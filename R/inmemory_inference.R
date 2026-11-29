# In-process SCEPTRE score preparation. No reuse across unequal low-MOI cell sets.
# Linux fork workers are created BEFORE Python/CUDA initialization. Workers never
# call CUDA; all GPU work runs in the parent. Only bounded waves return dense tiles.
.cuperturb_fit_worker <- function(job) .cuperturb_worker_state$fit_job(job)

.cuperturb_high_jobs <- function(passing, responses, gene_chunk) {
  tiles <- unname(split(responses, ceiling(seq_along(responses)/gene_chunk)))
  claimed <- character()
  jobs <- lapply(tiles, function(ids) {
    panel <- passing[passing$response_id %in% ids, , drop=FALSE]
    required <- unique(as.character(panel$grna_group))
    new_groups <- setdiff(required, claimed)
    claimed <<- c(claimed, new_groups)
    list(ids=ids, required_groups=required, guide_groups=new_groups)
  })
  expected <- unique(as.character(passing$grna_group))
  stopifnot(setequal(claimed, expected), !anyDuplicated(claimed))
  jobs
}

.cuperturb_probability_tile <- function(Z, coefficients, groups, budget) {
  bytes <- length(groups)*nrow(Z)*8
  if (bytes > budget) {
    stop("Current guide probability tile exceeds explicit host budget; reduce gene_chunk")
  }
  linkinv <- stats::binomial()$linkinv
  values <- lapply(groups, function(group) {
    beta <- coefficients[[group]]
    if (is.null(beta)) stop("Missing guide coefficient for ", group)
    array(linkinv(as.numeric(Z %*% beta)), nrow(Z))
  })
  list(values=values, bytes=bytes)
}

.cuperturb_softplus <- function(x) pmax(x, 0) + log1p(exp(-abs(x)))

.cuperturb_guide_design <- function(Z) {
  Z <- as.matrix(Z); q <- ncol(Z)
  triangle <- which(upper.tri(matrix(FALSE, q, q), diag=TRUE), arr.ind=TRUE)
  quadratic <- vapply(seq_len(nrow(triangle)), function(k)
    Z[, triangle[k, 1L]]*Z[, triangle[k, 2L]], numeric(nrow(Z)))
  if (is.null(dim(quadratic))) quadratic <- matrix(quadratic, ncol=1L)
  list(x_sum=colSums(Z), xtx=crossprod(Z), triangle=triangle,
       quadratic=quadratic)
}

.cuperturb_batched_guide_coefficients <- function(assignments, groups, Z,
                                                   group_chunk=32L,
                                                   epsilon=1e-8,
                                                   maxit=25L,
                                                   design=NULL) {
  Z <- as.matrix(Z)
  n <- nrow(Z); q <- ncol(Z)
  stopifnot(n > q, q >= 1L, group_chunk >= 1L, length(groups) >= 1L,
            qr(Z)$rank == q, all(is.finite(Z)))
  groups <- as.character(groups)
  if (is.null(design)) design <- .cuperturb_guide_design(Z)
  stopifnot(identical(dim(design$xtx), c(q, q)), nrow(design$quadratic) == n)
  x_sum <- design$x_sum; xtx <- design$xtx
  triangle <- design$triangle; quadratic <- design$quadratic
  answer <- vector("list", length(groups)); names(answer) <- groups
  iterations <- integer(length(groups)); converged <- logical(length(groups))
  linkinv <- stats::binomial()$linkinv
  initial_working_response <- log(3) + 4/3
  initial_deviance <- 2*n*log(4/3)
  for (start in seq.int(1L, length(groups), by=group_chunk)) {
    take <- seq.int(start, min(length(groups), start+group_chunk-1L))
    local_groups <- groups[take]
    indices <- lapply(local_groups, function(group) as.integer(assignments[[group]]))
    if (any(vapply(indices, function(idx)
      anyNA(idx) || any(idx < 1L | idx > n) || anyDuplicated(idx), logical(1)))) {
      stop("Guide assignments must be unique one-based indices in the covariate rows")
    }
    xty <- vapply(indices, function(idx) colSums(Z[idx, , drop=FALSE]), numeric(q))
    if (is.null(dim(xty))) xty <- matrix(xty, ncol=1L)
    beta <- solve(xtx, initial_working_response*(2*xty-x_sum))
    old_deviance <- rep(initial_deviance, length(take))
    local_converged <- logical(length(take))
    for (iteration in seq_len(maxit)) {
      eta <- Z %*% beta
      mu <- linkinv(eta)
      observed_eta <- vapply(seq_along(indices), function(k)
        sum(eta[indices[[k]], k]), numeric(1))
      deviance <- 2*(colSums(.cuperturb_softplus(eta))-observed_eta)
      newly_converged <- !local_converged &
        abs(deviance-old_deviance)/(0.1+abs(deviance)) < epsilon
      iterations[take[newly_converged]] <- iteration
      local_converged <- local_converged | newly_converged
      if (all(local_converged)) break
      active <- which(!local_converged)
      weights <- mu[, active, drop=FALSE]*(1-mu[, active, drop=FALSE])
      score <- xty[, active, drop=FALSE]-crossprod(Z, mu[, active, drop=FALSE])
      packed <- crossprod(weights, quadratic)
      for (position in seq_along(active)) {
        k <- active[[position]]
        H <- matrix(0, q, q)
        H[triangle] <- packed[position, ]
        H[lower.tri(H)] <- t(H)[lower.tri(H)]
        beta[, k] <- beta[, k] + solve(H, score[, position])
      }
      old_deviance[active] <- deviance[active]
    }
    for (k in seq_along(take)) answer[[take[[k]]]] <- array(beta[, k], q)
    converged[take] <- local_converged
  }
  if (!all(converged)) stop("Batched guide IRLS did not converge for ", sum(!converged), " guide(s)")
  attr(answer, "iterations") <- iterations
  answer
}

run_inmemory_inference <- function(s, mode, output, B=5000L, workers=8L,
                                   gene_chunk=16L, probability_budget=512*1024^2,
                                   guide_fit_backend=c("sceptre", "batched"),
                                   guide_chunk=32L) {
  guide_fit_backend <- match.arg(guide_fit_backend)
  stopifnot(mode %in% c("low", "high"), workers >= 1L, gene_chunk >= 1L)
  passing <- s@discovery_pairs_with_info
  passing <- passing[passing$pass_qc, , drop=FALSE]
  stopifnot(nrow(passing) > 0, !anyDuplicated(passing[, c("grna_group", "response_id")]))
  cells <- s@cells_in_use
  Z <- s@covariate_matrix[cells, , drop=FALSE]
  mat <- as(sceptre:::get_response_matrix(s), "RsparseMatrix")
  # Convert once, as the official high-MOI dispatcher does, then load CSR rows.
  stopifnot(inherits(mat, "dgRMatrix"))
  row_index <- setNames(seq_len(nrow(mat)), rownames(mat))
  groups <- unique(as.character(passing$grna_group))
  responses <- unique(as.character(passing$response_id))
  assignments <- s@grna_assignments$grna_group_idxs
  get_y <- function(id) sceptre:::load_csr_row(mat@j, mat@p, mat@x,
                                              row_index[[id]], ncol(mat))[cells]
  fit_piece <- function(y, current_Z) {
    fit <- sceptre:::perform_response_precomputation(y, current_Z)
    p <- sceptre:::compute_precomputation_pieces(y, current_Z, fit$fitted_coefs,
                                                 fit$theta, full_test_stat=TRUE)
    list(a=array(p$a, length(p$a)), w=array(p$w, length(p$w)), D=p$D)
  }
  guide_design <- if (mode == "high" && guide_fit_backend == "batched")
    .cuperturb_guide_design(Z) else NULL
  split_tiles <- function(x) unname(split(x, ceiling(seq_along(x)/gene_chunk)))
  fit_job <- function(job) {
    if (mode == "high") {
      response_started <- proc.time()[["elapsed"]]
      fits <- lapply(job$ids, function(id) {
        y <- get_y(id)
        fit <- sceptre:::perform_response_precomputation(y, Z)
        list(y=array(y, length(y)), coefficients=array(fit$fitted_coefs, ncol(Z)), theta=fit$theta)
      })
      response_seconds <- proc.time()[["elapsed"]]-response_started
      guide_started <- proc.time()[["elapsed"]]
      job_guide_coefficients <- if (guide_fit_backend == "batched" && length(job$guide_groups)) {
        .cuperturb_batched_guide_coefficients(
          assignments, job$guide_groups, Z, guide_chunk, design=guide_design)
      } else {
        setNames(lapply(job$guide_groups, function(group)
          array(sceptre:::perform_grna_precomputation(
            assignments[[group]], Z, return_fitted_values=FALSE), ncol(Z))), job$guide_groups)
      }
      list(ids=job$ids, required_groups=job$required_groups, fits=fits,
           guide_coefficients=job_guide_coefficients,
           response_worker_seconds=response_seconds,
           guide_worker_seconds=proc.time()[["elapsed"]]-guide_started)
    } else {
      selection <- low_moi_cell_selection(assignments[[job$group]],
                                          s@grna_assignments$all_nt_idxs, FALSE)
      current_Z <- Z[selection$selected_cells, , drop=FALSE]
      list(ids=job$ids, group=job$group, observed=selection$observed_indices-1L,
           pieces=lapply(job$ids, function(id) fit_piece(get_y(id)[selection$selected_cells], current_Z)))
    }
  }
  started <- proc.time()[["elapsed"]]
  # Never fork a process that has initialized Python, even if CUDA was not used.
  if (reticulate::py_available(initialize=FALSE)) stop("Start a fresh R process before creating fitting workers")
  if (exists(".cuperturb_worker_state", envir=.GlobalEnv, inherits=FALSE)) stop("Fitting workers already active")
  # Install before fork, then send only job IDs and global wrapper functions.
  # Sending a closure with the local environment would serialize the entire
  # sparse dataset and SCEPTRE object on every wave, defeating shared memory.
  assign(".cuperturb_worker_state", list(fit_job=fit_job), envir=.GlobalEnv)
  on.exit(rm(".cuperturb_worker_state", envir=.GlobalEnv), add=TRUE)
  cluster <- if (workers > 1L) parallel::makeForkCluster(workers) else NULL
  on.exit(if (!is.null(cluster)) parallel::stopCluster(cluster), add=TRUE)
  mapped <- function(x, fun) if (is.null(cluster)) lapply(x, fun) else parallel::parLapplyLB(cluster, x, fun)
  jobs <- if (mode == "high") .cuperturb_high_jobs(passing, responses, gene_chunk) else unlist(lapply(groups, function(group) {
    ids <- as.character(passing$response_id[passing$grna_group == group])
    lapply(split_tiles(ids), function(tile) list(group=group, ids=tile))
  }), recursive=FALSE)
  # Queue the first high-MOI response jobs before Python/CUDA startup. Workers
  # were forked above and never touch Python; subsequent fits can overlap parent
  # conversion and GPU inference without increasing the CPU worker count.
  guide_coefficients <- list()
  next_job <- 1L
  active_jobs <- 0L
  idle_nodes <- integer()
  if (mode == "high" && !is.null(cluster)) {
    initial <- min(length(cluster), length(jobs))
    for (node in seq_len(initial)) {
      parallel:::sendCall(cluster[[node]], .cuperturb_fit_worker,
                          list(jobs[[next_job]]), tag=next_job)
      next_job <- next_job + 1L
      active_jobs <- active_jobs + 1L
    }
  }
  pipeline_started <- proc.time()[["elapsed"]]
  bridge_started <- proc.time()[["elapsed"]]
  module <- reticulate::import("cuperturbtest.inmemory", convert=TRUE)
  engine <- module$InMemoryInference(mode, as.integer(B), 20260905L)
  bridge_startup <- proc.time()[["elapsed"]]-bridge_started
  fit_seconds <- 0; inference_seconds <- 0
  guide_worker_seconds <- 0; response_worker_seconds <- 0
  peak_probability_tile_bytes <- 0
  process_tiles <- function(wave) {
    tick <- proc.time()[["elapsed"]]
    for (tile in wave) {
      if (mode == "high") {
        engine$prepare_fits(tile$fits, Z)
        panel <- passing[passing$response_id %in% tile$ids, , drop=FALSE]
        tile_groups <- unique(as.character(panel$grna_group))
        ids_by_group <- lapply(tile_groups, function(group)
          as.character(panel$response_id[panel$grna_group == group]))
        probability_tile <- .cuperturb_probability_tile(
          Z, guide_coefficients, tile_groups, probability_budget)
        peak_probability_tile_bytes <<- max(peak_probability_tile_bytes, probability_tile$bytes)
        engine$infer_prepared_groups(
          lapply(ids_by_group, function(ids) array(match(ids, tile$ids)-1L, length(ids))),
          lapply(ids_by_group, as.list), as.list(tile_groups),
          lapply(tile_groups, function(group) array(assignments[[group]]-1L, length(assignments[[group]]))),
          probability_tile$values)
        rm(probability_tile)
      } else {
        engine$infer(tile$pieces, as.list(tile$ids), tile$group,
                     array(tile$observed, length(tile$observed)))
      }
    }
    inference_seconds <<- inference_seconds + proc.time()[["elapsed"]]-tick
    rm(wave, tile)
  }
  if (mode == "high" && !is.null(cluster)) {
    completed <- 0L
    pending <- list()
    while (completed < length(jobs)) {
      result <- parallel:::recvOneResult(cluster)
      active_jobs <- active_jobs - 1L
      idle_nodes <- c(idle_nodes, result$node)
      if (inherits(result$value, "try-error")) stop(result$value)
      tile <- result$value
      response_worker_seconds <- response_worker_seconds + tile$response_worker_seconds
      guide_worker_seconds <- guide_worker_seconds + tile$guide_worker_seconds
      if (length(tile$guide_coefficients)) {
        guide_coefficients[names(tile$guide_coefficients)] <- tile$guide_coefficients
      }
      pending[[as.character(result$tag)]] <- tile
      repeat {
        ready <- which(vapply(pending, function(x)
          all(x$required_groups %in% names(guide_coefficients)), logical(1)))
        if (!length(ready)) break
        chosen <- ready[[which.min(as.integer(names(pending)[ready]))]]
        process_tiles(list(pending[[chosen]]))
        pending[[chosen]] <- NULL
        completed <- completed + 1L
      }
      # At most `workers` fitted tiles are active or waiting in the parent.
      # A slow dependency therefore cannot create an unbounded result queue.
      while (length(idle_nodes) && next_job <= length(jobs) &&
             active_jobs + length(pending) < workers) {
        node <- idle_nodes[[1L]]; idle_nodes <- idle_nodes[-1L]
        parallel:::sendCall(cluster[[node]], .cuperturb_fit_worker,
                            list(jobs[[next_job]]), tag=next_job)
        next_job <- next_job + 1L; active_jobs <- active_jobs + 1L
      }
      if (completed %% 8L == 0L || completed == length(jobs))
        message("Pipelined tiles ", completed, "/", length(jobs))
    }
  } else {
    for (wave_start in seq.int(1L, length(jobs), by=workers)) {
      indices <- seq.int(wave_start, min(length(jobs), wave_start+workers-1L))
      tick <- proc.time()[["elapsed"]]
      wave <- mapped(jobs[indices], .cuperturb_fit_worker)
      fit_seconds <- fit_seconds + proc.time()[["elapsed"]]-tick
      if (mode == "high") {
        for (tile in wave) if (length(tile$guide_coefficients))
          guide_coefficients[names(tile$guide_coefficients)] <- tile$guide_coefficients
      }
      process_tiles(wave)
      message("Memory tiles ", max(indices), "/", length(jobs))
    }
  }
  pipeline_seconds <- proc.time()[["elapsed"]]-pipeline_started
  engine$finish(output)
  write.csv(data.frame(mode=mode, pairs=nrow(passing), unique_responses=length(responses),
      unique_groups=length(groups), response_fits=if (mode == "high") length(responses) else nrow(passing),
      guide_fits=if (mode == "high") length(groups) else 0L,
      workers=workers, gene_chunk=gene_chunk,
      probability_cache_bytes=if (mode == "high") length(groups)*nrow(Z)*8 else 0,
      materialized_probability_cache_bytes=0,
      guide_coefficient_cache_bytes=if (mode == "high") length(groups)*ncol(Z)*8 else 0,
      peak_probability_tile_bytes=peak_probability_tile_bytes,
      guide_fit_backend=if (mode == "high") guide_fit_backend else NA_character_,
      guide_fit_seconds=guide_worker_seconds, response_fit_and_ipc_seconds=fit_seconds,
      response_fit_worker_seconds=response_worker_seconds,
      response_fit_gpu_pipeline_seconds=if (mode == "high" && !is.null(cluster)) pipeline_seconds else NA_real_,
      response_gpu_overlap_enabled=mode == "high" && !is.null(cluster),
      bridge_startup_seconds=bridge_startup, inference_and_bridge_seconds=inference_seconds,
      analysis_seconds=proc.time()[["elapsed"]]-started,
      intermediate_array_files=0), file.path(output, "integration-summary.csv"), row.names=FALSE)
  invisible(NULL)
}
