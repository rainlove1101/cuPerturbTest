#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 4L) {
  stop("Usage: export_sceptre_backend_batches.R <prepared.rds> <low|high> <pairs.csv> <output-dir>")
}
input_path <- normalizePath(args[[1L]])
moi <- match.arg(args[[2L]], c("low", "high"))
pairs_path <- normalizePath(args[[3L]])
output_dir <- args[[4L]]
export_scope <- if (length(args) >= 5L) match.arg(args[[5L]], c("discovery", "controls")) else "discovery"
max_controls_per_type <- if (length(args) >= 6L) as.integer(args[[6L]]) else 256L
max_genes_per_batch <- if (length(args) >= 7L) as.integer(args[[7L]]) else 16L
stopifnot(max_genes_per_batch >= 1L)
source("R/calibration_cells.R")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(Matrix)
  library(sceptre)
})

phase_rows <- list()
record_phase <- function(name, code) {
  gc()
  timing <- system.time(value <- force(code))
  phase_rows[[length(phase_rows) + 1L]] <<- data.frame(
    phase = name,
    elapsed_seconds = unname(timing[["elapsed"]]),
    user_seconds = unname(timing[["user.self"]]),
    system_seconds = unname(timing[["sys.self"]])
  )
  write.csv(do.call(rbind, phase_rows), file.path(output_dir, "phase-times.csv"), row.names = FALSE)
  value
}

write_numeric <- function(path, values) {
  connection <- file(path, open = "wb")
  on.exit(close(connection))
  writeBin(as.double(values), connection, size = 8L, endian = "little")
}
write_integer <- function(path, values) {
  connection <- file(path, open = "wb")
  on.exit(close(connection))
  writeBin(as.integer(values), connection, size = 4L, endian = "little")
}

prepared <- record_phase("read_prepared_data", readRDS(input_path))
discovery_pairs <- read.csv(pairs_path, stringsAsFactors = FALSE)
discovery_pairs <- discovery_pairs[, c("grna_target", "response_id"), drop = FALSE]

s <- record_phase("import_data", import_data(
  response_matrix = prepared$response_matrix,
  grna_matrix = prepared$grna_matrix,
  extra_covariates = prepared$extra_covariates,
  grna_target_data_frame = prepared$grna_target_data_frame,
  response_names = prepared$response_names,
  moi = moi
))
positive_control_pairs <- construct_positive_control_pairs(s)
formula_object <- if (moi == "high") {
  ~ log(response_n_umis) + log(response_n_nonzero) + log(grna_n_nonzero + 1) + batch
} else {
  "default"
}
s <- record_phase("set_analysis_parameters", set_analysis_parameters(
  sceptre_object = s,
  discovery_pairs = discovery_pairs,
  positive_control_pairs = positive_control_pairs,
  formula_object = formula_object,
  resampling_approximation = "no_approximation",
  side = "left"
))
s <- record_phase("assign_grnas", assign_grnas(
  s, method = "thresholding", threshold = 1L, print_progress = FALSE
))
s <- record_phase("run_qc", run_qc(s, p_mito_threshold = 0.1))
if (export_scope == "controls") {
  set.seed(20260905L)
  s <- record_phase("construct_negative_controls", sceptre:::run_calibration_check_pt_1(
    s,
    n_calibration_pairs = max_controls_per_type
  ))
}

pairs_with_info <- s@discovery_pairs_with_info
write.csv(pairs_with_info, file.path(output_dir, "pairs-with-qc.csv"), row.names = FALSE)
if (export_scope == "discovery") {
  passing <- pairs_with_info[pairs_with_info$pass_qc, , drop = FALSE]
  passing$pair_type <- "discovery"
} else {
  positive <- s@positive_control_pairs_with_info
  positive <- positive[positive$pass_qc, c("response_id", "grna_group"), drop = FALSE]
  positive$pair_type <- "positive_control"
  negative <- s@negative_control_pairs[, c("response_id", "grna_group"), drop = FALSE]
  negative$pair_type <- "negative_control"
  set.seed(20260905L)
  if (nrow(positive) > max_controls_per_type) {
    positive <- positive[sample.int(nrow(positive), max_controls_per_type), , drop = FALSE]
  }
  if (nrow(negative) > max_controls_per_type) {
    negative <- negative[sample.int(nrow(negative), max_controls_per_type), , drop = FALSE]
  }
  passing <- rbind(positive, negative)
  write.csv(passing, file.path(output_dir, "control-pairs.csv"), row.names = FALSE)
}
if (!nrow(passing)) stop("No pairs passed SCEPTRE QC")

cells_in_use <- s@cells_in_use
covariate_matrix <- s@covariate_matrix[cells_in_use, , drop = FALSE]
grna_assignments <- s@grna_assignments
assignments <- grna_assignments$grna_group_idxs
all_nt_indices <- s@grna_assignments$all_nt_idxs
response_matrix <- prepared$response_matrix
response_fit_cache <- new.env(parent = emptyenv())

get_response <- function(response_id, selected_cells) {
  as.numeric(response_matrix[response_id, cells_in_use[selected_cells], drop = TRUE])
}

get_high_fit <- function(response_id) {
  if (!exists(response_id, envir = response_fit_cache, inherits = FALSE)) {
    y <- get_response(response_id, seq_along(cells_in_use))
    fit <- sceptre:::perform_response_precomputation(y, covariate_matrix)
    assign(response_id, fit, envir = response_fit_cache)
  }
  get(response_id, envir = response_fit_cache, inherits = FALSE)
}

group_ids <- unique(as.character(passing$grna_group))
batch_rows <- unlist(lapply(group_ids, function(group) {
  rows <- which(passing$grna_group == group)
  split(rows, ceiling(seq_along(rows) / max_genes_per_batch))
}), recursive = FALSE)
manifest_rows <- vector("list", length(batch_rows))
record_phase("fit_and_export_batches", {
  for (batch_index in seq_along(batch_rows)) {
    pair_rows <- passing[batch_rows[[batch_index]], , drop = FALSE]
    group_id <- as.character(pair_rows$grna_group[[1L]])
    response_ids <- as.character(pair_rows$response_id)
    treatment_indices <- assignments[[group_id]]
    if (is.null(treatment_indices) && pair_rows$pair_type[[1L]] == "negative_control") {
      nt_names <- strsplit(group_id, "&", fixed = TRUE)[[1L]]
      treatment_indices <- unique(unlist(grna_assignments$indiv_nt_grna_idxs[nt_names]))
    }
    if (is.null(treatment_indices)) stop("No assignment indices for group ", group_id)
    if (moi == "low") {
      selection <- low_moi_cell_selection(
        treatment_indices, all_nt_indices,
        pair_rows$pair_type[[1L]] == "negative_control"
      )
      selected_cells <- selection$selected_cells
      observed_indices <- selection$observed_indices
      current_covariates <- covariate_matrix[selected_cells, , drop = FALSE]
      probabilities <- NULL
    } else {
      selected_cells <- seq_along(cells_in_use)
      observed_indices <- treatment_indices
      current_covariates <- covariate_matrix
      probabilities <- sceptre:::perform_grna_precomputation(
        trt_idxs = treatment_indices,
        covariate_matrix = current_covariates,
        return_fitted_values = TRUE
      )
    }

    pieces <- vector("list", length(response_ids))
    for (gene_index in seq_along(response_ids)) {
      response_id <- response_ids[[gene_index]]
      y <- get_response(response_id, selected_cells)
      fit <- if (moi == "low") {
        sceptre:::perform_response_precomputation(y, current_covariates)
      } else {
        get_high_fit(response_id)
      }
      pieces[[gene_index]] <- sceptre:::compute_precomputation_pieces(
        expression_vector = y,
        covariate_matrix = current_covariates,
        fitted_coefs = fit$fitted_coefs,
        theta = fit$theta,
        full_test_stat = TRUE
      )
    }

    batch_name <- sprintf("batch-%04d", batch_index)
    batch_dir <- file.path(output_dir, "batches", batch_name)
    dir.create(batch_dir, recursive = TRUE, showWarnings = FALSE)
    a_matrix <- do.call(rbind, lapply(pieces, `[[`, "a"))
    w_matrix <- do.call(rbind, lapply(pieces, `[[`, "w"))
    D_values <- unlist(lapply(pieces, function(piece) as.double(t(piece$D))), use.names = FALSE)
    write_numeric(file.path(batch_dir, "a-row-major.f64"), t(a_matrix))
    write_numeric(file.path(batch_dir, "w-row-major.f64"), t(w_matrix))
    write_numeric(file.path(batch_dir, "D-row-major.f64"), D_values)
    write_integer(file.path(batch_dir, "observed-zero-based.i32"), observed_indices - 1L)
    if (!is.null(probabilities)) {
      write_numeric(file.path(batch_dir, "probabilities.f64"), probabilities)
    }
    write.csv(
      data.frame(
        batch = batch_name,
        mode = moi,
        grna_group = group_id,
        n_genes = length(response_ids),
        n_cells = length(selected_cells),
        n_covariates = ncol(current_covariates),
        n_treated = length(observed_indices),
        stringsAsFactors = FALSE
      ),
      file.path(batch_dir, "metadata.csv"),
      row.names = FALSE
    )
    write.csv(
      data.frame(
        gene_index = seq_along(response_ids) - 1L,
        response_id = response_ids,
        pair_type = pair_rows$pair_type
      ),
      file.path(batch_dir, "genes.csv"),
      row.names = FALSE
    )
    manifest_rows[[batch_index]] <- data.frame(
      batch = batch_name,
      grna_group = group_id,
      n_genes = length(response_ids),
      n_cells = length(selected_cells),
      n_covariates = ncol(current_covariates),
      n_treated = length(observed_indices),
      stringsAsFactors = FALSE
    )
    write.csv(do.call(rbind, manifest_rows[seq_len(batch_index)]),
              file.path(output_dir, "batch-manifest.csv"), row.names = FALSE)
    message("Exported batch ", batch_index, "/", length(batch_rows))
  }
})

manifest <- do.call(rbind, manifest_rows)
write.csv(manifest, file.path(output_dir, "batch-manifest.csv"), row.names = FALSE)
write.csv(
  data.frame(
    mode = moi,
    export_scope = export_scope,
    requested_pairs = if (export_scope == "discovery") nrow(discovery_pairs) else nrow(passing),
    passing_pairs = nrow(passing),
    batches = nrow(manifest),
    cells_after_qc = length(cells_in_use),
    sceptre_version = as.character(packageVersion("sceptre")),
    stringsAsFactors = FALSE
  ),
  file.path(output_dir, "export-summary.csv"),
  row.names = FALSE
)
writeLines(capture.output(sessionInfo()), file.path(output_dir, "session-info.txt"))
message("Exported ", nrow(passing), " passing pairs in ", nrow(manifest), " guide batches")
