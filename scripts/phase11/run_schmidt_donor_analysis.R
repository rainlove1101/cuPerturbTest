#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) {
  stop(paste(
    "Usage: run_schmidt_donor_analysis.R <prepared.rds> <output-dir> <B>",
    "[negative-controls] [gpu|cpu_reference] [resample-chunk]"
  ))
}
input_path <- normalizePath(args[[1L]])
output_dir <- args[[2L]]
B <- as.integer(args[[3L]])
negative_controls <- if (length(args) >= 4L) as.integer(args[[4L]]) else 256L
donor_backend <- if (length(args) >= 5L) as.character(args[[5L]]) else "gpu"
donor_chunk <- if (length(args) >= 6L) as.integer(args[[6L]]) else 8192L
if (dir.exists(output_dir)) stop("Refusing to overwrite experiment directory: ", output_dir)
dir.create(output_dir, recursive = TRUE)
stopifnot(B >= 1L)
stopifnot(negative_controls >= 1L)
stopifnot(donor_backend %in% c("gpu", "cpu_reference"))
stopifnot(donor_chunk >= 1L)

suppressPackageStartupMessages({
  library(Matrix)
  library(sceptre)
  library(reticulate)
})
source("R/calibration_cells.R")

phases <- list()
record <- function(name, code) {
  started <- proc.time()[["elapsed"]]
  value <- force(code)
  phases[[length(phases) + 1L]] <<- data.frame(
    phase = name,
    elapsed_seconds = proc.time()[["elapsed"]] - started
  )
  write.csv(do.call(rbind, phases), file.path(output_dir, "phase-times.csv"), row.names = FALSE)
  value
}

prepared <- record("read_prepared_data", readRDS(input_path))
cell_metadata <- prepared$cell_metadata
pairs <- prepared$discovery_pairs[, c("grna_target", "response_id"), drop = FALSE]
s <- record("import_data", import_data(
  prepared$response_matrix,
  prepared$grna_matrix,
  prepared$grna_target_data_frame,
  extra_covariates = prepared$extra_covariates,
  response_names = prepared$response_names,
  moi = "low"
))
rm(prepared)
gc()
s <- record("set_analysis_parameters", set_analysis_parameters(
  s,
  discovery_pairs = pairs,
  positive_control_pairs = construct_positive_control_pairs(s),
  formula_object = "default",
  resampling_approximation = "no_approximation",
  side = "right"
))
s <- record("assign_grnas", assign_grnas(
  s, method = "thresholding", threshold = 1L, print_progress = FALSE
))
s <- record("run_qc", run_qc(s, p_mito_threshold = 0.1))
write.csv(s@discovery_pairs_with_info, file.path(output_dir, "pairs-with-qc.csv"), row.names = FALSE)
passing <- s@discovery_pairs_with_info
passing <- passing[passing$pass_qc, , drop = FALSE]
if (!nrow(passing)) stop("No on-target Schmidt pairs passed SCEPTRE QC")
passing <- passing[, c("response_id", "grna_group"), drop = FALSE]
passing$pair_type <- "positive_control"

cells_in_use <- s@cells_in_use
covariate_matrix <- s@covariate_matrix[cells_in_use, , drop = FALSE]
assignments <- s@grna_assignments$grna_group_idxs
all_nt_indices <- s@grna_assignments$all_nt_idxs
response_matrix <- as(sceptre:::get_response_matrix(s), "RsparseMatrix")
stopifnot(inherits(response_matrix, "dgRMatrix"))
row_index <- setNames(seq_len(nrow(response_matrix)), rownames(response_matrix))
get_y <- function(response_id) {
  sceptre:::load_csr_row(
    response_matrix@j,
    response_matrix@p,
    response_matrix@x,
    row_index[[response_id]],
    ncol(response_matrix)
  )[cells_in_use]
}

# SCEPTRE's automatic calibration constructor has no eligible pair on this
# already-restricted on-target analysis family. Construct the equivalent
# two-NT-guide panel directly and retain the same pairwise nonzero thresholds.
negative <- record("construct_two_nt_guide_negative_controls", {
  nt_names <- names(s@grna_assignments$indiv_nt_grna_idxs)
  nt_groups <- combn(nt_names, 2L, simplify = FALSE)
  target_responses <- unique(as.character(passing$response_id))
  eligible_responses <- setdiff(rownames(response_matrix), target_responses)
  eligible_responses <- eligible_responses[!grepl("^MT-", eligible_responses)]
  n_nonzero_total <- s@n_nonzero_tot_vector
  if (is.null(names(n_nonzero_total))) names(n_nonzero_total) <- rownames(response_matrix)
  eligible_responses <- eligible_responses[
    n_nonzero_total[eligible_responses] >= s@n_nonzero_trt_thresh + s@n_nonzero_cntrl_thresh
  ]
  set.seed(20260906L)
  rows <- list()
  seen <- new.env(parent = emptyenv())
  attempts <- 0L
  candidate_count <- max(negative_controls * 2L, negative_controls + 32L)
  while (length(rows) < candidate_count && attempts < 100000L) {
    attempts <- attempts + 1L
    response_id <- sample(eligible_responses, 1L)
    nt_group <- nt_groups[[sample.int(length(nt_groups), 1L)]]
    group <- paste(nt_group, collapse = "&")
    key <- paste(response_id, group, sep = "\r")
    if (exists(key, envir = seen, inherits = FALSE)) next
    treatment_indices <- unique(unlist(s@grna_assignments$indiv_nt_grna_idxs[nt_group]))
    selection <- low_moi_cell_selection(treatment_indices, all_nt_indices, TRUE)
    # SCEPTRE stores individual NT guide positions in the NT-only coordinate system.
    nt_response <- get_y(response_id)[selection$selected_cells]
    n_treatment <- sum(nt_response[selection$observed_indices] != 0)
    n_control <- sum(nt_response[-selection$observed_indices] != 0)
    if (n_treatment < s@n_nonzero_trt_thresh || n_control < s@n_nonzero_cntrl_thresh) next
    assign(key, TRUE, envir = seen)
    rows[[length(rows) + 1L]] <- data.frame(
      response_id = response_id,
      grna_group = group,
      pair_type = "negative_control",
      n_nonzero_trt = n_treatment,
      n_nonzero_cntrl = n_control,
      stringsAsFactors = FALSE
    )
  }
  if (length(rows) < candidate_count) {
    stop("Unable to construct the requested reserve of two-NT-guide controls")
  }
  do.call(rbind, rows)
})
write.csv(negative, file.path(output_dir, "negative-control-panel.csv"), row.names = FALSE)
panel <- rbind(
  passing,
  negative[, c("response_id", "grna_group", "pair_type"), drop = FALSE]
)
if (anyDuplicated(panel[, c("response_id", "grna_group")])) {
  stop("Positive and negative control panel contains duplicate hypotheses")
}

module <- reticulate::import("cuperturbtest.donor_inference", convert = TRUE)
engine <- module$DonorConditionalInference(
  as.integer(B), 20260906L, 1L, donor_backend,
  as.integer(64 * 1024^2), as.integer(donor_chunk)
)
propensity_rows <- list()
fit_count <- 0L
tested_count <- 0L
tested_negative <- 0L
skipped_rows <- list()
fit_records <- list()

record("fit_once_and_test_four_null_laws", {
  for (pair_index in seq_len(nrow(panel))) {
    pair <- panel[pair_index, , drop = FALSE]
    group <- as.character(pair$grna_group[[1L]])
    response_id <- as.character(pair$response_id[[1L]])
    pair_type <- as.character(pair$pair_type[[1L]])
    if (pair_type == "negative_control" && tested_negative >= negative_controls) next
    treatment_indices <- assignments[[group]]
    if (is.null(treatment_indices) && pair_type == "negative_control") {
      nt_names <- strsplit(group, "&", fixed = TRUE)[[1L]]
      treatment_indices <- unique(unlist(s@grna_assignments$indiv_nt_grna_idxs[nt_names]))
    }
    if (is.null(treatment_indices)) stop("No treatment indices for ", group)
    selection <- low_moi_cell_selection(
      treatment_indices, all_nt_indices, pair_type == "negative_control"
    )
    selected_cells <- selection$selected_cells
    observed <- selection$observed_indices
    current_covariates <- covariate_matrix[selected_cells, , drop = FALSE]
    y <- get_y(response_id)[selected_cells]
    if (pair_type == "negative_control") {
      stopifnot(sum(y[observed] != 0) >= s@n_nonzero_trt_thresh,
                sum(y[-observed] != 0) >= s@n_nonzero_cntrl_thresh)
    }
    fit <- sceptre:::perform_response_precomputation(y, current_covariates)
    piece <- sceptre:::compute_precomputation_pieces(
      expression_vector = y,
      covariate_matrix = current_covariates,
      fitted_coefs = fit$fitted_coefs,
      theta = fit$theta,
      full_test_stat = TRUE
    )
    fit_count <- fit_count + 1L
    observed_weighted_mass <- sum(piece$w[observed])
    observed_denominator <- observed_weighted_mass - sum(
      rowSums(piece$D[, observed, drop = FALSE]) ^ 2
    )
    observed_relative_margin <- observed_denominator / max(
      abs(observed_weighted_mass), .Machine$double.xmin
    )
    if (!is.finite(observed_denominator) || observed_denominator <= 0 ||
        observed_relative_margin <= 1e-10) {
      skipped_rows[[length(skipped_rows) + 1L]] <- data.frame(
        response_id = response_id,
        grna_group = group,
        pair_type = pair_type,
        observed_denominator = observed_denominator,
        observed_relative_margin = observed_relative_margin,
        reason = "nonpositive or near-zero observed full-score denominator",
        stringsAsFactors = FALSE
      )
      next
    }
    tested_count <- tested_count + 1L
    if (pair_type == "negative_control") tested_negative <- tested_negative + 1L
    fit_records[[length(fit_records) + 1L]] <- list(
      response_id = response_id,
      grna_group = group,
      pair_type = pair_type,
      piece = piece,
      selected_cells = selected_cells,
      observed = observed
    )
    if (pair_index %% 25L == 0L || pair_index == nrow(panel)) {
      message("Fitted ", pair_index, "/", nrow(panel), " candidate pairs")
    }
  }

  group_names <- unique(vapply(fit_records, `[[`, character(1L), "grna_group"))
  for (group_index in seq_along(group_names)) {
    group <- group_names[[group_index]]
    records <- fit_records[
      vapply(fit_records, `[[`, character(1L), "grna_group") == group
    ]
    pair_types <- unique(vapply(records, `[[`, character(1L), "pair_type"))
    if (length(pair_types) != 1L) stop("Mixed pair types for group ", group)
    pair_type <- pair_types[[1L]]
    selected_cells <- records[[1L]]$selected_cells
    observed <- records[[1L]]$observed
    if (!all(vapply(records, function(x) identical(x$selected_cells, selected_cells), logical(1L))) ||
        !all(vapply(records, function(x) identical(x$observed, observed), logical(1L)))) {
      stop("Inconsistent cell selection within group ", group)
    }
    response_ids <- vapply(records, `[[`, character(1L), "response_id")
    pieces <- lapply(records, `[[`, "piece")
    engine$prepare(
      pieces, array(response_ids, length(response_ids)), group,
      array(as.integer(observed - 1L), length(observed)), pair_type
    )
    engine$infer_global()

    original_positions <- cells_in_use[selected_cells]
    current_metadata <- cell_metadata[original_positions, , drop = FALSE]
    stopifnot(identical(rownames(current_metadata), colnames(response_matrix)[original_positions]))
    treatment <- integer(length(selected_cells))
    treatment[observed] <- 1L
    donor_blocks <- array(as.character(current_metadata$donor), length(selected_cells))
    donor_well_blocks <- array(
      as.character(interaction(current_metadata$donor, current_metadata$well, drop = TRUE)),
      length(selected_cells)
    )
    uniform <- array(rep.int(0.5, length(selected_cells)), length(selected_cells))
    engine$infer_conditional(uniform, donor_blocks, "donor_uniform")

    design <- model.matrix(~ donor + well, data = current_metadata)
    propensity_fit <- glm.fit(
      x = design,
      y = treatment,
      family = binomial(),
      control = glm.control(epsilon = 1e-9, maxit = 100L)
    )
    if (!isTRUE(propensity_fit$converged) || any(!is.finite(propensity_fit$coefficients))) {
      stop("Guide propensity model failed for ", group)
    }
    probability <- pmin(pmax(propensity_fit$fitted.values, 1e-8), 1 - 1e-8)
    engine$infer_conditional(
      array(probability, length(probability)), donor_blocks, "donor_weighted_well"
    )
    engine$infer_conditional(uniform, donor_well_blocks, "donor_well_uniform")
    propensity_rows[[length(propensity_rows) + 1L]] <- data.frame(
      grna_group = group,
      coefficient = names(propensity_fit$coefficients),
      estimate = as.numeric(propensity_fit$coefficients),
      iterations = propensity_fit$iter,
      converged = propensity_fit$converged,
      stringsAsFactors = FALSE
    )
    if (group_index %% 20L == 0L || group_index == length(group_names)) {
      message("Tested ", group_index, "/", length(group_names), " guide groups")
    }
  }
})
if (length(skipped_rows)) {
  write.csv(do.call(rbind, skipped_rows), file.path(output_dir, "skipped-invalid-pairs.csv"), row.names = FALSE)
} else {
  write.csv(data.frame(), file.path(output_dir, "skipped-invalid-pairs.csv"), row.names = FALSE)
}
if (tested_negative != negative_controls) {
  stop("Only ", tested_negative, " valid negative controls were tested")
}

summary <- record("write_results", engine$finish(output_dir))
write.csv(do.call(rbind, propensity_rows), file.path(output_dir, "propensity-coefficients.csv"), row.names = FALSE)
write.csv(
  data.frame(
    accession = "GSE190604",
    B = B,
    requested_pairs = nrow(pairs),
    passing_positive_pairs = nrow(passing),
    negative_control_candidates = nrow(negative),
    negative_control_pairs = tested_negative,
    total_tested_hypotheses = tested_count,
    tested_methods = 4L,
    donor_backend = donor_backend,
    donor_resample_chunk = donor_chunk,
    attempted_response_fit_count = fit_count,
    response_fit_count = tested_count,
    expected_without_reuse = tested_count * 4L,
    cells_after_qc = length(cells_in_use),
    complete = TRUE
  ),
  file.path(output_dir, "completed.csv"),
  row.names = FALSE
)
writeLines(capture.output(sessionInfo()), file.path(output_dir, "session-info.txt"))
print(summary)
