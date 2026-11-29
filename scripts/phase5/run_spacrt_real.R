#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
process_started <- proc.time()[["elapsed"]]
if (length(args) < 3L) {
  stop("usage: run_spacrt_real.R PREPARED_RDS PAIRS_CSV OUTPUT_DIR [MAX_PAIRS]")
}
input_path <- normalizePath(args[[1L]])
pairs_path <- normalizePath(args[[2L]])
output_dir <- args[[3L]]
max_pairs <- if (length(args) >= 4L) as.integer(args[[4L]]) else Inf
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(Matrix)
  library(sceptre)
  library(spacrt)
})

prepared <- readRDS(input_path)
pairs <- read.csv(pairs_path, stringsAsFactors = FALSE)
pairs <- pairs[, c("grna_target", "response_id"), drop = FALSE]
s <- import_data(
  response_matrix = prepared$response_matrix,
  grna_matrix = prepared$grna_matrix,
  extra_covariates = prepared$extra_covariates,
  grna_target_data_frame = prepared$grna_target_data_frame,
  response_names = prepared$response_names,
  moi = "high"
)
positive <- construct_positive_control_pairs(s)
s <- set_analysis_parameters(
  s,
  discovery_pairs = pairs,
  positive_control_pairs = positive,
  formula_object = ~ log(response_n_umis) + log(response_n_nonzero) +
    log(grna_n_nonzero + 1) + batch,
  resampling_approximation = "no_approximation",
  side = "left"
)
s <- assign_grnas(s, method = "thresholding", threshold = 1L, print_progress = FALSE)
s <- run_qc(s, p_mito_threshold = 0.1)
passing <- s@discovery_pairs_with_info
passing <- passing[passing$pass_qc, , drop = FALSE]
if (is.finite(max_pairs)) passing <- head(passing, max_pairs)

cells_in_use <- s@cells_in_use
Z <- s@covariate_matrix[cells_in_use, , drop = FALSE]
# spaCRT adds an intercept internally; remove SCEPTRE's constant column.
varying <- apply(Z, 2L, function(column) diff(range(column)) > 0)
Z <- Z[, varying, drop = FALSE]
assignments <- s@grna_assignments$grna_group_idxs
response_matrix <- prepared$response_matrix

fit_x_cache <- new.env(parent = emptyenv())
fit_y_cache <- new.env(parent = emptyenv())
fit_seconds <- 0
fit_x <- function(group) {
  if (!exists(group, fit_x_cache, inherits = FALSE)) {
    X <- integer(length(cells_in_use))
    X[assignments[[group]]] <- 1L
    fit_start <- proc.time()[["elapsed"]]
    fitted <- spacrt:::fit_single_model(X, Z, "binomial", "glm", NULL)
    fit_seconds <<- fit_seconds + proc.time()[["elapsed"]] - fit_start
    assign(group, fitted, fit_x_cache)
  }
  get(group, fit_x_cache, inherits = FALSE)
}
fit_y <- function(response_id, Y) {
  if (!exists(response_id, fit_y_cache, inherits = FALSE)) {
    fit_start <- proc.time()[["elapsed"]]
    fitted <- spacrt:::fit_single_model(Y, Z, "negative.binomial", "glm", NULL)
    fit_seconds <<- fit_seconds + proc.time()[["elapsed"]] - fit_start
    assign(response_id, fitted, fit_y_cache)
  }
  get(response_id, fit_y_cache, inherits = FALSE)
}

result_rows <- vector("list", nrow(passing))
started_all <- proc.time()[["elapsed"]]
for (index in seq_len(nrow(passing))) {
  group <- as.character(passing$grna_group[[index]])
  response_id <- as.character(passing$response_id[[index]])
  X <- integer(length(cells_in_use))
  X[assignments[[group]]] <- 1L
  Y <- as.numeric(response_matrix[response_id, cells_in_use, drop = TRUE])
  started <- proc.time()[["elapsed"]]
  value <- tryCatch(
    spaCRT(
      X = X,
      Y = Y,
      Z = Z,
      family = list(XZ = "binomial", YZ = "negative.binomial"),
      fitted = list(XZ = fit_x(group), YZ = fit_y(response_id, Y)),
      alternative = "less"
    ),
    error = function(error) error
  )
  elapsed <- proc.time()[["elapsed"]] - started
  if (inherits(value, "error")) {
    result_rows[[index]] <- data.frame(
      grna_target = group, response_id = response_id,
      test_stat = NA_real_, p_value = NA_real_, spa_success = FALSE,
      elapsed_seconds = elapsed, error = conditionMessage(value)
    )
  } else {
    result_rows[[index]] <- data.frame(
      grna_target = group, response_id = response_id,
      test_stat = unname(value$test_stat), p_value = unname(value$p_value),
      spa_success = isTRUE(value$spa.success), elapsed_seconds = elapsed,
      error = ""
    )
  }
  if (index %% 25L == 0L) message("spaCRT ", index, "/", nrow(passing))
}
results <- do.call(rbind, result_rows)
write.csv(results, file.path(output_dir, "spacrt-results.csv"), row.names = FALSE)
summary <- data.frame(
  requested_pairs = nrow(pairs),
  passing_pairs = nrow(passing),
  finite_results = sum(is.finite(results$p_value)),
  spa_successes = sum(results$spa_success),
  fallback_or_error = sum(!results$spa_success),
  elapsed_seconds = proc.time()[["elapsed"]] - started_all,
  fitting_seconds = fit_seconds,
  testing_and_loop_seconds = proc.time()[["elapsed"]] - started_all - fit_seconds,
  input_to_results_seconds = proc.time()[["elapsed"]] - process_started,
  spacrt_version = as.character(packageVersion("spacrt")),
  sceptre_version = as.character(packageVersion("sceptre"))
)
write.csv(summary, file.path(output_dir, "spacrt-summary.csv"), row.names = FALSE)
writeLines(capture.output(sessionInfo()), file.path(output_dir, "session-info.txt"))
print(summary)
if (summary$finite_results != summary$passing_pairs) quit(status = 1L)
