#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 3L) {
  stop("Usage: run_gse314342_donor_analysis.R <panel-dir> <output-dir> <B> [resample-chunk]")
}
panel_dir <- normalizePath(args[[1L]])
output_dir <- args[[2L]]
B <- as.integer(args[[3L]])
resample_chunk <- if (length(args) >= 4L) as.integer(args[[4L]]) else 8192L
if (dir.exists(output_dir)) stop("Refusing to overwrite output directory: ", output_dir)
dir.create(output_dir, recursive = TRUE)
stopifnot(B >= 1L, resample_chunk >= 1L)

suppressPackageStartupMessages({
  library(sceptre)
  library(reticulate)
})

phases <- list()
record <- function(name, code) {
  started <- proc.time()[["elapsed"]]
  value <- force(code)
  phases[[length(phases) + 1L]] <<- data.frame(
    phase = name, elapsed_seconds = proc.time()[["elapsed"]] - started
  )
  write.csv(do.call(rbind, phases), file.path(output_dir, "phase-times.csv"), row.names = FALSE)
  value
}

np <- import("numpy", convert = FALSE)
counts <- record("read_compact_panel", {
  value <- py_to_r(np$load(file.path(panel_dir, "response-counts.npy"), allow_pickle = FALSE))
  storage.mode(value) <- "integer"
  value
})
cells <- read.csv(file.path(panel_dir, "cells.csv.gz"), stringsAsFactors = FALSE)
responses <- read.csv(file.path(panel_dir, "responses.csv"), stringsAsFactors = FALSE)
positive <- read.csv(file.path(panel_dir, "positive-pairs.csv"), stringsAsFactors = FALSE)
negative <- read.csv(file.path(panel_dir, "negative-pairs.csv"), stringsAsFactors = FALSE)
panel <- rbind(positive, negative)
stopifnot(nrow(counts) == nrow(responses), ncol(counts) == nrow(cells))
stopifnot(identical(responses$response_index, seq_len(nrow(responses)) - 1L))
response_row <- setNames(seq_len(nrow(responses)), responses$response_id)

module <- import("cuperturbtest.donor_inference", convert = TRUE)
engine <- module$DonorConditionalInference(
  as.integer(B), 20260906L, -1L, "gpu",
  as.integer(64 * 1024^2), as.integer(resample_chunk)
)

fit_rows <- list()
propensity_rows <- list()
burden_rows <- list()
tested_hypotheses <- 0L
tested_groups <- 0L

standardize <- function(x) {
  sx <- sd(x)
  if (!is.finite(sx) || sx == 0) return(rep.int(0, length(x)))
  (x - mean(x)) / sx
}

make_library_blocks <- function(donor, total_counts) {
  result <- character(length(donor))
  for (d in unique(donor)) {
    selected <- which(donor == d)
    ranks <- rank(total_counts[selected], ties.method = "average")
    bins <- pmin(5L, pmax(1L, ceiling(5 * ranks / length(selected))))
    result[selected] <- paste(d, bins, sep = ":q")
  }
  result
}

record("fit_once_and_test_four_null_laws", {
  groups <- unique(panel$grna_group)
  for (group_index in seq_along(groups)) {
    group <- groups[[group_index]]
    rows <- panel[panel$grna_group == group, , drop = FALSE]
    pair_type <- unique(rows$pair_type)
    if (length(pair_type) != 1L) stop("Mixed pair types for group ", group)
    if (pair_type == "positive_control") {
      selected <- which(cells$guide_type == "non-targeting" | cells$assigned_target == group)
      treatment <- cells$assigned_target[selected] == group
    } else {
      selected <- which(cells$guide_type == "non-targeting")
      treatment <- cells$assigned_guide[selected] == group
    }
    current <- cells[selected, , drop = FALSE]
    observed <- which(treatment)
    donor <- as.character(current$donor_id)
    if (any(table(donor[treatment]) == 0L) || length(unique(donor[treatment])) != 4L) {
      stop("Treatment burden is absent in a donor for group ", group)
    }
    design_data <- data.frame(
      donor = factor(donor),
      log_total = standardize(log1p(current$total_counts)),
      pct_mt = standardize(current$pct_mt)
    )
    covariates <- model.matrix(~ donor + log_total + pct_mt, design_data)

    pieces <- list()
    valid_response_ids <- character()
    for (response_id in rows$response_id) {
      y <- counts[response_row[[response_id]], selected]
      fit_started <- proc.time()[["elapsed"]]
      fit <- sceptre:::perform_response_precomputation(y, covariates)
      piece <- sceptre:::compute_precomputation_pieces(
        expression_vector = y,
        covariate_matrix = covariates,
        fitted_coefs = fit$fitted_coefs,
        theta = fit$theta,
        full_test_stat = TRUE
      )
      weighted_mass <- sum(piece$w[observed])
      denominator <- weighted_mass - sum(rowSums(piece$D[, observed, drop = FALSE]) ^ 2)
      relative_margin <- denominator / max(abs(weighted_mass), .Machine$double.xmin)
      valid <- is.finite(denominator) && denominator > 0 && relative_margin > 1e-10
      fit_rows[[length(fit_rows) + 1L]] <- data.frame(
        grna_group = group,
        response_id = response_id,
        pair_type = pair_type,
        n_cells = length(selected),
        n_treated = length(observed),
        theta = fit$theta,
        denominator = denominator,
        relative_margin = relative_margin,
        fit_seconds = proc.time()[["elapsed"]] - fit_started,
        valid = valid,
        stringsAsFactors = FALSE
      )
      if (valid) {
        pieces[[length(pieces) + 1L]] <- piece
        valid_response_ids <- c(valid_response_ids, response_id)
      }
    }
    if (!length(pieces)) next

    engine$prepare(
      pieces, array(valid_response_ids, length(valid_response_ids)), group,
      array(as.integer(observed - 1L), length(observed)), pair_type
    )
    engine$infer_global()
    uniform <- array(rep.int(0.5, length(selected)), length(selected))
    donor_blocks <- array(donor, length(selected))
    engine$infer_conditional(uniform, donor_blocks, "donor_uniform")

    propensity_design <- model.matrix(~ donor + log_total + pct_mt, design_data)
    propensity <- glm.fit(
      x = propensity_design,
      y = as.integer(treatment),
      family = binomial(),
      control = glm.control(epsilon = 1e-9, maxit = 100L)
    )
    if (!isTRUE(propensity$converged) || any(!is.finite(propensity$coefficients))) {
      stop("QC-sensitivity propensity fit failed for ", group)
    }
    probability <- pmin(pmax(propensity$fitted.values, 1e-8), 1 - 1e-8)
    engine$infer_conditional(
      array(probability, length(probability)), donor_blocks,
      "donor_qc_weighted_sensitivity"
    )
    library_blocks <- make_library_blocks(donor, current$total_counts)
    engine$infer_conditional(
      uniform, array(library_blocks, length(library_blocks)),
      "donor_library_quintile_sensitivity"
    )

    propensity_rows[[length(propensity_rows) + 1L]] <- data.frame(
      grna_group = group,
      coefficient = names(propensity$coefficients),
      estimate = as.numeric(propensity$coefficients),
      iterations = propensity$iter,
      converged = propensity$converged,
      stringsAsFactors = FALSE
    )
    burden <- table(factor(donor, levels = unique(cells$donor_id)), treatment)
    for (d in rownames(burden)) {
      burden_rows[[length(burden_rows) + 1L]] <- data.frame(
        grna_group = group,
        donor_id = d,
        treated = as.integer(burden[d, "TRUE"]),
        controls = as.integer(burden[d, "FALSE"]),
        prevalence = as.integer(burden[d, "TRUE"]) / sum(burden[d, ]),
        stringsAsFactors = FALSE
      )
    }
    tested_groups <- tested_groups + 1L
    tested_hypotheses <- tested_hypotheses + length(valid_response_ids)
    if (group_index %% 10L == 0L || group_index == length(groups)) {
      message("Tested ", group_index, "/", length(groups), " groups")
    }
  }
})

summary <- record("write_results", engine$finish(output_dir))
fit_frame <- do.call(rbind, fit_rows)
write.csv(fit_frame, file.path(output_dir, "fit-diagnostics.csv"), row.names = FALSE)
write.csv(do.call(rbind, propensity_rows), file.path(output_dir, "propensity-coefficients.csv"), row.names = FALSE)
write.csv(do.call(rbind, burden_rows), file.path(output_dir, "donor-burdens.csv"), row.names = FALSE)
write.csv(
  data.frame(
    accession = "GSE314342",
    condition = "Stim8hr",
    biological_donors = length(unique(cells$donor_id)),
    input_panel_cells = nrow(cells),
    B = B,
    resample_chunk = resample_chunk,
    requested_hypotheses = nrow(panel),
    tested_hypotheses = tested_hypotheses,
    tested_groups = tested_groups,
    invalid_score_hypotheses = sum(!fit_frame$valid),
    tested_methods = 4L,
    complete = tested_hypotheses == nrow(panel)
  ),
  file.path(output_dir, "completed.csv"), row.names = FALSE
)
writeLines(capture.output(sessionInfo()), file.path(output_dir, "session-info.txt"))
print(summary)
