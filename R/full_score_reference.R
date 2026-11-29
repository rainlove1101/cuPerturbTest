# Independent scalar reference for SCEPTRE's full negative-binomial score test.
#
# The functions here intentionally favor transparent loops over performance.
# They consume SCEPTRE's response-side precomputation (a, w, and D), so the
# Phase 1 equivalence test isolates the resampling score calculation that will
# later move to the GPU.

validate_full_score_inputs <- function(a, w, D) {
  if (!is.numeric(a) || !is.numeric(w) || !is.matrix(D)) {
    stop("a and w must be numeric vectors, and D must be a numeric matrix")
  }
  if (length(a) != length(w) || ncol(D) != length(a)) {
    stop("Incompatible dimensions among a, w, and D")
  }
  if (any(!is.finite(a)) || any(!is.finite(w)) || any(!is.finite(D))) {
    stop("a, w, and D must be finite")
  }
  invisible(TRUE)
}

full_score_reference <- function(a, w, D, treatment_indices) {
  validate_full_score_inputs(a, w, D)
  treatment_indices <- as.integer(treatment_indices)
  if (anyNA(treatment_indices) || any(treatment_indices < 1L) ||
      any(treatment_indices > length(a))) {
    stop("Treatment indices must be valid one-based cell indices")
  }

  numerator <- 0
  xwx <- 0
  for (cell in treatment_indices) {
    numerator <- numerator + a[[cell]]
    xwx <- xwx + w[[cell]]
  }

  projection <- 0
  if (nrow(D) > 0L) {
    for (row in seq_len(nrow(D))) {
      row_sum <- 0
      for (cell in treatment_indices) row_sum <- row_sum + D[row, cell]
      projection <- projection + row_sum * row_sum
    }
  }
  denominator_squared <- xwx - projection

  list(
    statistic = numerator / sqrt(denominator_squared),
    numerator = numerator,
    xwx = xwx,
    projection = projection,
    denominator_squared = denominator_squared
  )
}

empirical_p_value_reference <- function(null_statistics, observed, side_code) {
  side_code <- as.integer(side_code)
  if (side_code == -1L) {
    return((1 + sum(observed >= null_statistics)) / (1 + length(null_statistics)))
  }
  if (side_code == 1L) {
    return((1 + sum(observed <= null_statistics)) / (1 + length(null_statistics)))
  }
  if (side_code == 0L) {
    return(2 * min(
      empirical_p_value_reference(null_statistics, observed, -1L),
      empirical_p_value_reference(null_statistics, observed, 1L)
    ))
  }
  stop("side_code must be -1 (left), 0 (both), or 1 (right)")
}

fold_change_reference <- function(y, mu, treatment_indices) {
  treatment_indices <- as.integer(treatment_indices)
  n_treatment <- length(treatment_indices)
  sum_y <- 0
  sum_mu <- 0
  for (cell in treatment_indices) {
    sum_y <- sum_y + y[[cell]]
    sum_mu <- sum_mu + mu[[cell]]
  }
  fold_change <- (sum_y / n_treatment) / (sum_mu / n_treatment)
  squared_residual_sum <- 0
  for (cell in treatment_indices) {
    residual <- y[[cell]] - fold_change * mu[[cell]]
    squared_residual_sum <- squared_residual_sum + residual * residual
  }
  list(
    fold_change = fold_change,
    standard_error = sqrt(squared_residual_sum / (sum_mu * sum_mu))
  )
}

full_score_resampling_reference <- function(
    y,
    mu,
    a,
    w,
    D,
    observed_treatment_indices,
    synthetic_treatment_indices,
    side_code
) {
  observed <- full_score_reference(a, w, D, observed_treatment_indices)
  null_statistics <- vapply(
    synthetic_treatment_indices,
    function(indices) full_score_reference(a, w, D, indices)$statistic,
    numeric(1L)
  )
  effect <- fold_change_reference(y, mu, observed_treatment_indices)
  list(
    p = empirical_p_value_reference(null_statistics, observed$statistic, side_code),
    z_orig = observed$statistic,
    fc = effect$fold_change,
    se = effect$standard_error,
    resampling_dist = null_statistics,
    observed_components = observed
  )
}
