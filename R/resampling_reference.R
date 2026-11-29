# Transparent fixed-budget resampling generators for the Phase 1 CPU oracle.
# These use base R's RNG and are not expected to reproduce SCEPTRE's Boost RNG
# stream. Numerical equivalence is assessed by passing their generated indices
# to both score implementations.

with_reference_seed <- function(seed, code) {
  had_seed <- exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  if (had_seed) old_seed <- get(".Random.seed", envir = .GlobalEnv, inherits = FALSE)
  on.exit({
    if (had_seed) {
      assign(".Random.seed", old_seed, envir = .GlobalEnv)
    } else if (exists(".Random.seed", envir = .GlobalEnv, inherits = FALSE)) {
      rm(".Random.seed", envir = .GlobalEnv)
    }
  }, add = TRUE)
  set.seed(as.integer(seed))
  force(code)
}

generate_low_moi_permutation_indices <- function(n_cells, n_treated, B, seed) {
  n_cells <- as.integer(n_cells)
  n_treated <- as.integer(n_treated)
  B <- as.integer(B)
  if (anyNA(c(n_cells, n_treated, B)) || n_cells < 1L || B < 1L ||
      n_treated < 1L || n_treated > n_cells) {
    stop("Require n_cells >= n_treated >= 1 and B >= 1")
  }
  with_reference_seed(seed, {
    replicate(
      B,
      sort(sample.int(n_cells, size = n_treated, replace = FALSE)),
      simplify = FALSE
    )
  })
}

generate_high_moi_crt_indices <- function(probabilities, B, seed) {
  probabilities <- as.numeric(probabilities)
  B <- as.integer(B)
  if (length(probabilities) < 1L || any(!is.finite(probabilities)) ||
      any(probabilities < 0 | probabilities > 1) || is.na(B) || B < 1L) {
    stop("Require finite probabilities in [0, 1] and B >= 1")
  }
  with_reference_seed(seed, {
    lapply(seq_len(B), function(unused) which(runif(length(probabilities)) < probabilities))
  })
}

generate_reference_resamples <- function(
    mode,
    B,
    seed,
    n_cells = NULL,
    n_treated = NULL,
    probabilities = NULL
) {
  mode <- match.arg(mode, c("low_moi_permutation", "high_moi_crt"))
  if (mode == "low_moi_permutation") {
    return(generate_low_moi_permutation_indices(n_cells, n_treated, B, seed))
  }
  generate_high_moi_crt_indices(probabilities, B, seed)
}

run_fixed_budget_reference <- function(
    mode,
    y,
    mu,
    a,
    w,
    D,
    observed_treatment_indices,
    B,
    seed,
    side_code,
    probabilities = NULL
) {
  synthetic <- generate_reference_resamples(
    mode = mode,
    B = B,
    seed = seed,
    n_cells = length(y),
    n_treated = length(observed_treatment_indices),
    probabilities = probabilities
  )
  result <- full_score_resampling_reference(
    y = y,
    mu = mu,
    a = a,
    w = w,
    D = D,
    observed_treatment_indices = observed_treatment_indices,
    synthetic_treatment_indices = synthetic,
    side_code = side_code
  )
  result$synthetic_treatment_indices <- synthetic
  result
}
