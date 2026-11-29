# Cross-language compact-fit reference, independent of matrix layout/eigen signs.
suppressPackageStartupMessages({library(sceptre); library(reticulate)})
source("R/inmemory_inference.R")
module <- import("cuperturbtest.inmemory", convert=TRUE)
set.seed(2718L)
Z <- cbind(1, matrix(rnorm(101L*3L), ncol=3L))
y <- rpois(101L, exp(Z %*% c(.3, .1, -.2, .05)))
fit <- sceptre:::perform_response_precomputation(y, Z)
reference <- sceptre:::compute_precomputation_pieces(y, Z, fit$fitted_coefs, fit$theta, TRUE)
actual <- module$pieces_from_fits(list(list(y=array(y, length(y)),
    coefficients=array(fit$fitted_coefs, ncol(Z)), theta=fit$theta)), Z)
stopifnot(max(abs(actual[[1]][1, ]-reference$a)) < 1e-12,
          max(abs(actual[[2]][1, ]-reference$w)) < 1e-12)
for (i in seq_len(50L)) {
  idx <- sample.int(101L, 23L)
  rquad <- sum(rowSums(reference$D[, idx, drop=FALSE])^2)
  pyquad <- sum(rowSums(actual[[3]][1, , idx])^2)
  stopifnot(abs(rquad-pyquad) < 1e-10)
}
cat("R compact-fit full-score equivalence: 50 projections passed\n")

# Phase 9: every guide fit is assigned exactly once, while later response tiles
# retain the dependency without triggering a duplicate fit.
passing <- data.frame(
  grna_group=c("g1", "g2", "g1", "g3", "g2"),
  response_id=c("r1", "r1", "r2", "r3", "r4"),
  stringsAsFactors=FALSE)
jobs <- .cuperturb_high_jobs(passing, unique(passing$response_id), 2L)
stopifnot(length(jobs) == 2L,
          identical(unlist(lapply(jobs, `[[`, "guide_groups")), c("g1", "g2", "g3")),
          identical(jobs[[2L]]$required_groups, c("g3", "g2")))

# Reconstructing a probability tile from the retained glm.fit coefficients uses
# the same R matrix product/link inverse as the upstream fitted-value path.
set.seed(31415L)
Zg <- cbind(1, matrix(rnorm(200L*2L), ncol=2L))
idx <- sort(sample.int(nrow(Zg), 31L))
guide_fit <- stats::glm.fit(y=replace(integer(nrow(Zg)), idx, 1L), x=Zg,
                            family=stats::binomial())
tile <- .cuperturb_probability_tile(
  Zg, list(g=array(guide_fit$coefficients, ncol(Zg))), "g", 2^20)
stopifnot(identical(tile$values[[1L]], array(guide_fit$fitted.values, nrow(Zg))),
          tile$bytes == nrow(Zg)*8)
failed <- try(.cuperturb_probability_tile(
  Zg, list(g=guide_fit$coefficients), "g", 1L), silent=TRUE)
stopifnot(inherits(failed, "try-error"))
cat("R bounded guide scheduling/probability tile checks passed\n")

# The optional batched IRLS path is checked against the upstream glm.fit
# coefficients and fitted probabilities, not only against its own equations.
assignments <- list(g1=idx, g2=sort(sample.int(nrow(Zg), 47L)))
batched <- .cuperturb_batched_guide_coefficients(
  assignments, names(assignments), Zg, group_chunk=2L)
for (group in names(assignments)) {
  y <- replace(integer(nrow(Zg)), assignments[[group]], 1L)
  reference <- stats::glm.fit(y=y, x=Zg, family=stats::binomial())
  coefficient_error <- max(abs(batched[[group]]-reference$coefficients))
  probability_error <- max(abs(stats::binomial()$linkinv(Zg %*% batched[[group]])-
                               reference$fitted.values))
  stopifnot(coefficient_error < 1e-7, probability_error < 1e-8)
}
cat("R batched guide IRLS agrees with upstream glm.fit on the fixture\n")
