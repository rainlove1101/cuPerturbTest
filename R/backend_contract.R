#' Write one version-0.1.0 cuPerturbTest file-boundary batch.
#'
#' This public handoff keeps SCEPTRE null fitting in R and serializes only the
#' post-precomputation arrays consumed by the Python/CUDA backend. Matrices are
#' written little-endian in C row-major order.
#'
#' @param path Output batch directory.
#' @param a,w Numeric matrices with dimensions genes by cells.
#' @param D Numeric array with dimensions genes by covariates by cells.
#' @param observed Integer vector of zero-based treated-cell indices.
#' @param grna_group Stable guide/group identifier.
#' @param mode Either `low` or `high`.
#' @param probabilities Required length-cells vector for high MOI.
#' @param response_ids Optional response identifiers, one per gene.
#' @return Invisibly, the normalized output path.
write_cuperturbtest_batch <- function(
    path, a, w, D, observed, grna_group, mode,
    probabilities = NULL, response_ids = rownames(a)) {
  mode <- match.arg(mode, c("low", "high"))
  if (!is.matrix(a) || !is.matrix(w) || !identical(dim(a), dim(w))) {
    stop("a and w must be numeric matrices with identical dimensions")
  }
  if (!is.numeric(a) || !is.numeric(w) || any(!is.finite(a)) ||
      any(!is.finite(w)) || any(w < 0)) {
    stop("a and w must be finite numeric arrays and w must be nonnegative")
  }
  expected_d <- c(nrow(a), dim(D)[2], ncol(a))
  if (length(dim(D)) != 3L || !identical(as.integer(dim(D)), as.integer(expected_d)) ||
      !is.numeric(D) || any(!is.finite(D))) {
    stop("D must be finite with dimensions genes by covariates by cells")
  }
  observed <- as.integer(observed)
  if (anyNA(observed) || any(observed < 0L) || any(observed >= ncol(a)) ||
      anyDuplicated(observed)) {
    stop("observed must contain unique zero-based cell indices")
  }
  if (is.null(response_ids)) response_ids <- sprintf("response_%d", seq_len(nrow(a)))
  if (length(response_ids) != nrow(a) || anyNA(response_ids)) {
    stop("response_ids must contain one nonmissing identifier per gene")
  }
  if (mode == "high") {
    if (!is.numeric(probabilities) || length(probabilities) != ncol(a) ||
        any(!is.finite(probabilities)) || any(probabilities < 0 | probabilities > 1)) {
      stop("high-MOI probabilities must be a finite length-cells vector in [0, 1]")
    }
  } else if (!is.null(probabilities)) {
    stop("low-MOI batches must not supply Bernoulli probabilities")
  }

  dir.create(path, recursive = TRUE, showWarnings = FALSE)
  write.csv(data.frame(
    contract_version = "0.1.0", mode = mode, grna_group = as.character(grna_group),
    n_genes = nrow(a), n_cells = ncol(a), n_covariates = dim(D)[2],
    n_treated = length(observed), stringsAsFactors = FALSE
  ), file.path(path, "metadata.csv"), row.names = FALSE, quote = TRUE)
  write.csv(data.frame(
    gene_index = seq_len(nrow(a)) - 1L,
    response_id = as.character(response_ids), stringsAsFactors = FALSE
  ), file.path(path, "genes.csv"), row.names = FALSE, quote = TRUE)
  writeBin(as.double(t(a)), file.path(path, "a-row-major.f64"), size = 8L, endian = "little")
  writeBin(as.double(t(w)), file.path(path, "w-row-major.f64"), size = 8L, endian = "little")
  writeBin(as.double(aperm(D, c(3, 2, 1))), file.path(path, "D-row-major.f64"), size = 8L, endian = "little")
  writeBin(observed, file.path(path, "observed-zero-based.i32"), size = 4L, endian = "little")
  if (mode == "high") {
    writeBin(as.double(probabilities), file.path(path, "probabilities.f64"), size = 8L, endian = "little")
  }
  invisible(normalizePath(path, mustWork = TRUE))
}
