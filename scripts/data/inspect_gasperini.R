#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 1L) stop("Usage: inspect_gasperini.R <cds.rds.gz>")
path <- args[[1L]]
suppressPackageStartupMessages({
  library(Matrix)
  library(Biobase)
})
# GEO wrapped an already-compressed RDS in an additional gzip layer.
outer <- gzfile(path, open = "rb")
inner <- gzcon(outer)
on.exit(close(inner), add = TRUE)
obj <- readRDS(inner)
cat("class:", paste(class(obj), collapse = ","), "\n")
cat("typeof:", typeof(obj), " isS4:", isS4(obj), "\n")
cat("object_size_bytes:", as.numeric(object.size(obj)), "\n")
if (isS4(obj)) {
  # Attribute access works even when the legacy monocle class definition is
  # unavailable; this is enough to audit the serialized container safely.
  object_attributes <- attributes(obj)
  cat("attributes:", paste(names(object_attributes), collapse = ","), "\n")
  assay_data <- object_attributes[["assayData"]]
  cat("assayData_objects:", paste(ls(assay_data), collapse = ","), "\n")
  for (object_name in ls(assay_data)) {
    nested <- get(object_name, envir = assay_data)
    cat("assay:", object_name, "class:", class(nested)[[1L]], "dim:", paste(dim(nested), collapse = "x"), "\n")
  }
  pheno <- pData(object_attributes[["phenoData"]])
  feature <- pData(object_attributes[["featureData"]])
  cat("pheno_dim:", paste(dim(pheno), collapse = "x"), "columns:", paste(names(pheno), collapse = ","), "\n")
  cat("feature_dim:", paste(dim(feature), collapse = "x"), "columns:", paste(names(feature), collapse = ","), "\n")
  print(utils::head(pheno[, seq_len(min(10L, ncol(pheno))), drop = FALSE], 2L))
  print(utils::head(feature, 2L))
} else {
  str(obj, max.level = 1L)
}
