#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
project_root <- if (length(args) >= 1L) args[[1L]] else "/home/liuyq/jinleisun/cuPerturbTest"
raw_dir <- file.path(project_root, "data", "raw", "papalexi-2021-eccite")
extracted_dir <- file.path(raw_dir, "extracted")
output_dir <- file.path(project_root, "data", "processed", "papalexi-2021-eccite")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(data.table)
  library(Matrix)
})

read_dense_counts <- function(path, row_id_name) {
  message("Reading ", basename(path))
  tab <- fread(path, sep = "\t", header = TRUE, check.names = FALSE)
  ids <- as.character(tab[[1L]])
  tab[[1L]] <- NULL
  cell_ids <- names(tab)
  dense <- as.matrix(tab)
  storage.mode(dense) <- "integer"
  rm(tab)
  sparse <- as(dense, "dgCMatrix")
  rm(dense)
  rownames(sparse) <- ids
  colnames(sparse) <- cell_ids
  attr(sparse, "row_id_name") <- row_id_name
  sparse
}

response_path <- file.path(extracted_dir, "GSM4633614_ECCITE_cDNA_counts.tsv.gz")
grna_path <- file.path(extracted_dir, "GSM4633618_ECCITE_GDO_counts.tsv.gz")
barcode_path <- file.path(extracted_dir, "GSM4633618_ECCITE_GDO_Barcodes.csv.gz")
metadata_path <- file.path(raw_dir, "GSE153056_ECCITE_metadata.tsv.gz")
required <- c(response_path, grna_path, barcode_path, metadata_path)
if (any(!file.exists(required))) {
  stop("Missing input files: ", paste(required[!file.exists(required)], collapse = ", "))
}

response_matrix <- read_dense_counts(response_path, "gene_id")
grna_matrix <- read_dense_counts(grna_path, "guide_sequence")

guide_map <- fread(barcode_path, header = FALSE, col.names = c("guide_sequence", "grna_id"))
if (all(rownames(grna_matrix) %in% guide_map$grna_id)) {
  # GEO's processed GDO table already uses human-readable gRNA IDs.
  grna_ids <- rownames(grna_matrix)
} else {
  guide_order <- match(rownames(grna_matrix), guide_map$guide_sequence)
  if (anyNA(guide_order)) stop("Not every GDO row has a barcode mapping")
  grna_ids <- guide_map$grna_id[guide_order]
  rownames(grna_matrix) <- grna_ids
}

metadata <- fread(metadata_path, sep = "\t", header = TRUE, check.names = FALSE)
cell_ids <- as.character(metadata[[1L]])
metadata[[1L]] <- NULL
if (!identical(colnames(response_matrix), colnames(grna_matrix))) {
  stop("RNA and GDO cell orders differ")
}
if (!setequal(colnames(response_matrix), cell_ids)) {
  stop("Count matrices and metadata contain different cells")
}
metadata <- metadata[match(colnames(response_matrix), cell_ids)]

# The published GDO table has a non-zero floor across most guide/cell entries.
# Use the authors' per-cell guide call from the accompanying metadata to form
# the low-MOI one-hot assignment matrix, rather than re-thresholding that table.
assigned_index <- match(as.character(metadata$guide_ID), grna_ids)
assigned_cells <- which(!is.na(assigned_index))
grna_matrix <- sparseMatrix(
  i = assigned_index[assigned_cells],
  j = assigned_cells,
  x = rep.int(1L, length(assigned_cells)),
  dims = c(length(grna_ids), ncol(response_matrix)),
  dimnames = list(grna_ids, colnames(response_matrix))
)
grna_matrix <- as(grna_matrix, "dgCMatrix")

extra_covariates <- data.frame(
  replicate = factor(metadata$replicate),
  row.names = colnames(response_matrix)
)
if (length(unique(metadata$con)) > 1L) {
  extra_covariates$condition <- factor(metadata$con)
}

targets <- sub("g[0-9]+$", "", grna_ids)
targets[grepl("^(NT|eGFP)g[0-9]+$", grna_ids)] <- "non-targeting"
# The guide library uses the protein alias PDL1; the response matrix uses CD274.
targets[targets == "PDL1"] <- "CD274"
grna_target_data_frame <- data.frame(
  grna_id = grna_ids,
  grna_target = targets,
  stringsAsFactors = FALSE
)

prepared <- list(
  response_matrix = response_matrix,
  grna_matrix = grna_matrix,
  extra_covariates = extra_covariates,
  grna_target_data_frame = grna_target_data_frame,
  response_names = rownames(response_matrix),
  source_metadata = data.frame(
    accession = "GSE153056",
    assay = "ECCITE-seq pooled CRISPR screen",
    moi = "low",
    n_responses = nrow(response_matrix),
    n_grnas = nrow(grna_matrix),
    n_cells = ncol(response_matrix),
    response_nnz = length(response_matrix@x),
    grna_nnz = length(grna_matrix@x),
    prepared_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%OS%z"),
    stringsAsFactors = FALSE
  )
)

output_path <- file.path(output_dir, "sceptre-input.rds")
saveRDS(prepared, output_path, compress = FALSE)
write.csv(prepared$source_metadata, file.path(output_dir, "dataset-summary.csv"), row.names = FALSE)
write.csv(grna_target_data_frame, file.path(output_dir, "grna-target-map.csv"), row.names = FALSE)
message("Prepared ", output_path)
print(prepared$source_metadata)
