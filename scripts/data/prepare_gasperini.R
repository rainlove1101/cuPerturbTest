#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
project_root <- if (length(args) >= 1L) args[[1L]] else "/home/liuyq/jinleisun/cuPerturbTest"
raw_dir <- file.path(project_root, "data", "raw", "gasperini-2019-pilot-highmoi")
output_dir <- file.path(project_root, "data", "processed", "gasperini-2019-pilot-highmoi")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(Matrix)
  library(Biobase)
  library(data.table)
})

rds_path <- file.path(raw_dir, "GSE120861_pilot_highmoi_screen.cds.rds.gz")
pairs_path <- file.path(raw_dir, "GSE120861_gene_gRNAgroup_pair_table.pilot.txt.gz")
if (!file.exists(rds_path) || !file.exists(pairs_path)) stop("Gasperini source files are missing")

# GEO wrapped the already-compressed RDS in an additional gzip layer.
outer <- gzfile(rds_path, open = "rb")
inner <- gzcon(outer)
cds <- readRDS(inner)
close(inner)

object_attributes <- attributes(cds)
response_matrix <- get("exprs", envir = object_attributes[["assayData"]])
pheno <- pData(object_attributes[["phenoData"]])
feature <- pData(object_attributes[["featureData"]])
rm(cds, object_attributes)

if (!identical(colnames(response_matrix), rownames(pheno))) {
  stop("Expression columns and phenotype rows are not aligned")
}
if (!identical(rownames(response_matrix), rownames(feature))) {
  stop("Expression rows and feature rows are not aligned")
}

# Remove genes with no counts in the pilot while retaining stable Ensembl IDs.
keep_response <- Matrix::rowSums(response_matrix) > 0
response_matrix <- as(response_matrix[keep_response, , drop = FALSE], "dgCMatrix")
feature <- feature[keep_response, , drop = FALSE]
response_names <- as.character(feature$gene_short_name)
response_names[is.na(response_names) | response_names == ""] <- rownames(feature)[
  is.na(response_names) | response_names == ""
]

guide_columns <- names(pheno)[vapply(pheno, is.logical, logical(1L))]
if (length(guide_columns) < 100L) {
  stop("Failed to detect expanded high-MOI guide-group assignments")
}
message("Building sparse assignment matrix from ", length(guide_columns), " guide groups")
guide_dense <- as.matrix(pheno[, guide_columns, drop = FALSE])
storage.mode(guide_dense) <- "integer"
grna_matrix <- as(Matrix(t(guide_dense), sparse = TRUE), "dgCMatrix")
rm(guide_dense)
rownames(grna_matrix) <- guide_columns
colnames(grna_matrix) <- rownames(pheno)

is_nt <- grepl("^(random_|scrambled_|bassik_mch$)", guide_columns)
is_tss <- grepl("_TSS$", guide_columns)
targets <- guide_columns
targets[is_nt] <- "non-targeting"
# SCEPTRE constructs positive controls by matching grna_target to the response
# matrix row ID. The downloaded response rows are Ensembl IDs whereas TSS guide
# names use symbols, so resolve unambiguous symbols back to Ensembl IDs.
tss_symbols <- sub("_TSS$", "", guide_columns[is_tss])
symbol_counts <- table(response_names)
unique_symbol_to_id <- setNames(
  rownames(response_matrix)[symbol_counts[response_names] == 1L],
  response_names[symbol_counts[response_names] == 1L]
)
mapped_tss <- unname(unique_symbol_to_id[tss_symbols])
targets[is_tss] <- ifelse(is.na(mapped_tss), tss_symbols, mapped_tss)

grna_target_data_frame <- data.frame(
  grna_id = guide_columns,
  grna_target = targets,
  stringsAsFactors = FALSE
)
extra_covariates <- data.frame(
  batch = factor(pheno$sample),
  stringsAsFactors = TRUE,
  row.names = rownames(pheno)
)

published <- fread(pairs_path, sep = "\t", header = TRUE)
published_pairs <- unique(data.frame(
  grna_target = as.character(published$gRNAgroup),
  response_id = as.character(published$ENSG.targetgene),
  stringsAsFactors = FALSE
))
valid_enhancer_targets <- targets[!is_nt & !is_tss]
published_pairs <- published_pairs[
  published_pairs$grna_target %in% valid_enhancer_targets &
    published_pairs$response_id %in% rownames(response_matrix),
  ,
  drop = FALSE
]

prepared <- list(
  response_matrix = response_matrix,
  grna_matrix = grna_matrix,
  extra_covariates = extra_covariates,
  grna_target_data_frame = grna_target_data_frame,
  response_names = response_names,
  published_pairs = published_pairs,
  source_metadata = data.frame(
    accession = "GSE120861",
    assay = "Gasperini pilot high-MOI CRISPRi screen",
    moi = "high",
    n_responses = nrow(response_matrix),
    n_grna_groups = nrow(grna_matrix),
    n_cells = ncol(response_matrix),
    n_published_pairs = nrow(published_pairs),
    response_nnz = length(response_matrix@x),
    assignment_nnz = length(grna_matrix@x),
    prepared_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%OS%z"),
    stringsAsFactors = FALSE
  )
)

output_path <- file.path(output_dir, "sceptre-input.rds")
saveRDS(prepared, output_path, compress = FALSE)
write.csv(prepared$source_metadata, file.path(output_dir, "dataset-summary.csv"), row.names = FALSE)
write.csv(grna_target_data_frame, file.path(output_dir, "grna-target-map.csv"), row.names = FALSE)
write.csv(published_pairs, file.path(output_dir, "published-pairs.csv"), row.names = FALSE)
message("Prepared ", output_path)
print(prepared$source_metadata)
