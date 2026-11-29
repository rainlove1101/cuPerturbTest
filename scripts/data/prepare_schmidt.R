#!/usr/bin/env Rscript

args <- commandArgs(trailingOnly = TRUE)
project_root <- if (length(args) >= 1L) args[[1L]] else "/home/liuyq/jinleisun/cuPerturbTest"
input_path <- file.path(
  project_root, "data", "raw", "gse190604",
  "HuTcellsCRISPRaPerturbSeq_Re-stimulated.h5Seurat"
)
output_dir <- file.path(project_root, "data", "processed", "schmidt-2022-restimulated")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(Matrix)
  library(rhdf5)
})

if (!file.exists(input_path)) stop("Missing verified h5Seurat input: ", input_path)

read_factor <- function(path) {
  levels <- as.character(h5read(input_path, file.path(path, "levels")))
  values <- as.integer(h5read(input_path, file.path(path, "values")))
  factor(levels[values], levels = levels)
}

message("Reading raw RNA CSC arrays from h5Seurat")
dims <- as.integer(h5readAttributes(input_path, "assays/RNA/counts")$dims)
values <- as.double(h5read(input_path, "assays/RNA/counts/data"))
indices <- as.integer(h5read(input_path, "assays/RNA/counts/indices"))
indptr <- as.integer(h5read(input_path, "assays/RNA/counts/indptr"))
features <- as.character(h5read(input_path, "assays/RNA/features"))
cell_ids <- as.character(h5read(input_path, "cell.names"))
stopifnot(
  identical(dims, c(length(features), length(cell_ids))),
  length(indptr) == length(cell_ids) + 1L,
  length(values) == length(indices),
  indptr[[1L]] == 0L,
  tail(indptr, 1L) == length(values),
  !anyDuplicated(features),
  !anyDuplicated(cell_ids),
  all(values >= 0),
  all(values == floor(values))
)
response_matrix <- new(
  "dgCMatrix",
  x = values,
  i = indices,
  p = indptr,
  Dim = dims,
  Dimnames = list(features, cell_ids)
)
rm(values, indices, indptr)

donor <- as.character(h5read(input_path, "meta.data/donor"))
condition <- as.character(h5read(input_path, "meta.data/condition"))
guide_id <- read_factor("meta.data/guide_id")
gene <- read_factor("meta.data/gene")
crispr <- read_factor("meta.data/crispr")
n_count <- as.double(h5read(input_path, "meta.data/nCount_RNA"))
n_feature <- as.integer(h5read(input_path, "meta.data/nFeature_RNA"))
stopifnot(
  length(donor) == length(cell_ids),
  all(condition == "Re-stimulated"),
  all(as.character(guide_id) != ""),
  all((as.character(gene) == "NO-TARGET") == (as.character(crispr) == "NT"))
)

# One cell lacks a genetic donor call. Exclude it before defining donor blocks.
keep <- donor %in% c("Donor1", "Donor2")
response_matrix <- response_matrix[, keep, drop = FALSE]
cell_ids <- cell_ids[keep]
donor <- factor(donor[keep], levels = c("Donor1", "Donor2"))
guide_id <- droplevels(guide_id[keep])
gene <- droplevels(gene[keep])
crispr <- droplevels(crispr[keep])
n_count <- n_count[keep]
n_feature <- n_feature[keep]
well <- factor(sub("^.*-", "", cell_ids), levels = as.character(5:8))
stopifnot(!anyNA(well), identical(colnames(response_matrix), cell_ids))

guide_levels <- levels(guide_id)
grna_matrix <- sparseMatrix(
  i = as.integer(guide_id),
  j = seq_along(guide_id),
  x = rep.int(1, length(guide_id)),
  dims = c(length(guide_levels), length(cell_ids)),
  dimnames = list(guide_levels, cell_ids)
)
grna_matrix <- as(grna_matrix, "dgCMatrix")
targets <- sub("-[12]$", "", guide_levels)
targets[grepl("^NO-TARGET-", guide_levels)] <- "non-targeting"
grna_target_data_frame <- data.frame(
  grna_id = guide_levels,
  grna_target = targets,
  stringsAsFactors = FALSE
)

cell_metadata <- data.frame(
  cell_id = cell_ids,
  donor = donor,
  well = well,
  guide_id = as.character(guide_id),
  guide_target = as.character(gene),
  crispr = crispr,
  nCount_RNA = n_count,
  nFeature_RNA = n_feature,
  row.names = cell_ids,
  stringsAsFactors = FALSE
)
extra_covariates <- data.frame(
  donor = donor,
  well = well,
  row.names = cell_ids
)
positive_targets <- intersect(
  setdiff(unique(targets), "non-targeting"),
  rownames(response_matrix)
)
discovery_pairs <- unique(data.frame(
  grna_target = positive_targets,
  response_id = positive_targets,
  stringsAsFactors = FALSE
))

prepared <- list(
  response_matrix = response_matrix,
  grna_matrix = grna_matrix,
  extra_covariates = extra_covariates,
  grna_target_data_frame = grna_target_data_frame,
  response_names = rownames(response_matrix),
  discovery_pairs = discovery_pairs,
  cell_metadata = cell_metadata,
  source_metadata = data.frame(
    accession = "GSE190604",
    source_article = "Schmidt et al. Science 2022",
    assay = "primary human T-cell CRISPRa Perturb-seq, re-stimulated",
    moi = "low",
    donors = nlevels(donor),
    wells = nlevels(well),
    n_responses = nrow(response_matrix),
    n_grnas = nrow(grna_matrix),
    n_cells = ncol(response_matrix),
    n_non_targeting = sum(cell_metadata$crispr == "NT"),
    n_on_target_pairs = nrow(discovery_pairs),
    response_nnz = length(response_matrix@x),
    grna_nnz = length(grna_matrix@x),
    excluded_unassigned_donor_cells = sum(!keep),
    prepared_at = format(Sys.time(), "%Y-%m-%dT%H:%M:%OS%z"),
    stringsAsFactors = FALSE
  )
)

output_path <- file.path(output_dir, "sceptre-input.rds")
saveRDS(prepared, output_path, compress = FALSE)
write.csv(prepared$source_metadata, file.path(output_dir, "dataset-summary.csv"), row.names = FALSE)
write.csv(grna_target_data_frame, file.path(output_dir, "grna-target-map.csv"), row.names = FALSE)
write.csv(discovery_pairs, file.path(output_dir, "on-target-pairs.csv"), row.names = FALSE)
write.csv(
  as.data.frame.matrix(table(cell_metadata$donor, cell_metadata$well)),
  file.path(output_dir, "donor-well-cell-counts.csv")
)
message("Prepared ", output_path)
print(prepared$source_metadata)
