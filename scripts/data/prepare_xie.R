args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(Matrix))
root <- "data/processed/xie-2019-mosaic"
response <- as(readMM(file.path(root, "response.mtx")), "dgCMatrix")
grna <- as(readMM(file.path(root, "grna.mtx")), "dgCMatrix")
genes <- read.csv(file.path(root, "genes.csv"))
cells <- read.csv(file.path(root, "cells.csv"))
groups <- read.csv(file.path(root, "groups.csv"))
dimnames(response) <- list(genes$response_id, cells$cell_id)
dimnames(grna) <- list(groups$grna_id, cells$cell_id)
top <- names(sort(Matrix::rowSums(response), decreasing=TRUE))[seq_len(500L)]
candidate_pairs <- expand.grid(grna_target=groups$grna_target, response_id=top, stringsAsFactors=FALSE)
x <- list(response_matrix=response, grna_matrix=grna,
          extra_covariates=data.frame(batch=factor(cells$batch), row.names=cells$cell_id),
          grna_target_data_frame=groups, response_names=genes$response_name,
          published_pairs=candidate_pairs,
          source_metadata=list(accession="GSE129837", pair_scope="prespecified top-abundance gene x region panel; NOT published hits"))
saveRDS(x, file.path(root, "sceptre-input.rds"), compress=FALSE)
cat("Prepared", ncol(response), "cells", nrow(response), "genes", nrow(grna), "regions\n")
