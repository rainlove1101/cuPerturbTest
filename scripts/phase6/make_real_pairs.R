args <- commandArgs(trailingOnly=TRUE)
suppressPackageStartupMessages(library(Matrix))
x <- readRDS(args[[1]])
mode <- args[[2]]
n <- as.integer(args[[3]])
set.seed(20260905L)
if (mode == "high") {
  pairs <- unique(x$published_pairs[, c("grna_target", "response_id")])
} else {
  targets <- setdiff(unique(x$grna_target_data_frame$grna_target), "non-targeting")
  totals <- Matrix::rowSums(x$response_matrix)
  genes <- names(sort(totals, decreasing=TRUE))[seq_len(min(2000L, length(totals)))]
  pairs <- expand.grid(grna_target=targets, response_id=genes, stringsAsFactors=FALSE)
  pairs <- pairs[pairs$grna_target != pairs$response_id, ]
}
stopifnot(nrow(pairs) >= n)
pairs <- pairs[sample.int(nrow(pairs), n), ]
stopifnot(!anyDuplicated(pairs))
write.csv(pairs, args[[4]], row.names=FALSE)
