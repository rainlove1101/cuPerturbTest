#!/usr/bin/env Rscript
args <- commandArgs(trailingOnly=TRUE)
if (length(args) < 5L) stop("Usage: run_integrated.R input.rds low|high pairs.csv output gpu|cpu [B] [workers]")
input <- args[[1]]; mode <- match.arg(args[[2]], c("low", "high"))
pairs_path <- args[[3]]; output <- args[[4]]; backend <- match.arg(args[[5]], c("gpu", "cpu"))
B <- if (length(args)>=6L) as.integer(args[[6]]) else 5000L
workers <- if (length(args)>=7L) as.integer(args[[7]]) else 8L
guide_fit_backend <- Sys.getenv("CUPERTURBTEST_GUIDE_FIT_BACKEND", "sceptre")
guide_chunk <- as.integer(Sys.getenv("CUPERTURBTEST_GUIDE_CHUNK", "32"))
gene_chunk <- as.integer(Sys.getenv("CUPERTURBTEST_GENE_CHUNK", "16"))
stopifnot(B >= 1L, workers >= 1L, gene_chunk >= 1L)
if (dir.exists(output)) stop("Refusing to overwrite existing experiment directory: ", output)
dir.create(output, recursive=TRUE)
suppressPackageStartupMessages({library(Matrix); library(sceptre)})
source("R/calibration_cells.R")
source("R/inmemory_inference.R")
phases <- list()
record <- function(name, code) {
  tick <- proc.time()[["elapsed"]]; value <- force(code)
  phases[[length(phases)+1L]] <<- data.frame(phase=name, elapsed_seconds=proc.time()[["elapsed"]]-tick)
  write.csv(do.call(rbind, phases), file.path(output, "phase-times.csv"), row.names=FALSE)
  value
}
prepared <- record("read_prepared_data", readRDS(input))
pairs <- read.csv(pairs_path, stringsAsFactors=FALSE)[, c("grna_target", "response_id")]
stopifnot(!anyDuplicated(pairs))
s <- record("import_data", import_data(prepared$response_matrix, prepared$grna_matrix,
    prepared$grna_target_data_frame, extra_covariates=prepared$extra_covariates,
    response_names=prepared$response_names, moi=mode))
rm(prepared); gc()
s <- record("set_analysis_parameters", set_analysis_parameters(s, discovery_pairs=pairs,
    positive_control_pairs=construct_positive_control_pairs(s),
    formula_object=if (mode == "high") ~ log(response_n_umis) + log(response_n_nonzero) + log(grna_n_nonzero+1) + batch else "default",
    resampling_approximation="no_approximation", side="left"))
s <- record("assign_grnas", assign_grnas(s, method="thresholding", threshold=1L, print_progress=FALSE))
s <- record("run_qc", run_qc(s, p_mito_threshold=.1))
write.csv(s@discovery_pairs_with_info, file.path(output, "pairs-with-qc.csv"), row.names=FALSE)
s@B1 <- B; s@B2 <- 0L; s@B3 <- 0L
set.seed(20260905L)
if (backend == "gpu") {
  record("analysis_and_write_results", run_inmemory_inference(
    s, mode, output, B, workers, gene_chunk=gene_chunk,
    guide_fit_backend=guide_fit_backend, guide_chunk=guide_chunk))
} else {
  s <- record("analysis", run_discovery_analysis(s, print_progress=FALSE,
       parallel=workers>1L, n_processors=if (workers>1L) workers else "auto"))
  record("write_results", write.csv(get_result(s, "run_discovery_analysis"),
       file.path(output, "pair-results.csv"), row.names=FALSE))
}
writeLines(capture.output(sessionInfo()), file.path(output, "session-info.txt"))
write.csv(data.frame(backend=backend, mode=mode, B=B, workers=workers,
    requested_pairs=nrow(pairs), passing_pairs=sum(s@discovery_pairs_with_info$pass_qc),
    complete=TRUE), file.path(output, "completed.csv"), row.names=FALSE)
