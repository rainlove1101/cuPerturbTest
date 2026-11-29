source("R/backend_contract.R")

output <- tempfile("cuperturbtest-r-contract-")
a <- matrix(as.double(1:6), nrow = 2, byrow = TRUE)
w <- matrix(as.double(7:12), nrow = 2, byrow = TRUE)
D <- array(as.double(1:12), dim = c(2, 2, 3))
write_cuperturbtest_batch(
  output, a, w, D, observed = c(0L, 2L), grna_group = "guide-A",
  mode = "high", probabilities = c(0.1, 0.2, 0.3),
  response_ids = c("gene-A", "gene-B")
)

stopifnot(identical(
  readBin(file.path(output, "a-row-major.f64"), "double", 6, size = 8, endian = "little"),
  c(1, 2, 3, 4, 5, 6)
))
stopifnot(identical(
  readBin(file.path(output, "D-row-major.f64"), "double", 12, size = 8, endian = "little"),
  c(1, 5, 9, 3, 7, 11, 2, 6, 10, 4, 8, 12)
))
stopifnot(identical(
  readBin(file.path(output, "observed-zero-based.i32"), "integer", 2, size = 4, endian = "little"),
  c(0L, 2L)
))
unlink(output, recursive = TRUE)
cat("R file-boundary contract passed\n")

