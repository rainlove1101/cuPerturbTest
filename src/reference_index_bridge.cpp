#include <Rcpp.h>
#include <vector>

using namespace Rcpp;

// This bridge only transports deterministic index fixtures across the R/C++
// boundary. It contains no score-test implementation.

// [[Rcpp::export]]
SEXP index_list_to_xptr(List one_based_indices) {
  auto* output = new std::vector<std::vector<int>>(one_based_indices.size());
  for (R_xlen_t i = 0; i < one_based_indices.size(); ++i) {
    IntegerVector current = one_based_indices[i];
    std::vector<int> converted(current.size());
    for (R_xlen_t j = 0; j < current.size(); ++j) {
      if (IntegerVector::is_na(current[j]) || current[j] < 1) {
        delete output;
        stop("Indices must be positive and one-based");
      }
      converted[j] = current[j] - 1;
    }
    (*output)[i] = converted;
  }
  XPtr<std::vector<std::vector<int>>> pointer(output, true);
  return pointer;
}

// [[Rcpp::export]]
List xptr_to_index_list(SEXP pointer_sexp) {
  XPtr<std::vector<std::vector<int>>> pointer(pointer_sexp);
  List output(pointer->size());
  for (std::size_t i = 0; i < pointer->size(); ++i) {
    const std::vector<int>& current = (*pointer)[i];
    IntegerVector converted(current.size());
    for (std::size_t j = 0; j < current.size(); ++j) {
      converted[j] = current[j] + 1;
    }
    output[i] = converted;
  }
  return output;
}
