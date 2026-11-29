"""Raw CUDA full-score kernel for pre-generated sparse treatment indices."""

from __future__ import annotations

from time import perf_counter

import cupy as cp
import numpy as np

from .tail_comparison import reference_rows, CUDA_RADIUS
from .cupy_full_score import FullScoreResult, _as_gene_arrays
from .diagnostics import (
    DenominatorDiagnostics,
    InvalidDenominatorError,
    enforce_denominator_policy,
    observed_score_components,
)


_CUDA_SOURCE = CUDA_RADIUS + r"""
__device__ __forceinline__ double atomic_min_double(double* address, double value) {
  unsigned long long* bits = (unsigned long long*)address;
  unsigned long long old = *bits;
  while (value < __longlong_as_double(old)) {
    const unsigned long long assumed = old;
    old = atomicCAS(bits, assumed, __double_as_longlong(value));
    if (old == assumed) break;
  }
  return __longlong_as_double(old);
}

extern "C" __global__
void observed_full_score(
    const double* a, const double* w, const double* D,
    const int* observed_indices, const int n_observed,
    const int n_genes, const int n_covariates, const int n_cells,
    double* observed) {
  const int gene = blockDim.x * blockIdx.x + threadIdx.x;
  if (gene >= n_genes) return;
  double numerator = 0.0;
  double weighted_mass = 0.0;
  double coordinates[16];
  for (int q = 0; q < n_covariates; ++q) coordinates[q] = 0.0;
  for (int position = 0; position < n_observed; ++position) {
    const int cell = observed_indices[position];
    numerator += a[gene * n_cells + cell];
    weighted_mass += w[gene * n_cells + cell];
    for (int q = 0; q < n_covariates; ++q) {
      coordinates[q] += D[(gene * n_covariates + q) * n_cells + cell];
    }
  }
  double projection = 0.0;
  for (int q = 0; q < n_covariates; ++q) projection += coordinates[q] * coordinates[q];
  observed[gene] = numerator / sqrt(weighted_mass - projection);
}

extern "C" __global__
void fused_sparse_full_score(
    const double* a, const double* w, const double* D,
    const long long* offsets, const int* indices,
    const double* observed, const int n_samples, const int n_genes,
    const int n_covariates, const int n_cells, const int side_code,
    unsigned long long* counts_left, unsigned long long* counts_right,
    const double absolute_tolerance, const double relative_tolerance,
    unsigned long long* denominator_nonpositive,
    unsigned long long* denominator_near_zero,
    double* minimum_denominator, double* minimum_relative_margin,
    const int save_null, double* null_statistics,
    const int save_losses, unsigned char* loss_indicators) {
  const int task = blockDim.x * blockIdx.x + threadIdx.x;
  const int n_tasks = n_samples * n_genes;
  if (task >= n_tasks) return;
  const int sample = task / n_genes;
  const int gene = task - sample * n_genes;
  double numerator = 0.0;
  double weighted_mass = 0.0;
  double coordinates[16];
  for (int q = 0; q < n_covariates; ++q) coordinates[q] = 0.0;
  for (long long position = offsets[sample]; position < offsets[sample + 1]; ++position) {
    const int cell = indices[position];
    numerator += a[gene * n_cells + cell];
    weighted_mass += w[gene * n_cells + cell];
    for (int q = 0; q < n_covariates; ++q) {
      coordinates[q] += D[(gene * n_covariates + q) * n_cells + cell];
    }
  }
  double projection = 0.0;
  for (int q = 0; q < n_covariates; ++q) projection += coordinates[q] * coordinates[q];
  const double denominator = weighted_mass - projection;
  const double scale = fmax(fabs(weighted_mass), 2.2250738585072014e-308);
  const double relative_margin = denominator / scale;
  atomic_min_double(&minimum_denominator[gene], denominator);
  atomic_min_double(&minimum_relative_margin[gene], relative_margin);
  if (!isfinite(denominator) || denominator <= 0.0) {
    atomicAdd(&denominator_nonpositive[gene], 1ULL);
    if (save_null) {
      null_statistics[sample * n_genes + gene] =
        __longlong_as_double(0x7ff8000000000000ULL);
    }
    if (save_losses) loss_indicators[sample * n_genes + gene] = 0;
    return;
  }
  if (denominator <= absolute_tolerance + relative_tolerance * fabs(weighted_mass)) {
    atomicAdd(&denominator_near_zero[gene], 1ULL);
  }
  const double statistic = numerator / sqrt(denominator);
  // Count overlap in both tails when the exact score ordering is unresolved.
  const double slack = observed[n_genes + gene] + score_radius(
      statistic, denominator, observed[2 * n_genes + gene], observed[3 * n_genes + gene]);
  const bool left_loss = statistic - observed[gene] <= slack;
  const bool right_loss = observed[gene] - statistic <= slack;
  if ((side_code == -1 || side_code == 0) && left_loss) {
    atomicAdd(&counts_left[gene], 1ULL);
  }
  if ((side_code == 1 || side_code == 0) && right_loss) {
    atomicAdd(&counts_right[gene], 1ULL);
  }
  if (save_null) null_statistics[sample * n_genes + gene] = statistic;
  if (save_losses) {
    loss_indicators[sample * n_genes + gene] =
      (unsigned char)(side_code == -1 ? left_loss : right_loss);
  }
}
"""

_OBSERVED_KERNEL = cp.RawKernel(_CUDA_SOURCE, "observed_full_score")
_FUSED_KERNEL = cp.RawKernel(_CUDA_SOURCE, "fused_sparse_full_score")


def full_score_fused_indices(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    observed_indices: np.ndarray,
    synthetic_offsets: np.ndarray,
    synthetic_indices: np.ndarray,
    *,
    side_code: int = -1,
    resample_chunk_size: int = 64,
    gene_chunk_size: int = 32,
    return_null_statistics: bool = False,
    denominator_absolute_tolerance: float = 0.0,
    denominator_relative_tolerance: float = 1e-12,
    fail_on_nonpositive_denominator: bool = True,
    fail_on_near_zero_denominator: bool = False,
    return_loss_indicators: bool = False,
) -> FullScoreResult:
    """Fuse sparse-index score, denominator, comparison, and count reduction."""
    a, w, D = _as_gene_arrays(a, w, D)
    observed_indices = np.asarray(observed_indices, dtype=np.int32)
    offsets = np.asarray(synthetic_offsets, dtype=np.int64)
    indices = np.asarray(synthetic_indices, dtype=np.int32)
    n_genes, n_cells = a.shape
    n_covariates = D.shape[1]
    if n_covariates > 16:
        raise ValueError("The prototype fused kernel supports at most 16 covariates")
    if offsets.ndim != 1 or offsets.size < 2 or offsets[0] != 0 or offsets[-1] != indices.size:
        raise ValueError("Invalid CSR-style synthetic index representation")
    if np.any(np.diff(offsets) < 0) or np.any(indices < 0) or np.any(indices >= n_cells):
        raise ValueError("Synthetic indices or offsets are invalid")
    if (
        observed_indices.size < 1
        or np.any(observed_indices < 0)
        or np.any(observed_indices >= n_cells)
        or np.unique(observed_indices).size != observed_indices.size
    ):
        raise ValueError("Observed indices must be unique, valid zero-based cell indices")
    if side_code not in (-1, 0, 1) or resample_chunk_size < 1 or gene_chunk_size < 1:
        raise ValueError("Invalid side code or chunk size")

    B = offsets.size - 1
    (
        observed_host,
        observed_denominator,
        observed_relative_margin,
        observed_nonpositive,
        observed_near_zero,
    ) = observed_score_components(
        a,
        w,
        D,
        observed_indices,
        denominator_absolute_tolerance,
        denominator_relative_tolerance,
    )
    tail_ref = reference_rows(a, w, D, observed_host, observed_denominator)
    if fail_on_nonpositive_denominator and np.any(observed_nonpositive):
        raise InvalidDenominatorError(
            f"Nonpositive observed full-score denominator for "
            f"{int(np.sum(observed_nonpositive))} gene(s)"
        )
    if fail_on_near_zero_denominator and np.any(observed_near_zero):
        raise InvalidDenominatorError(
            f"Near-zero observed full-score denominator for "
            f"{int(np.sum(observed_near_zero))} gene(s)"
        )
    counts_left_host = np.zeros(n_genes, dtype=np.uint64)
    counts_right_host = np.zeros(n_genes, dtype=np.uint64)
    denominator_nonpositive = np.zeros(n_genes, dtype=np.uint64)
    denominator_near_zero = np.zeros(n_genes, dtype=np.uint64)
    minimum_denominator = np.full(n_genes, np.inf, dtype=np.float64)
    minimum_relative_margin = np.full(n_genes, np.inf, dtype=np.float64)
    null_host = np.empty((B, n_genes), dtype=np.float64) if return_null_statistics else None
    loss_host = np.empty((B, n_genes), dtype=np.uint8) if return_loss_indicators else None
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    peak_pool_bytes = 0
    started = perf_counter()
    threads = 128

    for gene_start in range(0, n_genes, gene_chunk_size):
        gene_stop = min(gene_start + gene_chunk_size, n_genes)
        block_genes = gene_stop - gene_start
        a_device = cp.asarray(np.ascontiguousarray(a[gene_start:gene_stop]))
        w_device = cp.asarray(np.ascontiguousarray(w[gene_start:gene_stop]))
        D_device = cp.asarray(np.ascontiguousarray(D[gene_start:gene_stop]))
        observed_device = cp.asarray(np.ascontiguousarray(tail_ref[:, gene_start:gene_stop]))
        left_device = cp.zeros(block_genes, dtype=cp.uint64)
        right_device = cp.zeros(block_genes, dtype=cp.uint64)
        nonpositive_device = cp.zeros(block_genes, dtype=cp.uint64)
        near_zero_device = cp.zeros(block_genes, dtype=cp.uint64)
        minimum_denominator_device = cp.full(block_genes, cp.inf, dtype=cp.float64)
        minimum_relative_device = cp.full(block_genes, cp.inf, dtype=cp.float64)

        for sample_start in range(0, B, resample_chunk_size):
            sample_stop = min(sample_start + resample_chunk_size, B)
            block_samples = sample_stop - sample_start
            index_start = int(offsets[sample_start])
            index_stop = int(offsets[sample_stop])
            local_offsets = cp.asarray(offsets[sample_start : sample_stop + 1] - index_start)
            local_indices = cp.asarray(indices[index_start:index_stop])
            null_device = (
                cp.empty((block_samples, block_genes), dtype=cp.float64)
                if return_null_statistics else cp.empty(1, dtype=cp.float64)
            )
            loss_device = (
                cp.empty((block_samples, block_genes), dtype=cp.uint8)
                if return_loss_indicators else cp.empty(1, dtype=cp.uint8)
            )
            n_tasks = block_samples * block_genes
            _FUSED_KERNEL(
                ((n_tasks + threads - 1) // threads,),
                (threads,),
                (
                    a_device, w_device, D_device, local_offsets, local_indices,
                    observed_device, np.int32(block_samples), np.int32(block_genes),
                    np.int32(n_covariates), np.int32(n_cells), np.int32(side_code),
                    left_device, right_device,
                    np.float64(denominator_absolute_tolerance),
                    np.float64(denominator_relative_tolerance),
                    nonpositive_device, near_zero_device,
                    minimum_denominator_device, minimum_relative_device,
                    np.int32(return_null_statistics), null_device,
                    np.int32(return_loss_indicators), loss_device,
                ),
            )
            if null_host is not None:
                null_host[sample_start:sample_stop, gene_start:gene_stop] = cp.asnumpy(null_device)
            if loss_host is not None:
                loss_host[sample_start:sample_stop, gene_start:gene_stop] = cp.asnumpy(loss_device)
            peak_pool_bytes = max(peak_pool_bytes, pool.total_bytes())
            del local_offsets, local_indices, null_device, loss_device

        counts_left_host[gene_start:gene_stop] = cp.asnumpy(left_device)
        counts_right_host[gene_start:gene_stop] = cp.asnumpy(right_device)
        denominator_nonpositive[gene_start:gene_stop] = cp.asnumpy(nonpositive_device)
        denominator_near_zero[gene_start:gene_stop] = cp.asnumpy(near_zero_device)
        minimum_denominator[gene_start:gene_stop] = cp.asnumpy(minimum_denominator_device)
        minimum_relative_margin[gene_start:gene_stop] = cp.asnumpy(minimum_relative_device)
        del (
            a_device, w_device, D_device, observed_device, left_device, right_device,
            nonpositive_device, near_zero_device, minimum_denominator_device,
            minimum_relative_device,
        )
        pool.free_all_blocks()

    cp.cuda.get_current_stream().synchronize()
    if side_code == -1:
        counts = counts_left_host
        p_values = (counts + 1.0) / (B + 1.0)
    elif side_code == 1:
        counts = counts_right_host
        p_values = (counts + 1.0) / (B + 1.0)
    else:
        left_p = (counts_left_host + 1.0) / (B + 1.0)
        right_p = (counts_right_host + 1.0) / (B + 1.0)
        counts = np.minimum(counts_left_host, counts_right_host)
        p_values = np.minimum(1.0, 2.0 * np.minimum(left_p, right_p))

    diagnostics = DenominatorDiagnostics(
        absolute_tolerance=denominator_absolute_tolerance,
        relative_tolerance=denominator_relative_tolerance,
        observed_denominator_squared=observed_denominator,
        observed_relative_margin=observed_relative_margin,
        observed_nonpositive=observed_nonpositive,
        observed_near_zero=observed_near_zero,
        null_min_denominator_squared=minimum_denominator,
        null_min_relative_margin=minimum_relative_margin,
        null_nonpositive_counts=denominator_nonpositive,
        null_near_zero_counts=denominator_near_zero,
        null_evaluations_per_gene=B,
    )
    enforce_denominator_policy(
        diagnostics,
        fail_on_nonpositive=fail_on_nonpositive_denominator,
        fail_on_near_zero=fail_on_near_zero_denominator,
    )
    return FullScoreResult(
        observed=observed_host,
        exceedance_counts=counts,
        p_values=p_values,
        null_statistics=null_host,
        elapsed_seconds=perf_counter() - started,
        peak_pool_bytes=peak_pool_bytes,
        resample_chunk_size=resample_chunk_size,
        gene_chunk_size=gene_chunk_size,
        denominator_diagnostics=diagnostics,
        loss_indicators=loss_host,
    )
