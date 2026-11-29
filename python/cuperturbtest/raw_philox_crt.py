"""Cell-streamed Bernoulli CRT with counter-based Philox device RNG."""

from __future__ import annotations

from time import perf_counter

import cupy as cp
import numpy as np

from .tail_comparison import reference_rows, CUDA_RADIUS
from .cupy_full_score import FullScoreResult, _as_gene_arrays
from .diagnostics import (
    observed_positions,
    require_observed_support,
    DenominatorDiagnostics,
    InvalidDenominatorError,
    enforce_denominator_policy,
    observed_score_components,
)
from .philox import derive_philox_key
from .scheduler import plan_high_moi_chunks


_CUDA_SOURCE = CUDA_RADIUS + r"""
__device__ __forceinline__ unsigned int philox_word0(
    unsigned long long seed, unsigned long long sample, unsigned long long cell) {
  unsigned int c0 = (unsigned int)cell;
  unsigned int c1 = (unsigned int)(cell >> 32);
  unsigned int c2 = (unsigned int)sample;
  unsigned int c3 = (unsigned int)(sample >> 32);
  unsigned int k0 = (unsigned int)seed;
  unsigned int k1 = (unsigned int)(seed >> 32);
  const unsigned int M0 = 0xD2511F53U;
  const unsigned int M1 = 0xCD9E8D57U;
  for (int round = 0; round < 10; ++round) {
    const unsigned int hi0 = __umulhi(M0, c0);
    const unsigned int hi1 = __umulhi(M1, c2);
    const unsigned int lo0 = M0 * c0;
    const unsigned int lo1 = M1 * c2;
    const unsigned int next0 = hi1 ^ c1 ^ k0;
    const unsigned int next1 = lo1;
    const unsigned int next2 = hi0 ^ c3 ^ k1;
    const unsigned int next3 = lo0;
    c0 = next0; c1 = next1; c2 = next2; c3 = next3;
    k0 += 0x9E3779B9U;
    k1 += 0xBB67AE85U;
  }
  return c0;
}

extern "C" __global__
void accumulate_philox_crt(
    const double* a, const double* w, const double* D, const double* probabilities,
    const int n_samples, const int n_genes, const int n_covariates,
    const int n_chunk_cells, const unsigned long long sample_start,
    const unsigned long long cell_start, const unsigned long long seed,
    double* numerator, double* weighted_mass, double* coordinates) {
  const int task = blockIdx.x;
  if (task >= n_samples * n_genes) return;
  const int lane = threadIdx.x;
  const int sample_local = task / n_genes;
  const int gene = task - sample_local * n_genes;
  const unsigned long long sample = sample_start + (unsigned long long)sample_local;
  double numerator_local = 0.0;
  double mass_local = 0.0;
  double coordinate_local[16];
  for (int q = 0; q < n_covariates; ++q) coordinate_local[q] = 0.0;
  for (int cell_local = lane; cell_local < n_chunk_cells; cell_local += blockDim.x) {
    const unsigned long long cell = cell_start + (unsigned long long)cell_local;
    const double uniform = ((double)philox_word0(seed, sample, cell) + 0.5) / 4294967296.0;
    if (uniform < probabilities[cell_local]) {
      numerator_local += a[gene * n_chunk_cells + cell_local];
      mass_local += w[gene * n_chunk_cells + cell_local];
      for (int q = 0; q < n_covariates; ++q) {
        coordinate_local[q] += D[(gene * n_covariates + q) * n_chunk_cells + cell_local];
      }
    }
  }

  extern __shared__ double partial[];
  partial[lane] = numerator_local;
  partial[blockDim.x + lane] = mass_local;
  for (int q = 0; q < n_covariates; ++q) {
    partial[(q + 2) * blockDim.x + lane] = coordinate_local[q];
  }
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (lane < stride) {
      for (int component = 0; component < n_covariates + 2; ++component) {
        partial[component * blockDim.x + lane] +=
          partial[component * blockDim.x + lane + stride];
      }
    }
    __syncthreads();
  }
  if (lane == 0) {
    numerator[task] += partial[0];
    weighted_mass[task] += partial[blockDim.x];
    for (int q = 0; q < n_covariates; ++q) {
      coordinates[task * n_covariates + q] += partial[(q + 2) * blockDim.x];
    }
  }
}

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
void finalize_philox_crt(
    const double* numerator, const double* weighted_mass, const double* coordinates,
    const double* observed, const int n_samples, const int n_genes,
    const int n_covariates, const int side_code,
    unsigned long long* counts_left, unsigned long long* counts_right,
    const double absolute_tolerance, const double relative_tolerance,
    unsigned long long* denominator_nonpositive,
    unsigned long long* denominator_near_zero,
    double* minimum_denominator, double* minimum_relative_margin,
    const int save_null, double* null_statistics,
    const int save_losses, unsigned char* loss_indicators) {
  const int task = blockDim.x * blockIdx.x + threadIdx.x;
  if (task >= n_samples * n_genes) return;
  const int gene = task % n_genes;
  double projection = 0.0;
  for (int q = 0; q < n_covariates; ++q) {
    const double value = coordinates[task * n_covariates + q];
    projection += value * value;
  }
  const double denominator = weighted_mass[task] - projection;
  const double scale = fmax(fabs(weighted_mass[task]), 2.2250738585072014e-308);
  const double relative_margin = denominator / scale;
  atomic_min_double(&minimum_denominator[gene], denominator);
  atomic_min_double(&minimum_relative_margin[gene], relative_margin);
  if (!isfinite(denominator) || denominator <= 0.0) {
    atomicAdd(&denominator_nonpositive[gene], 1ULL);
    if (save_null) {
      null_statistics[task] = __longlong_as_double(0x7ff8000000000000ULL);
    }
    if (save_losses) loss_indicators[task] = 0;
    return;
  }
  if (denominator <= absolute_tolerance + relative_tolerance * fabs(weighted_mass[task])) {
    atomicAdd(&denominator_near_zero[gene], 1ULL);
  }
  const double statistic = numerator[task] / sqrt(denominator);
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
  if (save_null) null_statistics[task] = statistic;
  if (save_losses) {
    loss_indicators[task] = (unsigned char)(side_code == -1 ? left_loss : right_loss);
  }
}
"""

_ACCUMULATE_KERNEL = cp.RawKernel(_CUDA_SOURCE, "accumulate_philox_crt")
_FINALIZE_KERNEL = cp.RawKernel(_CUDA_SOURCE, "finalize_philox_crt")


def _observed_scores(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    observed_indices: np.ndarray,
    absolute_tolerance: float = 0.0,
    relative_tolerance: float = 1e-12,
) -> np.ndarray:
    return observed_score_components(
        a, w, D, observed_indices, absolute_tolerance, relative_tolerance
    )[0]


def full_score_philox_crt_streaming(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    probabilities: np.ndarray,
    observed_indices: np.ndarray,
    B: int,
    seed: int,
    stream_id: int = 0,
    *,
    side_code: int = -1,
    resample_chunk_size: int = 64,
    gene_chunk_size: int = 32,
    cell_chunk_size: int = 8192,
    return_null_statistics: bool = False,
    denominator_absolute_tolerance: float = 0.0,
    denominator_relative_tolerance: float = 1e-12,
    fail_on_nonpositive_denominator: bool = True,
    fail_on_near_zero_denominator: bool = False,
    automatic_chunks: bool = False,
    memory_budget_bytes: int | None = None,
    sample_index_offset: int = 0,
    return_loss_indicators: bool = False,
) -> FullScoreResult:
    """Run a matrix-free, cell-streamed Bernoulli CRT using Philox4x32-10."""
    a, w, D = _as_gene_arrays(a, w, D)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    observed_indices = observed_positions(observed_indices, a.shape[1])
    n_genes, n_cells = a.shape
    n_covariates = D.shape[1]
    B = int(B)
    sample_index_offset = int(sample_index_offset)
    seed = derive_philox_key(seed, stream_id)
    chunk_plan = None
    if automatic_chunks:
        chunk_plan = plan_high_moi_chunks(
            n_cells,
            n_genes,
            n_covariates,
            B,
            memory_budget_bytes=memory_budget_bytes,
            return_null_statistics=return_null_statistics,
            return_loss_indicators=return_loss_indicators,
        )
        resample_chunk_size = chunk_plan.resample_chunk_size
        gene_chunk_size = chunk_plan.gene_chunk_size
        cell_chunk_size = chunk_plan.cell_chunk_size
    if probabilities.shape != (n_cells,) or np.any(~np.isfinite(probabilities)) or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Probabilities must be a finite length-N vector in [0, 1]")
    require_observed_support(probabilities, observed_indices)
    if n_covariates > 16 or B < 1:
        raise ValueError("Require at most 16 covariates and B >= 1")
    if sample_index_offset < 0 or sample_index_offset + B > 0xFFFFFFFFFFFFFFFF:
        raise ValueError("The logical Philox sample range must fit uint64")
    if min(resample_chunk_size, gene_chunk_size, cell_chunk_size) < 1:
        raise ValueError("Chunk sizes must be positive")
    if side_code not in (-1, 0, 1):
        raise ValueError("side_code must be -1, 0, or 1")
    if return_loss_indicators and side_code == 0:
        raise ValueError("Sequential loss indicators require a one-sided test")

    (
        observed,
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
    tail_ref = reference_rows(a, w, D, observed, observed_denominator)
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
    counts_left = np.zeros(n_genes, dtype=np.uint64)
    counts_right = np.zeros(n_genes, dtype=np.uint64)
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
        observed_device = cp.asarray(np.ascontiguousarray(tail_ref[:, gene_start:gene_stop]))
        for sample_start in range(0, B, resample_chunk_size):
            sample_stop = min(sample_start + resample_chunk_size, B)
            block_samples = sample_stop - sample_start
            shape = (block_samples, block_genes)
            numerator = cp.zeros(shape, dtype=cp.float64)
            weighted_mass = cp.zeros(shape, dtype=cp.float64)
            coordinates = cp.zeros((*shape, n_covariates), dtype=cp.float64)
            left_device = cp.zeros(block_genes, dtype=cp.uint64)
            right_device = cp.zeros(block_genes, dtype=cp.uint64)
            nonpositive_device = cp.zeros(block_genes, dtype=cp.uint64)
            near_zero_device = cp.zeros(block_genes, dtype=cp.uint64)
            minimum_denominator_device = cp.full(block_genes, cp.inf, dtype=cp.float64)
            minimum_relative_device = cp.full(block_genes, cp.inf, dtype=cp.float64)
            n_tasks = block_samples * block_genes
            grid = (n_tasks,)
            finalize_grid = ((n_tasks + threads - 1) // threads,)

            for cell_start in range(0, n_cells, cell_chunk_size):
                cell_stop = min(cell_start + cell_chunk_size, n_cells)
                chunk_cells = cell_stop - cell_start
                a_device = cp.asarray(np.ascontiguousarray(a[gene_start:gene_stop, cell_start:cell_stop]))
                w_device = cp.asarray(np.ascontiguousarray(w[gene_start:gene_stop, cell_start:cell_stop]))
                D_device = cp.asarray(
                    np.ascontiguousarray(D[gene_start:gene_stop, :, cell_start:cell_stop])
                )
                probability_device = cp.asarray(probabilities[cell_start:cell_stop])
                _ACCUMULATE_KERNEL(
                    grid,
                    (threads,),
                    (
                        a_device, w_device, D_device, probability_device,
                        np.int32(block_samples), np.int32(block_genes),
                        np.int32(n_covariates), np.int32(chunk_cells),
                        np.uint64(sample_index_offset + sample_start),
                        np.uint64(cell_start), np.uint64(seed),
                        numerator, weighted_mass, coordinates,
                    ),
                    shared_mem=(n_covariates + 2) * threads * 8,
                )
                peak_pool_bytes = max(peak_pool_bytes, pool.total_bytes())
                del a_device, w_device, D_device, probability_device

            null_device = (
                cp.empty(shape, dtype=cp.float64)
                if return_null_statistics else cp.empty(1, dtype=cp.float64)
            )
            loss_device = (
                cp.empty(shape, dtype=cp.uint8)
                if return_loss_indicators else cp.empty(1, dtype=cp.uint8)
            )
            _FINALIZE_KERNEL(
                finalize_grid,
                (threads,),
                (
                    numerator, weighted_mass, coordinates, observed_device,
                    np.int32(block_samples), np.int32(block_genes), np.int32(n_covariates),
                    np.int32(side_code), left_device, right_device,
                    np.float64(denominator_absolute_tolerance),
                    np.float64(denominator_relative_tolerance),
                    nonpositive_device, near_zero_device,
                    minimum_denominator_device, minimum_relative_device,
                    np.int32(return_null_statistics), null_device,
                    np.int32(return_loss_indicators), loss_device,
                ),
            )
            counts_left[gene_start:gene_stop] += cp.asnumpy(left_device)
            counts_right[gene_start:gene_stop] += cp.asnumpy(right_device)
            denominator_nonpositive[gene_start:gene_stop] += cp.asnumpy(nonpositive_device)
            denominator_near_zero[gene_start:gene_stop] += cp.asnumpy(near_zero_device)
            minimum_denominator[gene_start:gene_stop] = np.minimum(
                minimum_denominator[gene_start:gene_stop],
                cp.asnumpy(minimum_denominator_device),
            )
            minimum_relative_margin[gene_start:gene_stop] = np.minimum(
                minimum_relative_margin[gene_start:gene_stop],
                cp.asnumpy(minimum_relative_device),
            )
            if null_host is not None:
                null_host[sample_start:sample_stop, gene_start:gene_stop] = cp.asnumpy(null_device)
            if loss_host is not None:
                loss_host[sample_start:sample_stop, gene_start:gene_stop] = cp.asnumpy(loss_device)
            peak_pool_bytes = max(peak_pool_bytes, pool.total_bytes())
            del (
                numerator, weighted_mass, coordinates, left_device, right_device,
                nonpositive_device, near_zero_device, minimum_denominator_device,
                minimum_relative_device, null_device,
                loss_device,
            )
            pool.free_all_blocks()
        del observed_device

    cp.cuda.get_current_stream().synchronize()
    if side_code == -1:
        counts = counts_left
        p_values = (counts + 1.0) / (B + 1.0)
    elif side_code == 1:
        counts = counts_right
        p_values = (counts + 1.0) / (B + 1.0)
    else:
        left_p = (counts_left + 1.0) / (B + 1.0)
        right_p = (counts_right + 1.0) / (B + 1.0)
        counts = np.minimum(counts_left, counts_right)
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
        observed=observed,
        exceedance_counts=counts,
        p_values=p_values,
        null_statistics=null_host,
        elapsed_seconds=perf_counter() - started,
        peak_pool_bytes=peak_pool_bytes,
        resample_chunk_size=resample_chunk_size,
        gene_chunk_size=gene_chunk_size,
        denominator_diagnostics=diagnostics,
        chunk_plan=chunk_plan,
        loss_indicators=loss_host,
    )
