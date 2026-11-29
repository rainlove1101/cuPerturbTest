"""Exact low-MOI device permutation via counter-based reservoir sampling."""

from __future__ import annotations

from time import perf_counter

import cupy as cp
import numpy as np

from .tail_comparison import reference_rows
from .cupy_full_score import FullScoreResult, _as_gene_arrays
from .diagnostics import (
    DenominatorDiagnostics,
    InvalidDenominatorError,
    enforce_denominator_policy,
    observed_positions,
    observed_score_components,
)
from .philox import derive_philox_key
from .raw_fused_score import _FUSED_KERNEL
from .scheduler import plan_low_moi_chunks


_CUDA_SOURCE = r"""
__device__ __forceinline__ unsigned int philox_word0_perm(
    unsigned long long seed, unsigned long long sample, unsigned long long item) {
  unsigned int c0 = (unsigned int)item;
  unsigned int c1 = (unsigned int)(item >> 32);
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

__device__ __forceinline__ unsigned int unbiased_bounded(
    unsigned long long seed, unsigned long long sample,
    unsigned long long item, unsigned int bound) {
  const unsigned int threshold = ((unsigned int)(-bound)) % bound;
  unsigned int attempt = 0;
  while (true) {
    const unsigned long long attempt_seed =
      seed + ((unsigned long long)attempt) * 0x9E3779B97F4A7C15ULL;
    const unsigned int random_word = philox_word0_perm(attempt_seed, sample, item);
    const unsigned long long product =
      ((unsigned long long)random_word) * ((unsigned long long)bound);
    const unsigned int low = (unsigned int)product;
    if (low >= threshold) return (unsigned int)(product >> 32);
    ++attempt;
  }
}

extern "C" __global__
void generate_reservoirs(
    const int n_cells, const int n_treated, const int n_samples,
    const unsigned long long sample_start, const unsigned long long seed,
    int* reservoirs) {
  const int sample_local = blockDim.x * blockIdx.x + threadIdx.x;
  if (sample_local >= n_samples) return;
  int* reservoir = reservoirs + sample_local * n_treated;
  for (int position = 0; position < n_treated; ++position) reservoir[position] = position;
  const unsigned long long sample = sample_start + (unsigned long long)sample_local;
  for (int item = n_treated; item < n_cells; ++item) {
    const unsigned int position = unbiased_bounded(
      seed, sample, (unsigned long long)item, (unsigned int)(item + 1));
    if (position < (unsigned int)n_treated) reservoir[position] = item;
  }
}
"""

_RESERVOIR_KERNEL = cp.RawKernel(_CUDA_SOURCE, "generate_reservoirs")


def _reservoir_block(
    n_cells: int, n_treated: int, n_samples: int, sample_start: int, seed: int
) -> cp.ndarray:
    output = cp.empty((n_samples, n_treated), dtype=cp.int32)
    threads = 128
    _RESERVOIR_KERNEL(
        ((n_samples + threads - 1) // threads,),
        (threads,),
        (
            np.int32(n_cells), np.int32(n_treated), np.int32(n_samples),
            np.uint64(sample_start), np.uint64(seed), output,
        ),
    )
    return output


def generate_low_moi_reservoirs_gpu(
    n_cells: int, n_treated: int, B: int, seed: int, sample_start: int = 0
) -> np.ndarray:
    """Diagnostic helper returning device-generated fixed-size samples."""
    return cp.asnumpy(_reservoir_block(n_cells, n_treated, B, sample_start, seed))


def full_score_philox_permutation(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    observed_indices: np.ndarray,
    B: int,
    seed: int,
    stream_id: int = 0,
    *,
    side_code: int = -1,
    resample_chunk_size: int = 64,
    gene_chunk_size: int = 32,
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
    """Generate exact fixed-size samples on device and evaluate fused full scores."""
    a, w, D = _as_gene_arrays(a, w, D)
    observed_indices = observed_positions(observed_indices, a.shape[1])
    n_genes, n_cells = a.shape
    n_treated = observed_indices.size
    n_covariates = D.shape[1]
    B = int(B)
    sample_index_offset = int(sample_index_offset)
    seed = derive_philox_key(seed, stream_id)
    chunk_plan = None
    if automatic_chunks:
        chunk_plan = plan_low_moi_chunks(
            n_cells,
            n_genes,
            n_treated,
            n_covariates,
            B,
            memory_budget_bytes=memory_budget_bytes,
            return_null_statistics=return_null_statistics,
            return_loss_indicators=return_loss_indicators,
        )
        resample_chunk_size = chunk_plan.resample_chunk_size
        gene_chunk_size = chunk_plan.gene_chunk_size
    if not (
        n_cells >= n_treated >= 1
        and n_cells <= 0x7FFFFFFF
        and B >= 1
        and sample_index_offset >= 0
        and sample_index_offset + B <= 0xFFFFFFFFFFFFFFFF
    ):
        raise ValueError("Require 2^31 > n_cells >= n_treated >= 1 and B >= 1")
    if n_covariates > 16 or side_code not in (-1, 0, 1):
        raise ValueError("Require at most 16 covariates and a valid side code")
    if min(resample_chunk_size, gene_chunk_size) < 1:
        raise ValueError("Chunk sizes must be positive")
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

    for sample_start in range(0, B, resample_chunk_size):
        sample_stop = min(sample_start + resample_chunk_size, B)
        block_samples = sample_stop - sample_start
        reservoirs = _reservoir_block(
            n_cells, n_treated, block_samples,
            sample_index_offset + sample_start, seed,
        )
        offsets = cp.arange(
            0, (block_samples + 1) * n_treated, n_treated, dtype=cp.int64
        )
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
                    a_device, w_device, D_device, offsets, reservoirs,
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
                a_device, w_device, D_device, observed_device,
                left_device, right_device, nonpositive_device, near_zero_device,
                minimum_denominator_device, minimum_relative_device, null_device,
                loss_device,
            )
        del reservoirs, offsets
        pool.free_all_blocks()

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
