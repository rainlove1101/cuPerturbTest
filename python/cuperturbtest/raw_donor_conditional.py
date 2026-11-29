"""Device-streamed exact donor-block conditional Bernoulli inference."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cupy as cp
import numpy as np

from .tail_comparison import reference_rows
from .conditional_bernoulli import exponential_tilt
from .cupy_full_score import FullScoreResult, _as_gene_arrays
from .diagnostics import (
    DenominatorDiagnostics,
    InvalidDenominatorError,
    enforce_denominator_policy,
    observed_score_components,
)
from .philox import derive_philox_key
from .raw_fused_score import _FUSED_KERNEL


_CUDA_SOURCE = r"""
__device__ __forceinline__ unsigned int philox_word0_conditional(
    unsigned long long seed, unsigned long long sample,
    unsigned long long item) {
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

extern "C" __global__
void sample_conditional_positions(
    const double* log_weights, const double* log_elementary,
    const int n_free, const int sampled_total, const int table_width,
    const int n_samples, const unsigned long long sample_start,
    const unsigned long long seed, int* choices, unsigned int* failures) {
  const int sample_local = blockDim.x * blockIdx.x + threadIdx.x;
  if (sample_local >= n_samples) return;
  const unsigned long long sample =
    sample_start + (unsigned long long)sample_local;
  int remaining = sampled_total;
  int written = 0;
  int* row = choices + ((long long)sample_local) * sampled_total;
  for (int position = 0; position < n_free; ++position) {
    const int cells_left = n_free - position;
    bool take = remaining == cells_left;
    if (remaining > 0 && !take) {
      const double log_probability =
        log_weights[position]
        + log_elementary[((long long)position + 1) * table_width + remaining - 1]
        - log_elementary[((long long)position) * table_width + remaining];
      const double probability = exp(fmin(log_probability, 0.0));
      const double uniform =
        ((double)philox_word0_conditional(
          seed, sample, (unsigned long long)position) + 0.5)
        / 4294967296.0;
      take = uniform < probability;
    }
    if (take) {
      row[written++] = position;
      --remaining;
    }
  }
  if (remaining != 0 || written != sampled_total) atomicAdd(failures, 1U);
}

extern "C" __global__
void materialize_conditional_indices(
    const int* free_indices, const int* fixed_indices, const int* choices,
    const int n_free, const int fixed_count, const int sampled_total,
    const int block_total, const int complement, const int n_samples,
    const int output_width, const int output_column,
    int* output, unsigned int* failures) {
  const int sample = blockDim.x * blockIdx.x + threadIdx.x;
  if (sample >= n_samples) return;
  int* destination = output + ((long long)sample) * output_width + output_column;
  for (int j = 0; j < fixed_count; ++j) destination[j] = fixed_indices[j];
  int written = fixed_count;
  const int* row = choices + ((long long)sample) * sampled_total;
  if (complement) {
    int excluded_cursor = 0;
    for (int position = 0; position < n_free; ++position) {
      if (excluded_cursor < sampled_total && row[excluded_cursor] == position) {
        ++excluded_cursor;
      } else {
        destination[written++] = free_indices[position];
      }
    }
  } else {
    for (int j = 0; j < sampled_total; ++j) {
      destination[written++] = free_indices[row[j]];
    }
  }
  if (written != block_total) atomicAdd(failures, 1U);
}
"""

_SAMPLE_KERNEL = cp.RawKernel(_CUDA_SOURCE, "sample_conditional_positions")
_MATERIALIZE_KERNEL = cp.RawKernel(_CUDA_SOURCE, "materialize_conditional_indices")


@dataclass(frozen=True)
class DonorConditionalGPUExecution:
    """Timing and bounded-workspace diagnostics for one inference call."""

    sampler_seconds: float
    score_seconds: float
    plan_seconds: float
    blocks: int
    total_treated: int
    resample_chunk_size: int
    host_plan_bytes: int
    device_plan_bytes: int
    peak_assignment_bytes: int
    assignment_backend: str = "device Philox exact conditional Bernoulli streaming"


@dataclass
class _HostBlockPlan:
    label: object
    total: int
    fixed_indices: np.ndarray
    free_indices: np.ndarray
    sampled_total: int
    complement: bool
    log_weights: np.ndarray
    log_elementary: np.ndarray
    seed: int

    @property
    def nbytes(self) -> int:
        return sum(
            array.nbytes
            for array in (
                self.fixed_indices,
                self.free_indices,
                self.log_weights,
                self.log_elementary,
            )
        )


@dataclass
class _DeviceBlockPlan:
    total: int
    fixed_indices: cp.ndarray
    free_indices: cp.ndarray
    sampled_total: int
    complement: bool
    log_weights: cp.ndarray
    log_elementary: cp.ndarray
    seed: int

    @property
    def nbytes(self) -> int:
        return sum(
            array.nbytes
            for array in (
                self.fixed_indices,
                self.free_indices,
                self.log_weights,
                self.log_elementary,
            )
        )


def _validate_inputs(probabilities, donor_ids, observed, n_samples):
    probabilities = np.asarray(probabilities, dtype=np.float64)
    donor_ids = np.asarray(donor_ids)
    observed = np.asarray(observed)
    if probabilities.ndim != 1 or donor_ids.ndim != 1 or observed.ndim != 1:
        raise ValueError("probabilities, donor_ids, and observed must be vectors")
    if not (probabilities.size == donor_ids.size == observed.size):
        raise ValueError("probabilities, donor_ids, and observed must have equal length")
    if np.any(~np.isfinite(probabilities)) or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("probabilities must be finite and lie in [0, 1]")
    if not np.all((observed == 0) | (observed == 1)):
        raise ValueError("observed must be binary")
    if probabilities.size > np.iinfo(np.int32).max:
        raise ValueError("cell count exceeds the CUDA int32 index contract")
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    return probabilities, donor_ids, observed.astype(np.uint8, copy=False), n_samples


def _prepare_host_plans(probabilities, donor_ids, observed, seed):
    plans: list[_HostBlockPlan] = []
    total_treated = 0
    for block_index, donor in enumerate(np.unique(donor_ids)):
        block_cells = np.flatnonzero(donor_ids == donor).astype(np.int32)
        block_probabilities = probabilities[block_cells]
        total = int(np.sum(observed[block_cells]))
        tilted = exponential_tilt(block_probabilities, total)
        if np.all((tilted == 0) | (tilted == 1)):
            fixed_indices = block_cells[tilted == 1]
            free_indices = np.empty(0, dtype=np.int32)
            log_weights = np.empty(0, dtype=np.float64)
            log_elementary = np.zeros((1, 1), dtype=np.float64)
            sampled_total = 0
            complement = False
        else:
            fixed = tilted == 1
            free = (tilted > 0) & (tilted < 1)
            fixed_indices = block_cells[fixed]
            free_indices = block_cells[free]
            free_total = total - fixed_indices.size
            complement = free_total > free_indices.size // 2
            sampled_total = free_indices.size - free_total if complement else free_total
            free_probabilities = tilted[free]
            log_odds = np.log(free_probabilities) - np.log1p(-free_probabilities)
            log_weights = np.ascontiguousarray(
                -log_odds if complement else log_odds, dtype=np.float64
            )
            n_free = free_indices.size
            log_elementary = np.full(
                (n_free + 1, sampled_total + 1), -np.inf, dtype=np.float64
            )
            log_elementary[:, 0] = 0.0
            for position in range(n_free - 1, -1, -1):
                upper = min(sampled_total, n_free - position)
                log_elementary[position, 1 : upper + 1] = np.logaddexp(
                    log_elementary[position + 1, 1 : upper + 1],
                    log_weights[position]
                    + log_elementary[position + 1, :upper],
                )
        if fixed_indices.size + (
            free_indices.size - sampled_total if complement else sampled_total
        ) != total:
            raise RuntimeError("conditional Bernoulli plan has inconsistent burden")
        plans.append(
            _HostBlockPlan(
                label=donor.item() if hasattr(donor, "item") else donor,
                total=total,
                fixed_indices=np.ascontiguousarray(fixed_indices, dtype=np.int32),
                free_indices=np.ascontiguousarray(free_indices, dtype=np.int32),
                sampled_total=sampled_total,
                complement=complement,
                log_weights=log_weights,
                log_elementary=np.ascontiguousarray(log_elementary),
                seed=derive_philox_key(seed, block_index + 1),
            )
        )
        total_treated += total
    if total_treated != int(np.sum(observed)):
        raise RuntimeError("donor plans do not preserve the observed total")
    if total_treated < 1:
        raise ValueError("at least one treated cell is required")
    return plans, total_treated


def _to_device(plans):
    return [
        _DeviceBlockPlan(
            total=plan.total,
            fixed_indices=cp.asarray(plan.fixed_indices),
            free_indices=cp.asarray(plan.free_indices),
            sampled_total=plan.sampled_total,
            complement=plan.complement,
            log_weights=cp.asarray(plan.log_weights),
            log_elementary=cp.asarray(plan.log_elementary),
            seed=plan.seed,
        )
        for plan in plans
    ]


def _bounded_chunk_size(plans, total_treated, requested, budget, n_samples):
    requested = min(int(requested), int(n_samples))
    budget = int(budget)
    if requested < 1 or budget < 1:
        raise ValueError("chunk size and assignment memory budget must be positive")
    plan_bytes = sum(plan.nbytes for plan in plans)
    max_choice = max((plan.sampled_total for plan in plans), default=0)
    per_sample = 4 * (total_treated + max_choice)
    available = budget - plan_bytes - 12
    if available < per_sample:
        raise MemoryError(
            f"donor conditional plan requires {plan_bytes} bytes before a "
            f"single-sample assignment workspace under budget {budget}"
        )
    bounded = min(requested, max(1, available // max(per_sample + 8, 1)))
    while (
        plan_bytes + 4 + 8 * (bounded + 1) + bounded * per_sample > budget
        and bounded > 1
    ):
        bounded //= 2
    return int(bounded), int(plan_bytes)


def _generate_device_indices(plans, total_treated, n_samples, sample_start):
    indices = cp.empty((n_samples, total_treated), dtype=cp.int32)
    failures = cp.zeros(1, dtype=cp.uint32)
    threads = 128
    column = 0
    peak_choice_bytes = 0
    for plan in plans:
        choices = cp.empty((n_samples, plan.sampled_total), dtype=cp.int32)
        peak_choice_bytes = max(peak_choice_bytes, choices.nbytes)
        if plan.sampled_total:
            _SAMPLE_KERNEL(
                ((n_samples + threads - 1) // threads,),
                (threads,),
                (
                    plan.log_weights,
                    plan.log_elementary,
                    np.int32(plan.free_indices.size),
                    np.int32(plan.sampled_total),
                    np.int32(plan.sampled_total + 1),
                    np.int32(n_samples),
                    np.uint64(sample_start),
                    np.uint64(plan.seed),
                    choices,
                    failures,
                ),
            )
        _MATERIALIZE_KERNEL(
            ((n_samples + threads - 1) // threads,),
            (threads,),
            (
                plan.free_indices,
                plan.fixed_indices,
                choices,
                np.int32(plan.free_indices.size),
                np.int32(plan.fixed_indices.size),
                np.int32(plan.sampled_total),
                np.int32(plan.total),
                np.int32(plan.complement),
                np.int32(n_samples),
                np.int32(total_treated),
                np.int32(column),
                indices,
                failures,
            ),
        )
        column += plan.total
        del choices
    if column != total_treated:
        raise RuntimeError("device donor plans wrote an inconsistent width")
    return indices, failures, peak_choice_bytes


def generate_donor_block_conditional_indices_gpu(
    probabilities,
    donor_ids,
    observed,
    n_samples,
    seed,
    *,
    stream_id=0,
    sample_index_offset=0,
):
    """Diagnostic helper returning exact device-generated sparse indices."""
    probabilities, donor_ids, observed, n_samples = _validate_inputs(
        probabilities, donor_ids, observed, n_samples
    )
    sample_index_offset = int(sample_index_offset)
    if sample_index_offset < 0:
        raise ValueError("sample_index_offset must be nonnegative")
    mixed_seed = derive_philox_key(seed, stream_id)
    host_plans, total_treated = _prepare_host_plans(
        probabilities, donor_ids, observed, mixed_seed
    )
    device_plans = _to_device(host_plans)
    indices, failures, _ = _generate_device_indices(
        device_plans, total_treated, n_samples, sample_index_offset
    )
    output = cp.asnumpy(indices)
    if int(cp.asnumpy(failures)[0]):
        raise RuntimeError("device conditional Bernoulli sampler did not terminate")
    return output


def full_score_donor_conditional_streaming(
    a,
    w,
    D,
    observed_indices,
    probabilities,
    donor_ids,
    B,
    seed,
    stream_id=0,
    *,
    side_code=-1,
    resample_chunk_size=8192,
    gene_chunk_size=16,
    assignment_memory_budget_bytes=64 * 1024**2,
    return_null_statistics=False,
    denominator_absolute_tolerance=0.0,
    denominator_relative_tolerance=1e-12,
    fail_on_nonpositive_denominator=True,
    fail_on_near_zero_denominator=False,
    sample_index_offset=0,
):
    """Generate exact donor assignments by chunk and immediately score them."""
    a, w, D = _as_gene_arrays(a, w, D)
    observed_indices = np.asarray(observed_indices, dtype=np.int32)
    n_genes, n_cells = a.shape
    n_covariates = D.shape[1]
    B = int(B)
    sample_index_offset = int(sample_index_offset)
    if n_covariates > 16 or side_code not in (-1, 0, 1):
        raise ValueError("Require at most 16 covariates and a valid side code")
    if B < 1 or gene_chunk_size < 1 or sample_index_offset < 0:
        raise ValueError("B and chunk sizes must be positive")
    if (
        observed_indices.size < 1
        or np.any(observed_indices < 0)
        or np.any(observed_indices >= n_cells)
        or np.unique(observed_indices).size != observed_indices.size
    ):
        raise ValueError("observed indices must be unique valid cell positions")
    probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
    donor_ids = np.asarray(donor_ids).reshape(-1)
    observed_binary = np.zeros(n_cells, dtype=np.uint8)
    observed_binary[observed_indices] = 1
    probabilities, donor_ids, observed_binary, _ = _validate_inputs(
        probabilities, donor_ids, observed_binary, B
    )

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
            "Nonpositive observed full-score denominator for "
            f"{int(np.sum(observed_nonpositive))} gene(s)"
        )
    if fail_on_near_zero_denominator and np.any(observed_near_zero):
        raise InvalidDenominatorError(
            "Near-zero observed full-score denominator for "
            f"{int(np.sum(observed_near_zero))} gene(s)"
        )

    started = perf_counter()
    mixed_seed = derive_philox_key(seed, stream_id)
    host_plans, total_treated = _prepare_host_plans(
        probabilities, donor_ids, observed_binary, mixed_seed
    )
    if total_treated != observed_indices.size:
        raise RuntimeError("donor plans changed the observed treatment total")
    resample_chunk_size, host_plan_bytes = _bounded_chunk_size(
        host_plans,
        total_treated,
        resample_chunk_size,
        assignment_memory_budget_bytes,
        B,
    )
    device_plans = _to_device(host_plans)
    device_plan_bytes = sum(plan.nbytes for plan in device_plans)
    cp.cuda.get_current_stream().synchronize()
    plan_seconds = perf_counter() - started

    counts_left = np.zeros(n_genes, dtype=np.uint64)
    counts_right = np.zeros(n_genes, dtype=np.uint64)
    denominator_nonpositive = np.zeros(n_genes, dtype=np.uint64)
    denominator_near_zero = np.zeros(n_genes, dtype=np.uint64)
    minimum_denominator = np.full(n_genes, np.inf, dtype=np.float64)
    minimum_relative_margin = np.full(n_genes, np.inf, dtype=np.float64)
    null_host = (
        np.empty((B, n_genes), dtype=np.float64)
        if return_null_statistics
        else None
    )
    pool = cp.get_default_memory_pool()
    peak_pool_bytes = pool.total_bytes()
    peak_assignment_bytes = 0
    sampler_seconds = plan_seconds
    score_seconds = 0.0
    threads = 128

    for sample_start in range(0, B, resample_chunk_size):
        sample_stop = min(sample_start + resample_chunk_size, B)
        block_samples = sample_stop - sample_start
        assignment_started = perf_counter()
        indices, failures, choice_bytes = _generate_device_indices(
            device_plans,
            total_treated,
            block_samples,
            sample_index_offset + sample_start,
        )
        offsets = cp.arange(
            0,
            (block_samples + 1) * total_treated,
            total_treated,
            dtype=cp.int64,
        )
        cp.cuda.get_current_stream().synchronize()
        sampler_seconds += perf_counter() - assignment_started
        if int(cp.asnumpy(failures)[0]):
            raise RuntimeError("device conditional Bernoulli sampler did not terminate")
        peak_assignment_bytes = max(
            peak_assignment_bytes,
            int(indices.nbytes + offsets.nbytes + choice_bytes + failures.nbytes),
        )

        score_started = perf_counter()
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
            minimum_denominator_device = cp.full(
                block_genes, cp.inf, dtype=cp.float64
            )
            minimum_relative_device = cp.full(
                block_genes, cp.inf, dtype=cp.float64
            )
            null_device = (
                cp.empty((block_samples, block_genes), dtype=cp.float64)
                if return_null_statistics
                else cp.empty(1, dtype=cp.float64)
            )
            loss_device = cp.empty(1, dtype=cp.uint8)
            n_tasks = block_samples * block_genes
            _FUSED_KERNEL(
                ((n_tasks + threads - 1) // threads,),
                (threads,),
                (
                    a_device,
                    w_device,
                    D_device,
                    offsets,
                    indices,
                    observed_device,
                    np.int32(block_samples),
                    np.int32(block_genes),
                    np.int32(n_covariates),
                    np.int32(n_cells),
                    np.int32(side_code),
                    left_device,
                    right_device,
                    np.float64(denominator_absolute_tolerance),
                    np.float64(denominator_relative_tolerance),
                    nonpositive_device,
                    near_zero_device,
                    minimum_denominator_device,
                    minimum_relative_device,
                    np.int32(return_null_statistics),
                    null_device,
                    np.int32(0),
                    loss_device,
                ),
            )
            counts_left[gene_start:gene_stop] += cp.asnumpy(left_device)
            counts_right[gene_start:gene_stop] += cp.asnumpy(right_device)
            denominator_nonpositive[gene_start:gene_stop] += cp.asnumpy(
                nonpositive_device
            )
            denominator_near_zero[gene_start:gene_stop] += cp.asnumpy(
                near_zero_device
            )
            minimum_denominator[gene_start:gene_stop] = np.minimum(
                minimum_denominator[gene_start:gene_stop],
                cp.asnumpy(minimum_denominator_device),
            )
            minimum_relative_margin[gene_start:gene_stop] = np.minimum(
                minimum_relative_margin[gene_start:gene_stop],
                cp.asnumpy(minimum_relative_device),
            )
            if null_host is not None:
                null_host[
                    sample_start:sample_stop, gene_start:gene_stop
                ] = cp.asnumpy(null_device)
            del (
                a_device,
                w_device,
                D_device,
                observed_device,
                left_device,
                right_device,
                nonpositive_device,
                near_zero_device,
                minimum_denominator_device,
                minimum_relative_device,
                null_device,
                loss_device,
            )
        cp.cuda.get_current_stream().synchronize()
        score_seconds += perf_counter() - score_started
        peak_pool_bytes = max(peak_pool_bytes, pool.total_bytes())
        del indices, offsets, failures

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
    result = FullScoreResult(
        observed=observed,
        exceedance_counts=counts,
        p_values=p_values,
        null_statistics=null_host,
        elapsed_seconds=sampler_seconds + score_seconds,
        peak_pool_bytes=peak_pool_bytes,
        resample_chunk_size=resample_chunk_size,
        gene_chunk_size=gene_chunk_size,
        denominator_diagnostics=diagnostics,
    )
    execution = DonorConditionalGPUExecution(
        sampler_seconds=sampler_seconds,
        score_seconds=score_seconds,
        plan_seconds=plan_seconds,
        blocks=len(host_plans),
        total_treated=total_treated,
        resample_chunk_size=resample_chunk_size,
        host_plan_bytes=host_plan_bytes,
        device_plan_bytes=device_plan_bytes,
        peak_assignment_bytes=peak_assignment_bytes,
    )
    return result, execution
