"""Exact reference sampling for donor-block conditional Bernoulli laws."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import numpy as np

from .diagnostics import complete_donor_labels, require_observed_support


@dataclass(frozen=True)
class ConditionalBernoulliDiagnostics:
    """Sampling diagnostics for one fixed-burden block."""

    cells: int
    total: int
    samples: int
    proposals: int
    accepted_proposals: int
    tilted_variance: float
    algorithm: str = "sequential elementary-symmetric-polynomial sampler"

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_proposals / self.proposals


def _expit(values: np.ndarray) -> np.ndarray:
    output = np.empty_like(values, dtype=np.float64)
    positive = values >= 0
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exponential = np.exp(values[~positive])
    output[~positive] = exponential / (1.0 + exponential)
    return output


def exponential_tilt(probabilities: np.ndarray, total: int) -> np.ndarray:
    """Tilt Bernoulli odds so that the expected sum equals ``total``.

    Multiplying every odds value by the same positive constant leaves the
    Bernoulli law conditional on its sum unchanged.  The tilt therefore only
    improves rejection-sampling efficiency; it does not approximate the target
    distribution.
    """

    probabilities = np.asarray(probabilities, dtype=np.float64)
    total = int(total)
    if probabilities.ndim != 1 or np.any(~np.isfinite(probabilities)):
        raise ValueError("probabilities must be a finite vector")
    if np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    fixed_one = probabilities == 1
    free = (probabilities > 0) & (probabilities < 1)
    free_total = total - int(np.sum(fixed_one))
    if free_total < 0 or free_total > int(np.sum(free)):
        raise ValueError("fixed Bernoulli outcomes are incompatible with total")
    tilted = probabilities.copy()
    if not np.any(free) or free_total in (0, int(np.sum(free))):
        tilted[free] = float(free_total > 0)
        return tilted

    logits = np.log(probabilities[free]) - np.log1p(-probabilities[free])
    low, high = -1.0, 1.0
    while float(np.sum(_expit(logits + low))) > free_total:
        low *= 2.0
    while float(np.sum(_expit(logits + high))) < free_total:
        high *= 2.0
    for _ in range(80):
        midpoint = 0.5 * (low + high)
        if float(np.sum(_expit(logits + midpoint))) < free_total:
            low = midpoint
        else:
            high = midpoint
    tilted[free] = _expit(logits + 0.5 * (low + high))
    return tilted


def sample_conditional_bernoulli(
    probabilities: np.ndarray,
    total: int,
    n_samples: int,
    rng: np.random.Generator,
    *,
    proposal_batch_size: int = 4096,
    max_proposals: int = 100_000_000,
) -> tuple[np.ndarray, ConditionalBernoulliDiagnostics]:
    """Draw exact Bernoulli vectors conditional on a fixed total.

    The implementation uses a backward elementary-symmetric-polynomial table
    and sequential conditional inclusion probabilities. It is exact and does
    not rely on rejection acceptance for its runtime.
    """

    probabilities = np.asarray(probabilities, dtype=np.float64)
    indices, diagnostics = sample_conditional_bernoulli_indices(
        probabilities,
        total,
        n_samples,
        rng,
        proposal_batch_size=proposal_batch_size,
        max_proposals=max_proposals,
    )
    output = np.zeros((int(n_samples), probabilities.size), dtype=np.uint8)
    if indices.shape[1]:
        output[np.arange(int(n_samples))[:, None], indices] = 1
    return output, diagnostics


def sample_conditional_bernoulli_indices(
    probabilities: np.ndarray,
    total: int,
    n_samples: int,
    rng: np.random.Generator,
    *,
    proposal_batch_size: int = 4096,
    max_proposals: int = 100_000_000,
) -> tuple[np.ndarray, ConditionalBernoulliDiagnostics]:
    """Draw exact fixed-burden assignments as a sample-by-treated index array.

    The retained output has size ``n_samples * total``. A dynamic-programming
    table depends on cells and the smaller of selected/unselected totals, while
    no dense ``n_samples * cells`` assignment matrix is materialized.
    """

    probabilities = np.asarray(probabilities, dtype=np.float64)
    total, n_samples = int(total), int(n_samples)
    proposal_batch_size, max_proposals = int(proposal_batch_size), int(max_proposals)
    if n_samples < 1 or proposal_batch_size < 1 or max_proposals < n_samples:
        raise ValueError("sample and proposal counts must be positive and feasible")
    tilted = exponential_tilt(probabilities, total)
    deterministic = np.all((tilted == 0) | (tilted == 1))
    if deterministic:
        selected = np.flatnonzero(tilted == 1)
        output = np.broadcast_to(selected, (n_samples, total)).copy()
        diagnostics = ConditionalBernoulliDiagnostics(
            cells=probabilities.size,
            total=total,
            samples=n_samples,
            proposals=n_samples,
            accepted_proposals=n_samples,
            tilted_variance=0.0,
        )
        return output, diagnostics

    fixed_one = tilted == 1
    free = (tilted > 0) & (tilted < 1)
    fixed_indices = np.flatnonzero(fixed_one)
    free_indices = np.flatnonzero(free)
    free_total = total - fixed_indices.size
    complement = free_total > free_indices.size // 2
    sampled_total = free_indices.size - free_total if complement else free_total
    log_odds = np.log(tilted[free]) - np.log1p(-tilted[free])
    log_weights = -log_odds if complement else log_odds

    n_free = free_indices.size
    log_elementary = np.full((n_free + 1, sampled_total + 1), -np.inf)
    log_elementary[:, 0] = 0.0
    for position in range(n_free - 1, -1, -1):
        upper = min(sampled_total, n_free - position)
        log_elementary[position, 1 : upper + 1] = np.logaddexp(
            log_elementary[position + 1, 1 : upper + 1],
            log_weights[position] + log_elementary[position + 1, :upper],
        )

    chosen = np.empty((n_samples, sampled_total), dtype=np.int64)
    remaining = np.full(n_samples, sampled_total, dtype=np.int64)
    written = np.zeros(n_samples, dtype=np.int64)
    for position in range(n_free):
        cells_left = n_free - position
        forced = remaining == cells_left
        active = (remaining > 0) & ~forced
        take = forced.copy()
        if np.any(active):
            active_remaining = remaining[active]
            log_probability = (
                log_weights[position]
                + log_elementary[position + 1, active_remaining - 1]
                - log_elementary[position, active_remaining]
            )
            take[active] = rng.random(np.sum(active)) < np.exp(
                np.minimum(log_probability, 0.0)
            )
        rows = np.flatnonzero(take)
        if rows.size:
            chosen[rows, written[rows]] = position
            written[rows] += 1
            remaining[rows] -= 1
    if np.any(remaining) or np.any(written != sampled_total):
        raise RuntimeError("sequential conditional Bernoulli sampler did not terminate")

    output = np.empty((n_samples, total), dtype=np.int64)
    if fixed_indices.size:
        output[:, : fixed_indices.size] = fixed_indices
    if complement:
        all_free = np.arange(n_free)
        for sample in range(n_samples):
            selected_free = np.delete(all_free, chosen[sample])
            output[sample, fixed_indices.size :] = free_indices[selected_free]
    elif sampled_total:
        output[:, fixed_indices.size :] = free_indices[chosen]
    diagnostics = ConditionalBernoulliDiagnostics(
        cells=probabilities.size,
        total=total,
        samples=n_samples,
        proposals=n_samples,
        accepted_proposals=n_samples,
        tilted_variance=float(np.sum(tilted * (1.0 - tilted))),
    )
    return output, diagnostics


def sample_donor_block_conditional(
    probabilities: np.ndarray,
    donor_ids: np.ndarray,
    observed: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    *,
    proposal_batch_size: int = 4096,
) -> tuple[np.ndarray, dict[Hashable, ConditionalBernoulliDiagnostics]]:
    """Sample independent donor blocks while preserving each observed burden."""

    indices, diagnostics = sample_donor_block_conditional_indices(
        probabilities,
        donor_ids,
        observed,
        n_samples,
        rng,
        proposal_batch_size=proposal_batch_size,
    )
    samples = np.zeros((int(n_samples), np.asarray(probabilities).size), dtype=np.uint8)
    if indices.shape[1]:
        samples[np.arange(int(n_samples))[:, None], indices] = 1
    return samples, diagnostics


def sample_donor_block_conditional_indices(
    probabilities: np.ndarray,
    donor_ids: np.ndarray,
    observed: np.ndarray,
    n_samples: int,
    rng: np.random.Generator,
    *,
    proposal_batch_size: int = 4096,
) -> tuple[np.ndarray, dict[Hashable, ConditionalBernoulliDiagnostics]]:
    """Sample donor blocks as sparse indices with fixed total output width."""

    probabilities = np.asarray(probabilities, dtype=np.float64)
    donor_ids = complete_donor_labels(donor_ids)
    observed = np.asarray(observed)
    if probabilities.ndim != 1 or donor_ids.ndim != 1 or observed.ndim != 1:
        raise ValueError("probabilities, donor_ids, and observed must be vectors")
    if not (probabilities.size == donor_ids.size == observed.size):
        raise ValueError("probabilities, donor_ids, and observed must have equal length")
    if not np.all((observed == 0) | (observed == 1)):
        raise ValueError("observed must be binary")
    require_observed_support(probabilities, np.flatnonzero(observed))
    n_samples = int(n_samples)
    if n_samples < 1:
        raise ValueError("n_samples must be positive")
    output = np.empty((n_samples, int(np.sum(observed))), dtype=np.int64)
    diagnostics: dict[Hashable, ConditionalBernoulliDiagnostics] = {}
    column = 0
    for donor in np.unique(donor_ids):
        selected = np.flatnonzero(donor_ids == donor)
        total = int(np.sum(observed[selected]))
        block, block_diagnostics = sample_conditional_bernoulli_indices(
            probabilities[selected],
            total,
            n_samples,
            rng,
            proposal_batch_size=proposal_batch_size,
        )
        if total:
            output[:, column : column + total] = selected[block]
            column += total
        diagnostics[donor.item() if hasattr(donor, "item") else donor] = block_diagnostics
    if column != output.shape[1]:
        raise RuntimeError("donor-block sampler wrote an inconsistent treatment total")
    return output, diagnostics
