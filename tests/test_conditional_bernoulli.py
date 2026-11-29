from itertools import combinations

import numpy as np
import pytest

from cuperturbtest.conditional_bernoulli import (
    exponential_tilt,
    sample_conditional_bernoulli,
    sample_conditional_bernoulli_indices,
    sample_donor_block_conditional,
    sample_donor_block_conditional_indices,
)


def exact_subset_probabilities(probabilities, total):
    odds = probabilities / (1.0 - probabilities)
    subsets = list(combinations(range(probabilities.size), total))
    weights = np.asarray([np.prod(odds[list(subset)]) for subset in subsets])
    return subsets, weights / np.sum(weights)


def test_exponential_tilt_preserves_odds_ratios_and_target_mean():
    probabilities = np.asarray([0.02, 0.11, 0.37, 0.81, 0.95])
    tilted = exponential_tilt(probabilities, 2)
    original_odds = probabilities / (1 - probabilities)
    tilted_odds = tilted / (1 - tilted)
    assert np.sum(tilted) == pytest.approx(2.0, abs=1e-12)
    assert tilted_odds / original_odds == pytest.approx(
        np.repeat(tilted_odds[0] / original_odds[0], probabilities.size),
        rel=1e-12,
    )


def test_sampler_matches_enumerated_conditional_distribution():
    probabilities = np.asarray([0.08, 0.21, 0.55, 0.82])
    subsets, expected = exact_subset_probabilities(probabilities, 2)
    samples, diagnostics = sample_conditional_bernoulli(
        probabilities, 2, 100_000, np.random.default_rng(20260906)
    )
    observed = np.asarray([
        np.mean(np.all(samples[:, subset] == 1, axis=1)) for subset in subsets
    ])
    assert np.all(np.sum(samples, axis=1) == 2)
    assert np.max(np.abs(observed - expected)) < 0.005
    assert diagnostics.acceptance_rate > 0.05


def test_donor_blocks_preserve_every_observed_burden():
    probabilities = np.asarray([0.1, 0.2, 0.5, 0.8, 0.15, 0.4, 0.7])
    donors = np.asarray([0, 0, 0, 0, 1, 1, 1])
    observed = np.asarray([0, 1, 0, 1, 1, 0, 0])
    samples, diagnostics = sample_donor_block_conditional(
        probabilities, donors, observed, 1000, np.random.default_rng(7)
    )
    assert np.all(np.sum(samples[:, donors == 0], axis=1) == 2)
    assert np.all(np.sum(samples[:, donors == 1], axis=1) == 1)
    assert set(diagnostics) == {0, 1}


def test_donor_intercept_cancels_after_conditioning():
    slope = np.asarray([-1.2, -0.4, 0.1, 0.8, 1.4])
    first = 1.0 / (1.0 + np.exp(-(slope - 2.0)))
    second = 1.0 / (1.0 + np.exp(-(slope + 1.5)))
    assert exponential_tilt(first, 2) == pytest.approx(
        exponential_tilt(second, 2), abs=2e-15
    )


def test_fixed_probabilities_and_impossible_total():
    probabilities = np.asarray([1.0, 0.0, 0.25, 0.75])
    samples, _ = sample_conditional_bernoulli(
        probabilities, 2, 20, np.random.default_rng(1)
    )
    assert np.all(samples[:, 0] == 1)
    assert np.all(samples[:, 1] == 0)
    assert np.all(np.sum(samples, axis=1) == 2)
    with pytest.raises(ValueError, match="incompatible"):
        sample_conditional_bernoulli(
            probabilities, 0, 1, np.random.default_rng(1)
        )


def test_sparse_index_sampler_has_fixed_width_and_no_duplicates():
    probabilities = np.asarray([0.03, 0.2, 0.4, 0.7, 0.9])
    indices, _ = sample_conditional_bernoulli_indices(
        probabilities, 2, 500, np.random.default_rng(23), proposal_batch_size=64
    )
    assert indices.shape == (500, 2)
    assert np.all((indices >= 0) & (indices < probabilities.size))
    assert all(np.unique(row).size == 2 for row in indices)


def test_sparse_donor_indices_reconstruct_fixed_burdens():
    probabilities = np.asarray([0.1, 0.3, 0.7, 0.8, 0.2, 0.6])
    donors = np.asarray(["A", "A", "A", "B", "B", "B"])
    observed = np.asarray([1, 0, 1, 0, 1, 0])
    indices, diagnostics = sample_donor_block_conditional_indices(
        probabilities, donors, observed, 200, np.random.default_rng(11)
    )
    reconstructed = np.zeros((200, probabilities.size), dtype=np.uint8)
    reconstructed[np.arange(200)[:, None], indices] = 1
    assert indices.shape == (200, 3)
    assert np.all(np.sum(reconstructed[:, donors == "A"], axis=1) == 2)
    assert np.all(np.sum(reconstructed[:, donors == "B"], axis=1) == 1)
    assert set(diagnostics) == {"A", "B"}


def test_complement_sampler_matches_enumerated_distribution():
    probabilities = np.asarray([0.06, 0.25, 0.61, 0.9])
    subsets, expected = exact_subset_probabilities(probabilities, 3)
    samples, diagnostics = sample_conditional_bernoulli(
        probabilities, 3, 100_000, np.random.default_rng(31)
    )
    observed = np.asarray([
        np.mean(np.all(samples[:, subset] == 1, axis=1)) for subset in subsets
    ])
    assert np.max(np.abs(observed - expected)) < 0.005
    assert diagnostics.algorithm.startswith("sequential")
