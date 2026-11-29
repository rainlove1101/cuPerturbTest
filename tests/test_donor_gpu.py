from itertools import combinations

import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from cuperturbtest import (
    full_score_donor_conditional_streaming,
    generate_donor_block_conditional_indices_gpu,
)


def _require_device():
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("No usable CUDA device")


@pytest.mark.gpu
def test_device_sampler_matches_enumerated_distribution():
    _require_device()
    probabilities = np.asarray([0.08, 0.21, 0.55, 0.82])
    observed = np.asarray([1, 1, 0, 0], dtype=np.uint8)
    donors = np.zeros(4, dtype=np.int32)
    indices = generate_donor_block_conditional_indices_gpu(
        probabilities, donors, observed, 50_000, 20260906
    )
    subsets = list(combinations(range(4), 2))
    odds = probabilities / (1.0 - probabilities)
    weights = np.asarray([np.prod(odds[list(subset)]) for subset in subsets])
    expected = weights / weights.sum()
    observed_rates = np.asarray([
        np.mean(np.all(indices == np.asarray(subset), axis=1))
        for subset in subsets
    ])
    assert np.all(np.diff(indices, axis=1) > 0)
    assert np.max(np.abs(observed_rates - expected)) < 0.006


@pytest.mark.gpu
def test_device_sampler_preserves_burdens_and_sample_chunk_identity():
    _require_device()
    probabilities = np.asarray([0.1, 0.3, 0.7, 0.8, 0.2, 0.6])
    donors = np.asarray([0, 0, 0, 1, 1, 1])
    observed = np.asarray([1, 0, 1, 0, 1, 0], dtype=np.uint8)
    complete = generate_donor_block_conditional_indices_gpu(
        probabilities, donors, observed, 257, 11, stream_id=19
    )
    split = np.vstack([
        generate_donor_block_conditional_indices_gpu(
            probabilities, donors, observed, 103, 11, stream_id=19
        ),
        generate_donor_block_conditional_indices_gpu(
            probabilities,
            donors,
            observed,
            154,
            11,
            stream_id=19,
            sample_index_offset=103,
        ),
    ])
    np.testing.assert_array_equal(complete, split)
    assignments = np.zeros((257, probabilities.size), dtype=np.uint8)
    assignments[np.arange(257)[:, None], complete] = 1
    assert np.all(np.sum(assignments[:, donors == 0], axis=1) == 2)
    assert np.all(np.sum(assignments[:, donors == 1], axis=1) == 1)


@pytest.mark.gpu
def test_streamed_device_assignments_match_scalar_full_score():
    _require_device()
    rng = np.random.default_rng(31)
    n_cells, n_genes, n_covariates, B = 48, 4, 3, 257
    donors = np.repeat(np.arange(4), 12)
    z = rng.normal(size=n_cells)
    probabilities = 1.0 / (1.0 + np.exp(-0.7 * z))
    observed = np.zeros(n_cells, dtype=np.uint8)
    for donor in range(4):
        block = np.flatnonzero(donors == donor)
        observed[block[np.argsort(probabilities[block])[-(donor + 2):]]] = 1
    observed_indices = np.flatnonzero(observed).astype(np.int32)
    a = rng.normal(scale=0.2, size=(n_genes, n_cells))
    w = rng.uniform(0.8, 1.4, size=(n_genes, n_cells))
    D = rng.normal(scale=0.002, size=(n_genes, n_covariates, n_cells))
    stream_id = 23
    indices = generate_donor_block_conditional_indices_gpu(
        probabilities, donors, observed, B, 17, stream_id=stream_id
    )
    assignments = np.zeros((B, n_cells), dtype=np.float64)
    assignments[np.arange(B)[:, None], indices] = 1.0
    numerator = assignments @ a.T
    mass = assignments @ w.T
    coordinates = np.einsum("bn,gqn->bgq", assignments, D, optimize=True)
    scalar_null = numerator / np.sqrt(
        mass - np.sum(coordinates * coordinates, axis=2)
    )
    observed_assignment = observed[None, :].astype(np.float64)
    scalar_observed = (
        observed_assignment @ a.T
        / np.sqrt(
            observed_assignment @ w.T
            - np.sum(
                np.einsum(
                    "bn,gqn->bgq", observed_assignment, D, optimize=True
                ) ** 2,
                axis=2,
            )
        )
    )[0]
    scalar_counts = np.sum(
        scalar_null <= scalar_observed[None, :], axis=0
    ).astype(np.uint64)

    first, execution = full_score_donor_conditional_streaming(
        a,
        w,
        D,
        observed_indices,
        probabilities,
        donors,
        B,
        17,
        stream_id=stream_id,
        resample_chunk_size=37,
        gene_chunk_size=2,
        return_null_statistics=True,
    )
    second, _ = full_score_donor_conditional_streaming(
        a,
        w,
        D,
        observed_indices,
        probabilities,
        donors,
        B,
        17,
        stream_id=stream_id,
        resample_chunk_size=B,
        gene_chunk_size=n_genes,
        return_null_statistics=True,
    )
    np.testing.assert_allclose(first.observed, scalar_observed, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(first.null_statistics, scalar_null, rtol=2e-12, atol=2e-12)
    np.testing.assert_array_equal(first.exceedance_counts, scalar_counts)
    np.testing.assert_array_equal(first.exceedance_counts, second.exceedance_counts)
    np.testing.assert_array_equal(first.p_values, second.p_values)
    assert execution.peak_assignment_bytes < 64 * 1024**2
    assert execution.resample_chunk_size == 37


@pytest.mark.gpu
def test_assignment_budget_fails_before_unbounded_allocation():
    _require_device()
    n_cells = 16
    with pytest.raises(MemoryError, match="before a single-sample"):
        full_score_donor_conditional_streaming(
            np.ones((1, n_cells)),
            np.ones((1, n_cells)),
            np.zeros((1, 1, n_cells)),
            np.asarray([0, 1, 8, 9], dtype=np.int32),
            np.full(n_cells, 0.25),
            np.repeat(np.arange(2), 8),
            10,
            3,
            assignment_memory_budget_bytes=1,
        )
