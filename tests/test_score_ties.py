"""Regression tests for roundoff at an inclusive tail boundary."""
from itertools import combinations

import numpy as np
import pytest

pytest.importorskip("cupy")
from cuperturbtest import full_score_donor_conditional_streaming
from cuperturbtest.cupy_full_score import full_score_chunked
from cuperturbtest.raw_fused_score import full_score_fused_indices
from test_donor_gpu import _require_device


@pytest.mark.gpu
@pytest.mark.parametrize("side", [-1, 1, 0])
@pytest.mark.parametrize("support", ["unique", "multiple"])
def test_conditional_score_ties(side, support):
    _require_device()
    block_size = 8 if support == "unique" else 16
    cells = 2 * block_size
    donors = np.repeat([0, 1], block_size)
    treated = np.arange(8) if support == "unique" else np.r_[0:8, 16:24]
    residuals = np.where(donors == 0, 0.1, -0.1)[None, :]
    result, _ = full_score_donor_conditional_streaming(
        residuals, np.ones((1, cells)), np.full((1, 1, cells), 1 / np.sqrt(cells)),
        treated.astype(np.int32), np.full(cells, 0.5), donors, 999, 31,
        side_code=side, resample_chunk_size=37, return_null_statistics=True,
    )
    assert result.exceedance_counts.item() == 999
    assert result.p_values.item() == 1.0


@pytest.mark.gpu
@pytest.mark.parametrize("backend", [full_score_chunked, full_score_fused_indices])
@pytest.mark.parametrize("side", [-1, 1])
@pytest.mark.parametrize("chunk", [3, 15])
def test_enumerated_fixed_burden_counts(backend, side, chunk):
    _require_device()
    # At fixed burden with unit weights and no projection, the integer
    # numerator orders all assignments exactly, including repeated sums.
    values = np.array([-7, -3, -1, 1, 3, 7])
    observed = np.array([0, 5], dtype=np.int32)
    assignments = np.array(list(combinations(range(len(values)), 2)), dtype=np.int32)
    assignments[::2] = assignments[::2, ::-1]
    sums = values[assignments].sum(axis=1)
    expected = sums <= 0 if side == -1 else sums >= 0
    kwargs = {"return_loss_indicators": True} if backend is full_score_fused_indices else {}
    result = backend(
        (values * 0.1)[None, :], np.ones((1, 6)), np.zeros((1, 1, 6)),
        observed, np.arange(0, 2 * len(assignments) + 1, 2, dtype=np.int32),
        assignments.ravel(), side_code=side, resample_chunk_size=chunk, **kwargs,
    )
    assert 0 < expected.sum() < len(assignments)
    assert result.exceedance_counts.item() == expected.sum()
    if backend is full_score_fused_indices:
        np.testing.assert_array_equal(result.loss_indicators[:, 0], expected)
