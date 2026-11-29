"""Invalid assignments must fail before they can contribute a tail count."""
import numpy as np
import pytest

from cuperturbtest import sample_donor_block_conditional_indices
from cuperturbtest.diagnostics import complete_donor_labels, sparse_assignments


def score_pieces():
    a = np.array([[-3., -1., 1., 3.]])
    return a, np.ones_like(a), np.zeros((1, 1, 4))


@pytest.mark.parametrize("positions", [[0, 0], [-1, 0], [0.9, 1.8], [0, 4], [2**32, 1], [1, np.nan]])
@pytest.mark.parametrize("route", ["reservoir", "dense", "fused"])
def test_invalid_observation_is_rejected_before_cast(route, positions):
    pytest.importorskip("cupy")
    from cuperturbtest import full_score_chunked, full_score_fused_indices, full_score_philox_permutation
    with pytest.raises(ValueError, match="Observed indices"):
        if route == "reservoir":
            full_score_philox_permutation(*score_pieces(), positions, 999, 42)
        else:
            scorer = full_score_chunked if route == "dense" else full_score_fused_indices
            scorer(*score_pieces(), positions, [0, 2], [1, 2])


@pytest.mark.parametrize("offsets,indices", [
    ([0, 1.5, 2], [0, 1]), ([0, 2, 1], [0]), ([0, 2], [0, 0]),
    ([0, 2], [-1, 0]), ([0, 2], [0.1, 1]), ([0, 2], [1, 4]), ([0, 2], [2**32, 1]),
])
def test_synthetic_rows_use_valid_integer_positions(offsets, indices):
    with pytest.raises(ValueError, match="Synthetic|synthetic"):
        sparse_assignments(offsets, indices, 4)


def test_distinct_unsorted_cells_and_repeated_cells_in_different_draws():
    offsets, indices = sparse_assignments([0, 0, 2, 2, 4], [2, 0, 0, 2], 3)
    assert offsets.tolist() == [0, 0, 2, 2, 4]
    assert indices.tolist() == [2, 0, 0, 2]


@pytest.mark.parametrize("labels", [
    [0, 0, np.nan], ["D", "D", np.nan], ["D", "D", None],
    [1, 1, np.inf], ["D", "D", ""], np.ma.array([0, 0, 1], mask=[0, 0, 1]),
])
@pytest.mark.parametrize("treated", [True, False])
def test_missing_donor_rejected_in_both_arms(labels, treated):
    obs = [int(not treated), 0, int(treated)]
    with pytest.raises(ValueError, match="Missing donor label at cell position 2"):
        sample_donor_block_conditional_indices([0.5]*3, labels, obs, 8, np.random.default_rng(42))
    pytest.importorskip("cupy")
    from cuperturbtest import generate_donor_block_conditional_indices_gpu
    with pytest.raises(ValueError, match="Missing donor label at cell position 2"):
        generate_donor_block_conditional_indices_gpu([0.5]*3, labels, obs, 8, 42)


def test_valid_zero_burden_donor_kept_in_diagnostics():
    indices, info = sample_donor_block_conditional_indices(
        [0.5]*3, ["a", "a", "b"], [1, 0, 0], 40, np.random.default_rng(42)
    )
    assert info["b"].cells == 1 and info["b"].total == 0
    assert np.all(indices < 2)
    assert complete_donor_labels(["a", "a", "b"]).tolist() == ["a", "a", "b"]
