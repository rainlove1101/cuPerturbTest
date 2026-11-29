import numpy as np
import pytest

from cuperturbtest import AnytimeBCState, plan_high_moi_chunks
from itertools import product


@pytest.mark.parametrize("value", [256, -256, 1.5, -0.5, float("nan")])
def test_reject_loss_values_before_narrowing(value):
    state = AnytimeBCState.create(1, h=2, max_resamples=5)
    with pytest.raises(ValueError, match="binary"):
        state.update(np.array([0]), np.array([[value]]))
    assert state.draws[0] == 0


def test_high_planner_shrinks_samples_to_fit_small_budget():
    plan = plan_high_moi_chunks(
        10000, 32, 16, 100000, memory_budget_bytes=4 * 1024**2
    )
    assert plan.resample_chunk_size < 65536
    assert plan.estimated_peak_bytes <= plan.workspace_budget_bytes


def test_anytime_block_partition_and_hitting_time():
    losses = np.array([[0, 1], [1, 0], [0, 1], [1, 0], [0, 1]])
    whole = AnytimeBCState.create(2, 2, 5)
    split = AnytimeBCState.create(2, 2, 5)
    whole.update(np.array([0, 1]), losses)
    for row in losses:
        active = split.active_indices()
        if active.size:
            split.update(active, row[None, active])
    np.testing.assert_array_equal(whole.draws, [4, 3])
    np.testing.assert_array_equal(whole.draws, split.draws)
    np.testing.assert_array_equal(whole.p_values, split.p_values)


@pytest.mark.parametrize("h", [1, 2])
def test_exact_enumeration_discrete_ties_optional_stopping(h):
    # Entire equally likely observed + five resampled-statistic null space.
    samples = np.array(list(product(range(3), repeat=6)))
    state = AnytimeBCState.create(len(samples), h, 5)
    for draw in range(1, 6):
        active = state.active_indices()
        losses = samples[active, draw] >= samples[active, 0]
        state.update(active, losses[None, :])
    for alpha in [.05, .1, .2, .4, .5]:
        assert np.mean(state.p_values <= alpha) <= alpha
