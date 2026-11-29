import numpy as np
import pytest

import cuperturbtest as cpt


def test_version_and_cpu_import():
    assert cpt.__version__ == "0.2.3"


def test_philox_golden_vector():
    words = cpt.philox4x32_10_words(17, 23, np.arange(4, dtype=np.uint64))
    assert [part.tolist() for part in words] == [
        [3682550414, 307644991, 4136113675, 1771459682],
        [3971253908, 2246711238, 3410081724, 2855523549],
        [83646208, 277839307, 3875801171, 1690893012],
        [1053369451, 554610745, 3271735035, 1740826876],
    ]


def test_low_moi_reservoir_is_exact_and_split_invariant():
    complete = cpt.low_moi_reservoirs_cpu(101, 9, 17, 123)
    split = np.vstack([
        cpt.low_moi_reservoirs_cpu(101, 9, 5, 123),
        cpt.low_moi_reservoirs_cpu(101, 9, 12, 123, sample_start=5),
    ])
    assert np.array_equal(complete, split)
    assert all(np.unique(row).size == 9 for row in complete)
    assert np.all((complete >= 0) & (complete < 101))


def test_anytime_bc_reference_values_and_freeze():
    losses = np.asarray([0, 0, 1, 0, 1], dtype=np.uint8)
    assert cpt.anytime_bc_p_value(
        np.asarray([5]), np.asarray([2]), h=2
    )[0] == pytest.approx(0.4)
    state = cpt.AnytimeBCState.create(1, h=2, max_resamples=5)
    state.update(np.asarray([0]), losses[:, None])
    assert state.draws[0] == 5
    assert state.losses[0] == 2
    assert state.p_values[0] == pytest.approx(0.4)


def test_by_and_memory_plans_are_deterministic_without_cuda():
    rejected = cpt.by_rejections(np.asarray([0.001, 0.02, 0.5]), alpha=0.1)
    assert rejected.tolist() == [True, True, False]
    low = cpt.plan_low_moi_chunks(
        1_000_000, 20_000, 100_000, 5, 100_000,
        memory_budget_bytes=64 * 1024**2,
    )
    high = cpt.plan_high_moi_chunks(
        1_000_000, 20_000, 9, 100_000,
        memory_budget_bytes=64 * 1024**2,
    )
    assert low.estimated_peak_bytes <= low.workspace_budget_bytes
    assert high.estimated_peak_bytes <= high.workspace_budget_bytes


def test_gpu_entry_point_has_clear_optional_dependency_error(monkeypatch):
    cpt.__dict__.pop("full_score_philox_permutation", None)
    def missing_cupy(*_args, **_kwargs):
        raise ModuleNotFoundError("No module named 'cupy'", name="cupy")

    monkeypatch.setattr(cpt, "import_module", missing_cupy)
    with pytest.raises(RuntimeError, match="requires the 'gpu' extra"):
        _ = cpt.full_score_philox_permutation
