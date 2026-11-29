"""Observed configurations can be impossible even when their burden is attainable."""
import numpy as np
import pytest

from cuperturbtest import sample_donor_block_conditional_indices


@pytest.mark.parametrize("backend", ["host-donor", "device-donor", "crt", "grouped-crt"])
@pytest.mark.parametrize("probabilities", [
    [0, .5, .5, .5], [.5, 1, .5, .5], [1, 0, .5, .5],
])
def test_deterministic_cell_support(backend, probabilities):
    p = np.array(probabilities)
    idx = np.array([0, 2], dtype=np.int32)
    donors = np.zeros(4, dtype=np.int32)
    observed = np.array([1, 0, 1, 0], dtype=np.uint8)
    a = np.array([[2., 1., 4., 3.]])
    w = np.ones_like(a)
    D = np.zeros((1, 1, 4))
    def run():
        if backend == "host-donor":
            return sample_donor_block_conditional_indices(p, donors, observed, 37, np.random.default_rng(1))
        pytest.importorskip("cupy")
        if backend == "device-donor":
            from cuperturbtest import full_score_donor_conditional_streaming
            return full_score_donor_conditional_streaming(a, w, D, idx, p, donors, 37, 1)
        if backend == "crt":
            from cuperturbtest import full_score_philox_crt_streaming
            return full_score_philox_crt_streaming(a, w, D, p, idx, 37, 1)
        from cuperturbtest import full_score_grouped_philox_crt
        return full_score_grouped_philox_crt(a, w, D, p[None, :], [idx], [0], [0], 37, 1, [7])
    if p[0] == 1:
        run()
    else:
        with pytest.raises(ValueError, match="outside the support"):
            run()
