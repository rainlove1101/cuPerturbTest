import numpy as np
import pytest

cp = pytest.importorskip("cupy")

from cuperturbtest import full_score_philox_crt_streaming, full_score_philox_permutation


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["low", "high"])
def test_gpu_chunk_invariance(mode):
    try:
        if cp.cuda.runtime.getDeviceCount() < 1:
            pytest.skip("No CUDA device")
    except cp.cuda.runtime.CUDARuntimeError:
        pytest.skip("No usable CUDA device")
    rng = np.random.default_rng(7)
    n, genes, q, B = 257, 3, 2, 67
    a = rng.normal(0, .1, (genes, n))
    w = np.ones((genes, n))
    D = rng.normal(0, 1e-5, (genes, q, n))
    observed = np.arange(13, dtype=np.int32)
    if mode == "low":
        left = full_score_philox_permutation(
            a, w, D, observed, B, 11, resample_chunk_size=7, gene_chunk_size=1
        )
        right = full_score_philox_permutation(
            a, w, D, observed, B, 11, resample_chunk_size=67, gene_chunk_size=3
        )
    else:
        probabilities = np.full(n, .05)
        left = full_score_philox_crt_streaming(
            a, w, D, probabilities, observed, B, 11,
            resample_chunk_size=7, gene_chunk_size=1, cell_chunk_size=31,
        )
        right = full_score_philox_crt_streaming(
            a, w, D, probabilities, observed, B, 11,
            resample_chunk_size=67, gene_chunk_size=3, cell_chunk_size=257,
        )
    assert np.array_equal(left.exceedance_counts, right.exceedance_counts)


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["low", "high"])
@pytest.mark.parametrize("side", [-1, 0, 1])
def test_all_ties_have_unit_p_value(mode, side):
    n = 32
    a, w, D = np.zeros((1, n)), np.ones((1, n)), np.zeros((1, 1, n))
    observed = np.arange(16, dtype=np.int32)
    kwargs = dict(side_code=side, return_null_statistics=True)
    if mode == "low":
        result = full_score_philox_permutation(a, w, D, observed, 37, 9, **kwargs)
    else:
        result = full_score_philox_crt_streaming(
            a, w, D, np.full(n, 0.5), observed, 37, 9, **kwargs
        )
    np.testing.assert_array_equal(result.p_values, [1.0])
