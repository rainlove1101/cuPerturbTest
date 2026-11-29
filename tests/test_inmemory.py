import numpy as np
import pytest

from cuperturbtest.inmemory import pack_pieces, pieces_from_fits, InMemoryInference


def test_r_column_major_piece_packing():
    pieces = [dict(a=np.arange(5.)+k, w=np.ones(5),
                   D=np.asfortranarray(np.arange(15.).reshape(3, 5)+100*k)) for k in range(2)]
    a, w, D = pack_pieces(pieces)
    assert a.shape == w.shape == (2, 5)
    assert D.shape == (2, 3, 5)
    assert all(x.flags.c_contiguous for x in (a, w, D))
    np.testing.assert_array_equal(D[1], pieces[1]["D"])


def test_piece_axes_rejected():
    with pytest.raises(ValueError):
        pack_pieces([dict(a=np.ones(3), w=np.ones(3), D=np.ones((3, 2)))])
    with pytest.raises(ValueError):
        pack_pieces([])


def test_compact_fit_full_score_matches_direct_quadratic():
    rng = np.random.default_rng(194)
    Z = np.column_stack((np.ones(37), rng.normal(size=(37, 3))))
    fits = [dict(y=rng.poisson(3, 37), coefficients=rng.normal(0, .2, 4), theta=2.7)]
    a, w, D = pieces_from_fits(fits, Z)
    for _ in range(10):
        observed = rng.choice(37, size=8, replace=False)
        wzx = Z[observed].T @ w[0, observed]
        expected = w[0, observed].sum() - wzx @ np.linalg.solve(Z.T @ (w[0, :, None]*Z), wzx)
        actual = w[0, observed].sum() - np.square(D[0][:, observed].sum(axis=1)).sum()
        np.testing.assert_allclose(actual, expected, rtol=1e-12)


def test_invalid_budget_and_dispersion():
    with pytest.raises(ValueError):
        InMemoryInference("low", 1.5)
    with pytest.raises(ValueError):
        pieces_from_fits([dict(y=np.ones(4), coefficients=np.ones(1), theta=0)], np.ones((4, 1)))


def test_prepared_indices_cannot_wrap_or_narrow():
    engine = InMemoryInference("high", 7)
    engine.prepared = (np.ones((2, 4)), np.ones((2, 4)), np.ones((2, 1, 4)))
    for indices in [[-1], [0.5], [2], [0, 0], [float("nan")]]:
        with pytest.raises(ValueError):
            engine.infer_prepared(indices, ["g"], "guide", [0], np.full(4, .2))


@pytest.mark.gpu
@pytest.mark.parametrize("mode", ["low", "high"])
def test_bridge_matches_backend_and_rejects_duplicate_family(mode, tmp_path):
    pytest.importorskip("cupy")
    from cuperturbtest import full_score_philox_permutation, full_score_philox_crt_streaming
    from cuperturbtest.inmemory import hashlib
    n = 23
    pieces = [dict(a=np.arange(n, dtype=float)-7, w=np.ones(n), D=np.full((1, n), .03))]
    engine = InMemoryInference(mode, 31)
    probs = np.full(n, .35) if mode == "high" else None
    observed = np.array([1, 6, 9, 14])
    for bad in [[1.5], [2**32], [-1], [1, 1]]:
        with pytest.raises(ValueError):
            engine.infer(pieces, "response", "guide", bad, probs)
    engine.infer(pieces, "response", "guide", observed, probs)
    a, w, D = pack_pieces(pieces)
    stream = int.from_bytes(hashlib.blake2b(b"guide", digest_size=8).digest(), "little")
    if mode == "low":
        ref = full_score_philox_permutation(a, w, D, observed, 31, 20260905, stream_id=stream)
    else:
        ref = full_score_philox_crt_streaming(a, w, D, probs, observed, 31, 20260905, stream_id=stream)
    assert engine.rows[0]["exceedance_count"] == ref.exceedance_counts[0]
    with pytest.raises(ValueError, match="Duplicate"):
        engine.infer(pieces, "response", "guide", observed, probs)
    assert engine.finish(str(tmp_path))["intermediate_array_files"] == 0
