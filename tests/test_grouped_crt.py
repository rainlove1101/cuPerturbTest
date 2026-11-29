import hashlib
import numpy as np
import pytest


@pytest.mark.gpu
def test_grouped_crt_exactly_matches_individual_streams():
    pytest.importorskip("cupy")
    from cuperturbtest import full_score_grouped_philox_crt, full_score_philox_crt_streaming

    rng=np.random.default_rng(818)
    genes,cells,q,B=3,67,3,211
    a=rng.normal(size=(genes,cells)); w=rng.uniform(.5,2,size=(genes,cells))
    D=rng.normal(scale=.015,size=(genes,q,cells))
    probs=np.vstack([rng.uniform(.1,.3,cells),rng.uniform(.2,.4,cells)])
    observed=[np.flatnonzero(rng.random(cells)<probs[i]) for i in range(2)]
    pair_gene=np.array([0,2,1,2]); pair_group=np.array([0,0,1,1])
    names=["guide-a","guide-b"]
    streams=[int.from_bytes(hashlib.blake2b(x.encode(),digest_size=8).digest(),"little") for x in names]
    grouped=full_score_grouped_philox_crt(a,w,D,probs,observed,pair_gene,pair_group,B,19,streams)
    cursor=0
    for group in range(2):
        indices=np.flatnonzero(pair_group==group)
        genes_for_group=pair_gene[indices]
        reference=full_score_philox_crt_streaming(
            a[genes_for_group],w[genes_for_group],D[genes_for_group],probs[group],observed[group],B,19,
            stream_id=streams[group],resample_chunk_size=B,gene_chunk_size=len(indices),cell_chunk_size=cells)
        np.testing.assert_array_equal(grouped.exceedance_counts[indices],reference.exceedance_counts)
        np.testing.assert_array_equal(grouped.p_values[indices],reference.p_values)
        np.testing.assert_allclose(grouped.observed[indices],reference.observed,rtol=1e-14,atol=1e-14)
        cursor+=len(indices)
    assert cursor==len(pair_gene)


@pytest.mark.gpu
def test_grouped_crt_rejects_invalid_pair_indices():
    pytest.importorskip("cupy")
    from cuperturbtest import full_score_grouped_philox_crt
    a=np.ones((1,9)); w=np.ones_like(a); D=np.full((1,1,9),.01)
    with pytest.raises(ValueError,match="gene"):
        full_score_grouped_philox_crt(a,w,D,np.full((1,9),.2),[np.array([1,2])],
                                      [1],[0],7,1,[0])
    with pytest.raises(ValueError,match="finite"):
        full_score_grouped_philox_crt(np.full((1,9),np.nan),w,D,np.full((1,9),.2),
                                      [np.array([1,2])],[0],[0],7,1,[0])
    with pytest.raises(ValueError,match="nonnegative"):
        full_score_grouped_philox_crt(a,w,D,np.full((1,9),.2),[np.array([1,2])],
                                      [0],[0],7,1,[0],denominator_relative_tolerance=-1)
