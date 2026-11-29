"""Fused high-MOI CRT for several guide groups sharing one response tile."""
from __future__ import annotations

from time import perf_counter
import cupy as cp
import numpy as np

from .tail_comparison import reference_rows
from .cupy_full_score import FullScoreResult, _as_gene_arrays
from .diagnostics import (DenominatorDiagnostics, InvalidDenominatorError,
                          observed_positions, require_observed_support,
                          enforce_denominator_policy, validate_tolerances)
from .philox import derive_philox_key
from .raw_philox_crt import _FINALIZE_KERNEL
from .scheduler import MemoryBudgetError

_SOURCE = r"""
__device__ __forceinline__ unsigned int philox_word0_grouped(
    unsigned long long seed, unsigned long long sample, unsigned long long cell) {
  unsigned int c0=(unsigned int)cell, c1=(unsigned int)(cell>>32);
  unsigned int c2=(unsigned int)sample, c3=(unsigned int)(sample>>32);
  unsigned int k0=(unsigned int)seed, k1=(unsigned int)(seed>>32);
  const unsigned int M0=0xD2511F53U, M1=0xCD9E8D57U;
  for (int round=0; round<10; ++round) {
    const unsigned int hi0=__umulhi(M0,c0), hi1=__umulhi(M1,c2);
    const unsigned int lo0=M0*c0, lo1=M1*c2;
    const unsigned int n0=hi1^c1^k0, n1=lo1, n2=hi0^c3^k1, n3=lo0;
    c0=n0; c1=n1; c2=n2; c3=n3;
    k0+=0x9E3779B9U; k1+=0xBB67AE85U;
  }
  return c0;
}

extern "C" __global__
void accumulate_grouped_crt(
    const double* a, const double* w, const double* D, const double* probabilities,
    const int* pair_gene, const int* pair_group, const unsigned long long* group_seeds,
    const int n_cells, const int n_samples, const int n_pairs, const int n_covariates,
    const unsigned long long sample_start, double* numerator, double* weighted_mass,
    double* coordinates) {
  const int task=blockIdx.x;
  if (task>=n_samples*n_pairs) return;
  const int lane=threadIdx.x;
  const int sample_local=task/n_pairs, pair=task-sample_local*n_pairs;
  const int gene=pair_gene[pair], group=pair_group[pair];
  const unsigned long long sample=sample_start+(unsigned long long)sample_local;
  const unsigned long long seed=group_seeds[group];
  double num=0.0, mass=0.0, coord[16];
  for (int q=0; q<n_covariates; ++q) coord[q]=0.0;
  for (int cell=lane; cell<n_cells; cell+=blockDim.x) {
    const double u=((double)philox_word0_grouped(seed,sample,(unsigned long long)cell)+0.5)/4294967296.0;
    if (u<probabilities[group*n_cells+cell]) {
      num+=a[gene*n_cells+cell]; mass+=w[gene*n_cells+cell];
      for (int q=0; q<n_covariates; ++q)
        coord[q]+=D[(gene*n_covariates+q)*n_cells+cell];
    }
  }
  extern __shared__ double partial[];
  partial[lane]=num; partial[blockDim.x+lane]=mass;
  for (int q=0; q<n_covariates; ++q) partial[(q+2)*blockDim.x+lane]=coord[q];
  __syncthreads();
  for (int stride=blockDim.x/2; stride>0; stride>>=1) {
    if (lane<stride) for (int c=0; c<n_covariates+2; ++c)
      partial[c*blockDim.x+lane]+=partial[c*blockDim.x+lane+stride];
    __syncthreads();
  }
  if (lane==0) {
    numerator[task]=partial[0]; weighted_mass[task]=partial[blockDim.x];
    for (int q=0; q<n_covariates; ++q)
      coordinates[task*n_covariates+q]=partial[(q+2)*blockDim.x];
  }
}
"""
_ACCUMULATE = cp.RawKernel(_SOURCE, "accumulate_grouped_crt")


def full_score_grouped_philox_crt(a, w, D, probabilities, observed_by_group,
                                  pair_gene, pair_group, B, seed, stream_ids,
                                  *, side_code=-1, memory_budget_bytes=256*1024**2,
                                  denominator_absolute_tolerance=0.0,
                                  denominator_relative_tolerance=1e-12):
    """Test flattened pairs while uploading each response tile only once."""
    a, w, D = _as_gene_arrays(a, w, D)
    validate_tolerances(denominator_absolute_tolerance, denominator_relative_tolerance)
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(w)) or np.any(~np.isfinite(D)) or np.any(w < 0):
        raise ValueError("a, w, and D must be finite and w must be nonnegative")
    probabilities = np.asarray(probabilities, dtype=np.float64)
    pair_gene = np.asarray(pair_gene)
    pair_group = np.asarray(pair_group)
    n_genes, n_cells = a.shape
    n_pairs, q = pair_gene.size, D.shape[1]
    B, budget = int(B), int(memory_budget_bytes)
    if pair_gene.ndim != 1 or pair_group.shape != (n_pairs,) or n_pairs < 1:
        raise ValueError("Pair gene/group indices must be nonempty aligned vectors")
    for values, bound, label in [(pair_gene, n_genes, "gene"), (pair_group, len(probabilities), "group")]:
        if (not np.all(np.isfinite(values)) or np.any(values != np.floor(values))
                or np.any(values < 0) or np.any(values >= bound)):
            raise ValueError(f"Invalid pair {label} indices")
    pair_gene, pair_group = pair_gene.astype(np.int32), pair_group.astype(np.int32)
    n_groups = probabilities.shape[0]
    if probabilities.shape != (n_groups, n_cells) or n_groups != len(observed_by_group):
        raise ValueError("Probabilities/observed groups are inconsistent")
    if len(stream_ids) != n_groups or B < 1 or q > 16 or side_code not in (-1, 0, 1):
        raise ValueError("Invalid group count, B, covariate count, or side")
    if np.any(~np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be finite and in [0,1]")

    observed = np.empty(n_pairs); observed_den = np.empty(n_pairs); observed_rel = np.empty(n_pairs)
    observed_bad = np.zeros(n_pairs, bool); observed_near = np.zeros(n_pairs, bool)
    positions = {}
    for group in np.unique(pair_group):
        idx = observed_positions(observed_by_group[group], n_cells)
        require_observed_support(probabilities[group], idx)
        positions[group] = idx
    for pair in range(n_pairs):
        idx = positions[pair_group[pair]]
        gene = pair_gene[pair]
        mass = w[gene, idx].sum(); coord = D[gene][:, idx].sum(axis=1)
        denominator = mass - np.square(coord).sum()
        observed_den[pair] = denominator
        observed_rel[pair] = denominator/max(abs(mass), np.finfo(float).tiny)
        observed_bad[pair] = not np.isfinite(denominator) or denominator <= 0
        observed_near[pair] = (not observed_bad[pair] and denominator <=
                               denominator_absolute_tolerance + denominator_relative_tolerance*abs(mass))
        observed[pair] = np.nan if observed_bad[pair] else a[gene, idx].sum()/np.sqrt(denominator)
    if np.any(observed_bad):
        raise InvalidDenominatorError(f"Nonpositive observed full-score denominator for {observed_bad.sum()} pair(s)")

    static = (a.nbytes+w.nbytes+D.nbytes+probabilities.nbytes +
              pair_gene.nbytes+pair_group.nbytes+n_groups*8+n_pairs*4*8)
    per_sample = n_pairs*(q+2)*8
    available = budget-static
    if available < per_sample:
        raise MemoryBudgetError(f"Grouped tile requires at least {static+per_sample} bytes")
    resample_chunk = min(B, max(1, available//per_sample))
    pool=cp.get_default_memory_pool(); pool.free_all_blocks(); start=perf_counter(); threads=128
    a_d=cp.asarray(np.ascontiguousarray(a)); w_d=cp.asarray(np.ascontiguousarray(w))
    D_d=cp.asarray(np.ascontiguousarray(D)); p_d=cp.asarray(np.ascontiguousarray(probabilities))
    pg_d=cp.asarray(pair_gene); pgrp_d=cp.asarray(pair_group)
    seeds_d=cp.asarray(np.asarray([derive_philox_key(seed, sid) for sid in stream_ids], dtype=np.uint64))
    obs_d=cp.asarray(reference_rows(a, w, D, observed, observed_den, pair_gene))
    left=np.zeros(n_pairs,np.uint64); right=np.zeros(n_pairs,np.uint64)
    bad=np.zeros(n_pairs,np.uint64); near=np.zeros(n_pairs,np.uint64)
    min_den=np.full(n_pairs,np.inf); min_rel=np.full(n_pairs,np.inf)
    peak=pool.total_bytes()
    for sample_start in range(0,B,resample_chunk):
        block=min(resample_chunk,B-sample_start); shape=(block,n_pairs); tasks=block*n_pairs
        num=cp.empty(shape,np.float64); mass=cp.empty(shape,np.float64); coords=cp.empty((*shape,q),np.float64)
        ld=cp.zeros(n_pairs,np.uint64); rd=cp.zeros(n_pairs,np.uint64)
        bd=cp.zeros(n_pairs,np.uint64); nd=cp.zeros(n_pairs,np.uint64)
        md=cp.full(n_pairs,cp.inf,np.float64); mr=cp.full(n_pairs,cp.inf,np.float64)
        _ACCUMULATE((tasks,),(threads,),(a_d,w_d,D_d,p_d,pg_d,pgrp_d,seeds_d,
                    np.int32(n_cells),np.int32(block),np.int32(n_pairs),np.int32(q),
                    np.uint64(sample_start),num,mass,coords),shared_mem=(q+2)*threads*8)
        scratch=cp.empty(1,np.float64); loss=cp.empty(1,np.uint8)
        _FINALIZE_KERNEL(((tasks+threads-1)//threads,),(threads,),(num,mass,coords,obs_d,
            np.int32(block),np.int32(n_pairs),np.int32(q),np.int32(side_code),ld,rd,
            np.float64(denominator_absolute_tolerance),np.float64(denominator_relative_tolerance),
            bd,nd,md,mr,np.int32(0),scratch,np.int32(0),loss))
        left+=cp.asnumpy(ld); right+=cp.asnumpy(rd); bad+=cp.asnumpy(bd); near+=cp.asnumpy(nd)
        min_den=np.minimum(min_den,cp.asnumpy(md)); min_rel=np.minimum(min_rel,cp.asnumpy(mr))
        peak=max(peak,pool.total_bytes())
        del num,mass,coords,ld,rd,bd,nd,md,mr,scratch,loss
    cp.cuda.get_current_stream().synchronize()
    if side_code == -1: counts=left; p_values=(left+1)/(B+1)
    elif side_code == 1: counts=right; p_values=(right+1)/(B+1)
    else:
        counts=np.minimum(left,right); p_values=np.minimum(1,2*np.minimum((left+1)/(B+1),(right+1)/(B+1)))
    diagnostics=DenominatorDiagnostics(denominator_absolute_tolerance,denominator_relative_tolerance,
        observed_den,observed_rel,observed_bad,observed_near,min_den,min_rel,bad,near,B)
    enforce_denominator_policy(diagnostics,fail_on_nonpositive=True,fail_on_near_zero=False)
    elapsed=perf_counter()-start
    del a_d,w_d,D_d,p_d,pg_d,pgrp_d,seeds_d,obs_d
    pool.free_all_blocks()
    return FullScoreResult(observed,counts,p_values,None,elapsed,peak,int(resample_chunk),n_genes,
                           diagnostics,None,None)
