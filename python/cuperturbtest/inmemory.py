"""Reticulate handoff: bounded score tiles, no intermediate array files.

R vectors must be dimensioned arrays to avoid elementwise Python-list conversion.
This interface copies tiles into C layout; it does not promise zero-copy CUDA.
"""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np


def pack_pieces(pieces):
    if not pieces:
        raise ValueError("At least one score piece is required")
    a = np.stack([np.asarray(p["a"], dtype=np.float64).reshape(-1) for p in pieces])
    w = np.stack([np.asarray(p["w"], dtype=np.float64).reshape(-1) for p in pieces])
    D = np.stack([np.asarray(p["D"], dtype=np.float64) for p in pieces])
    if a.shape != w.shape or D.ndim != 3 or D.shape[0] != a.shape[0] or D.shape[2] != a.shape[1]:
        raise ValueError("Inconsistent gene/covariate/cell axes")
    return tuple(np.ascontiguousarray(x) for x in (a, w, D))


def pieces_from_fits(fits, covariates):
    """Full-score algebra from SCEPTRE fits, bounded by the current gene tile.

    Eigenvectors can differ in signs/order from R's symmetric eigensolver; only
    the squared norm of their projected sum enters the statistic.
    """
    Z = np.asarray(covariates, dtype=np.float64)
    if Z.ndim != 2 or not np.all(np.isfinite(Z)):
        raise ValueError("Covariates must be a finite matrix")
    pieces = []
    for fit in fits:
        y = np.asarray(fit["y"], dtype=np.float64).reshape(-1)
        beta = np.asarray(fit["coefficients"], dtype=np.float64).reshape(-1)
        theta = float(fit["theta"])
        if y.shape != (len(Z),) or beta.shape != (Z.shape[1],) or not np.isfinite(theta) or theta <= 0:
            raise ValueError("Invalid response fit dimensions or dispersion")
        mu = np.exp(Z @ beta)
        denom = 1 + mu/theta
        w = mu/denom
        a = (y-mu)/denom
        wZ = w[:, None]*Z
        eigenvalues, vectors = np.linalg.eigh(Z.T @ wZ)
        if np.any(eigenvalues <= 0) or not np.all(np.isfinite(eigenvalues)):
            raise ValueError("Nonpositive weighted covariate information")
        D = (vectors.T / np.sqrt(eigenvalues)[:, None]) @ wZ.T
        pieces.append(dict(a=a, w=w, D=D))
    return pack_pieces(pieces)


class InMemoryInference:
    def __init__(self, mode, resamples, seed=20260905, memory_budget_bytes=64*1024**2):
        if mode not in ("low", "high"):
            raise ValueError("mode must be low or high")
        self.mode = mode
        if int(resamples) != resamples or resamples < 1:
            raise ValueError("resamples must be a positive integer")
        self.resamples = int(resamples)
        self.seed = int(seed)
        self.memory_budget_bytes = int(memory_budget_bytes)
        self.rows = []
        self.keys = set()
        self.batches = []
        self.precomputation_seconds = 0.0
        self.prepared = None

    def prepare_fits(self, fits, covariates):
        start = perf_counter()
        self.prepared = pieces_from_fits(fits, covariates)
        self.precomputation_seconds += perf_counter()-start

    def infer_prepared(self, indices, response_ids, group, observed, probabilities):
        if self.prepared is None:
            raise ValueError("Prepare a response tile first")
        indices = np.asarray(indices).reshape(-1)
        if (not np.all(np.isfinite(indices)) or np.any(indices != np.floor(indices))
                or np.any(indices < 0) or np.any(indices >= len(self.prepared[0]))
                or len(np.unique(indices)) != len(indices)):
            raise ValueError("Invalid or duplicated prepared response indices")
        indices = indices.astype(np.intp)
        arrays = tuple(x[indices] for x in self.prepared)
        return self._infer_arrays(arrays, response_ids, group, observed, probabilities)

    def infer_prepared_groups(self, gene_indices, response_ids, groups,
                              observed_by_group, probabilities_by_group):
        """Fuse all guide groups represented in the current response tile."""
        from .grouped_crt import full_score_grouped_philox_crt
        if self.mode != "high" or self.prepared is None:
            raise ValueError("Grouped prepared inference requires a prepared high-MOI tile")
        groups = list(groups); gene_lists = list(gene_indices); id_lists = list(response_ids)
        observed = list(observed_by_group); probabilities = list(probabilities_by_group)
        if not (len(groups) == len(gene_lists) == len(id_lists) == len(observed) == len(probabilities)):
            raise ValueError("Grouped request fields are inconsistent")
        pair_gene=[]; pair_group=[]; flat_ids=[]
        for group_index, (indices, ids) in enumerate(zip(gene_lists,id_lists)):
            indices=np.asarray(indices).reshape(-1); ids=[ids] if isinstance(ids,str) else list(ids)
            if len(indices)!=len(ids): raise ValueError("Gene indices and response IDs differ")
            pair_gene.extend(indices); pair_group.extend([group_index]*len(indices)); flat_ids.extend(ids)
        keys={(str(groups[g]),str(gene)) for g,ids in enumerate(id_lists)
              for gene in ([ids] if isinstance(ids,str) else list(ids))}
        if len(keys)!=len(flat_ids) or self.keys.intersection(keys):
            raise ValueError("Duplicate hypothesis in the analysis family")
        streams=[int.from_bytes(hashlib.blake2b(str(g).encode(),digest_size=8).digest(),"little") for g in groups]
        start=perf_counter()
        result=full_score_grouped_philox_crt(*self.prepared,np.stack([np.asarray(p).reshape(-1) for p in probabilities]),
            [np.asarray(x).reshape(-1) for x in observed],pair_gene,pair_group,self.resamples,self.seed,
            streams,side_code=-1,memory_budget_bytes=256*1024**2)
        for i,(group_index,gene) in enumerate(zip(pair_group,flat_ids)):
            self.rows.append(dict(grna_group=str(groups[group_index]),response_id=str(gene),B=self.resamples,
                observed_score=float(result.observed[i]),exceedance_count=int(result.exceedance_counts[i]),
                p_value=float(result.p_values[i])))
        self.keys.update(keys)
        self.batches.append(dict(pairs=len(flat_ids),pack_seconds=0.0,backend_seconds=result.elapsed_seconds,
            call_seconds=perf_counter()-start,peak_pool_bytes=result.peak_pool_bytes))
        return len(flat_ids)

    def infer(self, pieces, response_ids, group, observed, probabilities=None):
        start = perf_counter()
        a, w, D = pack_pieces(pieces)
        return self._infer_arrays((a, w, D), response_ids, group, observed, probabilities, start)

    def _infer_arrays(self, arrays, response_ids, group, observed, probabilities, start=None):
        from . import full_score_philox_crt_streaming, full_score_philox_permutation
        start = perf_counter() if start is None else start
        a, w, D = arrays
        # reticulate collapses character vectors of length one into scalars.
        ids = [response_ids] if isinstance(response_ids, str) else list(response_ids)
        if len(ids) != len(a) or len(set(ids)) != len(ids):
            raise ValueError("One unique response identifier per piece is required")
        group = str(group)
        new_keys = {(group, str(gene)) for gene in ids}
        if self.keys.intersection(new_keys):
            raise ValueError("Duplicate hypothesis in the analysis family")
        observed = np.atleast_1d(np.asarray(observed))
        if (observed.ndim != 1 or not np.all(np.isfinite(observed))
                or np.any(observed != np.floor(observed)) or np.any(observed < 0)
                or np.any(observed >= a.shape[1]) or np.any(observed > np.iinfo(np.int32).max)
                or len(np.unique(observed)) != len(observed)):
            raise ValueError("Observed indices must be unique, integral, zero-based cell positions")
        observed = observed.astype(np.int32)
        stream = int.from_bytes(hashlib.blake2b(group.encode(), digest_size=8).digest(), "little")
        kwargs = dict(stream_id=stream, side_code=-1, automatic_chunks=True,
                      memory_budget_bytes=self.memory_budget_bytes, return_null_statistics=False)
        packed = perf_counter()
        if self.mode == "low":
            if probabilities is not None:
                raise ValueError("Low-MOI permutation must not receive probabilities")
            result = full_score_philox_permutation(a, w, D, observed, self.resamples, self.seed, **kwargs)
        else:
            if probabilities is None:
                raise ValueError("High-MOI CRT requires probabilities")
            result = full_score_philox_crt_streaming(
                a, w, D, np.asarray(probabilities).reshape(-1), observed,
                self.resamples, self.seed, **kwargs)
        for i, gene in enumerate(ids):
            self.rows.append(dict(grna_group=group, response_id=str(gene), B=self.resamples,
                                  observed_score=float(result.observed[i]),
                                  exceedance_count=int(result.exceedance_counts[i]),
                                  p_value=float(result.p_values[i])))
        self.keys.update(new_keys)
        self.batches.append(dict(pairs=len(ids), pack_seconds=packed-start,
                                 backend_seconds=result.elapsed_seconds,
                                 call_seconds=perf_counter()-start,
                                 peak_pool_bytes=result.peak_pool_bytes))
        return len(ids)

    def finish(self, output):
        if not self.rows:
            raise ValueError("No hypotheses were tested")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        rows = sorted(self.rows, key=lambda x: (x["grna_group"], x["response_id"]))
        with (output / "pair-results.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        report = dict(mode=self.mode, pairs=len(rows), batches=len(self.batches), B=self.resamples,
                      pack_seconds=sum(r["pack_seconds"] for r in self.batches),
                      backend_seconds=sum(r["backend_seconds"] for r in self.batches),
                      bridge_call_seconds=sum(r["call_seconds"] for r in self.batches),
                      compact_fit_precomputation_seconds=self.precomputation_seconds,
                      peak_pool_bytes=max(r["peak_pool_bytes"] for r in self.batches),
                      intermediate_array_files=0, complete=True)
        (output / "gpu-summary.json").write_text(json.dumps(report, indent=2)+"\n")
        return report
