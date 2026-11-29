"""Memory-bounded CuPy operator-composition prototype for the full score."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cupy as cp
import numpy as np

from .diagnostics import (
    DenominatorDiagnostics, InvalidDenominatorError, observed_positions, sparse_assignments,
)
from .scheduler import ChunkPlan
from .tail_comparison import component_errors, radius


@dataclass
class FullScoreResult:
    observed: np.ndarray
    exceedance_counts: np.ndarray
    p_values: np.ndarray
    null_statistics: np.ndarray | None
    elapsed_seconds: float
    peak_pool_bytes: int
    resample_chunk_size: int
    gene_chunk_size: int
    denominator_diagnostics: DenominatorDiagnostics | None = None
    chunk_plan: ChunkPlan | None = None
    loss_indicators: np.ndarray | None = None


def _as_gene_arrays(
    a: np.ndarray, w: np.ndarray, D: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    a = np.asarray(a, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    D = np.asarray(D, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if w.ndim == 1:
        w = w[None, :]
    if D.ndim == 2:
        D = D[None, :, :]
    if a.shape != w.shape or D.shape[0] != a.shape[0] or D.shape[2] != a.shape[1]:
        raise ValueError("Expected a/w as [genes,cells] and D as [genes,covariates,cells]")
    return a, w, D


def _score_tile(
    assignment: cp.ndarray,
    a: cp.ndarray,
    w: cp.ndarray,
    D: cp.ndarray,
    label: str,
) -> tuple[cp.ndarray, cp.ndarray]:
    numerator = assignment @ a.T
    weighted_mass = assignment @ w.T
    projection_coordinates = cp.einsum("bn,gqn->bgq", assignment, D)
    denominator_squared = weighted_mass - cp.sum(
        projection_coordinates * projection_coordinates, axis=2
    )
    invalid = ~cp.isfinite(denominator_squared) | (denominator_squared <= 0)
    if bool(cp.any(invalid)):
        raise InvalidDenominatorError(f"Nonpositive or nonfinite {label} full-score denominator")
    scores = numerator / cp.sqrt(denominator_squared)
    if not bool(cp.all(cp.isfinite(scores))):
        raise ValueError(f"Nonfinite {label} full score")
    return scores, denominator_squared


def _materialize_tile(
    offsets: np.ndarray,
    indices: np.ndarray,
    start: int,
    stop: int,
    n_cells: int,
) -> cp.ndarray:
    tile = cp.zeros((stop - start, n_cells), dtype=cp.float64)
    local_offsets = offsets[start : stop + 1] - offsets[start]
    counts = np.diff(local_offsets)
    if local_offsets[-1] != 0:
        rows = cp.repeat(cp.arange(stop - start, dtype=cp.int32), cp.asarray(counts))
        columns = cp.asarray(indices[offsets[start] : offsets[stop]], dtype=cp.int32)
        tile[rows, columns] = 1.0
    return tile


def full_score_chunked(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    observed_indices: np.ndarray,
    synthetic_offsets: np.ndarray,
    synthetic_indices: np.ndarray,
    *,
    side_code: int = -1,
    resample_chunk_size: int = 64,
    gene_chunk_size: int = 32,
    return_null_statistics: bool = False,
) -> FullScoreResult:
    """Compute full scores without materializing the complete B-by-N matrix."""
    a, w, D = _as_gene_arrays(a, w, D)
    if not (np.isfinite(a).all() and np.isfinite(w).all() and np.isfinite(D).all()) or np.any(w < 0):
        raise ValueError("Dense score components must be finite and weights nonnegative")
    observed_indices = observed_positions(observed_indices, a.shape[1])
    offsets, indices = sparse_assignments(synthetic_offsets, synthetic_indices, a.shape[1])
    if side_code not in (-1, 0, 1):
        raise ValueError("side_code must be -1, 0, or 1")
    if resample_chunk_size < 1 or gene_chunk_size < 1:
        raise ValueError("Chunk sizes must be positive")

    n_genes, n_cells = a.shape
    B = offsets.size - 1
    if observed_indices.size < 1:
        raise ValueError("At least one observed treated cell is required")
    counts_left = np.zeros(n_genes, dtype=np.int64)
    counts_right = np.zeros(n_genes, dtype=np.int64)
    observed = np.empty(n_genes, dtype=np.float64)
    null_output = np.empty((B, n_genes), dtype=np.float64) if return_null_statistics else None
    pool = cp.get_default_memory_pool()
    pool.free_all_blocks()
    peak_pool_bytes = 0
    started = perf_counter()

    observed_assignment = cp.zeros((1, n_cells), dtype=cp.float64)
    observed_assignment[0, cp.asarray(observed_indices)] = 1.0
    for gene_start in range(0, n_genes, gene_chunk_size):
        gene_stop = min(gene_start + gene_chunk_size, n_genes)
        a_device = cp.asarray(a[gene_start:gene_stop])
        w_device = cp.asarray(w[gene_start:gene_stop])
        D_device = cp.asarray(D[gene_start:gene_stop])
        observed_tile, observed_den = _score_tile(observed_assignment, a_device, w_device, D_device, "observed")
        observed_block = observed_tile[0]
        en, ed = (cp.asarray(v) for v in component_errors(
            a[gene_start:gene_stop], w[gene_start:gene_stop], D[gene_start:gene_stop]))
        observed_radius = radius(cp, observed_block, observed_den[0], en, ed)
        observed[gene_start:gene_stop] = cp.asnumpy(observed_block)

        for sample_start in range(0, B, resample_chunk_size):
            sample_stop = min(sample_start + resample_chunk_size, B)
            assignment = _materialize_tile(offsets, indices, sample_start, sample_stop, n_cells)
            null_block, null_den = _score_tile(assignment, a_device, w_device, D_device, "null")
            slack = observed_radius + radius(cp, null_block, null_den, en, ed)
            if side_code in (-1, 0):
                counts_left[gene_start:gene_stop] += cp.asnumpy(
                    cp.sum(null_block - observed_block <= slack, axis=0)
                )
            if side_code in (0, 1):
                counts_right[gene_start:gene_stop] += cp.asnumpy(
                    cp.sum(observed_block - null_block <= slack, axis=0)
                )
            if null_output is not None:
                null_output[sample_start:sample_stop, gene_start:gene_stop] = cp.asnumpy(null_block)
            peak_pool_bytes = max(peak_pool_bytes, pool.total_bytes())
            del assignment, null_block

        del a_device, w_device, D_device, observed_block
        pool.free_all_blocks()

    cp.cuda.get_current_stream().synchronize()
    if side_code == -1:
        exceedance_counts = counts_left
        p_values = (counts_left + 1.0) / (B + 1.0)
    elif side_code == 1:
        exceedance_counts = counts_right
        p_values = (counts_right + 1.0) / (B + 1.0)
    else:
        left_p = (counts_left + 1.0) / (B + 1.0)
        right_p = (counts_right + 1.0) / (B + 1.0)
        exceedance_counts = np.minimum(counts_left, counts_right)
        p_values = np.minimum(1.0, 2.0 * np.minimum(left_p, right_p))

    return FullScoreResult(
        observed=observed,
        exceedance_counts=exceedance_counts,
        p_values=p_values,
        null_statistics=null_output,
        elapsed_seconds=perf_counter() - started,
        peak_pool_bytes=peak_pool_bytes,
        resample_chunk_size=resample_chunk_size,
        gene_chunk_size=gene_chunk_size,
    )
