"""Conservative device-workspace planning for the two fixed GPU backends."""

from __future__ import annotations

from dataclasses import asdict, dataclass


class MemoryBudgetError(MemoryError):
    """Raised before allocation when no valid chunk fits the workspace budget."""


@dataclass(frozen=True)
class ChunkPlan:
    mode: str
    resample_chunk_size: int
    gene_chunk_size: int
    cell_chunk_size: int
    workspace_budget_bytes: int
    estimated_peak_bytes: int
    device_free_bytes: int | None
    device_total_bytes: int | None

    def to_dict(self) -> dict[str, str | int | None]:
        return asdict(self)


_MIB = 1024**2
_DEFAULT_CAP = 512 * _MIB
_FIXED_SAFETY = 2 * _MIB
_LOW_RESAMPLE_CAP = 16_384
_HIGH_RESAMPLE_CAP = 65_536


def query_device_memory() -> tuple[int, int]:
    import cupy as cp

    free_bytes, total_bytes = cp.cuda.runtime.memGetInfo()
    return int(free_bytes), int(total_bytes)


def resolve_workspace_budget(
    memory_budget_bytes: int | None,
) -> tuple[int, int | None, int | None]:
    if memory_budget_bytes is not None:
        budget = int(memory_budget_bytes)
        if budget < 1:
            raise ValueError("memory_budget_bytes must be positive")
        return budget, None, None
    free_bytes, total_bytes = query_device_memory()
    budget = min(_DEFAULT_CAP, max(1, free_bytes // 2))
    return budget, free_bytes, total_bytes


def estimate_high_moi_peak(
    resamples: int,
    genes: int,
    cells: int,
    covariates: int,
    *,
    return_null_statistics: bool,
    return_loss_indicators: bool = False,
) -> int:
    cell_tile = 8 * cells * (genes * (covariates + 2) + 1)
    accumulator = 8 * resamples * genes * (covariates + 2)
    null_output = 8 * resamples * genes if return_null_statistics else 8
    loss_output = resamples * genes if return_loss_indicators else 1
    per_gene = genes * (6 * 8 + 4 * 8)
    return _FIXED_SAFETY + cell_tile + accumulator + null_output + loss_output + per_gene


def estimate_low_moi_peak(
    resamples: int,
    genes: int,
    cells: int,
    treated: int,
    covariates: int,
    *,
    return_null_statistics: bool,
    return_loss_indicators: bool = False,
) -> int:
    response_tile = 8 * genes * cells * (covariates + 2)
    reservoirs = 4 * resamples * treated + 8 * (resamples + 1)
    null_output = 8 * resamples * genes if return_null_statistics else 8
    loss_output = resamples * genes if return_loss_indicators else 1
    per_gene = genes * (6 * 8 + 4 * 8)
    return _FIXED_SAFETY + response_tile + reservoirs + null_output + loss_output + per_gene


def _aligned_cells(value: int) -> int:
    if value <= 256:
        return max(1, value)
    return max(256, (value // 256) * 256)


def plan_high_moi_chunks(
    n_cells: int,
    n_genes: int,
    n_covariates: int,
    B: int,
    *,
    memory_budget_bytes: int | None = None,
    return_null_statistics: bool = False,
    return_loss_indicators: bool = False,
) -> ChunkPlan:
    budget, free_bytes, total_bytes = resolve_workspace_budget(memory_budget_bytes)
    # Large sample tiles amortize repeated response/covariate transfers across
    # the cell-streaming loop. The memory estimator remains the hard limit.
    resamples = min(int(B), _HIGH_RESAMPLE_CAP)
    genes = min(int(n_genes), 16)
    if min(n_cells, n_genes, B) < 1 or not 0 <= n_covariates <= 16:
        raise ValueError("Invalid high-MOI dimensions")
    while resamples >= 1:
        fixed = estimate_high_moi_peak(
            resamples, genes, 0, n_covariates,
            return_null_statistics=return_null_statistics,
            return_loss_indicators=return_loss_indicators,
        )
        bytes_per_cell = 8 * (genes * (n_covariates + 2) + 1)
        maximum_cells = (budget - fixed) // bytes_per_cell
        if maximum_cells >= 1:
            cells = min(int(n_cells), _aligned_cells(int(maximum_cells)))
            cells = min(cells, int(n_cells))
            estimate = estimate_high_moi_peak(
                resamples, genes, cells, n_covariates,
                return_null_statistics=return_null_statistics,
                return_loss_indicators=return_loss_indicators,
            )
            if estimate <= budget:
                return ChunkPlan(
                    "high", resamples, genes, cells, budget, estimate,
                    free_bytes, total_bytes,
                )
        if genes > 1:
            genes //= 2
        else:
            resamples //= 2
            genes = min(int(n_genes), 16)
    raise MemoryBudgetError(
        f"High-MOI minimum chunk exceeds workspace budget of {budget} bytes"
    )


def plan_low_moi_chunks(
    n_cells: int,
    n_genes: int,
    n_treated: int,
    n_covariates: int,
    B: int,
    *,
    memory_budget_bytes: int | None = None,
    return_null_statistics: bool = False,
    return_loss_indicators: bool = False,
) -> ChunkPlan:
    budget, free_bytes, total_bytes = resolve_workspace_budget(memory_budget_bytes)
    if (
        min(n_cells, n_genes, n_treated, B) < 1
        or n_treated > n_cells
        or not 0 <= n_covariates <= 16
    ):
        raise ValueError("Invalid low-MOI dimensions")
    # The reservoir kernel maps one thread to one resample. Starting at 64
    # leaves a 4090 almost idle even when tens of MiB of workspace are free.
    # Search down from an occupancy-oriented cap and retain the same hard
    # memory preflight below.
    resamples = min(int(B), _LOW_RESAMPLE_CAP)
    genes = min(int(n_genes), 16)
    while resamples >= 1:
        current_genes = genes
        while current_genes >= 1:
            estimate = estimate_low_moi_peak(
                resamples, current_genes, n_cells, n_treated, n_covariates,
                return_null_statistics=return_null_statistics,
                return_loss_indicators=return_loss_indicators,
            )
            if estimate <= budget:
                return ChunkPlan(
                    "low", resamples, current_genes, int(n_cells), budget, estimate,
                    free_bytes, total_bytes,
                )
            current_genes //= 2
        resamples //= 2
    minimum = estimate_low_moi_peak(
        1, 1, n_cells, n_treated, n_covariates,
        return_null_statistics=return_null_statistics,
        return_loss_indicators=return_loss_indicators,
    )
    raise MemoryBudgetError(
        f"Low-MOI minimum chunk requires {minimum} bytes, budget is {budget} bytes"
    )
