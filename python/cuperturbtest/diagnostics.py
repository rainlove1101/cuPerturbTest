"""Full-score denominator diagnostics shared by GPU backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _integer_vector(values, upper):
    if np.ma.is_masked(values):
        return False
    v = np.asarray(values)
    return (v.ndim == 1 and v.dtype.kind in "fiu"
            and (v.dtype.kind != "f" or (np.isfinite(v).all() and np.equal(v, np.floor(v)).all()))
            and not np.any(v < 0) and not np.any(v > upper))


def sparse_assignments(offsets, indices, n_cells):
    """Validate each CSR row as a binary assignment before narrowing its positions."""
    if not _integer_vector(indices, min(n_cells - 1, np.iinfo(np.int32).max)):
        raise ValueError("Synthetic indices must be valid integer cell positions")
    indices = np.asarray(indices, dtype=np.int32)
    if not _integer_vector(offsets, indices.size):
        raise ValueError("Synthetic offsets must be integer positions in the index vector")
    offsets = np.asarray(offsets, dtype=np.int64)
    if (offsets.size < 2 or offsets[0] != 0 or offsets[-1] != indices.size
            or np.any(offsets[1:] < offsets[:-1])):
        raise ValueError("Invalid CSR-style synthetic offsets")
    # Bound temporary storage. Keys encode the row as well as the cell, so
    # a repeated position in separate draws is valid.
    start = 0
    while start < offsets.size - 1:
        stop = max(start + 1, int(np.searchsorted(offsets, offsets[start] + 1_000_000, side="right") - 1))
        stop = min(stop, start + 1_000_000)
        row_ids = np.repeat(np.arange(stop - start, dtype=np.int64), np.diff(offsets[start:stop + 1]))
        keys = row_ids * np.int64(n_cells) + indices[offsets[start]:offsets[stop]]
        keys.sort()
        if np.any(keys[1:] == keys[:-1]):
            raise ValueError("Synthetic indices must be unique within each draw")
        start = stop
    return offsets, indices


def complete_donor_labels(labels):
    """Require an identified donor for every eligible cell, including controls."""
    if np.ma.is_masked(labels):
        i = np.flatnonzero(np.ma.getmaskarray(labels))[0]
        raise ValueError(f"Missing donor label at cell position {i}")
    ids = np.asarray(labels)
    if ids.ndim != 1:
        raise ValueError("donor_ids must be a vector")
    # Preserve missing values in mixed Python sequences before NumPy can
    # promote them to literal character labels.
    if ids.dtype.kind in "SU" and not isinstance(labels, np.ndarray):
        ids = np.asarray(labels, dtype=object)
    if ids.dtype.kind in "biu":
        return ids
    if ids.dtype.kind in "fc":
        bad = ~np.isfinite(ids)
    elif ids.dtype.kind in "mM":
        bad = np.isnat(ids)
    elif ids.dtype.kind in "SU":
        bad = np.char.str_len(np.char.strip(ids)) == 0
    else:
        def valid(value):
            if isinstance(value, (str, bytes)):
                return bool(value.strip())
            if isinstance(value, (np.datetime64, np.timedelta64)):
                return not np.isnat(value)
            if isinstance(value, (float, complex, np.floating, np.complexfloating)):
                return bool(np.isfinite(value))
            try:
                return value is not None and bool(value == value)
            except (ValueError, TypeError):
                return False
        bad = np.fromiter((not valid(value) for value in ids), dtype=bool, count=ids.size)
    if np.any(bad):
        raise ValueError(f"Missing donor label at cell position {np.flatnonzero(bad)[0]}")
    return ids


def observed_positions(indices, n_cells):
    """Validate a binary assignment's positions before converting the index dtype."""
    if (not _integer_vector(indices, min(n_cells - 1, np.iinfo(np.int32).max))
            or np.unique(indices).size != np.size(indices)):
        raise ValueError("Observed indices must be unique valid integer cell positions")
    return np.asarray(indices, dtype=np.int32)


def require_observed_support(probabilities, indices):
    """The observed assignment must have positive probability under the supplied law."""
    treated = probabilities[indices]
    if np.any(treated == 0) or np.count_nonzero(treated == 1) != np.count_nonzero(probabilities == 1):
        raise ValueError("Observed assignment is outside the support of the supplied probabilities")


class InvalidDenominatorError(RuntimeError):
    """Raised when a full-score denominator is nonpositive or too small."""


@dataclass
class DenominatorDiagnostics:
    absolute_tolerance: float
    relative_tolerance: float
    observed_denominator_squared: np.ndarray
    observed_relative_margin: np.ndarray
    observed_nonpositive: np.ndarray
    observed_near_zero: np.ndarray
    null_min_denominator_squared: np.ndarray
    null_min_relative_margin: np.ndarray
    null_nonpositive_counts: np.ndarray
    null_near_zero_counts: np.ndarray
    null_evaluations_per_gene: int

    def summary(self) -> dict[str, float | int]:
        return {
            "absolute_tolerance": self.absolute_tolerance,
            "relative_tolerance": self.relative_tolerance,
            "observed_nonpositive_count": int(np.sum(self.observed_nonpositive)),
            "observed_near_zero_count": int(np.sum(self.observed_near_zero)),
            "observed_min_denominator_squared": float(
                np.min(self.observed_denominator_squared)
            ),
            "observed_min_relative_margin": float(np.min(self.observed_relative_margin)),
            "null_nonpositive_count": int(np.sum(self.null_nonpositive_counts)),
            "null_near_zero_count": int(np.sum(self.null_near_zero_counts)),
            "null_min_denominator_squared": float(
                np.min(self.null_min_denominator_squared)
            ),
            "null_min_relative_margin": float(np.min(self.null_min_relative_margin)),
            "null_evaluations": int(
                self.null_evaluations_per_gene * self.null_nonpositive_counts.size
            ),
        }


def validate_tolerances(absolute_tolerance: float, relative_tolerance: float) -> None:
    if (
        not np.isfinite(absolute_tolerance)
        or not np.isfinite(relative_tolerance)
        or absolute_tolerance < 0
        or relative_tolerance < 0
    ):
        raise ValueError("Denominator tolerances must be finite and nonnegative")


def observed_score_components(
    a: np.ndarray,
    w: np.ndarray,
    D: np.ndarray,
    observed_indices: np.ndarray,
    absolute_tolerance: float,
    relative_tolerance: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return observed scores and per-gene denominator diagnostics."""
    validate_tolerances(absolute_tolerance, relative_tolerance)
    if np.any(~np.isfinite(a)) or np.any(~np.isfinite(w)) or np.any(~np.isfinite(D)):
        raise ValueError("a, w, and D must contain only finite values")
    numerator = np.sum(a[:, observed_indices], axis=1)
    weighted_mass = np.sum(w[:, observed_indices], axis=1)
    coordinates = np.sum(D[:, :, observed_indices], axis=2)
    denominator_squared = weighted_mass - np.sum(coordinates * coordinates, axis=1)
    scale = np.maximum(np.abs(weighted_mass), np.finfo(np.float64).tiny)
    relative_margin = denominator_squared / scale
    nonpositive = (~np.isfinite(denominator_squared)) | (denominator_squared <= 0)
    near_zero = (~nonpositive) & (
        denominator_squared
        <= absolute_tolerance + relative_tolerance * np.abs(weighted_mass)
    )
    score = np.full(a.shape[0], np.nan, dtype=np.float64)
    valid = ~nonpositive
    score[valid] = numerator[valid] / np.sqrt(denominator_squared[valid])
    return score, denominator_squared, relative_margin, nonpositive, near_zero


def enforce_denominator_policy(
    diagnostics: DenominatorDiagnostics,
    *,
    fail_on_nonpositive: bool,
    fail_on_near_zero: bool,
) -> None:
    summary = diagnostics.summary()
    if fail_on_nonpositive and (
        summary["observed_nonpositive_count"] or summary["null_nonpositive_count"]
    ):
        raise InvalidDenominatorError(
            "Nonpositive full-score denominator detected: "
            f"observed={summary['observed_nonpositive_count']}, "
            f"null={summary['null_nonpositive_count']}, "
            f"minimum={summary['null_min_denominator_squared']:.6g}"
        )
    if fail_on_near_zero and (
        summary["observed_near_zero_count"] or summary["null_near_zero_count"]
    ):
        raise InvalidDenominatorError(
            "Near-zero full-score denominator detected: "
            f"observed={summary['observed_near_zero_count']}, "
            f"null={summary['null_near_zero_count']}, "
            f"minimum relative margin={summary['null_min_relative_margin']:.6g}"
        )
