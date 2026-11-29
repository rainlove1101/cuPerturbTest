"""Full-score denominator diagnostics shared by GPU backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def observed_positions(indices, n_cells):
    """Validate a binary assignment's positions before converting the index dtype."""
    indices = np.asarray(indices)
    if (indices.ndim != 1 or indices.dtype.kind not in "fiu"
            or np.any(~np.isfinite(indices)) or np.any(indices != np.floor(indices))
            or np.any(indices < 0) or np.any(indices >= n_cells)
            or np.unique(indices).size != indices.size):
        raise ValueError("Observed indices must be unique valid integer cell positions")
    return indices.astype(np.int32, copy=False)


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
