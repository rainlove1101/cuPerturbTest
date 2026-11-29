"""Proof-matched anytime-valid Besag-Clifford state and BY decisions."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def anytime_bc_p_value(draws: np.ndarray, losses: np.ndarray, h: int) -> np.ndarray:
    """Equation (5) of Fischer, Barry, and Ramdas (arXiv:2404.15586v4)."""
    draws = np.asarray(draws, dtype=np.int64)
    losses = np.asarray(losses, dtype=np.int64)
    h = int(h)
    if (
        h < 1
        or np.any(draws < 0)
        or np.any(losses < 0)
        or np.any(losses > h)
        or np.any(losses > draws)
    ):
        raise ValueError("Require h >= 1 and 0 <= losses <= min(h, draws)")
    denominator = draws + h - losses
    return np.minimum(1.0, h / denominator.astype(np.float64))


def by_rejections(p_values: np.ndarray, alpha: float) -> np.ndarray:
    """Benjamini-Yekutieli rejection mask under arbitrary dependence."""
    p_values = np.asarray(p_values, dtype=np.float64)
    if p_values.ndim != 1 or np.any(~np.isfinite(p_values)) or np.any(
        (p_values < 0) | (p_values > 1)
    ):
        raise ValueError("p_values must be a finite vector in [0, 1]")
    if not np.isfinite(alpha) or not 0 < alpha < 1:
        raise ValueError("alpha must lie strictly between zero and one")
    m = p_values.size
    if m == 0:
        return np.zeros(0, dtype=bool)
    harmonic = np.sum(1.0 / np.arange(1, m + 1, dtype=np.float64))
    order = np.argsort(p_values, kind="mergesort")
    critical = alpha * np.arange(1, m + 1, dtype=np.float64) / (m * harmonic)
    passing = p_values[order] <= critical
    if not np.any(passing):
        return np.zeros(m, dtype=bool)
    rank = int(np.flatnonzero(passing)[-1])
    threshold = critical[rank]
    return p_values <= threshold


def select_h_for_by_resolution(
    n_hypotheses: int,
    alpha: float,
    max_resamples: int,
    *,
    h_cap: int = 10,
) -> int:
    """Largest h that can reach the rank-one BY threshold at max_resamples."""
    n_hypotheses, max_resamples, h_cap = (
        int(n_hypotheses), int(max_resamples), int(h_cap)
    )
    if min(n_hypotheses, max_resamples, h_cap) < 1 or not 0 < alpha < 1:
        raise ValueError("Invalid BY resolution configuration")
    harmonic = np.sum(1.0 / np.arange(1, n_hypotheses + 1, dtype=np.float64))
    threshold = alpha / (n_hypotheses * harmonic)
    maximum_h = int(np.floor(threshold * max_resamples / (1.0 - threshold)))
    if maximum_h < 1:
        required = int(np.ceil((1.0 - threshold) / threshold))
        raise ValueError(
            "max_resamples cannot resolve even one BY rejection with h=1; "
            f"require at least {required}"
        )
    return min(h_cap, maximum_h)


@dataclass
class AnytimeBCState:
    """Vector state with exact within-block h-th-loss localization."""

    h: int
    max_resamples: int
    draws: np.ndarray
    losses: np.ndarray
    p_values: np.ndarray
    sampling_active: np.ndarray
    sampling_stop_draw: np.ndarray
    sampling_stop_reason: np.ndarray
    rejected: np.ndarray
    rejection_draw: np.ndarray

    @classmethod
    def create(cls, n_hypotheses: int, h: int, max_resamples: int) -> "AnytimeBCState":
        n_hypotheses, h, max_resamples = (
            int(n_hypotheses), int(h), int(max_resamples)
        )
        if min(n_hypotheses, h, max_resamples) < 1:
            raise ValueError("n_hypotheses, h, and max_resamples must be positive")
        return cls(
            h=h,
            max_resamples=max_resamples,
            draws=np.zeros(n_hypotheses, dtype=np.int64),
            losses=np.zeros(n_hypotheses, dtype=np.int64),
            p_values=np.ones(n_hypotheses, dtype=np.float64),
            sampling_active=np.ones(n_hypotheses, dtype=bool),
            sampling_stop_draw=np.full(n_hypotheses, -1, dtype=np.int64),
            sampling_stop_reason=np.full(n_hypotheses, "", dtype=object),
            rejected=np.zeros(n_hypotheses, dtype=bool),
            rejection_draw=np.full(n_hypotheses, -1, dtype=np.int64),
        )

    def active_indices(self) -> np.ndarray:
        return np.flatnonzero(self.sampling_active)

    def update(self, hypothesis_indices: np.ndarray, loss_indicators: np.ndarray) -> None:
        indices = np.asarray(hypothesis_indices, dtype=np.int64)
        indicators = np.asarray(loss_indicators)
        if indicators.ndim != 2 or indicators.shape[1] != indices.size:
            raise ValueError("loss_indicators must be [new draws, selected hypotheses]")
        if np.unique(indices).size != indices.size or np.any(
            (indices < 0) | (indices >= self.draws.size)
        ):
            raise ValueError("hypothesis indices must be unique and valid")
        if np.any(~self.sampling_active[indices]) or not np.all(
            (indicators == 0) | (indicators == 1)
        ):
            raise ValueError("Can only update active hypotheses with binary losses")
        if indicators.shape[0] < 1:
            raise ValueError("At least one new draw is required")
        if np.any(self.draws[indices] + indicators.shape[0] > self.max_resamples):
            raise ValueError("Update would exceed max_resamples")

        cumulative = np.cumsum(indicators, axis=0, dtype=np.int64)
        needed = self.h - self.losses[indices]
        crossed = cumulative[-1] >= needed
        if np.any(crossed):
            crossing_matrix = cumulative[:, crossed] >= needed[crossed][None, :]
            crossing_position = np.argmax(crossing_matrix, axis=0) + 1
            crossed_indices = indices[crossed]
            self.draws[crossed_indices] += crossing_position
            self.losses[crossed_indices] = self.h
            self.p_values[crossed_indices] = (
                self.h / self.draws[crossed_indices].astype(np.float64)
            )
            self.sampling_active[crossed_indices] = False
            self.sampling_stop_draw[crossed_indices] = self.draws[crossed_indices]
            self.sampling_stop_reason[crossed_indices] = "h_losses"

        if np.any(~crossed):
            continuing = indices[~crossed]
            self.draws[continuing] += indicators.shape[0]
            self.losses[continuing] += cumulative[-1, ~crossed]
            candidate = anytime_bc_p_value(
                self.draws[continuing], self.losses[continuing], self.h
            )
            self.p_values[continuing] = np.minimum(
                self.p_values[continuing], candidate
            )
            at_maximum = self.draws[continuing] == self.max_resamples
            if np.any(at_maximum):
                finished = continuing[at_maximum]
                self.sampling_active[finished] = False
                self.sampling_stop_draw[finished] = self.draws[finished]
                self.sampling_stop_reason[finished] = "max_resamples"

    def apply_by(self, alpha: float, decision_draw: int) -> np.ndarray:
        rejection_mask = by_rejections(self.p_values, alpha)
        newly_rejected = rejection_mask & ~self.rejected
        self.rejected |= rejection_mask
        self.rejection_draw[newly_rejected] = int(decision_draw)
        active_rejections = newly_rejected & self.sampling_active
        self.sampling_active[active_rejections] = False
        self.sampling_stop_draw[active_rejections] = self.draws[active_rejections]
        self.sampling_stop_reason[active_rejections] = "by_rejection"
        return newly_rejected

    def apply_single_threshold(self, alpha: float) -> np.ndarray:
        if not 0 < alpha < 1:
            raise ValueError("alpha must lie strictly between zero and one")
        newly_rejected = (self.p_values <= alpha) & ~self.rejected
        self.rejected |= newly_rejected
        self.rejection_draw[newly_rejected] = self.draws[newly_rejected]
        active_rejections = newly_rejected & self.sampling_active
        self.sampling_active[active_rejections] = False
        self.sampling_stop_draw[active_rejections] = self.draws[active_rejections]
        self.sampling_stop_reason[active_rejections] = "single_rejection"
        return newly_rejected

    def audit_rows(self) -> list[dict[str, object]]:
        return [
            {
                "hypothesis_index": index,
                "draws": int(self.draws[index]),
                "losses": int(self.losses[index]),
                "anytime_p_value": float(self.p_values[index]),
                "sampling_stop_draw": int(self.sampling_stop_draw[index]),
                "sampling_stop_reason": str(self.sampling_stop_reason[index]),
                "rejected": bool(self.rejected[index]),
                "rejection_draw": int(self.rejection_draw[index]),
            }
            for index in range(self.draws.size)
        ]
