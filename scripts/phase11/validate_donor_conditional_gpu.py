#!/usr/bin/env python3
"""Validate donor-conditional assignments through the fused GPU full score."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


def scalar_scores(a, w, D, assignments):
    assignments = np.asarray(assignments, dtype=np.float64)
    numerator = assignments @ a.T
    mass = assignments @ w.T
    coordinates = np.einsum("bn,gqn->bgq", assignments, D, optimize=True)
    denominator_squared = mass - np.sum(coordinates * coordinates, axis=2)
    if np.any(denominator_squared <= 0):
        raise RuntimeError("fixture produced a nonpositive denominator")
    return numerator / np.sqrt(denominator_squared)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--resamples", type=int, default=1000)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import (
        full_score_fused_indices,
        sample_donor_block_conditional_indices,
    )

    rng = np.random.default_rng(20260906)
    n_cells, n_genes, n_covariates = 256, 7, 4
    donors = np.repeat(np.arange(4), n_cells // 4)
    z = rng.normal(size=n_cells)
    donor_intercept = np.asarray([-2.2, -1.8, -1.4, -1.0])
    probabilities = 1.0 / (
        1.0 + np.exp(-(donor_intercept[donors] + 0.8 * z))
    )
    observed = (rng.random(n_cells) < probabilities).astype(np.uint8)
    conditional_probabilities = 1.0 / (1.0 + np.exp(-0.8 * z))
    sparse_indices, sampler_diagnostics = sample_donor_block_conditional_indices(
        conditional_probabilities,
        donors,
        observed,
        options.resamples,
        rng,
        proposal_batch_size=2048,
    )
    assignments = np.zeros((options.resamples, n_cells), dtype=np.uint8)
    assignments[np.arange(options.resamples)[:, None], sparse_indices] = 1
    offsets = np.arange(options.resamples + 1, dtype=np.int64) * sparse_indices.shape[1]
    indices = sparse_indices.astype(np.int32, copy=False).ravel()

    a = rng.normal(size=(n_genes, n_cells))
    a -= np.mean(a, axis=1, keepdims=True)
    w = rng.uniform(0.7, 1.4, size=(n_genes, n_cells))
    D = rng.normal(scale=0.002, size=(n_genes, n_covariates, n_cells))
    observed_indices = np.flatnonzero(observed).astype(np.int32)
    observed_assignments = observed[None, :]
    cpu_observed = scalar_scores(a, w, D, observed_assignments)[0]
    cpu_null = scalar_scores(a, w, D, assignments)
    cpu_counts = np.sum(cpu_null <= cpu_observed[None, :], axis=0).astype(np.uint64)
    cpu_p = (cpu_counts + 1.0) / (options.resamples + 1.0)

    first = full_score_fused_indices(
        a, w, D, observed_indices, offsets, indices,
        resample_chunk_size=32,
        gene_chunk_size=2,
        return_null_statistics=True,
    )
    second = full_score_fused_indices(
        a, w, D, observed_indices, offsets, indices,
        resample_chunk_size=257,
        gene_chunk_size=7,
        return_null_statistics=True,
    )
    observed_totals = np.asarray([
        np.sum(observed[donors == donor]) for donor in np.unique(donors)
    ])
    burden_exact = all(
        np.all(np.sum(assignments[:, donors == donor], axis=1)
               == observed_totals[donor])
        for donor in np.unique(donors)
    )
    checks = {
        "donor_burdens_exact": bool(burden_exact),
        "observed_score_matches_scalar": bool(np.allclose(
            first.observed, cpu_observed, rtol=1e-12, atol=1e-12
        )),
        "null_scores_match_scalar": bool(np.allclose(
            first.null_statistics, cpu_null, rtol=2e-12, atol=2e-12
        )),
        "tail_counts_match_scalar": bool(np.array_equal(
            first.exceedance_counts, cpu_counts
        )),
        "p_values_match_scalar": bool(np.array_equal(first.p_values, cpu_p)),
        "gpu_chunk_invariant_counts": bool(np.array_equal(
            first.exceedance_counts, second.exceedance_counts
        )),
        "gpu_chunk_invariant_p_values": bool(np.array_equal(
            first.p_values, second.p_values
        )),
    }
    report = {
        "mode": "donor-block conditional Bernoulli plus fused GPU score",
        "cells": n_cells,
        "donors": int(np.unique(donors).size),
        "genes": n_genes,
        "covariates": n_covariates,
        "resamples": options.resamples,
        "observed_donor_burdens": observed_totals.tolist(),
        "sampler_acceptance_rates": {
            str(donor): diagnostic.acceptance_rate
            for donor, diagnostic in sampler_diagnostics.items()
        },
        "max_observed_absolute_error": float(np.max(np.abs(
            first.observed - cpu_observed
        ))),
        "max_null_absolute_error": float(np.max(np.abs(
            first.null_statistics - cpu_null
        ))),
        "retained_assignment_shape": list(sparse_indices.shape),
        "checks": checks,
        "pass": bool(all(checks.values())),
        "scope": "CPU exact sparse-index randomization feeding fused GPU scoring",
    }
    (options.output / "donor-gpu-equivalence.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
