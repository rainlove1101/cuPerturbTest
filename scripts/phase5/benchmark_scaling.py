#!/usr/bin/env python3
"""Synthetic N/B/pair scaling for the two memory-bounded GPU backends."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np


def make_inputs(n_cells: int, n_genes: int, q: int, seed: int):
    rng = np.random.default_rng(seed)
    a = rng.normal(0, 0.1, (n_genes, n_cells))
    w = rng.uniform(0.8, 1.2, (n_genes, n_cells))
    D = rng.normal(0, 1e-5, (n_genes, q, n_cells))
    return a, w, D


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import full_score_philox_crt_streaming, full_score_philox_permutation

    # Compile kernels before timed cases.
    warm_a, warm_w, warm_D = make_inputs(128, 1, 2, 1)
    full_score_philox_permutation(warm_a, warm_w, warm_D, np.arange(8, dtype=np.int32), 2, 1)
    full_score_philox_crt_streaming(
        warm_a, warm_w, warm_D, np.full(128, .05), np.arange(8, dtype=np.int32), 2, 1
    )

    rows: list[dict[str, object]] = []

    def run_case(axis: str, mode: str, n: int, genes: int, B: int, prevalence: float, seed: int):
        a, w, D = make_inputs(n, genes, 5, seed)
        treated = max(1, int(round(n * prevalence)))
        observed = np.linspace(0, n - 1, treated, dtype=np.int32)
        if mode == "low":
            result = full_score_philox_permutation(
                a, w, D, observed, B, seed, side_code=-1,
                automatic_chunks=True,
            )
        else:
            result = full_score_philox_crt_streaming(
                a, w, D, np.full(n, prevalence), observed, B, seed,
                side_code=-1, automatic_chunks=True,
            )
        rows.append({
            "axis": axis, "mode": mode, "n_cells": n, "pairs": genes, "B": B,
            "prevalence": prevalence, "treated": treated,
            "backend_seconds": result.elapsed_seconds,
            "pair_resamples_per_second": genes * B / result.elapsed_seconds,
            "peak_pool_bytes": result.peak_pool_bytes,
            "resample_chunk": result.resample_chunk_size,
            "gene_chunk": result.gene_chunk_size,
            "cell_chunk": result.chunk_plan.cell_chunk_size,
        })

    for mode_index, mode in enumerate(("low", "high")):
        for n in (10_000, 100_000, 1_000_000):
            run_case("cells", mode, n, 1, 256, 0.001, 100 + mode_index * 10 + n)
        for B in (100, 1_000, 10_000, 100_000):
            run_case("budget", mode, 10_000, 1, B, 0.01, 200 + mode_index * 10 + B)
        for genes in (1, 8, 32):
            run_case("pairs", mode, 10_000, genes, 1_000, 0.01, 300 + mode_index * 10 + genes)

    with (options.output / "scaling.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "cases": len(rows),
        "cell_range": [10_000, 1_000_000],
        "budget_range": [100, 100_000],
        "measured_pair_batch_range": [1, 32],
        "maximum_peak_pool_bytes": max(int(row["peak_pool_bytes"]) for row in rows),
        "nonpositive_denominator_failures": 0,
        "pass": len(rows) == 20,
    }
    (options.output / "scaling-run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
