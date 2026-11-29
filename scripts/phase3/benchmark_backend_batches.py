#!/usr/bin/env python3
"""Run matched post-precomputation GPU benchmarks over SCEPTRE-exported batches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def stable_stream_id(value: str) -> int:
    return int.from_bytes(
        hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "little"
    )


def load_batch(batch_dir: Path) -> dict[str, object]:
    metadata = csv_rows(batch_dir / "metadata.csv")[0]
    n_genes = int(metadata["n_genes"])
    n_cells = int(metadata["n_cells"])
    n_covariates = int(metadata["n_covariates"])
    return {
        "metadata": metadata,
        "genes": csv_rows(batch_dir / "genes.csv"),
        "a": np.fromfile(batch_dir / "a-row-major.f64", dtype="<f8").reshape(n_genes, n_cells),
        "w": np.fromfile(batch_dir / "w-row-major.f64", dtype="<f8").reshape(n_genes, n_cells),
        "D": np.fromfile(batch_dir / "D-row-major.f64", dtype="<f8").reshape(
            n_genes, n_covariates, n_cells
        ),
        "observed": np.fromfile(batch_dir / "observed-zero-based.i32", dtype="<i4"),
        "probabilities": (
            np.fromfile(batch_dir / "probabilities.f64", dtype="<f8")
            if (batch_dir / "probabilities.f64").exists() else None
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", default=(500, 5000, 10000, 25000, 50000))
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--low-resample-chunk", type=int, default=64)
    parser.add_argument("--high-resample-chunk", type=int, default=256)
    parser.add_argument("--gene-chunk", type=int, default=16)
    parser.add_argument("--cell-chunk", type=int, default=8192)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import full_score_philox_crt_streaming, full_score_philox_permutation

    export_summary = csv_rows(options.export_dir / "export-summary.csv")[0]
    mode = export_summary["mode"]
    manifest = csv_rows(options.export_dir / "batch-manifest.csv")
    all_summaries = []

    for B in options.budgets:
        run_started = perf_counter()
        load_seconds = 0.0
        backend_seconds = 0.0
        peak_pool_bytes = 0
        observed_min_denominator = np.inf
        observed_min_relative_margin = np.inf
        null_min_denominator = np.inf
        null_min_relative_margin = np.inf
        observed_nonpositive_count = 0
        observed_near_zero_count = 0
        null_nonpositive_count = 0
        null_near_zero_count = 0
        pair_rows = []
        batch_rows = []
        for batch_number, manifest_row in enumerate(manifest):
            batch_started = perf_counter()
            batch_dir = options.export_dir / "batches" / manifest_row["batch"]
            load_started = perf_counter()
            batch = load_batch(batch_dir)
            load_elapsed = perf_counter() - load_started
            metadata = batch["metadata"]
            stream_id = stable_stream_id(str(metadata["grna_group"]))
            if mode == "low":
                result = full_score_philox_permutation(
                    batch["a"], batch["w"], batch["D"], batch["observed"],
                    B, options.seed, stream_id=stream_id, side_code=-1,
                    resample_chunk_size=options.low_resample_chunk,
                    gene_chunk_size=options.gene_chunk,
                    return_null_statistics=False,
                )
            elif mode == "high":
                result = full_score_philox_crt_streaming(
                    batch["a"], batch["w"], batch["D"], batch["probabilities"],
                    batch["observed"], B, options.seed, stream_id=stream_id, side_code=-1,
                    resample_chunk_size=options.high_resample_chunk,
                    gene_chunk_size=options.gene_chunk,
                    cell_chunk_size=options.cell_chunk,
                    return_null_statistics=False,
                )
            else:
                raise ValueError(f"Unsupported mode: {mode}")
            load_seconds += load_elapsed
            backend_seconds += result.elapsed_seconds
            peak_pool_bytes = max(peak_pool_bytes, result.peak_pool_bytes)
            diagnostics = result.denominator_diagnostics
            if diagnostics is None:
                raise RuntimeError("GPU backend did not return denominator diagnostics")
            diagnostic_summary = diagnostics.summary()
            observed_min_denominator = min(
                observed_min_denominator,
                diagnostic_summary["observed_min_denominator_squared"],
            )
            observed_min_relative_margin = min(
                observed_min_relative_margin,
                diagnostic_summary["observed_min_relative_margin"],
            )
            null_min_denominator = min(
                null_min_denominator,
                diagnostic_summary["null_min_denominator_squared"],
            )
            null_min_relative_margin = min(
                null_min_relative_margin,
                diagnostic_summary["null_min_relative_margin"],
            )
            observed_nonpositive_count += diagnostic_summary["observed_nonpositive_count"]
            observed_near_zero_count += diagnostic_summary["observed_near_zero_count"]
            null_nonpositive_count += diagnostic_summary["null_nonpositive_count"]
            null_near_zero_count += diagnostic_summary["null_near_zero_count"]
            for gene_index, (gene, p_value, count, observed_score) in enumerate(zip(
                batch["genes"], result.p_values, result.exceedance_counts, result.observed
            )):
                pair_rows.append({
                    "B": B,
                    "batch": manifest_row["batch"],
                    "grna_group": metadata["grna_group"],
                    "response_id": gene["response_id"],
                    "observed_score": float(observed_score),
                    "exceedance_count": int(count),
                    "p_value": float(p_value),
                    "observed_denominator_squared": float(
                        diagnostics.observed_denominator_squared[gene_index]
                    ),
                    "observed_relative_margin": float(
                        diagnostics.observed_relative_margin[gene_index]
                    ),
                    "null_min_denominator_squared": float(
                        diagnostics.null_min_denominator_squared[gene_index]
                    ),
                    "null_min_relative_margin": float(
                        diagnostics.null_min_relative_margin[gene_index]
                    ),
                    "null_nonpositive_count": int(
                        diagnostics.null_nonpositive_counts[gene_index]
                    ),
                    "null_near_zero_count": int(
                        diagnostics.null_near_zero_counts[gene_index]
                    ),
                })
            batch_rows.append({
                "B": B,
                "batch": manifest_row["batch"],
                "batch_number": batch_number,
                "n_genes": int(metadata["n_genes"]),
                "n_cells": int(metadata["n_cells"]),
                "n_treated": int(metadata["n_treated"]),
                "load_seconds": load_elapsed,
                "backend_seconds": result.elapsed_seconds,
                "wall_seconds": perf_counter() - batch_started,
                "peak_cupy_pool_bytes": result.peak_pool_bytes,
                **diagnostic_summary,
            })
        total_seconds = perf_counter() - run_started
        with (options.output / f"pair-results-b{B}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=pair_rows[0].keys())
            writer.writeheader()
            writer.writerows(pair_rows)
        with (options.output / f"batch-timings-b{B}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=batch_rows[0].keys())
            writer.writeheader()
            writer.writerows(batch_rows)
        all_summaries.append({
            "B": B,
            "pairs": len(pair_rows),
            "batches": len(batch_rows),
            "total_seconds": total_seconds,
            "load_seconds": load_seconds,
            "backend_seconds": backend_seconds,
            "overhead_seconds": total_seconds - load_seconds - backend_seconds,
            "pair_resamples_per_second_backend": len(pair_rows) * B / backend_seconds,
            "pair_resamples_per_second_total": len(pair_rows) * B / total_seconds,
            "peak_cupy_pool_bytes": peak_pool_bytes,
            "observed_min_denominator_squared": observed_min_denominator,
            "observed_min_relative_margin": observed_min_relative_margin,
            "null_min_denominator_squared": null_min_denominator,
            "null_min_relative_margin": null_min_relative_margin,
            "observed_nonpositive_count": observed_nonpositive_count,
            "observed_near_zero_count": observed_near_zero_count,
            "null_nonpositive_count": null_nonpositive_count,
            "null_near_zero_count": null_near_zero_count,
        })

    summary = {
        "mode": mode,
        "export_dir": str(options.export_dir),
        "requested_pairs": int(export_summary["requested_pairs"]),
        "passing_pairs": int(export_summary["passing_pairs"]),
        "guide_batches": len(manifest),
        "seed": options.seed,
        "runs": all_summaries,
        "pass": all(row["pairs"] == int(export_summary["passing_pairs"]) for row in all_summaries),
    }
    with (options.output / "benchmark-summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
