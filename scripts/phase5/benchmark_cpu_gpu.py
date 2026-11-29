#!/usr/bin/env python3
"""Matched C++/OpenMP and fused-CUDA benchmark at the SCEPTRE export boundary."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import numpy as np


def csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def stable_stream_id(value: str) -> int:
    return int.from_bytes(hashlib.blake2b(value.encode("utf-8"), digest_size=8).digest(), "little")


def load_batch(batch_dir: Path) -> dict[str, object]:
    metadata = csv_rows(batch_dir / "metadata.csv")[0]
    genes = int(metadata["n_genes"])
    cells = int(metadata["n_cells"])
    covariates = int(metadata["n_covariates"])
    return {
        "metadata": metadata,
        "genes": csv_rows(batch_dir / "genes.csv"),
        "a": np.fromfile(batch_dir / "a-row-major.f64", dtype="<f8").reshape(genes, cells),
        "w": np.fromfile(batch_dir / "w-row-major.f64", dtype="<f8").reshape(genes, cells),
        "D": np.fromfile(batch_dir / "D-row-major.f64", dtype="<f8").reshape(genes, covariates, cells),
        "observed": np.fromfile(batch_dir / "observed-zero-based.i32", dtype="<i4"),
        "probabilities": (
            np.fromfile(batch_dir / "probabilities.f64", dtype="<f8")
            if (batch_dir / "probabilities.f64").exists() else None
        ),
    }


def read_cpu_result(path: Path) -> list[dict[str, str]]:
    return csv_rows(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--binary", type=Path, default=Path("build/cpu_openmp_backend"))
    parser.add_argument("--budgets", type=int, nargs="+", default=(500, 5000))
    parser.add_argument("--threads", type=int, nargs="+", default=(1, 24))
    parser.add_argument("--low-resample-chunk", type=int, default=16384)
    parser.add_argument("--high-resample-chunk", type=int, default=65536)
    parser.add_argument("--gene-chunk", type=int, default=16)
    parser.add_argument("--cell-chunk", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--max-batches", type=int)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import full_score_philox_crt_streaming, full_score_philox_permutation
    from cuperturbtest.philox import derive_philox_key

    export_summary = csv_rows(options.export_dir / "export-summary.csv")[0]
    mode = export_summary["mode"]
    manifest = csv_rows(options.export_dir / "batch-manifest.csv")
    if options.max_batches is not None:
        manifest = manifest[: options.max_batches]
    summaries: list[dict[str, object]] = []
    comparisons: list[dict[str, object]] = []

    for B in options.budgets:
        gpu_by_batch: dict[str, object] = {}
        gpu_started = perf_counter()
        gpu_backend_seconds = 0.0
        gpu_pairs = 0
        for manifest_row in manifest:
            batch_name = manifest_row["batch"]
            batch_dir = options.export_dir / "batches" / batch_name
            batch = load_batch(batch_dir)
            stream_id = stable_stream_id(str(batch["metadata"]["grna_group"]))
            if mode == "low":
                result = full_score_philox_permutation(
                    batch["a"], batch["w"], batch["D"], batch["observed"],
                    B, options.seed, stream_id=stream_id, side_code=-1,
                    resample_chunk_size=options.low_resample_chunk,
                    gene_chunk_size=options.gene_chunk,
                )
            else:
                result = full_score_philox_crt_streaming(
                    batch["a"], batch["w"], batch["D"], batch["probabilities"],
                    batch["observed"], B, options.seed, stream_id=stream_id,
                    side_code=-1, resample_chunk_size=options.high_resample_chunk,
                    gene_chunk_size=options.gene_chunk,
                    cell_chunk_size=options.cell_chunk,
                )
            gpu_backend_seconds += result.elapsed_seconds
            gpu_pairs += len(batch["genes"])
            gpu_by_batch[batch_name] = result
        gpu_wall = perf_counter() - gpu_started
        summaries.append({
            "mode": mode, "B": B, "backend": "cuda", "threads": "",
            "batches": len(manifest), "pairs": gpu_pairs,
            "backend_seconds": gpu_backend_seconds, "wall_seconds": gpu_wall,
            "pair_resamples_per_second": gpu_pairs * B / gpu_backend_seconds,
        })

        for threads in options.threads:
            cpu_started = perf_counter()
            cpu_backend_seconds = 0.0
            cpu_pairs = 0
            for manifest_row in manifest:
                batch_name = manifest_row["batch"]
                batch_dir = options.export_dir / "batches" / batch_name
                metadata = csv_rows(batch_dir / "metadata.csv")[0]
                stream_id = stable_stream_id(metadata["grna_group"])
                key = derive_philox_key(options.seed, stream_id)
                tag = f"b{B}-{batch_name}-t{threads}"
                result_csv = options.output / f"cpu-{tag}.csv"
                timing_json = options.output / f"cpu-{tag}.json"
                subprocess.run([
                    str(options.binary), mode, str(batch_dir), str(B), str(key),
                    str(threads), str(result_csv), str(timing_json),
                ], check=True)
                timing = json.loads(timing_json.read_text(encoding="utf-8"))
                cpu_backend_seconds += timing["backend_seconds"]
                cpu_result = read_cpu_result(result_csv)
                cpu_pairs += len(cpu_result)
                gpu_result = gpu_by_batch[batch_name]
                for row in cpu_result:
                    gene = int(row["gene_index"])
                    cpu_count = int(row["exceedance_count"])
                    gpu_count = int(gpu_result.exceedance_counts[gene])
                    comparisons.append({
                        "mode": mode, "B": B, "threads": threads,
                        "batch": batch_name, "gene_index": gene,
                        "cpu_count": cpu_count, "gpu_count": gpu_count,
                        "count_difference": cpu_count - gpu_count,
                        "observed_absolute_difference": abs(
                            float(row["observed_score"]) - float(gpu_result.observed[gene])
                        ),
                    })
            cpu_wall = perf_counter() - cpu_started
            summaries.append({
                "mode": mode, "B": B, "backend": "openmp", "threads": threads,
                "batches": len(manifest), "pairs": cpu_pairs,
                "backend_seconds": cpu_backend_seconds, "wall_seconds": cpu_wall,
                "pair_resamples_per_second": cpu_pairs * B / cpu_backend_seconds,
            })

    with (options.output / "benchmark-summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    with (options.output / "cpu-gpu-equivalence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)

    maximum_count_difference = max(abs(int(row["count_difference"])) for row in comparisons)
    maximum_observed_difference = max(float(row["observed_absolute_difference"]) for row in comparisons)
    report = {
        "mode": mode,
        "budgets": options.budgets,
        "threads": options.threads,
        "chunks": {
            "low_resample": options.low_resample_chunk,
            "high_resample": options.high_resample_chunk,
            "gene": options.gene_chunk,
            "cell": options.cell_chunk,
        },
        "batches": len(manifest),
        "pairs": gpu_pairs,
        "maximum_count_difference": maximum_count_difference,
        "maximum_observed_absolute_difference": maximum_observed_difference,
        "exact_tail_count_equivalence": maximum_count_difference == 0,
        "pass": maximum_count_difference == 0 and maximum_observed_difference <= 1e-10,
    }
    (options.output / "benchmark-run.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
