#!/usr/bin/env python3
"""Shard independent guide batches across two or more GPUs and audit equality."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import multiprocessing as mp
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
    genes = int(metadata["n_genes"])
    cells = int(metadata["n_cells"])
    covariates = int(metadata["n_covariates"])
    return {
        "metadata": metadata,
        "genes": csv_rows(batch_dir / "genes.csv"),
        "a": np.fromfile(batch_dir / "a-row-major.f64", dtype="<f8").reshape(genes, cells),
        "w": np.fromfile(batch_dir / "w-row-major.f64", dtype="<f8").reshape(genes, cells),
        "D": np.fromfile(batch_dir / "D-row-major.f64", dtype="<f8").reshape(
            genes, covariates, cells
        ),
        "observed": np.fromfile(batch_dir / "observed-zero-based.i32", dtype="<i4"),
        "probabilities": (
            np.fromfile(batch_dir / "probabilities.f64", dtype="<f8")
            if (batch_dir / "probabilities.f64").exists()
            else None
        ),
    }


def run_shard(arguments: tuple[object, ...]) -> dict[str, object]:
    (
        device,
        root,
        export_dir,
        mode,
        manifest,
        budget,
        seed,
        low_chunk,
        high_chunk,
        gene_chunk,
        cell_chunk,
    ) = arguments
    sys.path.insert(0, str(Path(root) / "python"))
    import cupy as cp

    cp.cuda.Device(int(device)).use()
    from cuperturbtest import full_score_philox_crt_streaming, full_score_philox_permutation

    started = perf_counter()
    backend_seconds = 0.0
    peak_pool_bytes = 0
    rows: list[dict[str, object]] = []
    for manifest_row in manifest:
        batch_name = manifest_row["batch"]
        batch = load_batch(Path(export_dir) / "batches" / batch_name)
        stream_id = stable_stream_id(str(batch["metadata"]["grna_group"]))
        if mode == "low":
            result = full_score_philox_permutation(
                batch["a"], batch["w"], batch["D"], batch["observed"],
                budget, seed, stream_id=stream_id, side_code=-1,
                resample_chunk_size=low_chunk, gene_chunk_size=gene_chunk,
            )
        else:
            result = full_score_philox_crt_streaming(
                batch["a"], batch["w"], batch["D"], batch["probabilities"],
                batch["observed"], budget, seed, stream_id=stream_id, side_code=-1,
                resample_chunk_size=high_chunk, gene_chunk_size=gene_chunk,
                cell_chunk_size=cell_chunk,
            )
        backend_seconds += result.elapsed_seconds
        peak_pool_bytes = max(peak_pool_bytes, int(result.peak_pool_bytes))
        for gene, count, p_value in zip(
            batch["genes"], result.exceedance_counts, result.p_values
        ):
            rows.append({
                "batch": batch_name,
                "grna_group": batch["metadata"]["grna_group"],
                "response_id": gene["response_id"],
                "exceedance_count": int(count),
                "p_value": float(p_value),
                "device": int(device),
            })
    cp.cuda.Stream.null.synchronize()
    return {
        "device": int(device),
        "batches": len(manifest),
        "pairs": len(rows),
        "backend_seconds": backend_seconds,
        "wall_seconds": perf_counter() - started,
        "peak_cupy_pool_bytes": peak_pool_bytes,
        "rows": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=50_000)
    parser.add_argument("--devices", type=int, nargs="+", default=(0, 1))
    parser.add_argument("--seed", type=int, default=20260905)
    parser.add_argument("--low-resample-chunk", type=int, default=16_384)
    parser.add_argument("--high-resample-chunk", type=int, default=65_536)
    parser.add_argument("--gene-chunk", type=int, default=16)
    parser.add_argument("--cell-chunk", type=int, default=8192)
    parser.add_argument("--reference", type=Path)
    options = parser.parse_args()
    if len(set(options.devices)) != len(options.devices):
        raise ValueError("devices must be unique")
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    export_summary = csv_rows(options.export_dir / "export-summary.csv")[0]
    mode = export_summary["mode"]
    manifest = csv_rows(options.export_dir / "batch-manifest.csv")
    shards = [manifest[index::len(options.devices)] for index in range(len(options.devices))]
    arguments = [
        (
            device, root, options.export_dir, mode, shard, options.budget,
            options.seed, options.low_resample_chunk, options.high_resample_chunk,
            options.gene_chunk, options.cell_chunk,
        )
        for device, shard in zip(options.devices, shards)
    ]
    started = perf_counter()
    with mp.get_context("spawn").Pool(len(options.devices)) as pool:
        device_results = pool.map(run_shard, arguments)
    total_seconds = perf_counter() - started
    pair_rows = sorted(
        [row for result in device_results for row in result.pop("rows")],
        key=lambda row: (str(row["batch"]), str(row["response_id"])),
    )
    exact_reference = None
    maximum_count_difference = None
    if options.reference:
        reference = {
            (row["batch"], row["response_id"]): int(row["exceedance_count"])
            for row in csv_rows(options.reference)
        }
        differences = [
            int(row["exceedance_count"]) - reference[(str(row["batch"]), str(row["response_id"]))]
            for row in pair_rows
        ]
        maximum_count_difference = max(abs(value) for value in differences)
        exact_reference = maximum_count_difference == 0 and len(reference) == len(pair_rows)
    with (options.output / "pair-results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(pair_rows[0]))
        writer.writeheader()
        writer.writerows(pair_rows)
    summary = {
        "mode": mode,
        "budget": options.budget,
        "devices": options.devices,
        "batches": len(manifest),
        "pairs": len(pair_rows),
        "total_seconds": total_seconds,
        "aggregate_backend_seconds": sum(float(row["backend_seconds"]) for row in device_results),
        "pair_resamples_per_second_total": len(pair_rows) * options.budget / total_seconds,
        "device_results": device_results,
        "reference": str(options.reference) if options.reference else None,
        "maximum_count_difference": maximum_count_difference,
        "exact_reference": exact_reference,
        "pass": len(pair_rows) == int(export_summary["passing_pairs"])
        and (exact_reference is not False),
    }
    (options.output / "dual-gpu-summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

