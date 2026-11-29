#!/usr/bin/env python3
"""Operator-fusion, device-RNG, and chunk-size ablations on real batches."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_batch(path: Path):
    meta = rows(path / "metadata.csv")[0]
    g, n, q = int(meta["n_genes"]), int(meta["n_cells"]), int(meta["n_covariates"])
    return {
        "meta": meta,
        "a": np.fromfile(path / "a-row-major.f64", "<f8").reshape(g, n),
        "w": np.fromfile(path / "w-row-major.f64", "<f8").reshape(g, n),
        "D": np.fromfile(path / "D-row-major.f64", "<f8").reshape(g, q, n),
        "observed": np.fromfile(path / "observed-zero-based.i32", "<i4"),
        "probabilities": (
            np.fromfile(path / "probabilities.f64", "<f8")
            if (path / "probabilities.f64").exists() else None
        ),
    }


def stream_id(name: str) -> int:
    return int.from_bytes(hashlib.blake2b(name.encode(), digest_size=8).digest(), "little")


def csr_from_equal(indices: np.ndarray):
    B, count = indices.shape
    return np.arange(0, (B + 1) * count, count, dtype=np.int64), indices.reshape(-1)


def csr_from_lists(index_lists: list[np.ndarray]):
    offsets = np.zeros(len(index_lists) + 1, dtype=np.int64)
    offsets[1:] = np.cumsum([x.size for x in index_lists])
    return offsets, np.concatenate(index_lists).astype(np.int32)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("low_export", type=Path)
    parser.add_argument("high_export", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=20260905)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import (
        full_score_chunked,
        full_score_fused_indices,
        full_score_philox_crt_streaming,
        full_score_philox_permutation,
    )
    from cuperturbtest.philox import derive_philox_key, low_moi_reservoirs_cpu, philox_uniforms

    low_manifest = rows(options.low_export / "batch-manifest.csv")
    high_manifest = rows(options.high_export / "batch-manifest.csv")
    low_path = options.low_export / "batches" / low_manifest[0]["batch"]
    high_choice = max(high_manifest, key=lambda row: int(row["n_genes"]))
    high_path = options.high_export / "batches" / high_choice["batch"]
    low, high = load_batch(low_path), load_batch(high_path)
    output_rows: list[dict[str, object]] = []
    checks: dict[str, bool] = {}

    # One common, counter-addressed low-MOI stream for all three score backends.
    low_B = 2_000
    low_sid = stream_id(low["meta"]["grna_group"])
    low_key = derive_philox_key(options.seed, low_sid)
    started = perf_counter()
    reservoirs = low_moi_reservoirs_cpu(
        low["a"].shape[1], low["observed"].size, low_B, low_key
    )
    low_generation = perf_counter() - started
    low_offsets, low_indices = csr_from_equal(reservoirs)
    low_results = {
        "cupy_dense_tile": full_score_chunked(
            low["a"], low["w"], low["D"], low["observed"], low_offsets, low_indices,
            resample_chunk_size=128, gene_chunk_size=16,
        ),
        "fused_host_indices": full_score_fused_indices(
            low["a"], low["w"], low["D"], low["observed"], low_offsets, low_indices,
            resample_chunk_size=2_000, gene_chunk_size=16,
        ),
        "fused_device_rng": full_score_philox_permutation(
            low["a"], low["w"], low["D"], low["observed"], low_B, options.seed,
            stream_id=low_sid, resample_chunk_size=2_000, gene_chunk_size=16,
        ),
    }
    low_reference = low_results["fused_device_rng"].exceedance_counts
    for method, result in low_results.items():
        checks[f"low_{method}_counts"] = bool(np.array_equal(result.exceedance_counts, low_reference))
        output_rows.append({
            "mode": "low", "experiment": "fusion", "method": method,
            "B": low_B, "resample_chunk": result.resample_chunk_size,
            "cell_chunk": "", "backend_seconds": result.elapsed_seconds,
            "host_rng_seconds": low_generation if method != "fused_device_rng" else 0.0,
            "composed_seconds": result.elapsed_seconds + (
                low_generation if method != "fused_device_rng" else 0.0
            ),
            "peak_pool_bytes": result.peak_pool_bytes,
        })

    # High-MOI composition uses the identical Philox Bernoulli draws.
    high_B = 500
    high_sid = stream_id(high["meta"]["grna_group"])
    high_key = derive_philox_key(options.seed, high_sid)
    cells = np.arange(high["a"].shape[1], dtype=np.uint64)
    started = perf_counter()
    high_lists = [
        np.flatnonzero(philox_uniforms(high_key, sample, cells) < high["probabilities"]).astype(np.int32)
        for sample in range(high_B)
    ]
    high_generation = perf_counter() - started
    high_offsets, high_indices = csr_from_lists(high_lists)
    high_results = {
        "cupy_dense_tile": full_score_chunked(
            high["a"], high["w"], high["D"], high["observed"], high_offsets, high_indices,
            resample_chunk_size=64, gene_chunk_size=16,
        ),
        "fused_host_indices": full_score_fused_indices(
            high["a"], high["w"], high["D"], high["observed"], high_offsets, high_indices,
            resample_chunk_size=500, gene_chunk_size=16,
        ),
        "fused_device_rng": full_score_philox_crt_streaming(
            high["a"], high["w"], high["D"], high["probabilities"], high["observed"],
            high_B, options.seed, stream_id=high_sid, resample_chunk_size=256,
            gene_chunk_size=16, cell_chunk_size=8192,
        ),
    }
    high_reference = high_results["fused_device_rng"].exceedance_counts
    for method, result in high_results.items():
        checks[f"high_{method}_counts"] = bool(np.array_equal(result.exceedance_counts, high_reference))
        output_rows.append({
            "mode": "high", "experiment": "fusion", "method": method,
            "B": high_B, "resample_chunk": result.resample_chunk_size,
            "cell_chunk": "", "backend_seconds": result.elapsed_seconds,
            "host_rng_seconds": high_generation if method != "fused_device_rng" else 0.0,
            "composed_seconds": result.elapsed_seconds + (
                high_generation if method != "fused_device_rng" else 0.0
            ),
            "peak_pool_bytes": result.peak_pool_bytes,
        })

    # Occupancy and cell-streaming sensitivity on the same real batches.
    low_chunk_reference = None
    for chunk in (64, 256, 1_024, 4_096, 16_384):
        result = full_score_philox_permutation(
            low["a"], low["w"], low["D"], low["observed"], 50_000, options.seed,
            stream_id=low_sid, resample_chunk_size=chunk, gene_chunk_size=16,
        )
        if low_chunk_reference is None:
            low_chunk_reference = result.exceedance_counts
        checks[f"low_chunk_{chunk}"] = bool(np.array_equal(result.exceedance_counts, low_chunk_reference))
        output_rows.append({
            "mode": "low", "experiment": "chunk", "method": "fused_device_rng",
            "B": 50_000, "resample_chunk": chunk, "cell_chunk": "",
            "backend_seconds": result.elapsed_seconds, "host_rng_seconds": 0.0,
            "composed_seconds": result.elapsed_seconds, "peak_pool_bytes": result.peak_pool_bytes,
        })

    high_chunk_reference = None
    for resample_chunk, cell_chunk in ((64, 8192), (256, 2048), (256, 8192), (256, 32768), (1024, 8192)):
        result = full_score_philox_crt_streaming(
            high["a"], high["w"], high["D"], high["probabilities"], high["observed"],
            5_000, options.seed, stream_id=high_sid,
            resample_chunk_size=resample_chunk, gene_chunk_size=16,
            cell_chunk_size=cell_chunk,
        )
        if high_chunk_reference is None:
            high_chunk_reference = result.exceedance_counts
        checks[f"high_chunk_{resample_chunk}_{cell_chunk}"] = bool(
            np.array_equal(result.exceedance_counts, high_chunk_reference)
        )
        output_rows.append({
            "mode": "high", "experiment": "chunk", "method": "fused_device_rng",
            "B": 5_000, "resample_chunk": resample_chunk, "cell_chunk": cell_chunk,
            "backend_seconds": result.elapsed_seconds, "host_rng_seconds": 0.0,
            "composed_seconds": result.elapsed_seconds, "peak_pool_bytes": result.peak_pool_bytes,
        })

    with (options.output / "ablation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(output_rows[0]))
        writer.writeheader()
        writer.writerows(output_rows)
    report = {
        "low_batch": low_path.name,
        "high_batch": high_path.name,
        "low_host_rng_seconds": low_generation,
        "high_host_rng_seconds": high_generation,
        "checks": checks,
        "pass": all(checks.values()),
    }
    (options.output / "ablation-run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
