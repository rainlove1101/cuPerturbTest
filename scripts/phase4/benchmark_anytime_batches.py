#!/usr/bin/env python3
"""Run anytime-valid BC + BY with guide-aware active-pair GPU compaction."""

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
    return int.from_bytes(hashlib.blake2b(value.encode(), digest_size=8).digest(), "little")


def mapped_batch(batch_dir: Path) -> dict[str, object]:
    metadata = csv_rows(batch_dir / "metadata.csv")[0]
    genes = int(metadata["n_genes"])
    cells = int(metadata["n_cells"])
    covariates = int(metadata["n_covariates"])
    return {
        "metadata": metadata,
        "genes": csv_rows(batch_dir / "genes.csv"),
        "a": np.memmap(
            batch_dir / "a-row-major.f64", mode="r", dtype="<f8", shape=(genes, cells)
        ),
        "w": np.memmap(
            batch_dir / "w-row-major.f64", mode="r", dtype="<f8", shape=(genes, cells)
        ),
        "D": np.memmap(
            batch_dir / "D-row-major.f64", mode="r", dtype="<f8",
            shape=(genes, covariates, cells),
        ),
        "observed": np.fromfile(batch_dir / "observed-zero-based.i32", dtype="<i4"),
        "probabilities": (
            np.memmap(
                batch_dir / "probabilities.f64", mode="r", dtype="<f8", shape=(cells,)
            )
            if (batch_dir / "probabilities.f64").exists() else None
        ),
    }


def close_mapped_batch(batch: dict[str, object]) -> None:
    for name in ("a", "w", "D", "probabilities"):
        value = batch.pop(name, None)
        if isinstance(value, np.memmap):
            value._mmap.close()
    batch.pop("observed", None)


def average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=np.float64)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1) + 1
        start = stop
    return ranks


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("export_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fixed-results", type=Path)
    parser.add_argument("--max-resamples", type=int, required=True)
    parser.add_argument("--checkpoint", type=int, default=256)
    parser.add_argument("--h", type=int)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=20260905)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import (
        AnytimeBCState,
        by_rejections,
        full_score_philox_crt_streaming,
        full_score_philox_permutation,
        select_h_for_by_resolution,
    )

    export_summary = csv_rows(options.export_dir / "export-summary.csv")[0]
    mode = export_summary["mode"]
    manifest = csv_rows(options.export_dir / "batch-manifest.csv")
    batches = []
    pair_metadata = []
    load_started = perf_counter()
    next_pair = 0
    for entry in manifest:
        batch_dir = options.export_dir / "batches" / entry["batch"]
        batch = {"metadata": csv_rows(batch_dir / "metadata.csv")[0],
                 "genes": csv_rows(batch_dir / "genes.csv"), "batch_dir": batch_dir}
        count = len(batch["genes"])
        batch["global_indices"] = np.arange(next_pair, next_pair + count, dtype=np.int64)
        for gene in batch["genes"]:
            pair_metadata.append({
                "batch": entry["batch"],
                "grna_group": batch["metadata"]["grna_group"],
                "response_id": gene["response_id"],
            })
        next_pair += count
        batches.append(batch)
    load_seconds = perf_counter() - load_started
    if next_pair != int(export_summary["passing_pairs"]):
        raise RuntimeError("Export manifest pair count is inconsistent")

    selected_h = options.h or select_h_for_by_resolution(
        next_pair, options.alpha, options.max_resamples
    )
    state = AnytimeBCState.create(next_pair, selected_h, options.max_resamples)
    checkpoint_rows = []
    backend_seconds = 0.0
    generated_pair_resamples = 0
    peak_pool_bytes = 0
    global_start = 0
    started = perf_counter()

    while np.any(state.sampling_active):
        step = min(options.checkpoint, options.max_resamples - global_start)
        active_before = int(np.sum(state.sampling_active))
        active_batches = 0
        checkpoint_backend = 0.0
        for batch in batches:
            global_indices = batch["global_indices"]
            local_active = np.flatnonzero(state.sampling_active[global_indices])
            if local_active.size == 0:
                continue
            batch.update(mapped_batch(batch["batch_dir"]))
            active_batches += 1
            selected_global = global_indices[local_active]
            metadata = batch["metadata"]
            common = dict(
                B=step,
                seed=options.seed,
                stream_id=stable_stream_id(str(metadata["grna_group"])),
                side_code=-1,
                sample_index_offset=global_start,
                return_loss_indicators=True,
                return_null_statistics=False,
                gene_chunk_size=16,
            )
            if mode == "low":
                result = full_score_philox_permutation(
                    np.asarray(batch["a"][local_active]),
                    np.asarray(batch["w"][local_active]),
                    np.asarray(batch["D"][local_active]),
                    batch["observed"],
                    resample_chunk_size=64,
                    **common,
                )
            elif mode == "high":
                result = full_score_philox_crt_streaming(
                    np.asarray(batch["a"][local_active]),
                    np.asarray(batch["w"][local_active]),
                    np.asarray(batch["D"][local_active]),
                    batch["probabilities"],
                    batch["observed"],
                    resample_chunk_size=256,
                    cell_chunk_size=8192,
                    **common,
                )
            else:
                raise ValueError(f"Unsupported mode: {mode}")
            close_mapped_batch(batch)
            state.update(selected_global, result.loss_indicators)
            checkpoint_backend += result.elapsed_seconds
            peak_pool_bytes = max(peak_pool_bytes, result.peak_pool_bytes)
            generated_pair_resamples += step * local_active.size

        global_start += step
        backend_seconds += checkpoint_backend
        newly_rejected = state.apply_by(options.alpha, global_start)
        checkpoint_rows.append({
            "checkpoint_end": global_start,
            "active_pairs_before": active_before,
            "active_guide_batches": active_batches,
            "newly_rejected": int(np.sum(newly_rejected)),
            "total_rejected": int(np.sum(state.rejected)),
            "active_pairs_after": int(np.sum(state.sampling_active)),
            "effective_pair_resamples": int(np.sum(state.draws)),
            "generated_pair_resamples": generated_pair_resamples,
            "checkpoint_backend_seconds": checkpoint_backend,
        })
        with (options.output / "checkpoint-progress.json").open("w") as handle:
            json.dump(checkpoint_rows[-1], handle, indent=2)
        if global_start >= options.max_resamples:
            break

    elapsed = perf_counter() - started
    audit_rows = state.audit_rows()
    fixed_by = None
    fixed_map = {}
    if options.fixed_results:
        for row in csv_rows(options.fixed_results):
            fixed_map[(row["response_id"], row["grna_group"])] = float(row["p_value"])
        fixed_values = np.asarray([
            fixed_map[(pair["response_id"], pair["grna_group"])]
            for pair in pair_metadata
        ])
        fixed_by = by_rejections(fixed_values, options.alpha)
    else:
        fixed_values = np.full(next_pair, np.nan)

    for index, row in enumerate(audit_rows):
        row.update(pair_metadata[index])
        row["fixed_p_value"] = float(fixed_values[index])
        row["fixed_by_rejected"] = bool(fixed_by[index]) if fixed_by is not None else ""
    with (options.output / "pair-audit.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(audit_rows[0]))
        writer.writeheader()
        writer.writerows(audit_rows)
    with (options.output / "checkpoint-audit.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(checkpoint_rows[0]))
        writer.writeheader()
        writer.writerows(checkpoint_rows)

    full_budget_pair_resamples = next_pair * options.max_resamples
    summary = {
        "method": "anytime-valid Besag-Clifford with BY",
        "mode": mode,
        "pairs": next_pair,
        "guide_batches": len(batches),
        "h": selected_h,
        "h_selection": "explicit" if options.h is not None else "rank_one_by_resolution",
        "alpha": options.alpha,
        "max_resamples": options.max_resamples,
        "checkpoint": options.checkpoint,
        "load_seconds": load_seconds,
        "adaptive_wall_seconds": elapsed,
        "backend_seconds": backend_seconds,
        "peak_cupy_pool_bytes": peak_pool_bytes,
        "effective_pair_resamples": int(np.sum(state.draws)),
        "generated_pair_resamples": generated_pair_resamples,
        "full_budget_pair_resamples": full_budget_pair_resamples,
        "effective_draw_fraction": float(np.sum(state.draws) / full_budget_pair_resamples),
        "generated_draw_fraction": float(generated_pair_resamples / full_budget_pair_resamples),
        "rejections": int(np.sum(state.rejected)),
        "stop_reasons": {
            reason: int(np.sum(state.sampling_stop_reason == reason))
            for reason in ("h_losses", "by_rejection", "max_resamples")
        },
        "checkpoints_executed": len(checkpoint_rows),
        "all_pairs_stopped": bool(np.all(~state.sampling_active)),
    }
    if fixed_by is not None:
        finite = np.isfinite(fixed_values)
        summary["fixed_comparison"] = {
            "fixed_by_rejections": int(np.sum(fixed_by)),
            "rejection_overlap": int(np.sum(fixed_by & state.rejected)),
            "adaptive_only": int(np.sum(state.rejected & ~fixed_by)),
            "fixed_only": int(np.sum(fixed_by & ~state.rejected)),
            "spearman_p_value_correlation": float(np.corrcoef(
                average_ranks(state.p_values[finite]), average_ranks(fixed_values[finite])
            )[0, 1]),
        }
    summary["pass"] = (
        summary["all_pairs_stopped"]
        and sum(summary["stop_reasons"].values()) == next_pair
        and generated_pair_resamples <= full_budget_pair_resamples
    )
    with (options.output / "anytime-summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2))
    return 0 if summary["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
