#!/usr/bin/env python3
"""Summarize discovery, control, anytime, and spaCRT real-data agreement."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def adjusted(p_values: np.ndarray, method: str) -> np.ndarray:
    if np.any(~np.isfinite(p_values)) or np.any((p_values < 0) | (p_values > 1)):
        raise ValueError("Multiplicity input must contain only finite p-values in [0,1]")
    count = p_values.size
    order = np.argsort(p_values)
    factor = np.sum(1.0 / np.arange(1, count + 1)) if method == "by" else 1.0
    scaled = p_values[order] * count * factor / np.arange(1, count + 1)
    scaled = np.minimum.accumulate(scaled[::-1])[::-1]
    result = np.empty(count)
    result[order] = np.minimum(scaled, 1.0)
    return result


def ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="mergesort")
    result = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        result[order[start:stop]] = (start + stop - 1) / 2.0
        start = stop
    return result


def correlation(left: np.ndarray, right: np.ndarray) -> float:
    return float(np.corrcoef(left, right)[0, 1])


def discovery_summary(name: str, official_path: Path, gpu_path: Path, output: Path):
    official = read_rows(official_path)
    qc_failed = sum(row.get("pass_qc", "true").lower() != "true" for row in official)
    official = [row for row in official if row.get("pass_qc", "true").lower() == "true"]
    gpu = read_rows(gpu_path)
    official_map = {(row["grna_target"], row["response_id"]): row for row in official}
    gpu_map = {(row["grna_group"], row["response_id"]): row for row in gpu}
    if len(official_map) != len(official) or len(gpu_map) != len(gpu):
        raise ValueError("Duplicate hypothesis keys in discovery inputs")
    if set(official_map) != set(gpu_map):
        raise ValueError("Cannot compare multiplicity decisions on a silently intersected family")
    keys = sorted(set(official_map) & set(gpu_map))
    p_official = np.asarray([float(official_map[key]["p_value"]) for key in keys])
    p_gpu = np.asarray([float(gpu_map[key]["p_value"]) for key in keys])
    log_official = -np.log10(np.maximum(p_official, np.finfo(float).tiny))
    log_gpu = -np.log10(np.maximum(p_gpu, np.finfo(float).tiny))
    q_official = adjusted(p_official, "bh")
    q_gpu = adjusted(p_gpu, "bh")
    reject_official = q_official <= .1
    reject_gpu = q_gpu <= .1
    order_official = np.argsort(p_official)
    order_gpu = np.argsort(p_gpu)
    top_count = min(20, len(keys))
    top_overlap = len(set(order_official[:top_count]) & set(order_gpu[:top_count]))
    top_official_tied = set(np.flatnonzero(p_official <= p_official[order_official[top_count-1]]))
    top_gpu_tied = set(np.flatnonzero(p_gpu <= p_gpu[order_gpu[top_count-1]]))
    union = np.sum(reject_official | reject_gpu)
    result = {
        "pairs": len(keys),
        "official_qc_failed_excluded": qc_failed,
        "official_only_pairs": len(set(official_map) - set(gpu_map)),
        "gpu_only_pairs": len(set(gpu_map) - set(official_map)),
        "pearson_log10_p": correlation(log_official, log_gpu),
        "spearman_p": correlation(ranks(p_official), ranks(p_gpu)),
        "official_bh_discoveries_q_0_1": int(np.sum(reject_official)),
        "gpu_bh_discoveries_q_0_1": int(np.sum(reject_gpu)),
        "bh_overlap": int(np.sum(reject_official & reject_gpu)),
        "bh_jaccard": float(np.sum(reject_official & reject_gpu) / max(union, 1)),
        "top20_overlap": top_overlap,
        "top20_overlap_warning": "arbitrary when the budget floor produces ties; use inclusive tied sets below",
        "top20_with_ties_official_size": len(top_official_tied),
        "top20_with_ties_gpu_size": len(top_gpu_tied),
        "top20_with_ties_overlap": len(top_official_tied & top_gpu_tied),
    }
    table = []
    for index, key in enumerate(keys):
        table.append({
            "dataset": name,
            "grna_target": key[0], "response_id": key[1],
            "official_p": p_official[index], "gpu_p": p_gpu[index],
            "official_bh_q": q_official[index], "gpu_bh_q": q_gpu[index],
            "official_significant": bool(reject_official[index]),
            "gpu_significant": bool(reject_gpu[index]),
        })
    table.sort(key=lambda row: row["gpu_p"])
    with (output / f"{name}-discovery-agreement.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    return result, table


def control_summary(name: str, export_dir: Path, gpu_path: Path, output: Path):
    type_map = {}
    for manifest in read_rows(export_dir / "batch-manifest.csv"):
        for gene in read_rows(export_dir / "batches" / manifest["batch"] / "genes.csv"):
            type_map[(manifest["batch"], gene["response_id"])] = gene["pair_type"]
    gpu = read_rows(gpu_path)
    p = np.asarray([float(row["p_value"]) for row in gpu])
    q_bh, q_by = adjusted(p, "bh"), adjusted(p, "by")
    detailed = []
    for index, row in enumerate(gpu):
        detailed.append({
            "dataset": name, "pair_type": type_map[(row["batch"], row["response_id"])],
            "grna_group": row["grna_group"], "response_id": row["response_id"],
            "observed_score": float(row["observed_score"]), "p_value": p[index],
            "bh_q_value": q_bh[index], "by_q_value": q_by[index],
        })
    with (output / f"{name}-controls.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(detailed[0]))
        writer.writeheader()
        writer.writerows(detailed)
    result = {}
    for pair_type in ("negative_control", "positive_control"):
        selected = [row for row in detailed if row["pair_type"] == pair_type]
        selected_p = np.asarray([row["p_value"] for row in selected])
        result[pair_type] = {
            "pairs": len(selected),
            "bh_rejections_separate_family": int(np.sum(adjusted(selected_p, "bh") <= .1)),
            "by_rejections_separate_family": int(np.sum(adjusted(selected_p, "by") <= .1)),
            "p_le_0_01": float(np.mean(selected_p <= .01)),
            "p_le_0_05": float(np.mean(selected_p <= .05)),
            "p_le_0_1": float(np.mean(selected_p <= .1)),
            "bh_discoveries_q_0_1_joint_family": int(sum(row["bh_q_value"] <= .1 for row in selected)),
            "by_discoveries_q_0_1_joint_family": int(sum(row["by_q_value"] <= .1 for row in selected)),
            "median_p": float(np.median(selected_p)),
            "median_observed_score": float(np.median([row["observed_score"] for row in selected])),
        }
    return result


def spacrt_summary(spacrt_path: Path, high_table: list[dict[str, object]]):
    spacrt = read_rows(spacrt_path)
    gpu = {(row["grna_target"], row["response_id"]): row for row in high_table}
    matched = [row for row in spacrt if (row["grna_target"], row["response_id"]) in gpu]
    spa_p = np.asarray([float(row["p_value"]) for row in matched])
    gpu_p = np.asarray([float(gpu[(row["grna_target"], row["response_id"])]["gpu_p"]) for row in matched])
    spa_q, gpu_q = adjusted(spa_p, "bh"), adjusted(gpu_p, "bh")
    spa_reject, gpu_reject = spa_q <= .1, gpu_q <= .1
    union = np.sum(spa_reject | gpu_reject)
    return {
        "matched_pairs": len(matched),
        "spa_successes": sum(row["spa_success"].lower() == "true" for row in matched),
        "pearson_log10_p": correlation(-np.log10(spa_p), -np.log10(gpu_p)),
        "spearman_p": correlation(ranks(spa_p), ranks(gpu_p)),
        "spacrt_bh_discoveries_q_0_1": int(np.sum(spa_reject)),
        "gpu_bh_discoveries_q_0_1": int(np.sum(gpu_reject)),
        "bh_overlap": int(np.sum(spa_reject & gpu_reject)),
        "bh_jaccard": float(np.sum(spa_reject & gpu_reject) / max(union, 1)),
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    for mode in ("low", "high"):
        parser.add_argument(f"--{mode}-official", type=Path, required=True)
        parser.add_argument(f"--{mode}-gpu", type=Path, required=True)
        parser.add_argument(f"--{mode}-control-export", type=Path, required=True)
        parser.add_argument(f"--{mode}-control-gpu", type=Path, required=True)
        parser.add_argument(f"--{mode}-anytime", type=Path, required=True)
    parser.add_argument("--spacrt", type=Path, required=True)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    result = {"discovery": {}, "controls": {}, "anytime": {}}
    high_table = None
    for mode in ("low", "high"):
        discovery, table = discovery_summary(
            mode, getattr(options, f"{mode}_official"), getattr(options, f"{mode}_gpu"), options.output
        )
        result["discovery"][mode] = discovery
        if mode == "high":
            high_table = table
        result["controls"][mode] = control_summary(
            mode, getattr(options, f"{mode}_control_export"),
            getattr(options, f"{mode}_control_gpu"), options.output
        )
        anytime = json.loads((getattr(options, f"{mode}_anytime") / "anytime-summary.json").read_text())
        result["anytime"][mode] = anytime
    result["spacrt"] = spacrt_summary(options.spacrt, high_table)
    result["pass"] = (
        all(result["discovery"][mode]["spearman_p"] > .99 for mode in ("low", "high"))
        and result["spacrt"]["matched_pairs"] > 0
    )
    (options.output / "real-data-summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0 if result["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
