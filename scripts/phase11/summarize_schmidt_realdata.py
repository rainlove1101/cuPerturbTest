#!/usr/bin/env python3
"""Summarize the frozen Schmidt donor-conditional real-data experiment."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METHODS = [
    "global_permutation",
    "donor_uniform",
    "donor_weighted_well",
    "donor_well_uniform",
]
LABELS = {
    "global_permutation": "Global permutation",
    "donor_uniform": "Donor-uniform",
    "donor_weighted_well": "Donor + well odds",
    "donor_well_uniform": "Donor×well-uniform",
}
COLORS = {
    "global_permutation": "#345995",
    "donor_uniform": "#2A9D8F",
    "donor_weighted_well": "#E07A5F",
    "donor_well_uniform": "#8D6A9F",
}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def bh_rejections(values, level=0.1):
    values = np.asarray(values)
    order = np.argsort(values)
    passing = values[order] <= level * np.arange(1, values.size + 1) / values.size
    rejected = np.zeros(values.size, dtype=bool)
    if np.any(passing):
        rejected[order[: np.max(np.flatnonzero(passing)) + 1]] = True
    return rejected


def average_ranks(values):
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(values.size, dtype=float)
    start = 0
    while start < values.size:
        stop = start + 1
        while stop < values.size and values[order[stop]] == values[order[start]]:
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", type=Path, required=True)
    parser.add_argument("--dataset-summary", type=Path, required=True)
    parser.add_argument("--provenance", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    analysis = options.real / "analysis"
    options.output.mkdir(parents=True, exist_ok=True)
    rows = read_csv(analysis / "pair-results.csv")
    completed = read_csv(analysis / "completed.csv")[0]
    run = json.loads((analysis / "donor-realdata-summary.json").read_text())
    if not run["complete"] or completed["complete"] != "TRUE":
        raise RuntimeError("Real-data run is not complete")

    summaries = []
    vectors = {}
    keys_by_type = {}
    for pair_type in ("positive_control", "negative_control"):
        keys = sorted({
            (row["grna_group"], row["response_id"])
            for row in rows if row["pair_type"] == pair_type
        })
        keys_by_type[pair_type] = keys
        for method in METHODS:
            lookup = {
                (row["grna_group"], row["response_id"]): float(row["p_value"])
                for row in rows
                if row["pair_type"] == pair_type and row["method"] == method
            }
            values = np.asarray([lookup[key] for key in keys])
            vectors[(pair_type, method)] = values
            summaries.append({
                "pair_type": pair_type,
                "method": method,
                "pairs": values.size,
                "minimum_p": float(np.min(values)),
                "median_p": float(np.median(values)),
                "rate_p_le_0_05": float(np.mean(values <= 0.05)),
                "rate_p_le_0_10": float(np.mean(values <= 0.10)),
            })
    write_csv(options.output / "table-phase11-schmidt-controls.csv", summaries)

    comparisons = []
    base = vectors[("negative_control", "global_permutation")]
    base_ranks = average_ranks(base)
    for method in METHODS[1:]:
        values = vectors[("negative_control", method)]
        ranks = average_ranks(values)
        comparisons.append({
            "method": method,
            "pairs": values.size,
            "maximum_absolute_p_difference": float(np.max(np.abs(values - base))),
            "median_p_difference": float(np.median(values - base)),
            "spearman_correlation": float(np.corrcoef(base_ranks, ranks)[0, 1]),
            "changed_p_values": int(np.sum(values != base)),
            "changed_0_05_decisions": int(np.sum((values <= 0.05) != (base <= 0.05))),
        })
    write_csv(options.output / "table-phase11-schmidt-comparisons.csv", comparisons)

    discoveries = []
    all_keys = sorted({
        (row["grna_group"], row["response_id"], row["pair_type"]) for row in rows
    })
    for method in METHODS:
        lookup = {
            (row["grna_group"], row["response_id"], row["pair_type"]):
                float(row["p_value"])
            for row in rows if row["method"] == method
        }
        values = np.asarray([lookup[key] for key in all_keys])
        rejected = bh_rejections(values)
        discoveries.append({
            "method": method,
            "bh_q": 0.1,
            "discoveries": int(np.sum(rejected)),
            "positive_control_discoveries": int(np.sum([
                reject and key[2] == "positive_control"
                for reject, key in zip(rejected, all_keys)
            ])),
            "negative_control_discoveries": int(np.sum([
                reject and key[2] == "negative_control"
                for reject, key in zip(rejected, all_keys)
            ])),
        })
    write_csv(options.output / "table-phase11-schmidt-bh.csv", discoveries)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.1), constrained_layout=True)
    expected = (np.arange(len(base)) + 0.5) / len(base)
    for method in METHODS:
        values = np.sort(vectors[("negative_control", method)])
        axes[0].plot(values, expected, color=COLORS[method], label=LABELS[method])
    axes[0].plot([0, 1], [0, 1], "--", color="black", linewidth=1)
    axes[0].set(xlabel="Negative-control p value", ylabel="Empirical CDF",
                title="Negative-control calibration")

    weighted = vectors[("negative_control", "donor_weighted_well")]
    axes[1].scatter(base, weighted, s=14, alpha=0.65, color=COLORS["donor_weighted_well"])
    axes[1].plot([0, 1], [0, 1], "--", color="black", linewidth=1)
    axes[1].set(xlabel="Global permutation p value",
                ylabel="Donor + well-odds p value", title="Paired sensitivity")
    axes[1].set_aspect("equal", adjustable="box")

    x = np.arange(len(METHODS)); width = 0.35
    rates05 = [np.mean(vectors[("negative_control", method)] <= 0.05) for method in METHODS]
    rates10 = [np.mean(vectors[("negative_control", method)] <= 0.10) for method in METHODS]
    axes[2].bar(x - width / 2, rates05, width, label="p ≤ 0.05", color="#4C78A8")
    axes[2].bar(x + width / 2, rates10, width, label="p ≤ 0.10", color="#F2A65A")
    axes[2].axhline(0.05, color="#4C78A8", linestyle="--", linewidth=1)
    axes[2].axhline(0.10, color="#F2A65A", linestyle="--", linewidth=1)
    axes[2].set_xticks(x, ["Global", "Donor", "Donor+well", "Donor×well"], rotation=20)
    axes[2].set(ylabel="Negative-control rate", title="Threshold diagnostics")
    axes[2].legend(frameon=False)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=4, frameon=False)
    fig.savefig(options.output / "figure-phase11-schmidt-realdata.png", dpi=200)
    fig.savefig(options.output / "figure-phase11-schmidt-realdata.svg")
    plt.close(fig)

    source_paths = [
        analysis / "pair-results.csv",
        analysis / "completed.csv",
        analysis / "donor-realdata-summary.json",
        options.dataset_summary,
        options.provenance,
    ]
    report = {
        "status": "complete",
        "dataset": read_csv(options.dataset_summary)[0],
        "download_provenance": json.loads(options.provenance.read_text()),
        "run": run,
        "completed": completed,
        "control_summaries": summaries,
        "comparisons_to_global": comparisons,
        "bh": discoveries,
        "source_sha256": {str(path): sha256(path) for path in source_paths},
        "limitations": [
            "The dataset contains two donors and one re-stimulated condition.",
            "Guide odds are estimated from the analyzed cells and are model-dependent.",
            "The donor-conditional assignment sampler is CPU reference code; full-score evaluation is GPU fused.",
            "Constructed negative controls are diagnostics, not known-null biological truth.",
        ],
    }
    (options.output / "phase11-schmidt-summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"status": "complete", "output": str(options.output)}))


if __name__ == "__main__":
    main()
