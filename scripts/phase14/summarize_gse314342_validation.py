#!/usr/bin/env python3
"""Summarize the formal and chunk-invariance GSE314342 validation runs."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest, kstest


def bh(p_values: np.ndarray) -> np.ndarray:
    p_values = np.asarray(p_values, dtype=float)
    order = np.argsort(p_values)
    adjusted = np.empty_like(p_values)
    ranked = p_values[order] * p_values.size / np.arange(1, p_values.size + 1)
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    adjusted[order] = np.minimum(ranked, 1.0)
    return adjusted


def process_metrics(path: Path) -> dict:
    text = path.read_text()
    elapsed_line = next(line for line in text.splitlines() if "Elapsed (wall clock) time" in line)
    elapsed = elapsed_line.rsplit(" ", 1)[-1].strip()
    parts = [float(value) for value in elapsed.split(":")]
    seconds = parts[-1] + (60 * parts[-2] if len(parts) >= 2 else 0) + (3600 * parts[-3] if len(parts) == 3 else 0)
    rss = int(re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text).group(1))
    return {"wall_seconds": seconds, "maximum_rss_kib": rss}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("panel_dir", type=Path)
    parser.add_argument("formal_dir", type=Path)
    parser.add_argument("chunk_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    build = json.loads((args.panel_dir / "build-summary.json").read_text())
    formal = pd.read_csv(args.formal_dir / "analysis/pair-results.csv")
    chunk = pd.read_csv(args.chunk_dir / "analysis/pair-results.csv")
    formal_summary = json.loads((args.formal_dir / "analysis/donor-realdata-summary.json").read_text())
    chunk_summary = json.loads((args.chunk_dir / "analysis/donor-realdata-summary.json").read_text())
    cells = pd.read_csv(args.panel_dir / "cells.csv.gz")
    burden = pd.read_csv(args.formal_dir / "analysis/donor-burdens.csv")

    keys = ["grna_group", "response_id", "pair_type", "method"]
    a = formal.sort_values(keys).reset_index(drop=True)
    b = chunk.sort_values(keys).reset_index(drop=True)
    same_keys = a[keys].equals(b[keys])
    count_identical = bool(np.array_equal(a["exceedance_count"], b["exceedance_count"]))
    p_max_diff = float(np.max(np.abs(a["p_value"] - b["p_value"])))
    score_max_diff = float(np.max(np.abs(a["observed_score"] - b["observed_score"])))

    method_rows = []
    for (pair_type, method), frame in formal.groupby(["pair_type", "method"], sort=True):
        p = frame["p_value"].to_numpy()
        row = {
            "pair_type": pair_type,
            "method": method,
            "n": len(frame),
            "p_le_0_05": int((p <= 0.05).sum()),
            "rate_p_le_0_05": float((p <= 0.05).mean()),
            "bh_0_05": int((bh(p) <= 0.05).sum()),
            "median_p": float(np.median(p)),
            "minimum_p": float(np.min(p)),
        }
        if pair_type == "negative_control":
            test = binomtest(row["p_le_0_05"], row["n"], 0.05)
            ci = test.proportion_ci(confidence_level=0.95, method="exact")
            ks = kstest(p, "uniform")
            row.update({
                "binomial_p_value": float(test.pvalue),
                "exact_ci_low": float(ci.low),
                "exact_ci_high": float(ci.high),
                "ks_statistic": float(ks.statistic),
                "ks_p_value": float(ks.pvalue),
            })
        method_rows.append(row)
    method_frame = pd.DataFrame(method_rows)
    method_frame.to_csv(args.output_dir / "method-summary.csv", index=False)

    wide = formal.pivot(index=["grna_group", "response_id", "pair_type"], columns="method", values="p_value")
    comparison_rows = []
    columns = sorted(wide.columns)
    for i, left in enumerate(columns):
        for right in columns[i + 1:]:
            comparison_rows.append({
                "method_left": left,
                "method_right": right,
                "maximum_absolute_p_difference": float((wide[left] - wide[right]).abs().max()),
                "pearson_p_correlation": float(wide[left].corr(wide[right])),
            })
    pd.DataFrame(comparison_rows).to_csv(args.output_dir / "method-comparisons.csv", index=False)

    donor_cells = cells.groupby(["donor_label", "donor_id", "guide_type"]).size().rename("cells").reset_index()
    donor_cells.to_csv(args.output_dir / "retained-cells-by-donor.csv", index=False)
    prevalence = burden.groupby("grna_group").agg(
        minimum_prevalence=("prevalence", "min"), maximum_prevalence=("prevalence", "max")
    )
    prevalence["max_min_ratio"] = prevalence["maximum_prevalence"] / prevalence["minimum_prevalence"]
    prevalence.to_csv(args.output_dir / "donor-prevalence-range.csv")

    formal_time = process_metrics(args.formal_dir / "process-time.txt")
    chunk_time = process_metrics(args.chunk_dir / "process-time.txt")
    performance = pd.DataFrame([
        {"chunk": 8192, **formal_time, "sampler_seconds": formal_summary["sampler_seconds"],
         "score_seconds": formal_summary["score_seconds"], "peak_assignment_bytes": formal_summary["peak_retained_assignment_bytes"],
         "peak_gpu_pool_bytes": formal_summary["peak_gpu_pool_bytes"]},
        {"chunk": 257, **chunk_time, "sampler_seconds": chunk_summary["sampler_seconds"],
         "score_seconds": chunk_summary["score_seconds"], "peak_assignment_bytes": chunk_summary["peak_retained_assignment_bytes"],
         "peak_gpu_pool_bytes": chunk_summary["peak_gpu_pool_bytes"]},
    ])
    performance.to_csv(args.output_dir / "performance-summary.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    colors = {"negative_control": "#377eb8", "positive_control": "#e41a1c"}
    for pair_type, points in wide.reset_index().groupby("pair_type"):
        axes[0].scatter(
            points["global_permutation"], points["donor_uniform"], s=18, alpha=0.7,
            label=pair_type.replace("_", " "), color=colors[pair_type]
        )
    axes[0].plot([0, 1], [0, 1], color="black", linewidth=0.8)
    axes[0].set(xlabel="Global permutation p", ylabel="Donor-uniform p", xlim=(-0.02, 1.02), ylim=(-0.02, 1.02))
    axes[0].legend(frameon=False)
    negative = formal[formal["pair_type"] == "negative_control"]
    display_names = {
        "donor_library_quintile_sensitivity": "donor-library quintile",
        "donor_qc_weighted_sensitivity": "fitted QC odds",
        "donor_uniform": "donor uniform",
        "global_permutation": "global permutation",
    }
    for method, frame in negative.groupby("method"):
        values = np.sort(frame["p_value"].to_numpy())
        axes[1].step(
            values,
            np.arange(1, len(values) + 1) / len(values),
            where="post",
            label=display_names[method],
        )
    axes[1].plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=0.8)
    axes[1].set(xlabel="Negative-control p", ylabel="Empirical CDF", xlim=(0, 1), ylim=(0, 1))
    axes[1].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(
        args.output_dir / "figure-multidonor-validation.png",
        dpi=300,
        bbox_inches="tight",
        metadata={"Software": "cuPerturbTest"},
    )
    fig.savefig(
        args.output_dir / "figure-multidonor-validation.svg",
        bbox_inches="tight",
        metadata={"Date": None},
    )
    plt.close(fig)

    donor_uniform = method_frame[method_frame["method"] == "donor_uniform"].set_index("pair_type")
    report = {
        "complete": bool(same_keys and count_identical and p_max_diff == 0 and score_max_diff == 0),
        "dataset": "GSE314342",
        "biological_donors": build["biological_donors"],
        "input_cells": build["input_cells"],
        "retained_panel_cells": build["retained_panel_cells"],
        "hypotheses": int(formal[["grna_group", "response_id"]].drop_duplicates().shape[0]),
        "methods": int(formal["method"].nunique()),
        "donor_uniform_positive_rate_at_0_05": float(donor_uniform.loc["positive_control", "rate_p_le_0_05"]),
        "donor_uniform_negative_rate_at_0_05": float(donor_uniform.loc["negative_control", "rate_p_le_0_05"]),
        "donor_uniform_negative_exact_95_ci": [
            float(donor_uniform.loc["negative_control", "exact_ci_low"]),
            float(donor_uniform.loc["negative_control", "exact_ci_high"]),
        ],
        "donor_uniform_negative_ks_p_value": float(donor_uniform.loc["negative_control", "ks_p_value"]),
        "chunk_invariance": {
            "same_keys": same_keys, "counts_identical": count_identical,
            "maximum_p_difference": p_max_diff, "maximum_observed_score_difference": score_max_diff,
        },
        "formal_performance": performance.iloc[0].to_dict(),
        "small_chunk_performance": performance.iloc[1].to_dict(),
        "largest_donor_uniform_vs_global_p_difference": float(
            (wide["donor_uniform"] - wide["global_permutation"]).abs().max()
        ),
        "minimum_donor_prevalence_ratio": float(prevalence["max_min_ratio"].min()),
        "median_donor_prevalence_ratio": float(prevalence["max_min_ratio"].median()),
        "maximum_donor_prevalence_ratio": float(prevalence["max_min_ratio"].max()),
        "interpretation": "NTC pairs are diagnostics, not guaranteed-null hypotheses; fitted QC odds are sensitivity analyses.",
    }
    (args.output_dir / "phase14-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
