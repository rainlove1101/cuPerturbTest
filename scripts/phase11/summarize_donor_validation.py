#!/usr/bin/env python3
"""Freeze Phase 11 donor-conditional tables, checks, and one paper figure."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


DISPLAY = {
    "oracle_bernoulli": "Oracle Bernoulli",
    "pooled_bernoulli": "Pooled Bernoulli",
    "donor_uniform": "Donor-uniform",
    "donor_conditional": "Donor-conditional",
    "donor_conditional_misspecified": "Misspecified conditional",
}
VALID = {"oracle_bernoulli", "donor_conditional"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--marginal", type=Path, required=True)
    parser.add_argument("--families", type=Path, required=True)
    parser.add_argument("--gpu", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)

    marginal_path = options.marginal / "donor-conditional-summary.csv"
    family_path = options.families / "donor-family-summary.csv"
    gpu_path = options.gpu / "donor-gpu-equivalence.json"
    marginal = read_csv(marginal_path)
    families = read_csv(family_path)
    gpu = json.loads(gpu_path.read_text(encoding="utf-8"))
    marginal_run = json.loads(
        (options.marginal / "donor-conditional-run.json").read_text(encoding="utf-8")
    )
    family_run = json.loads(
        (options.families / "donor-family-run.json").read_text(encoding="utf-8")
    )
    if not (marginal_run["pass"] and family_run["pass"] and gpu["pass"]):
        raise RuntimeError("A required Phase 11 acceptance gate did not pass")

    write_csv(options.output / "table-phase11-marginal.csv", marginal)
    write_csv(options.output / "table-phase11-families.csv", families)

    methods = list(DISPLAY)
    colors = ["#345995", "#E07A5F", "#999999", "#2A9D8F", "#C7A252"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), constrained_layout=True)
    scenarios = ["donor_intercept_null", "within_donor_null"]
    titles = ["Donor-intercept null", "Within-donor confounded null"]
    for axis, scenario, title in zip(axes[:2], scenarios, titles):
        values = [
            float(next(row["rejection_rate"] for row in marginal
                       if row["scenario"] == scenario and row["method"] == method))
            for method in methods
        ]
        bars = axis.bar(np.arange(len(methods)), values, color=colors)
        for bar, method in zip(bars, methods):
            if method not in VALID:
                bar.set_hatch("///")
                bar.set_alpha(0.72)
        axis.axhline(0.05, color="black", linestyle="--", linewidth=1)
        axis.set_title(title)
        axis.set_ylabel("Rejection rate")
        axis.set_xticks([])
        axis.set_ylim(0, max(0.18, max(values) * 1.08))

    family_by_method = {row["method"]: row for row in families}
    for method, color in zip(methods, colors):
        row = family_by_method[method]
        marker = "o" if method in VALID else "X"
        axes[2].scatter(float(row["empirical_fdr"]), float(row["mean_power"]),
                        s=65, color=color, marker=marker, label=DISPLAY[method])
    axes[2].axvline(float(family_run["alpha"]), color="black", linestyle="--", linewidth=1)
    axes[2].set_title("BY family experiment")
    axes[2].set_xlabel("Empirical FDR")
    axes[2].set_ylabel("Mean power")
    axes[2].set_xlim(left=0)
    axes[2].set_ylim(0, 1)
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=DISPLAY[method])
               for method, color in zip(methods, colors)]
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    fig.savefig(options.output / "figure-phase11-donor-validation.png", dpi=200)
    fig.savefig(options.output / "figure-phase11-donor-validation.svg")
    plt.close(fig)

    sources = [marginal_path, family_path, gpu_path]
    report = {
        "status": "accepted reference implementation; real-data evidence summarized separately",
        "marginal_run": marginal_run,
        "family_run": family_run,
        "gpu_equivalence": gpu,
        "source_sha256": {str(path): sha256(path) for path in sources},
        "interpretation": {
            "valid_methods": sorted(VALID),
            "negative_controls": sorted(set(methods) - VALID),
            "gpu_scope": gpu["scope"],
            "novelty": "application and integration candidate; conditional Bernoulli law is established",
        },
    }
    (options.output / "phase11-summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output": str(options.output), "pass": True}))


if __name__ == "__main__":
    main()
