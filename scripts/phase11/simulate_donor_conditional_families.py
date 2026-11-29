#!/usr/bin/env python3
"""Family-level BY study for the donor-conditional reference CRT."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "scripts" / "phase11"))
from cuperturbtest import by_rejections
from simulate_donor_conditional import METHODS, one_trial


def one_family(task):
    family, hypotheses, null_fraction, budget, alpha = task
    rng = np.random.default_rng(0xD0A0_0000 + family)
    is_null = rng.random(hypotheses) < null_fraction
    p_values = {method: np.empty(hypotheses) for method in METHODS}
    for hypothesis in range(hypotheses):
        scenario = "within_donor_null" if is_null[hypothesis] else "within_donor_power"
        trial = family * hypotheses + hypothesis
        rows = one_trial((scenario, trial, budget))
        for row in rows:
            p_values[row["method"]][hypothesis] = row["p_value"]
    output = []
    for method in METHODS:
        rejected = by_rejections(p_values[method], alpha)
        discoveries = int(np.sum(rejected))
        false_discoveries = int(np.sum(rejected & is_null))
        true_discoveries = int(np.sum(rejected & ~is_null))
        alternatives = int(np.sum(~is_null))
        output.append({
            "family": family,
            "method": method,
            "nulls": int(np.sum(is_null)),
            "alternatives": alternatives,
            "discoveries": discoveries,
            "false_discoveries": false_discoveries,
            "true_discoveries": true_discoveries,
            "fdp": false_discoveries / max(discoveries, 1),
            "power": true_discoveries / max(alternatives, 1),
        })
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--families", type=int, default=500)
    parser.add_argument("--hypotheses", type=int, default=20)
    parser.add_argument("--null-fraction", type=float, default=0.8)
    parser.add_argument("--budget", type=int, default=999)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    tasks = [
        (family, options.hypotheses, options.null_fraction,
         options.budget, options.alpha)
        for family in range(options.families)
    ]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=options.workers) as executor:
        nested = list(executor.map(one_family, tasks, chunksize=1))
    rows = [row for family in nested for row in family]
    with (options.output / "donor-family-trials.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summaries = []
    valid_gates = []
    for method in METHODS:
        selected = [row for row in rows if row["method"] == method]
        fdp = np.asarray([row["fdp"] for row in selected])
        power = np.asarray([row["power"] for row in selected])
        fdr = float(np.mean(fdp))
        fdr_se = float(np.std(fdp, ddof=1) / np.sqrt(fdp.size))
        valid = method in ("oracle_bernoulli", "donor_conditional")
        gate = not valid or fdr <= options.alpha + 4 * fdr_se
        if valid:
            valid_gates.append(gate)
        summaries.append({
            "method": method,
            "families": options.families,
            "hypotheses": options.hypotheses,
            "empirical_fdr": fdr,
            "fdr_standard_error": fdr_se,
            "mean_power": float(np.mean(power)),
            "mean_discoveries": float(np.mean([
                row["discoveries"] for row in selected
            ])),
            "valid_fdr_gate": gate if valid else "",
        })
    with (options.output / "donor-family-summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    report = {
        "method": "BY on donor-block conditional Bernoulli CRT p-values",
        "families": options.families,
        "hypotheses": options.hypotheses,
        "null_fraction": options.null_fraction,
        "budget": options.budget,
        "alpha": options.alpha,
        "workers": options.workers,
        "elapsed_seconds": perf_counter() - started,
        "all_valid_fdr_gates_pass": bool(all(valid_gates)),
    }
    report["pass"] = report["all_valid_fdr_gates_pass"]
    (options.output / "donor-family-run.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
