#!/usr/bin/env python3
"""Family-level BY FDR/power simulation using full NB score GPU losses."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--hypotheses", type=int, default=20)
    parser.add_argument("--null-fraction", type=float, default=0.8)
    parser.add_argument("--budget", type=int, default=999)
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument("--checkpoint", type=int, default=64)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    sys.path.insert(0, str(root / "scripts" / "phase5"))
    from cuperturbtest import (
        AnytimeBCState,
        by_rejections,
        full_score_philox_crt_streaming,
        full_score_philox_permutation,
        select_h_for_by_resolution,
    )
    from simulate_full_score import simulate_replicate

    h = select_h_for_by_resolution(
        options.hypotheses, options.alpha, options.budget
    )
    templates = {
        "low": {
            "scenario": "family_low", "scenario_index": "101", "mode": "low",
            "n_cells": "2000", "prevalence": "0.02", "donors": "8",
            "batch_confounding": "1", "dispersion": "0.5", "dropout": "0.2",
            "assignment_model": "uniform", "adjust_donor": "1", "adjust_batch": "1",
            "expected_null_valid": "1",
        },
        "high": {
            "scenario": "family_high", "scenario_index": "102", "mode": "high",
            "n_cells": "2000", "prevalence": "0.02", "donors": "8",
            "batch_confounding": "1", "dispersion": "0.5", "dropout": "0.2",
            "assignment_model": "correct", "adjust_donor": "1", "adjust_batch": "1",
            "expected_null_valid": "1",
        },
    }
    trial_rows = []
    started = perf_counter()
    for mode, template in templates.items():
        for trial in range(options.trials):
            rng = np.random.default_rng(20260905 + 10_007 * trial + (mode == "high"))
            is_null = rng.random(options.hypotheses) < options.null_fraction
            loss_matrix = np.empty((options.budget, options.hypotheses), dtype=np.uint8)
            fixed_p = np.empty(options.hypotheses, dtype=np.float64)
            for hypothesis in range(options.hypotheses):
                scenario = dict(template)
                scenario["log_effect"] = "0" if is_null[hypothesis] else "-0.5"
                replicate = trial * options.hypotheses + hypothesis
                a, w, D, observed, probabilities = simulate_replicate(scenario, replicate)
                seed = 0xF00D0000 + replicate
                if mode == "low":
                    result = full_score_philox_permutation(
                        a, w, D, observed, options.budget, seed,
                        stream_id=hypothesis, side_code=-1,
                        resample_chunk_size=64, gene_chunk_size=1,
                        return_loss_indicators=True,
                    )
                else:
                    result = full_score_philox_crt_streaming(
                        a, w, D, probabilities, observed, options.budget, seed,
                        stream_id=hypothesis, side_code=-1,
                        resample_chunk_size=256, gene_chunk_size=1,
                        cell_chunk_size=8192, return_loss_indicators=True,
                    )
                loss_matrix[:, hypothesis] = result.loss_indicators[:, 0]
                fixed_p[hypothesis] = result.p_values[0]

            fixed_rejected = by_rejections(fixed_p, options.alpha)
            state = AnytimeBCState.create(options.hypotheses, h, options.budget)
            generated = 0
            generated_pair_draws = 0
            while np.any(state.sampling_active):
                active = state.active_indices()
                step = min(options.checkpoint, options.budget - generated)
                state.update(active, loss_matrix[generated : generated + step, active])
                generated_pair_draws += step * active.size
                generated += step
                state.apply_by(options.alpha, generated)

            for method, rejected in (("fixed", fixed_rejected), ("avbc", state.rejected)):
                discoveries = int(np.sum(rejected))
                false_discoveries = int(np.sum(rejected & is_null))
                true_discoveries = int(np.sum(rejected & ~is_null))
                alternatives = int(np.sum(~is_null))
                trial_rows.append({
                    "mode": mode,
                    "trial": trial,
                    "method": method,
                    "h": h if method == "avbc" else "",
                    "nulls": int(np.sum(is_null)),
                    "alternatives": alternatives,
                    "discoveries": discoveries,
                    "false_discoveries": false_discoveries,
                    "true_discoveries": true_discoveries,
                    "fdp": false_discoveries / max(discoveries, 1),
                    "power": true_discoveries / max(alternatives, 1),
                    "generated_pair_draws": (
                        options.hypotheses * options.budget
                        if method == "fixed" else generated_pair_draws
                    ),
                })

    with (options.output / "family-trials.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(trial_rows[0]))
        writer.writeheader()
        writer.writerows(trial_rows)

    summaries = []
    gates = []
    for mode in templates:
        for method in ("fixed", "avbc"):
            selected = [
                row for row in trial_rows
                if row["mode"] == mode and row["method"] == method
            ]
            fdp = np.asarray([row["fdp"] for row in selected], dtype=np.float64)
            power = np.asarray([row["power"] for row in selected], dtype=np.float64)
            fdr = float(np.mean(fdp))
            fdr_se = float(np.std(fdp, ddof=1) / np.sqrt(len(fdp)))
            gate = fdr <= options.alpha + 4 * fdr_se
            gates.append(gate)
            summaries.append({
                "mode": mode,
                "method": method,
                "trials": len(selected),
                "hypotheses": options.hypotheses,
                "h": h if method == "avbc" else "",
                "empirical_fdr": fdr,
                "fdr_standard_error": fdr_se,
                "mean_power": float(np.mean(power)),
                "mean_discoveries": float(np.mean([row["discoveries"] for row in selected])),
                "mean_generated_pair_draws": float(np.mean([
                    row["generated_pair_draws"] for row in selected
                ])),
                "generated_fraction": float(np.mean([
                    row["generated_pair_draws"]
                    / (options.hypotheses * options.budget)
                    for row in selected
                ])),
                "fdr_gate": gate,
            })
    with (options.output / "family-summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    report = {
        "trials_per_mode": options.trials,
        "hypotheses": options.hypotheses,
        "null_fraction": options.null_fraction,
        "budget": options.budget,
        "alpha": options.alpha,
        "adaptive_h": h,
        "elapsed_seconds": perf_counter() - started,
        "pass": bool(all(gates)),
    }
    with (options.output / "family-run.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
