#!/usr/bin/env python3
"""Prespecified NB/covariate/assignment simulation through the full GPU score."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


def read_scenarios(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def logistic(value: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-value))


def fit_nb_null(y: np.ndarray, Z: np.ndarray, dispersion: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    beta = np.linalg.lstsq(Z, np.log(y + 0.5), rcond=None)[0]
    for _ in range(50):
        eta = np.clip(Z @ beta, -12, 12)
        mu = np.exp(eta)
        weights = mu / (1.0 + dispersion * mu)
        working = eta + (y - mu) / np.maximum(mu, 1e-12)
        normal = Z.T @ (weights[:, None] * Z) + np.eye(Z.shape[1]) * 1e-10
        update = np.linalg.solve(normal, Z.T @ (weights * working))
        if np.max(np.abs(update - beta)) < 1e-9:
            beta = update
            break
        beta = update
    mu = np.exp(np.clip(Z @ beta, -12, 12))
    weights = mu / (1.0 + dispersion * mu)
    a = (y - mu) / (1.0 + dispersion * mu)
    information = Z.T @ (weights[:, None] * Z) + np.eye(Z.shape[1]) * 1e-10
    cholesky = np.linalg.cholesky(information)
    D = np.linalg.solve(cholesky, (weights[:, None] * Z).T)
    return a[None, :], weights[None, :], D[None, :, :]


def sample_fixed(rng: np.random.Generator, weights: np.ndarray, count: int) -> np.ndarray:
    probabilities = weights / np.sum(weights)
    return np.sort(rng.choice(weights.size, count, replace=False, p=probabilities)).astype(np.int32)


def simulate_replicate(scenario: dict[str, str], replicate: int):
    scenario_index = int(scenario["scenario_index"])
    rng = np.random.default_rng(20260905 + scenario_index * 1_000_003 + replicate)
    n = int(scenario["n_cells"])
    prevalence = float(scenario["prevalence"])
    donors = int(scenario["donors"])
    confounding = float(scenario["batch_confounding"])
    dispersion = float(scenario["dispersion"])
    dropout = float(scenario["dropout"])
    effect = float(scenario["log_effect"])
    donor = rng.integers(0, donors, n) if donors > 1 else np.zeros(n, dtype=int)
    batch = ((donor % 2) ^ (rng.random(n) < 0.15)).astype(float) if donors > 1 else (
        rng.random(n) < 0.5
    ).astype(float)
    continuous = rng.normal(size=n)

    full_columns = [np.ones(n), continuous, batch]
    if donors > 1:
        full_columns.extend((donor == level).astype(float) for level in range(1, donors))
    Z_full = np.column_stack(full_columns)
    beta_full = np.zeros(Z_full.shape[1])
    beta_full[0] = np.log(2.0)
    beta_full[1] = 0.2
    confounding_direction = (
        -1.0
        if int(scenario["expected_null_valid"]) == 0 and effect == 0
        else 1.0
    )
    beta_full[2] = confounding_direction * 0.7 * confounding
    if donors > 1:
        beta_full[3:] = confounding_direction * np.linspace(-0.4, 0.4, donors - 1)

    fit_columns = [np.ones(n), continuous]
    if int(scenario["adjust_batch"]):
        fit_columns.append(batch)
    if donors > 1 and int(scenario["adjust_donor"]):
        fit_columns.extend((donor == level).astype(float) for level in range(1, donors))
    Z_fit = np.column_stack(fit_columns)

    assignment_logit = np.log(prevalence / (1.0 - prevalence))
    donor_shift = np.zeros(n)
    if donors > 1:
        donor_shift = np.linspace(-0.8, 0.8, donors)[donor]
    true_probability = logistic(
        assignment_logit + 1.5 * confounding * batch + confounding * donor_shift
    )
    mode = scenario["mode"]
    if mode == "low":
        treated = max(1, int(round(prevalence * n)))
        if scenario["assignment_model"] == "uniform":
            observed = sample_fixed(rng, np.ones(n), treated)
        elif scenario["assignment_model"] == "donor_fixed":
            pieces = []
            allocation = np.bincount(donor, minlength=donors) * prevalence
            counts = np.floor(allocation).astype(int)
            for index in np.argsort(allocation - counts)[::-1][: treated - np.sum(counts)]:
                counts[index] += 1
            for level, count in enumerate(counts):
                cells = np.flatnonzero(donor == level)
                bias = np.exp(2.0 * confounding * batch[cells] + donor_shift[cells])
                pieces.append(cells[sample_fixed(rng, bias, int(count))])
            observed = np.sort(np.concatenate(pieces)).astype(np.int32)
        else:
            raise ValueError("Unknown low-MOI assignment model")
        x = np.zeros(n)
        x[observed] = 1.0
        used_probability = None
    else:
        x = (rng.random(n) < true_probability).astype(float)
        if not np.any(x) or np.all(x):
            raise ValueError(f"Undefined Bernoulli comparison in {scenario['scenario']} "
                             f"replicate {replicate}: one observed arm is empty")
        observed = np.flatnonzero(x).astype(np.int32)
        if scenario["assignment_model"] == "correct":
            used_probability = true_probability
        elif scenario["assignment_model"] == "constant":
            used_probability = np.full(n, np.mean(true_probability))
        else:
            raise ValueError("Unknown high-MOI assignment model")

    mean = np.exp(np.clip(Z_full @ beta_full + effect * x, -10, 10))
    if dispersion > 0:
        size = 1.0 / dispersion
        y = rng.negative_binomial(size, size / (size + mean)).astype(float)
    else:
        y = rng.poisson(mean).astype(float)
    if dropout > 0:
        y[rng.random(n) < dropout] = 0.0
    a, w, D = fit_nb_null(y, Z_fit, dispersion)
    return a, w, D, observed, used_probability


def anytime_decision(State, losses: np.ndarray, h: int, alpha: float, checkpoint: int):
    state = State.create(1, h, losses.size)
    generated = 0
    while state.sampling_active[0]:
        step = min(checkpoint, losses.size - generated)
        state.update(np.asarray([0]), losses[generated : generated + step, None])
        generated += step
        state.apply_single_threshold(alpha)
    return bool(state.rejected[0]), float(state.p_values[0]), int(state.draws[0]), generated


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("scenarios", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budget", type=int, default=999)
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--checkpoint", type=int, default=64)
    parser.add_argument("--replicate-cap", type=int)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import (
        AnytimeBCState,
        full_score_philox_crt_streaming,
        full_score_philox_permutation,
    )

    scenarios = read_scenarios(options.scenarios)
    for index, scenario in enumerate(scenarios):
        scenario["scenario_index"] = str(index)
    result_rows = []
    started = perf_counter()
    for scenario in scenarios:
        repetitions = int(scenario["replicates"])
        if options.replicate_cap is not None:
            repetitions = min(repetitions, options.replicate_cap)
        for replicate in range(repetitions):
            a, w, D, observed, probabilities = simulate_replicate(scenario, replicate)
            seed = 0xC0DEC0DE + int(scenario["scenario_index"]) * 1_000_003 + replicate
            common = dict(
                B=options.budget,
                seed=seed,
                stream_id=int(scenario["scenario_index"]),
                side_code=-1,
                return_loss_indicators=True,
                resample_chunk_size=256 if scenario["mode"] == "high" else 64,
            )
            if scenario["mode"] == "low":
                result = full_score_philox_permutation(
                    a, w, D, observed, gene_chunk_size=1, **common
                )
            else:
                result = full_score_philox_crt_streaming(
                    a, w, D, probabilities, observed,
                    gene_chunk_size=1, cell_chunk_size=8192, **common
                )
            losses = result.loss_indicators[:, 0]
            fixed_p = float(result.p_values[0])
            row = {
                "scenario": scenario["scenario"],
                "mode": scenario["mode"],
                "replicate": replicate,
                "expected_null_valid": int(scenario["expected_null_valid"]),
                "log_effect": float(scenario["log_effect"]),
                "observed_treated": observed.size,
                "fixed_p_value": fixed_p,
                "fixed_rejected": fixed_p <= options.alpha,
                "backend_seconds": result.elapsed_seconds,
            }
            for h in (1, 4, 10):
                rejected, p_value, draws, generated = anytime_decision(
                    AnytimeBCState, losses, h, options.alpha, options.checkpoint
                )
                row.update({
                    f"avbc_h{h}_p_value": p_value,
                    f"avbc_h{h}_rejected": rejected,
                    f"avbc_h{h}_effective_draws": draws,
                    f"avbc_h{h}_generated_draws": generated,
                })
            result_rows.append(row)

    with (options.output / "simulation-replicates.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    summaries = []
    methods = ["fixed", "avbc_h1", "avbc_h4", "avbc_h10"]
    for scenario in scenarios:
        selected = [row for row in result_rows if row["scenario"] == scenario["scenario"]]
        for method in methods:
            rejections = np.asarray([row[f"{method}_rejected"] for row in selected], dtype=float)
            rate = float(np.mean(rejections))
            standard_error = float(np.sqrt(rate * (1 - rate) / len(selected)))
            generated = (
                options.budget if method == "fixed" else
                float(np.mean([row[f"{method}_generated_draws"] for row in selected]))
            )
            summaries.append({
                "scenario": scenario["scenario"],
                "mode": scenario["mode"],
                "method": method,
                "replicates": len(selected),
                "expected_null_valid": int(scenario["expected_null_valid"]),
                "log_effect": float(scenario["log_effect"]),
                "rejection_rate": rate,
                "standard_error": standard_error,
                "mean_generated_draws": generated,
                "generated_fraction": generated / options.budget,
            })
    with (options.output / "simulation-summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)

    valid_nulls = [
        row for row in summaries
        if row["expected_null_valid"] == 1 and row["log_effect"] == 0
    ]
    calibration_checks = [
        row["rejection_rate"] <= options.alpha + 4 * np.sqrt(
            options.alpha * (1 - options.alpha) / row["replicates"]
        )
        for row in valid_nulls
    ]
    report = {
        "budget": options.budget,
        "alpha": options.alpha,
        "checkpoint": options.checkpoint,
        "scenarios": len(scenarios),
        "replicates": len(result_rows),
        "elapsed_seconds": perf_counter() - started,
        "valid_null_method_checks": len(calibration_checks),
        "valid_null_calibration_pass": bool(all(calibration_checks)),
        "pass": bool(all(calibration_checks)),
    }
    with (options.output / "simulation-run.json").open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2)
        handle.write("\n")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
