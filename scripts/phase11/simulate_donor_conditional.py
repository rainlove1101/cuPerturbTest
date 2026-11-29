#!/usr/bin/env python3
"""Calibration and power study for donor-block conditional Bernoulli CRT."""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np


SCENARIOS = {
    "donor_intercept_null": {"assignment_slope": 0.0, "effect": 0.0},
    "within_donor_null": {"assignment_slope": 1.0, "effect": 0.0},
    "within_donor_power": {"assignment_slope": 1.0, "effect": -0.5},
}
METHODS = (
    "oracle_bernoulli",
    "pooled_bernoulli",
    "donor_uniform",
    "donor_conditional",
    "donor_conditional_misspecified",
)


def expit(value):
    return 1.0 / (1.0 + np.exp(-value))


def left_tail_for_count_outcome(assignments, observed, outcome):
    """Order centered-count scores exactly, even when treated totals differ.

    With n cells, k treated cells and integer counts y, the score is
    U / sqrt(n*k*(n-k)), where U = n*sum(x*y) - k*sum(y).
    Squared signed scores can be compared by integer cross multiplication.
    """
    cells = outcome.size
    total = sum(map(int, outcome))
    if cells * total > np.iinfo(np.int64).max:
        raise OverflowError("Count sums exceed the reference simulator's int64 range")
    k = assignments.sum(axis=1, dtype=np.int64)
    k_obs = int(observed.sum())
    if np.any((k == 0) | (k == cells)) or k_obs in (0, cells):
        raise ValueError("The centered-count score requires two nonempty arms")
    num = cells * (assignments @ outcome) - k * total
    obs = cells * int(observed @ outcome) - k_obs * total
    if obs == 0:
        return num <= 0
    den = k * (cells - k)
    den_obs = k_obs * (cells - k_obs)
    # Fall back to Python integers before any squared product could overflow.
    limit = np.iinfo(np.int64).max
    bound = max(int(np.abs(num).max()), abs(obs)) ** 2
    if bound * max(int(den.max()), den_obs) > limit:
        num = num.astype(object)
        den = den.astype(object)
    lhs, rhs = num * num * den_obs, den * obs**2
    if obs > 0:
        return (num <= 0) | (lhs <= rhs)
    return (num < 0) & (lhs >= rhs)


def uniform_donor_samples(observed, donors, budget, rng):
    samples = np.zeros((budget, observed.size), dtype=np.uint8)
    for donor in np.unique(donors):
        selected = np.flatnonzero(donors == donor)
        total = int(np.sum(observed[selected]))
        if total == 0:
            continue
        if total == selected.size:
            samples[:, selected] = 1
            continue
        keys = rng.random((budget, selected.size))
        chosen = np.argpartition(keys, total - 1, axis=1)[:, :total]
        rows = np.arange(budget)[:, None]
        samples[rows, selected[chosen]] = 1
    return samples


def one_trial(task):
    scenario_name, trial, budget = task
    root = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(root / "python"))
    from cuperturbtest import sample_donor_block_conditional

    parameters = SCENARIOS[scenario_name]
    rng = np.random.default_rng(20260906 + 100_003 * trial
                                + 10_000_019 * list(SCENARIOS).index(scenario_name))
    donor_count, cells_per_donor = 8, 20
    donors = np.repeat(np.arange(donor_count), cells_per_donor)
    donor_axis = np.linspace(-1.0, 1.0, donor_count)
    z = rng.normal(size=donors.size)
    intercept = -1.8 + 0.75 * donor_axis[donors]
    assignment_slope = parameters["assignment_slope"]
    true_probability = expit(intercept + assignment_slope * z)
    observed = (rng.random(donors.size) < true_probability).astype(np.uint8)
    if np.sum(observed) in (0, observed.size):
        return one_trial((scenario_name, trial + 10_000_000, budget))

    log_mean = (
        2.0 - 0.8 * donor_axis[donors] - 0.8 * z
        + 0.25 * (z * z - 1.0) + parameters["effect"] * observed
    )
    mean = np.exp(log_mean)
    size = 2.0
    outcome = rng.negative_binomial(size, size / (size + mean)).astype(np.int64)

    method_samples = {
        "oracle_bernoulli": (
            rng.random((budget, donors.size)) < true_probability[None, :]
        ).astype(np.uint8),
        "pooled_bernoulli": (
            rng.random((budget, donors.size)) < np.mean(observed)
        ).astype(np.uint8),
        "donor_uniform": uniform_donor_samples(observed, donors, budget, rng),
    }
    within_donor_probability = expit(assignment_slope * z)
    method_samples["donor_conditional"], _ = sample_donor_block_conditional(
        within_donor_probability, donors, observed, budget, rng,
        proposal_batch_size=1024,
    )
    misspecified_probability = expit(0.5 * assignment_slope * z)
    method_samples["donor_conditional_misspecified"], _ = (
        sample_donor_block_conditional(
            misspecified_probability, donors, observed, budget, rng,
            proposal_batch_size=1024,
        )
    )

    rows = []
    donor_totals = np.asarray([
        np.sum(observed[donors == donor]) for donor in np.unique(donors)
    ])
    for method, samples in method_samples.items():
        losses = left_tail_for_count_outcome(samples, observed, outcome)
        p_value = (1 + int(np.count_nonzero(losses))) / (budget + 1)
        preserves_burdens = all(
            np.all(np.sum(samples[:, donors == donor], axis=1) == donor_totals[donor])
            for donor in np.unique(donors)
        ) if method.startswith("donor_") else False
        rows.append({
            "scenario": scenario_name,
            "trial": trial,
            "method": method,
            "null": parameters["effect"] == 0,
            "p_value": p_value,
            "reject_0_05": p_value <= 0.05,
            "observed_total": int(np.sum(observed)),
            "preserves_all_donor_burdens": preserves_burdens,
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--trials", type=int, default=1000)
    parser.add_argument("--budget", type=int, default=999)
    parser.add_argument("--workers", type=int, default=8)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    tasks = [
        (scenario, trial, options.budget)
        for scenario in SCENARIOS for trial in range(options.trials)
    ]
    started = perf_counter()
    with ProcessPoolExecutor(max_workers=options.workers) as executor:
        nested_rows = list(executor.map(one_trial, tasks, chunksize=4))
    rows = [row for group in nested_rows for row in group]
    with (options.output / "donor-conditional-trials.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summaries = []
    valid_gates = []
    burden_gates = []
    for scenario in SCENARIOS:
        for method in METHODS:
            selected = [
                row for row in rows
                if row["scenario"] == scenario and row["method"] == method
            ]
            rate = float(np.mean([row["reject_0_05"] for row in selected]))
            standard_error = float(np.sqrt(0.05 * 0.95 / len(selected)))
            is_null = bool(selected[0]["null"])
            oracle_valid = method == "oracle_bernoulli"
            conditional_valid = method == "donor_conditional"
            gate = (not is_null or not (oracle_valid or conditional_valid)
                    or rate <= 0.05 + 4 * standard_error)
            valid_gates.append(gate)
            if method.startswith("donor_"):
                burden_gate = all(row["preserves_all_donor_burdens"] for row in selected)
                burden_gates.append(burden_gate)
            summaries.append({
                "scenario": scenario,
                "method": method,
                "trials": len(selected),
                "rejection_rate": rate,
                "binomial_se_at_0_05": standard_error if is_null else "",
                "valid_null_gate": gate if is_null and (oracle_valid or conditional_valid) else "",
                "mean_observed_total": float(np.mean([
                    row["observed_total"] for row in selected
                ])),
            })
    with (options.output / "donor-conditional-summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    report = {
        "method": "donor-block conditional Bernoulli CRT reference",
        "scenarios": list(SCENARIOS),
        "methods": list(METHODS),
        "trials_per_scenario": options.trials,
        "budget": options.budget,
        "workers": options.workers,
        "elapsed_seconds": perf_counter() - started,
        "all_valid_null_gates_pass": bool(all(valid_gates)),
        "all_donor_burdens_preserved": bool(all(burden_gates)),
    }
    report["pass"] = report["all_valid_null_gates_pass"] and report[
        "all_donor_burdens_preserved"
    ]
    (options.output / "donor-conditional-run.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
