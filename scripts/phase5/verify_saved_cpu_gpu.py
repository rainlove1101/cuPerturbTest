#!/usr/bin/env python3
"""Compare saved OpenMP per-batch counts with a saved GPU batch benchmark."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def read_rows(path: Path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("cpu_dir", type=Path)
    parser.add_argument("gpu_dir", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--budgets", type=int, nargs="+", required=True)
    parser.add_argument("--threads", type=int, default=24)
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    records = []
    for B in options.budgets:
        gpu_rows = read_rows(options.gpu_dir / f"pair-results-b{B}.csv")
        by_batch: dict[str, list[dict[str, str]]] = {}
        for row in gpu_rows:
            by_batch.setdefault(row["batch"], []).append(row)
        for batch, batch_gpu in by_batch.items():
            cpu_rows = read_rows(options.cpu_dir / f"cpu-b{B}-{batch}-t{options.threads}.csv")
            if len(cpu_rows) != len(batch_gpu):
                raise RuntimeError(f"Pair count mismatch for B={B}, {batch}")
            for cpu, gpu in zip(cpu_rows, batch_gpu):
                records.append({
                    "B": B,
                    "batch": batch,
                    "gene_index": cpu["gene_index"],
                    "cpu_count": cpu["exceedance_count"],
                    "gpu_count": gpu["exceedance_count"],
                    "difference": int(cpu["exceedance_count"]) - int(gpu["exceedance_count"]),
                })
    with (options.output / "saved-equivalence.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    maximum = max(abs(row["difference"]) for row in records)
    report = {
        "cpu_dir": str(options.cpu_dir),
        "gpu_dir": str(options.gpu_dir),
        "budgets": options.budgets,
        "comparisons": len(records),
        "maximum_count_difference": maximum,
        "pass": maximum == 0,
    }
    (options.output / "saved-equivalence.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
