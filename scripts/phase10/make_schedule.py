"""Create a frozen, counterbalanced five-repeat Phase 10 run schedule."""
import csv
import random
from pathlib import Path

root = Path(__file__).resolve().parents[2]
output = root / "results/phase10/schedule.csv"
output.parent.mkdir(parents=True, exist_ok=True)
rng = random.Random(20260905)
conditions = [(dataset, B) for dataset in ("low", "high", "xie")
              for B in (5000, 25000, 50000)]
gpu_first = {}
for index, condition in enumerate(conditions):
    count = 2 if index % 2 == 0 else 3
    gpu_first[condition] = set(rng.sample(range(1, 6), count))

rows = []
position = 1
for repeat in range(1, 6):
    round_conditions = conditions.copy()
    rng.shuffle(round_conditions)
    for dataset, B in round_conditions:
        first = "gpu" if repeat in gpu_first[(dataset, B)] else "cpu"
        rows.append({"position": position, "dataset": dataset, "B": B,
                     "repeat": repeat, "first": first,
                     "second": "cpu" if first == "gpu" else "gpu"})
        position += 1

with output.open("w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
print(output)
