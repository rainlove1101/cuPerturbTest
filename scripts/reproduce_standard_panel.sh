#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 4 || ( $1 != low && $1 != high ) ]]; then
    echo "Usage: bash scripts/reproduce_standard_panel.sh low|high prepared.rds pairs.csv new-output-directory" >&2
    exit 2
fi
mode=$1
input=$(realpath "$2")
pairs=$(realpath "$3")
output=$(realpath -m "$4")
mkdir -p "$(dirname "$output")"
mkdir "$output"
cd "$(dirname "$0")/.."
python_bin=${RETICULATE_PYTHON:-python}
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for scope in controls discovery; do
    Rscript scripts/phase3/export_sceptre_backend_batches.R "$input" "$mode" "$pairs" "$output/$scope-export" "$scope" 2048 16
done
"$python_bin" scripts/phase3/benchmark_backend_batches.py "$output/controls-export" "$output/controls" --budgets 5000 --low-resample-chunk 4096 --high-resample-chunk 65536
Rscript scripts/phase6/adjust_controls.R "$output/controls-export/control-pairs.csv" "$output/controls/pair-results-b5000.csv" "$output/controls-adjusted.csv"
"$python_bin" scripts/phase4/benchmark_anytime_batches.py "$output/discovery-export" "$output/anytime" --max-resamples 250000 --checkpoint 1024 --h 1
