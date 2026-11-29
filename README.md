# cuPerturbTest

cuPerturbTest performs full-score randomization tests for single-cell CRISPR screens. Its GPU backends evaluate a covariate-adjusted score for fixed-burden permutations, Bernoulli conditional randomization and donor-burden-conditioned assignments. R scripts connect the resampling code to SCEPTRE.

## Installation and verification

Use Python 3.10 or later on Linux with a compatible NVIDIA driver and CUDA toolkit. The tested environment used Python 3.12, CUDA 12.x and CuPy 14.2.0. From the repository root, in a virtual environment, run

~~~sh
python -m pip install -e '.[gpu,test]'
export RETICULATE_PYTHON="$(command -v python)"
python -m pytest -q tests
~~~

Some Linux distributions install CUDA headers in /usr/include. Set CUDA_PATH=/usr for that layout. The R workflows require Matrix, reticulate and the SCEPTRE revision pinned in config/versions.env. R 4.6.0 was used for the panel analyses. Check config/public_datasets.tsv for study accessions.

## Complete-process benchmark

The timing boundary begins with a prepared R object and ends after writing discovery results. The supplemental analysis inputs include the pre-QC pairs for each dataset. In the commands below INPUT is a prepared SCEPTRE input RDS, PAIRS is a CSV with grna_target and response_id, and MODE is low or high. Use a new output directory for each process.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONPATH="$PWD/python"
Rscript scripts/phase7/run_integrated.R "$INPUT" "$MODE" "$PAIRS" output_cpu cpu 5000 8
# For a high-MOI panel use batched guide fitting and four host workers.
CUPERTURBTEST_GUIDE_FIT_BACKEND=batched Rscript scripts/phase7/run_integrated.R "$INPUT" high "$PAIRS" output_gpu gpu 5000 4
# For a low-MOI panel use eight host workers.
Rscript scripts/phase7/run_integrated.R "$INPUT" low "$PAIRS" output_gpu_low gpu 5000 8
~~~

The four-donor adapter and analysis are in scripts/phase14. The two-donor screen in scripts/phase11/run_schmidt_donor_analysis.R applies its eligibility criteria in the same non-targeting cell coordinates used for inference. The supplementary example provides compact input for running the four-donor analysis without downloading the full study.

## Standard real-panel controls and adaptive discovery

From the repository root, run the following Linux command once for the Papalexi panel (MODE=low) and once for Gasperini (MODE=high). INPUT is the prepared R object and PAIRS is the corresponding low-pairs-2048.csv or high-pairs-2048.csv from the supplement. OUT must be a new directory. The study used the pinned SCEPTRE version and CuPy environment above.

~~~sh
bash scripts/reproduce_standard_panel.sh "$MODE" "$INPUT" "$PAIRS" "$OUT"
~~~

Each run assigns guides at threshold 1, applies SCEPTRE QC with a mitochondrial fraction ceiling of 0.1, and exports fitted score pieces separately for controls and discovery. For controls, the pinned SCEPTRE calibration routine requests 2,048 negative pairs with seed 20260905. The exporter retrieves passing positive and constructed negative pairs, resets the same seed and samples without replacement within either type that exceeds 2,048. R/calibration_cells.R defines the eligible-cell coordinates for low-MOI controls. The workflow joins the 5,000-draw integer counts to the selected keys and applies BH and BY to the joint positive and negative family. The adaptive discovery run uses h=1, a 1,024-draw checkpoint, BY at 0.10 and a maximum of 250,000 draws per pair. Inspect controls-adjusted.csv and anytime/pair-audit.csv in OUT. To recreate the archived candidate list, use Rscript scripts/phase6/make_real_pairs.R "$INPUT" "$MODE" 2048 candidate-pairs.csv.

## Numerical comparison and versions

Starting in v0.2.1, the GPU backend counts inclusive tails using the sum of observed and resampled score uncertainty radii. Each radius depends on the eligible-cell residual, mass and nuisance-projection scales, as well as the squared denominator for the particular assignment. Scores whose order cannot be resolved within these margins count in both inclusive tails. Fixed-budget counts and sequential loss indicators use the same comparison. A nearly singular denominator may make a comparison uninformative. Use the denominator diagnostics and the strict inference entry points. The optimized kernels accept at most 16 projection rows after categorical covariates have been expanded and reject larger designs.

Release v0.2.2 also orders the centered integer-count statistics in the secondary donor-law simulation by exact integer cross multiplication. Its GPU scoring and sampling code is identical to v0.2.1. The tag v0.2.0-benchmark identifies the original timing implementation. That release could split equal mathematical scores across CPU and GPU reduction orders. The accompanying study labels historical measurements separately from the v0.2.1 validation runs.

The standalone scalar R fixture in R/full_score_reference.R mirrors upstream numeric comparisons. Deployed panel analyses call the rounding-aware GPU backends. The v0.2.2 suite passed all 65 tests with CuPy 14.2.0 on an RTX 4090 (CUDA 12.x) and an RTX 5060 Ti (CUDA 13.x).

Release v0.2.3 checks that an observed assignment has positive support under the supplied Bernoulli probabilities. A treated cell with probability zero or an untreated cell with probability one raises an error before inference. Deterministic probabilities consistent with the data remain supported. The numerical score kernels and the integer reference from v0.2.2 are retained. The v0.2.3 suite passed 77 tests on each of the two GPUs with CuPy 14.2.0.


Release v0.2.4 validates the observed cell set before integer conversion, rejects repeated cells within a supplied synthetic draw, and checks donor labels for every eligible cell. Integer-valued numeric position vectors from R remain supported. The released numerical comparison rule is unchanged.

Release v0.2.5 applies explicit observed and null denominator checks to the dense operator reference. Any nonpositive or nonfinite denominator stops that reference run before counting tails, including an empty synthetic treatment set. The streaming, fused and grouped panel inference paths retain their v0.2.4 implementations. Keep the default nonpositive-denominator error enabled for statistical inference. Disabling it in a diagnostic run allows inspection of degenerate cases and does not validate p-values for affected genes.

Release v0.2.6 stops the standard simulation if the independent Bernoulli assignment leaves an observed arm empty. The exception identifies the design and replicate. This change affects the simulation driver. The statistical package's score and resampling implementations match v0.2.5.
