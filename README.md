# cuPerturbTest

cuPerturbTest computes Monte Carlo tail counts for single-cell CRISPR association tests using NumPy, CuPy and an optional SCEPTRE R workflow. The fixed-size permutation, Bernoulli CRT and donor-burden-conditioned routes use the complete nuisance-projected score. The Python test suite includes small synthetic inputs. Public dataset accessions and upstream software revisions are in config.

This revision preserves the original timing implementation. Its floating-point comparison can split mathematically tied scores. Use the corrected release for inference.

## Native installation

Use Python 3.10 or later on Linux with a CUDA-compatible NVIDIA driver and a matching CuPy wheel. For the tested CUDA 12 setup, install in a dedicated virtual environment.

```sh
python -m pip install -e . pytest cupy-cuda12x==14.2.0
python -m pytest -q tests
```

On Ubuntu installations that keep toolkit headers in /usr/include, set CUDA_PATH=/usr. R workflows require Matrix, reticulate and the SCEPTRE revision in config/versions.env. Point RETICULATE_PYTHON at the same environment. The four-donor analysis scripts are under scripts/phase14. The corrected negative-control screen for the two-donor data is in scripts/phase11/run_schmidt_donor_analysis.R.

