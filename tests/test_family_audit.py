import csv
import importlib.util
from pathlib import Path

import pytest

path = Path(__file__).resolve().parents[1] / "scripts/phase5/analyze_real_data.py"
spec = importlib.util.spec_from_file_location("real_data_analysis", path)
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


def write_rows(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def test_discovery_does_not_silently_intersect_families(tmp_path):
    official = tmp_path / "official.csv"
    gpu = tmp_path / "gpu.csv"
    write_rows(official, [dict(grna_target="g", response_id="y", pass_qc="TRUE", p_value=.1)])
    write_rows(gpu, [dict(grna_group="different", response_id="y", p_value=.1)])
    with pytest.raises(ValueError, match="silently intersected"):
        analysis.discovery_summary("test", official, gpu, tmp_path)


def test_duplicate_pair_keys_are_rejected(tmp_path):
    official = tmp_path / "official.csv"
    gpu = tmp_path / "gpu.csv"
    row = dict(grna_target="g", response_id="y", pass_qc="TRUE", p_value=.1)
    write_rows(official, [row, row])
    write_rows(gpu, [dict(grna_group="g", response_id="y", p_value=.1)])
    with pytest.raises(ValueError, match="Duplicate"):
        analysis.discovery_summary("test", official, gpu, tmp_path)


def test_anytime_mappings_are_explicitly_closed(tmp_path):
    import numpy as np
    source = path.parents[1] / "phase4/benchmark_anytime_batches.py"
    spec = importlib.util.spec_from_file_location("anytime_batches", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    data = tmp_path / "values.f64"
    np.ones(4).tofile(data)
    for _ in range(200):
        mapped = np.memmap(data, mode="r", dtype="<f8", shape=(4,))
        batch = {"a": mapped}
        module.close_mapped_batch(batch)
        assert mapped._mmap.closed
        assert not batch
