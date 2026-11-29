"""Publication regression: superseded control summaries must never be published."""

import importlib.util
import json
from pathlib import Path

import pytest


source = Path(__file__).resolve().parents[1] / "scripts/release/paper_evidence.py"
spec = importlib.util.spec_from_file_location("paper_evidence", source)
evidence = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evidence)


def test_incomplete_evidence_is_rejected_before_publication(tmp_path):
    directory = tmp_path / "results/phase6/analysis"
    directory.mkdir(parents=True)
    (directory / "validation-summary.json").write_text(json.dumps({"status": "partial"}))
    with pytest.raises(ValueError, match="coordinate-corrected"):
        evidence.load_real_data_evidence(tmp_path)


def test_claimed_calibration_must_agree_with_retained_pairs(tmp_path):
    directory = tmp_path / "results/phase6/analysis"
    directory.mkdir(parents=True)
    report = {"status": "planned experiments complete; scientific limitations remain",
              "controls": {"low": {"negative_control": {
                  "pairs": 2, "p_le_0_01": 0.0, "p_le_0_05": 0.0}}}}
    (directory / "validation-summary.json").write_text(json.dumps(report))
    (directory / "low-controls.csv").write_text(
        "pair_type,p_value,bh_q_value,by_q_value\n"
        "negative_control,0.04,0.08,0.16\nnegative_control,0.5,0.5,1.0\n")
    with pytest.raises(ValueError, match="p_le_0_05 differs from pair table"):
        evidence.load_real_data_evidence(tmp_path)
