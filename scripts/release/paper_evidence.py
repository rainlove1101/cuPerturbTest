"""Load corrected real-data evidence and check it against retained pair tables."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path


def load_real_data_evidence(root: Path) -> dict:
    directory = root / "results/phase6/analysis"
    report = json.loads((directory / "validation-summary.json").read_text(encoding="utf-8"))
    if report["status"] != "planned experiments complete; scientific limitations remain":
        raise ValueError("Require the completed, coordinate-corrected Phase 6 evidence")
    for mode in ("low", "high"):
        with (directory / f"{mode}-controls.csv").open(encoding="utf-8", newline="") as handle:
            rows = list(csv.DictReader(handle))
        for kind in ("negative_control", "positive_control"):
            selected = [row for row in rows if row["pair_type"] == kind]
            expected = report["controls"][mode][kind]
            if len(selected) != expected["pairs"]:
                raise ValueError(f"{mode}/{kind}: control family size differs from summary")
            for threshold, key in ((.01, "p_le_0_01"), (.05, "p_le_0_05"), (.1, "p_le_0_1")):
                rate = sum(float(row["p_value"]) <= threshold for row in selected) / len(selected)
                if not math.isclose(rate, expected[key], abs_tol=1e-12):
                    raise ValueError(f"{mode}/{kind}: {key} differs from pair table")
            for correction in ("bh", "by"):
                count = sum(float(row[f"{correction}_q_value"]) <= .1 for row in selected)
                if count != expected[f"{correction}_discoveries_q_0_1_joint_family"]:
                    raise ValueError(f"{mode}/{kind}: joint {correction} count differs")
    return report


def real_data_table(report: dict) -> list[dict]:
    rows = []
    for mode in ("low", "high", "xie"):
        discovery = report["discovery"][mode]
        row = {"mode": mode, "pairs": discovery["pairs"],
               "sceptre_gpu_spearman": discovery["spearman_p"],
               "official_bh_rejections": discovery["official_bh_discoveries_q_0_1"],
               "gpu_bh_rejections": discovery["gpu_bh_discoveries_q_0_1"],
               "bh_overlap": discovery["bh_overlap"],
               "bh_jaccard": discovery["bh_jaccard"]}
        # Xie is an agreement panel, not an additional constructed-control panel.
        for key in ("negative_pairs", "positive_pairs", "negative_p_le_0_05",
                    "positive_p_le_0_05", "negative_joint_bh_rejections",
                    "negative_joint_by_rejections", "adaptive_by_rejections",
                    "adaptive_max_resamples", "adaptive_generated_fraction"):
            row[key] = ""
        if mode in ("low", "high"):
            controls = report["controls"][mode]
            negative, positive = controls["negative_control"], controls["positive_control"]
            row.update(negative_pairs=negative["pairs"], positive_pairs=positive["pairs"],
                       negative_p_le_0_05=negative["p_le_0_05"],
                       positive_p_le_0_05=positive["p_le_0_05"],
                       negative_joint_bh_rejections=negative["bh_discoveries_q_0_1_joint_family"],
                       negative_joint_by_rejections=negative["by_discoveries_q_0_1_joint_family"],
                       adaptive_by_rejections=report["anytime"][mode]["rejections"],
                       adaptive_max_resamples=report["anytime"][mode]["max_resamples"],
                       adaptive_generated_fraction=report["anytime"][mode]["generated_draw_fraction"])
        rows.append(row)
    return rows
