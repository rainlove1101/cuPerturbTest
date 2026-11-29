#!/usr/bin/env python3
"""Create the compact Phase 11 evidence archive and checksum."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tarfile


ROOT = Path(__file__).resolve().parents[2]
OUTPUT = ROOT / "results" / "phase11-evidence.tar.gz"
INCLUDE = [
    "results/phase11/20260906T070053+0800-donor-conditional-simulation",
    "results/phase11/20260906T070108+0800-donor-conditional-families",
    "results/phase11/20260906T070132+0800-donor-gpu-equivalence",
    "results/phase11/20260906T065746+0800-schmidt-donor-formal",
    "results/phase11/20260906T064621+0800-schmidt-donor-pilot",
    "results/phase11/20260906T064859+0800-schmidt-controls-smoke",
    "results/phase11/20260906T065136+0800-schmidt-controls-smoke2",
    "results/phase11/20260906T065245+0800-schmidt-controls-smoke3",
    "results/phase11/20260906T065349+0800-schmidt-controls-smoke4",
    "results/phase11/20260906T065501+0800-schmidt-denominator-debug",
    "results/phase11/analysis",
    "results/phase11/gse190604-h5seurat-inventory.json",
    "results/phase11/schmidt-dataset-summary.csv",
    "results/phase11/schmidt-download-provenance.json",
    "docs/decisions/0010-donor-block-conditional-bernoulli.md",
    "docs/reports/phase11-donor-conditional-2026-09-06.md",
    "scripts/phase11",
    "scripts/data/fetch_remote_zip_member.py",
    "scripts/data/inspect_h5seurat.py",
    "scripts/data/prepare_schmidt.R",
    "python/cuperturbtest/conditional_bernoulli.py",
    "python/cuperturbtest/donor_inference.py",
    "tests/test_conditional_bernoulli.py",
]


def main():
    missing = [relative for relative in INCLUDE if not (ROOT / relative).exists()]
    if missing:
        raise FileNotFoundError("Missing Phase 11 evidence: " + ", ".join(missing))
    with tarfile.open(OUTPUT, "w:gz", compresslevel=9) as archive:
        for relative in INCLUDE:
            archive.add(ROOT / relative, arcname=relative, recursive=True)
    digest = hashlib.sha256(OUTPUT.read_bytes()).hexdigest()
    checksum = OUTPUT.with_suffix(OUTPUT.suffix + ".sha256")
    checksum.write_text(f"{digest}  {OUTPUT.name}\n", encoding="ascii")
    print({"archive": str(OUTPUT), "bytes": OUTPUT.stat().st_size, "sha256": digest})


if __name__ == "__main__":
    main()
