#!/usr/bin/env python3
"""Build a compact four-donor GSE314342 validation panel from raw 10x H5 files.

The public processed H5AD files use a per-guide mixture model.  This adapter is
deliberately conservative and reproducible from the GEO matrices alone: a cell
is assigned only when exactly one non-ProbeNTC guide has at least three UMIs.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import urllib.request

import h5py
import numpy as np
import pandas as pd


FILES = (
    ("GSM9393828_CD4i_R1L01_D1_Stim8hr_sample_filtered_feature_bc_matrix.h5", "D1", "CE0008162", "R1L01", 670268411),
    ("GSM9393828_CD4i_R1L01_D2_Stim8hr_sample_filtered_feature_bc_matrix.h5", "D2", "CE0010866", "R1L01", 737339335),
    ("GSM9393851_CD4i_R2L01_D3_Stim8hr_sample_filtered_feature_bc_matrix.h5", "D3", "CE0008678", "R2L01", 584005169),
    ("GSM9393851_CD4i_R2L01_D4_Stim8hr_sample_filtered_feature_bc_matrix.h5", "D4", "CE0006864", "R2L01", 557744550),
)

METADATA_URL = (
    "https://raw.githubusercontent.com/emdann/GWT_perturbseq_analysis_2025/"
    "master/metadata/suppl_tables/sgrna_library_metadata.suppl_table.csv"
)
DE_URL = (
    "https://raw.githubusercontent.com/emdann/GWT_perturbseq_analysis_2025/"
    "master/metadata/suppl_tables/DE_stats.suppl_table.csv"
)


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def download_if_needed(url: str, path: Path) -> None:
    if path.exists():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url) as response, path.open("wb") as handle:
        while True:
            block = response.read(1024**2)
            if not block:
                break
            handle.write(block)


def decode(dataset) -> np.ndarray:
    return dataset[:].astype("U")


def validate_feature_layout(matrix) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    feature_type = decode(matrix["features/feature_type"])
    names = decode(matrix["features/name"])
    guide_rows = np.flatnonzero(feature_type == "CRISPR Guide Capture")
    gene_rows = np.flatnonzero(feature_type == "Gene Expression")
    if not np.array_equal(gene_rows, np.arange(gene_rows.size)):
        raise ValueError("Expected gene-expression features to precede guide features")
    if not np.array_equal(guide_rows, np.arange(gene_rows.size, names.size)):
        raise ValueError("Expected a contiguous CRISPR-guide feature block")
    return names[guide_rows], names[gene_rows], decode(matrix["features/id"])[gene_rows]


def is_false_flag(values: pd.Series) -> np.ndarray:
    return values.fillna(False).astype(str).str.lower().isin(("false", "0", "nan", "")).to_numpy()


def first_pass(path: Path, valid_guides: set[str], donor_index: int, chunk_cells: int):
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        guide_names, gene_names, gene_ids = validate_feature_layout(matrix)
        n_genes = gene_names.size
        n_cells = int(matrix["shape"][1])
        barcodes = decode(matrix["barcodes"])
        indptr = matrix["indptr"][:]
        data_ds = matrix["data"]
        indices_ds = matrix["indices"]

        eligible = np.array([
            (not name.startswith("ProbeNTC-"))
            and (name.startswith("NTC-") or name in valid_guides)
            for name in guide_names
        ])
        assignment = np.full(n_cells, -1, dtype=np.int32)
        assignment_status = np.zeros(n_cells, dtype=np.uint8)  # 0 none, 1 single, 2 multi
        top_umi = np.zeros(n_cells, dtype=np.int32)
        total_counts = np.zeros(n_cells, dtype=np.int64)
        detected_genes = np.zeros(n_cells, dtype=np.int32)
        mt_counts = np.zeros(n_cells, dtype=np.int64)
        gene_sum = np.zeros(gene_names.size, dtype=np.int64)
        gene_nonzero = np.zeros(gene_names.size, dtype=np.int64)
        mt_gene = np.char.startswith(gene_names, "MT-")

        for start in range(0, n_cells, chunk_cells):
            end = min(start + chunk_cells, n_cells)
            lo, hi = int(indptr[start]), int(indptr[end])
            idx = indices_ds[lo:hi]
            val = data_ds[lo:hi]
            expr = idx < n_genes
            expr_idx = idx[expr]
            expr_val = val[expr]
            gene_sum += np.bincount(expr_idx, weights=expr_val, minlength=gene_names.size).astype(np.int64)
            gene_nonzero += np.bincount(expr_idx, minlength=gene_names.size).astype(np.int64)
            local_ptr = indptr[start:end + 1] - lo
            for local_cell in range(end - start):
                a, b = int(local_ptr[local_cell]), int(local_ptr[local_cell + 1])
                cell_idx = idx[a:b]
                cell_val = val[a:b]
                split = int(np.searchsorted(cell_idx, n_genes))
                gx = cell_idx[:split]
                gv = cell_val[:split]
                absolute_cell = start + local_cell
                total_counts[absolute_cell] = int(gv.sum(dtype=np.int64))
                detected_genes[absolute_cell] = gx.size
                if gx.size:
                    mt_counts[absolute_cell] = int(gv[mt_gene[gx]].sum(dtype=np.int64))
                gr = cell_idx[split:] - n_genes
                grv = cell_val[split:]
                passing = eligible[gr] & (grv >= 3)
                n_passing = int(passing.sum())
                if n_passing == 1:
                    selected = int(gr[np.flatnonzero(passing)[0]])
                    assignment[absolute_cell] = selected
                    assignment_status[absolute_cell] = 1
                    top_umi[absolute_cell] = int(grv[np.flatnonzero(passing)[0]])
                elif n_passing > 1:
                    assignment_status[absolute_cell] = 2
                    top_umi[absolute_cell] = int(grv[passing].max())
            print(f"{path.name}: cells {end}/{n_cells}", flush=True)

    return {
        "donor_index": np.full(n_cells, donor_index, dtype=np.int8),
        "barcodes": barcodes,
        "assignment": assignment,
        "assignment_status": assignment_status,
        "top_umi": top_umi,
        "total_counts": total_counts,
        "detected_genes": detected_genes,
        "mt_counts": mt_counts,
        "guide_names": guide_names,
        "gene_names": gene_names,
        "gene_ids": gene_ids,
        "gene_sum": gene_sum,
        "gene_nonzero": gene_nonzero,
    }


def extract_counts(path: Path, wanted_local_cells: np.ndarray, response_names: list[str], chunk_cells: int) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        matrix = handle["matrix"]
        guide_names, gene_names, _ = validate_feature_layout(matrix)
        row_for_name = {name: i for i, name in enumerate(gene_names)}
        missing = sorted(set(response_names) - set(row_for_name))
        if missing:
            raise ValueError(f"Response genes absent from {path.name}: {missing[:5]}")
        feature_to_response = np.full(int(matrix["shape"][0]), -1, dtype=np.int32)
        for response_index, name in enumerate(response_names):
            feature_to_response[row_for_name[name]] = response_index
        output = np.zeros((len(response_names), wanted_local_cells.size), dtype=np.int32)
        output_column = {int(cell): i for i, cell in enumerate(wanted_local_cells)}
        indptr = matrix["indptr"][:]
        data_ds = matrix["data"]
        indices_ds = matrix["indices"]
        n_cells = int(matrix["shape"][1])
        for start in range(0, n_cells, chunk_cells):
            end = min(start + chunk_cells, n_cells)
            selected = wanted_local_cells[(wanted_local_cells >= start) & (wanted_local_cells < end)]
            if not selected.size:
                continue
            lo, hi = int(indptr[start]), int(indptr[end])
            idx = indices_ds[lo:hi]
            val = data_ds[lo:hi]
            local_ptr = indptr[start:end + 1] - lo
            for cell in selected:
                local = int(cell - start)
                a, b = int(local_ptr[local]), int(local_ptr[local + 1])
                response_index = feature_to_response[idx[a:b]]
                keep = response_index >= 0
                output[response_index[keep], output_column[int(cell)]] = val[a:b][keep]
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--positive-targets", type=int, default=64)
    parser.add_argument("--negative-groups", type=int, default=32)
    parser.add_argument("--responses-per-negative", type=int, default=4)
    parser.add_argument("--chunk-cells", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=20260906)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=False)
    provenance = args.output_dir / "provenance"
    provenance.mkdir()
    guide_metadata_path = provenance / "sgrna_library_metadata.suppl_table.csv"
    de_path = provenance / "DE_stats.suppl_table.csv"
    download_if_needed(METADATA_URL, guide_metadata_path)
    download_if_needed(DE_URL, de_path)

    guide_metadata = pd.read_csv(guide_metadata_path, low_memory=False)
    valid_metadata = guide_metadata[is_false_flag(guide_metadata["flag"])].copy()
    valid_metadata = valid_metadata[valid_metadata["target_gene_name"].notna()]
    guide_to_target = dict(zip(valid_metadata["sgRNA"], valid_metadata["target_gene_name"]))
    valid_guides = set(guide_to_target)

    passes = []
    file_records = []
    for donor_index, (filename, label, donor, lane, expected_size) in enumerate(FILES):
        path = args.input_dir / filename
        if path.stat().st_size != expected_size:
            raise ValueError(f"Unexpected size for {path}: {path.stat().st_size} != {expected_size}")
        result = first_pass(path, valid_guides, donor_index, args.chunk_cells)
        if passes:
            if not np.array_equal(result["guide_names"], passes[0]["guide_names"]):
                raise ValueError("Guide feature order differs across donor files")
            if set(result["gene_names"]) != set(passes[0]["gene_names"]):
                raise ValueError("Gene feature names differ across donor files")
        passes.append(result)
        file_records.append({
            "filename": filename, "label": label, "donor_id": donor, "lane": lane,
            "bytes": path.stat().st_size, "md5": md5(path), "cells": len(result["barcodes"]),
        })

    guide_names = passes[0]["guide_names"]
    assigned_guide = np.concatenate([
        np.where(x["assignment"] >= 0, guide_names[np.maximum(x["assignment"], 0)], "") for x in passes
    ])
    status = np.concatenate([x["assignment_status"] for x in passes])
    donor_index = np.concatenate([x["donor_index"] for x in passes])
    total_counts = np.concatenate([x["total_counts"] for x in passes])
    detected_genes = np.concatenate([x["detected_genes"] for x in passes])
    mt_counts = np.concatenate([x["mt_counts"] for x in passes])
    top_umi = np.concatenate([x["top_umi"] for x in passes])
    pct_mt = mt_counts / np.maximum(total_counts, 1)
    assigned_target = np.array([
        "NTC" if name.startswith("NTC-") else guide_to_target.get(name, "")
        for name in assigned_guide
    ])
    qc = (
        (status == 1) & (total_counts >= 1000) & (detected_genes >= 500)
        & (pct_mt <= 0.15) & (assigned_target != "")
    )

    donor_labels = np.array([x[1] for x in FILES])[donor_index]
    donor_ids = np.array([x[2] for x in FILES])[donor_index]
    lanes = np.array([x[3] for x in FILES])[donor_index]
    guide_counts = pd.crosstab(assigned_target[qc], donor_labels[qc])

    de = pd.read_csv(de_path, low_memory=False)
    candidates = de[
        (de["culture_condition"] == "Stim8hr")
        & (~de["low_target_gex"].fillna(True).astype(bool))
        & (de["n_guides"].fillna(0) >= 2)
        & de["target_baseMean"].notna()
    ].copy()
    available_genes = set(passes[0]["gene_names"])
    candidates = candidates[candidates["target_contrast_gene_name"].isin(available_genes)]
    candidates = candidates[candidates["target_contrast_gene_name"].isin(guide_counts.index)]
    candidates["minimum_donor_cells"] = candidates["target_contrast_gene_name"].map(
        guide_counts.min(axis=1)
    )
    candidates = candidates[candidates["minimum_donor_cells"] >= 2]
    candidates = candidates.sort_values(
        ["target_baseMean", "target_contrast_gene_name"], ascending=[False, True]
    )
    positive_targets = candidates["target_contrast_gene_name"].drop_duplicates().head(args.positive_targets).tolist()
    if len(positive_targets) != args.positive_targets:
        raise ValueError(f"Only {len(positive_targets)} eligible positive targets")

    ntc_mask = qc & (assigned_target == "NTC")
    ntc_counts = pd.crosstab(assigned_guide[ntc_mask], donor_labels[ntc_mask])
    for donor in np.array([x[1] for x in FILES]):
        if donor not in ntc_counts.columns:
            ntc_counts[donor] = 0
    ntc_counts["minimum"] = ntc_counts[[x[1] for x in FILES]].min(axis=1)
    ntc_counts["total"] = ntc_counts[[x[1] for x in FILES]].sum(axis=1)
    ntc_counts = ntc_counts.sort_values(["minimum", "total"], ascending=False)
    negative_groups = ntc_counts[ntc_counts["minimum"] >= 1].head(args.negative_groups).index.tolist()
    if len(negative_groups) != args.negative_groups:
        raise ValueError(f"Only {len(negative_groups)} eligible NTC guide groups")

    canonical_genes = passes[0]["gene_names"]
    total_gene_sum = np.zeros(canonical_genes.size, dtype=np.int64)
    total_gene_nonzero = np.zeros(canonical_genes.size, dtype=np.int64)
    canonical_index = {name: i for i, name in enumerate(canonical_genes)}
    for result in passes:
        reorder = np.array([canonical_index[name] for name in result["gene_names"]])
        total_gene_sum[reorder] += result["gene_sum"]
        total_gene_nonzero[reorder] += result["gene_nonzero"]
    negative_candidates = [
        name for _, name in sorted(zip(total_gene_sum, canonical_genes), reverse=True)
        if name not in positive_targets and not name.startswith("MT-")
        and total_gene_nonzero[canonical_index[name]] >= 10000
    ][:2000]
    needed_negative = args.negative_groups * args.responses_per_negative
    rng = np.random.default_rng(args.seed)
    negative_responses = rng.choice(negative_candidates, size=needed_negative, replace=False).tolist()
    negative_pairs = []
    cursor = 0
    for group in negative_groups:
        for _ in range(args.responses_per_negative):
            negative_pairs.append((group, negative_responses[cursor]))
            cursor += 1

    keep_cell = qc & ((assigned_target == "NTC") | np.isin(assigned_target, positive_targets))
    counts_by_donor = []
    selected_local_by_donor = []
    offsets = np.cumsum([0] + [len(x["barcodes"]) for x in passes])
    response_names = positive_targets + negative_responses
    for i, (filename, *_rest) in enumerate(FILES):
        local = np.flatnonzero(keep_cell[offsets[i]:offsets[i + 1]])
        selected_local_by_donor.append(local)
        counts_by_donor.append(extract_counts(args.input_dir / filename, local, response_names, args.chunk_cells))
        print(f"extracted {len(local)} cells from {filename}", flush=True)
    counts = np.concatenate(counts_by_donor, axis=1)
    selected_global = np.concatenate([offsets[i] + x for i, x in enumerate(selected_local_by_donor)])
    np.save(args.output_dir / "response-counts.npy", counts, allow_pickle=False)

    barcodes = np.concatenate([x["barcodes"] for x in passes])
    cell_frame = pd.DataFrame({
        "cell_id": [f"{donor_labels[i]}:{barcodes[i]}" for i in selected_global],
        "donor_label": donor_labels[selected_global],
        "donor_id": donor_ids[selected_global],
        "lane": lanes[selected_global],
        "assigned_guide": assigned_guide[selected_global],
        "assigned_target": assigned_target[selected_global],
        "guide_type": np.where(assigned_target[selected_global] == "NTC", "non-targeting", "targeting"),
        "top_guide_umi": top_umi[selected_global],
        "total_counts": total_counts[selected_global],
        "detected_genes": detected_genes[selected_global],
        "pct_mt": pct_mt[selected_global],
    })
    cell_frame.to_csv(args.output_dir / "cells.csv.gz", index=False)
    pd.DataFrame({"response_index": np.arange(len(response_names)), "response_id": response_names}).to_csv(
        args.output_dir / "responses.csv", index=False
    )
    pd.DataFrame({"grna_group": positive_targets, "response_id": positive_targets, "pair_type": "positive_control"}).to_csv(
        args.output_dir / "positive-pairs.csv", index=False
    )
    pd.DataFrame(negative_pairs, columns=("grna_group", "response_id")).assign(pair_type="negative_control").to_csv(
        args.output_dir / "negative-pairs.csv", index=False
    )
    donor_burdens = pd.crosstab(
        [cell_frame["assigned_target"], cell_frame["assigned_guide"]], cell_frame["donor_label"]
    )
    donor_burdens.to_csv(args.output_dir / "assignment-burdens.csv")
    candidates.head(args.positive_targets).to_csv(args.output_dir / "positive-selection.csv", index=False)
    ntc_counts.loc[negative_groups].to_csv(args.output_dir / "negative-group-selection.csv")

    report = {
        "complete": True,
        "accession": "GSE314342",
        "condition": "Stim8hr",
        "biological_donors": len(FILES),
        "input_cells": int(sum(len(x["barcodes"]) for x in passes)),
        "single_guide_cells": int((status == 1).sum()),
        "multi_guide_cells": int((status == 2).sum()),
        "qc_single_guide_cells": int(qc.sum()),
        "retained_panel_cells": int(keep_cell.sum()),
        "retained_ntc_cells": int(ntc_mask.sum()),
        "positive_pairs": len(positive_targets),
        "negative_pairs": len(negative_pairs),
        "guide_assignment": "exactly one non-ProbeNTC guide with >=3 UMI; flagged targeting guides excluded",
        "cell_qc": "total_counts>=1000, detected_genes>=500, pct_mt<=0.15",
        "positive_selection": "top baseline expression among Stim8hr measured two-guide targets with >=2 retained cells per donor; no effect-size/significance filter",
        "files": file_records,
        "metadata_sources": {"guide_library": METADATA_URL, "de_statistics": DE_URL},
        "metadata_md5": {"guide_library": md5(guide_metadata_path), "de_statistics": md5(de_path)},
        "counts_shape": list(counts.shape),
    }
    (args.output_dir / "build-summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
