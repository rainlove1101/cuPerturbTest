#!/usr/bin/env python3
"""GSE129837 adapter: aligned 10x counts and author-annotated guide groups.

Thresholding follows the SCEPTRE manuscript Xie preprocessing: a guide is
present when its UMI count exceeds its mean among nonzero cells. Ambiguous
(duplicated) spacer annotations are excluded, never assigned arbitrarily.
"""
import csv
import gzip
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import h5py
import numpy as np
import openpyxl
from scipy import io, sparse


def main():
    raw = Path("data/raw/xie-2019")
    output = Path("data/processed/xie-2019-mosaic")
    output.mkdir(parents=True, exist_ok=True)
    sheet = openpyxl.load_workbook(raw / "all_oligos.xlsx", read_only=True, data_only=True).worksheets[0]
    entries = [(str(r[3]).upper(), str(r[5])) for r in sheet.iter_rows(min_row=2, values_only=True)]
    frequency = Counter(s for s, _ in entries)
    annotations = [(s, g) for s, g in entries if frequency[s] == 1 and g.startswith("chr")]
    guide_index = {s: i for i, (s, _) in enumerate(annotations)}
    groups = sorted({g for _, g in annotations})
    group_index = {g: i for i, g in enumerate(groups)}
    matrices, guide_matrices, cells, batches = [], [], [], []
    umi_totals = np.zeros(len(annotations), dtype=np.float64)
    nonzero_counts = np.zeros(len(annotations), dtype=np.int64)
    ids, names = None, None
    for path in sorted((raw / "extracted").glob("*.h5")):
        batch = re.search(r"Batch-(\d_\d)", path.name)[1]
        with h5py.File(path) as h5:
            block = h5[next(iter(h5.keys()))]
            current_ids = block["genes"][:].astype(str)
            current_names = block["gene_names"][:].astype(str)
            if ids is None:
                ids, names = current_ids, current_names
            else:
                assert np.array_equal(ids, current_ids)
            barcodes = block["barcodes"][:].astype(str)
            expression = sparse.csc_matrix((block["data"][:], block["indices"][:],
                                             block["indptr"][:]), shape=block["shape"][:])
        guide_file, = (raw / "extracted").glob(f"*Batch_{batch}_sgRNA_UMI.txt.gz")
        lookup = {barcode.removesuffix("-1"): i for i, barcode in enumerate(barcodes)}
        i, j, values = [], [], []
        seen = set()
        with gzip.open(guide_file, "rt") as handle:
            for line in handle:
                parts = line.rstrip().split("\t")
                barcode = parts[0]
                assert barcode not in seen
                seen.add(barcode)
                seqs, counts = parts[3].split(";"), parts[5].split(";")
                assert len(seqs) == len(counts)
                for seq, count in zip(seqs, counts):
                    if seq.upper() in guide_index:
                        guide = guide_index[seq.upper()]
                        count = int(count)
                        umi_totals[guide] += count
                        nonzero_counts[guide] += count > 0
                        if barcode in lookup:
                            i.append(guide); j.append(lookup[barcode]); values.append(count)
        guide_matrix = sparse.csc_matrix((values, (i, j)), shape=(len(annotations), len(barcodes)))
        keep = np.asarray(guide_matrix.sum(axis=0)).ravel() > 0
        matrices.append(expression[:, keep])
        guide_matrices.append(guide_matrix[:, keep])
        cells.extend(f"{b}_{batch}" for b in barcodes[keep])
        batches.extend([batch] * int(keep.sum()))
        print(batch, "RNA cells", len(barcodes), "aligned guide cells", int(keep.sum()), flush=True)
    response = sparse.hstack(matrices, format="csc")
    del matrices
    guides = sparse.hstack(guide_matrices, format="csr")
    del guide_matrices
    for row in range(guides.shape[0]):
        start, stop = guides.indptr[row:row+2]
        values = guides.data[start:stop]
        if values.size:
            guides.data[start:stop] = values > umi_totals[row] / nonzero_counts[row]
    guides.eliminate_zeros()
    aggregator = sparse.csr_matrix((np.ones(len(annotations)),
                                   ([group_index[g] for _, g in annotations], np.arange(len(annotations)))),
                                  shape=(len(groups), len(annotations)))
    grouped = (aggregator @ guides).tocsc()
    grouped.data[:] = 1
    keep = np.asarray(response.sum(axis=1)).ravel() > 0
    response, ids, names = response[keep], ids[keep], names[keep]
    assert len(set(cells)) == len(cells)
    io.mmwrite(output / "response.mtx", response, field="integer")
    io.mmwrite(output / "grna.mtx", grouped, field="integer")
    for filename, header, rows in [
        ("genes.csv", ["response_id", "response_name"], zip(ids, names)),
        ("cells.csv", ["cell_id", "batch"], zip(cells, batches)),
        ("groups.csv", ["grna_id", "grna_target"], zip(groups, groups)),
        ("guide-annotations.csv", ["spacer", "hg38_region"], annotations),
    ]:
        with (output / filename).open("w", newline="") as handle:
            writer = csv.writer(handle); writer.writerow(header); writer.writerows(rows)
    files = [raw / "GSE129837-geo_RAW.tar", raw / "all_oligos.xlsx"]
    hashes = {}
    for path in files:
        with path.open("rb") as handle:
            hashes[path.name] = hashlib.file_digest(handle, "sha256").hexdigest()
    report = dict(accession="GSE129837", cells=len(cells), genes=len(ids), groups=len(groups),
                  source_sha256=hashes, annotation_rows=len(entries), unambiguous_guides=len(annotations),
                  assignment="UMI > guide nonzero mean, then any guide in hg38 region",
                  negative_controls="No experimentally annotated non-targeting guides; not fabricated",
                  preprocessing_scope="all aligned expressed genes; not restricted to protein-coding")
    (output / "provenance.json").write_text(json.dumps(report, indent=2)+"\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
