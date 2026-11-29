#!/usr/bin/env python3
"""Write a bounded structural inventory of an h5Seurat file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import h5py
import numpy as np


def json_value(value):
    """Convert small HDF5 attribute values to JSON-compatible values."""

    value = np.asarray(value)
    if value.size > 32:
        return {"dtype": str(value.dtype), "shape": list(value.shape)}
    output = value.tolist()
    if isinstance(output, bytes):
        return output.decode("utf-8", errors="replace")
    if isinstance(output, list):
        return [
            item.decode("utf-8", errors="replace") if isinstance(item, bytes) else item
            for item in output
        ]
    return output


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()

    nodes = []
    with h5py.File(options.input, "r") as handle:
        root_attributes = {
            key: json_value(value) for key, value in handle.attrs.items()
        }

        def visit(name, node):
            entry = {
                "path": "/" + name,
                "kind": "dataset" if isinstance(node, h5py.Dataset) else "group",
                "attributes": {
                    key: json_value(value) for key, value in node.attrs.items()
                },
            }
            if isinstance(node, h5py.Dataset):
                entry.update({
                    "shape": list(node.shape),
                    "dtype": str(node.dtype),
                    "compression": node.compression,
                    "chunks": list(node.chunks) if node.chunks else None,
                })
            nodes.append(entry)

        handle.visititems(visit)
    report = {
        "input": options.input.as_posix(),
        "bytes": options.input.stat().st_size,
        "root_attributes": root_attributes,
        "nodes": nodes,
    }
    options.output.parent.mkdir(parents=True, exist_ok=True)
    options.output.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(json.dumps({"nodes": len(nodes), "output": str(options.output)}))


if __name__ == "__main__":
    main()
