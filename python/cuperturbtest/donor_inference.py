"""In-process real-data bridge for donor-conditional full-score inference."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from .conditional_bernoulli import sample_donor_block_conditional_indices
from .inmemory import pack_pieces


class DonorConditionalInference:
    """Reuse each response fit across global and donor-conditional null laws."""

    def __init__(
        self,
        resamples,
        seed=20260906,
        side_code=-1,
        donor_backend="gpu",
        assignment_memory_budget_bytes=64 * 1024**2,
        resample_chunk_size=8192,
    ):
        if int(resamples) != resamples or resamples < 1:
            raise ValueError("resamples must be a positive integer")
        self.resamples = int(resamples)
        self.seed = int(seed)
        self.side_code = int(side_code)
        if self.side_code not in (-1, 1):
            raise ValueError("side_code must be -1 (left) or 1 (right)")
        self.donor_backend = str(donor_backend)
        if self.donor_backend not in ("gpu", "cpu_reference"):
            raise ValueError("donor_backend must be 'gpu' or 'cpu_reference'")
        self.assignment_memory_budget_bytes = int(assignment_memory_budget_bytes)
        self.resample_chunk_size = int(resample_chunk_size)
        if self.assignment_memory_budget_bytes < 1 or self.resample_chunk_size < 1:
            raise ValueError("assignment memory budget and chunk size must be positive")
        self.current = None
        self.rows = []
        self.diagnostics = []

    def prepare(self, pieces, response_ids, group, observed, pair_type="discovery"):
        a, w, D = pack_pieces(pieces)
        ids = [response_ids] if isinstance(response_ids, str) else list(response_ids)
        observed = np.asarray(observed).reshape(-1)
        if len(ids) != len(a) or len(set(ids)) != len(ids):
            raise ValueError("One unique response identifier per score piece is required")
        if (np.any(observed != np.floor(observed)) or np.any(observed < 0)
                or np.any(observed >= a.shape[1])
                or np.unique(observed).size != observed.size):
            raise ValueError("Observed indices must be unique zero-based cell positions")
        self.current = {
            "arrays": (a, w, D),
            "response_ids": [str(value) for value in ids],
            "group": str(group),
            "observed": observed.astype(np.int32),
            "pair_type": str(pair_type),
        }
        return len(ids)

    def _record(self, method, result, sampler_seconds, score_seconds, extra):
        current = self.current
        for index, response_id in enumerate(current["response_ids"]):
            self.rows.append({
                "grna_group": current["group"],
                "response_id": response_id,
                "pair_type": current["pair_type"],
                "method": method,
                "B": self.resamples,
                "n_cells": current["arrays"][0].shape[1],
                "n_treated": current["observed"].size,
                "observed_score": float(result.observed[index]),
                "exceedance_count": int(result.exceedance_counts[index]),
                "p_value": float(result.p_values[index]),
            })
        diagnostic = {
            "grna_group": current["group"],
            "method": method,
            "sampler_seconds": sampler_seconds,
            "score_seconds": score_seconds,
            "peak_gpu_pool_bytes": int(result.peak_pool_bytes),
        }
        diagnostic.update(extra)
        self.diagnostics.append(diagnostic)
        return len(current["response_ids"])

    def infer_global(self):
        if self.current is None:
            raise ValueError("Call prepare before inference")
        from .raw_philox_permutation import full_score_philox_permutation

        current = self.current
        stream = int.from_bytes(
            hashlib.blake2b(current["group"].encode(), digest_size=8).digest(),
            "little",
        )
        started = perf_counter()
        result = full_score_philox_permutation(
            *current["arrays"],
            current["observed"],
            self.resamples,
            self.seed,
            stream_id=stream,
            side_code=self.side_code,
            automatic_chunks=True,
            memory_budget_bytes=64 * 1024**2,
        )
        return self._record(
            "global_permutation", result, 0.0, perf_counter() - started,
            {"blocks": 1, "retained_assignment_bytes": 0,
             "minimum_acceptance_rate": None,
             "maximum_acceptance_rate": None,
             "assignment_backend": "device Philox fixed-size reservoir",
             "plan_seconds": 0.0, "host_plan_bytes": 0,
             "device_plan_bytes": 0, "resample_chunk_size": None},
        )

    def infer_conditional(self, probabilities, blocks, method):
        if self.current is None:
            raise ValueError("Call prepare before inference")
        current = self.current
        n_cells = current["arrays"][0].shape[1]
        probabilities = np.asarray(probabilities, dtype=np.float64).reshape(-1)
        blocks = np.asarray(blocks).reshape(-1)
        if probabilities.shape != (n_cells,) or blocks.shape != (n_cells,):
            raise ValueError("Probabilities and blocks must match the selected cells")
        observed_binary = np.zeros(n_cells, dtype=np.uint8)
        observed_binary[current["observed"]] = 1
        method = str(method)
        stream = int.from_bytes(
            hashlib.blake2b(
                (current["group"] + "\0" + method).encode(), digest_size=8
            ).digest(),
            "little",
        )
        if self.donor_backend == "gpu":
            from .raw_donor_conditional import full_score_donor_conditional_streaming

            result, execution = full_score_donor_conditional_streaming(
                *current["arrays"],
                current["observed"],
                probabilities,
                blocks,
                self.resamples,
                self.seed,
                stream_id=stream,
                side_code=self.side_code,
                resample_chunk_size=self.resample_chunk_size,
                gene_chunk_size=16,
                assignment_memory_budget_bytes=self.assignment_memory_budget_bytes,
            )
            return self._record(
                method,
                result,
                execution.sampler_seconds,
                execution.score_seconds,
                {
                    "blocks": execution.blocks,
                    "minimum_acceptance_rate": None,
                    "maximum_acceptance_rate": None,
                    "retained_assignment_bytes": execution.peak_assignment_bytes,
                    "assignment_backend": execution.assignment_backend,
                    "plan_seconds": execution.plan_seconds,
                    "host_plan_bytes": execution.host_plan_bytes,
                    "device_plan_bytes": execution.device_plan_bytes,
                    "resample_chunk_size": execution.resample_chunk_size,
                },
            )

        from .raw_fused_score import full_score_fused_indices

        rng = np.random.default_rng(self.seed + stream)
        started = perf_counter()
        indices, sampler_diagnostics = sample_donor_block_conditional_indices(
            probabilities,
            blocks,
            observed_binary,
            self.resamples,
            rng,
            proposal_batch_size=512,
        )
        sampler_seconds = perf_counter() - started
        if indices.size and (indices.max() > np.iinfo(np.int32).max):
            raise ValueError("Selected cell index exceeds the CUDA int32 contract")
        offsets = np.arange(self.resamples + 1, dtype=np.int64) * indices.shape[1]
        score_started = perf_counter()
        result = full_score_fused_indices(
            *current["arrays"],
            current["observed"],
            offsets,
            indices.astype(np.int32, copy=False).ravel(),
            side_code=self.side_code,
            resample_chunk_size=256,
            gene_chunk_size=16,
        )
        rates = [value.acceptance_rate for value in sampler_diagnostics.values()]
        return self._record(
            method,
            result,
            sampler_seconds,
            perf_counter() - score_started,
            {
                "blocks": len(sampler_diagnostics),
                "minimum_acceptance_rate": min(rates),
                "maximum_acceptance_rate": max(rates),
                "retained_assignment_bytes": int(indices.nbytes),
                "assignment_backend": "CPU exact sparse-index DP reference",
                "plan_seconds": None,
                "host_plan_bytes": None,
                "device_plan_bytes": 0,
                "resample_chunk_size": self.resamples,
            },
        )

    def finish(self, output):
        if not self.rows:
            raise ValueError("No hypotheses were tested")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        rows = sorted(
            self.rows,
            key=lambda row: (row["grna_group"], row["response_id"], row["method"]),
        )
        with (output / "pair-results.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        with (output / "method-diagnostics.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.diagnostics[0]))
            writer.writeheader()
            writer.writerows(self.diagnostics)
        report = {
            "complete": True,
            "B": self.resamples,
            "side_code": self.side_code,
            "pairs": len(rows),
            "unique_hypotheses": len({
                (row["grna_group"], row["response_id"]) for row in rows
            }),
            "methods": sorted({row["method"] for row in rows}),
            "response_fits_reused_across_methods": True,
            "intermediate_array_files": 0,
            "sampler_seconds": sum(row["sampler_seconds"] for row in self.diagnostics),
            "score_seconds": sum(row["score_seconds"] for row in self.diagnostics),
            "peak_gpu_pool_bytes": max(
                row["peak_gpu_pool_bytes"] for row in self.diagnostics
            ),
            "peak_retained_assignment_bytes": max(
                row["retained_assignment_bytes"] for row in self.diagnostics
            ),
            "scope": "estimated real-data odds are model-dependent, not oracle-exact",
        }
        (output / "donor-realdata-summary.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        return report
