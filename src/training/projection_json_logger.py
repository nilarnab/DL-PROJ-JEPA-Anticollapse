"""Incremental local JSON storage for Slow SVReg projection diagnostics."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch


class ProjectionJSONLogger:
    """Save the first few training batches of every epoch in one JSON file."""

    def __init__(
        self,
        path: str | Path,
        *,
        job_id: str,
        num_directions: int,
        max_batches_per_epoch: int = 32,
        print_epoch_statistics: bool = False,
    ):
        if num_directions < 1:
            raise ValueError("num_directions must be positive")
        if max_batches_per_epoch < 1:
            raise ValueError("max_batches_per_epoch must be positive")
        self.path = Path(path)
        self.job_id = str(job_id)
        self.num_directions = int(num_directions)
        self.max_batches_per_epoch = int(max_batches_per_epoch)
        self.print_epoch_statistics = bool(print_epoch_statistics)
        self._statistics_header_printed = False
        self._batches: dict[str, dict] = {}

        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.path.exists():
            with self.path.open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                size = stream.tell()
                stream.seek(max(0, size - 3))
                self._has_epochs = stream.read().endswith(b"}]}")
        else:
            header = {
                "job_id": self.job_id,
                "num_directions": self.num_directions,
                "epochs": [],
            }
            self.path.write_text(json.dumps(header, separators=(",", ":")))
            self._has_epochs = False

    def wants_batch(self, batch_index: int) -> bool:
        return batch_index < self.max_batches_per_epoch

    @torch.no_grad()
    def log_batch(
        self,
        *,
        batch_index: int,
        sample_ids,
        projections: torch.Tensor,
    ) -> None:
        if not self.wants_batch(batch_index):
            return
        projections = projections.detach().float().cpu()
        if projections.ndim != 2 or projections.shape[1] != self.num_directions:
            raise ValueError(
                f"Expected projections (batch, {self.num_directions}), "
                f"got {tuple(projections.shape)}"
            )
        sample_ids = list(sample_ids)
        if len(sample_ids) != projections.shape[0]:
            raise ValueError("sample IDs and projection rows must have equal length")
        self._batches[str(batch_index)] = {
            f"sample_{sample_index + 1}": {
                "id": sample_ids[sample_index],
                "projections": projections[sample_index].tolist(),
            }
            for sample_index in range(projections.shape[0])
        }

    def end_epoch(self, epoch: int) -> None:
        epoch_payload = {
            "epoch": int(epoch),
            "batches": self._batches,
        }
        encoded = json.dumps(epoch_payload, separators=(",", ":")).encode()
        with self.path.open("r+b") as stream:
            stream.seek(0, os.SEEK_END)
            end = stream.tell()
            if end < 2:
                raise ValueError(f"Projection JSON is malformed: {self.path}")
            stream.seek(end - 2)
            if stream.read(2) != b"]}":
                raise ValueError(f"Projection JSON is malformed: {self.path}")
            stream.seek(end - 2)
            prefix = b"," if self._has_epochs else b""
            stream.write(prefix + encoded + b"]}")
            stream.flush()
            os.fsync(stream.fileno())
        self._has_epochs = True
        if self.print_epoch_statistics:
            from src.evaluation.analyze_projection_clumping import (
                analyze_epoch,
                format_header,
                format_row,
            )

            row = analyze_epoch(
                epoch_payload,
                variance_eps=1e-4,
                variance_floor=1.0,
                null_samples=100_000,
                null_percentile=95.0,
                seed=0,
            )
            if not self._statistics_header_printed:
                print("projection clumping diagnostics (training batches)")
                print(format_header())
                self._statistics_header_printed = True
            print(format_row(row), flush=True)
        self._batches = {}
