"""Summarize per-epoch clumping in saved Slow SVReg projections."""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections.abc import Iterator
from functools import lru_cache
from pathlib import Path

import numpy as np


EPOCHS_PATTERN = re.compile(r'"epochs"\s*:\s*\[')


def iter_epochs(path: str | Path, chunk_size: int = 1024 * 1024) -> Iterator[dict]:
    """Stream epoch objects without loading a potentially large JSON file."""
    decoder = json.JSONDecoder()
    with Path(path).open(encoding="utf-8") as stream:
        buffer = ""
        match = EPOCHS_PATTERN.search(buffer)
        while match is None:
            chunk = stream.read(chunk_size)
            if not chunk:
                raise ValueError(f"Projection JSON has no epochs array: {path}")
            buffer += chunk
            match = EPOCHS_PATTERN.search(buffer)
        buffer = buffer[match.end() :]

        while True:
            buffer = buffer.lstrip(" \t\r\n,")
            if buffer.startswith("]"):
                return
            try:
                payload, end = decoder.raw_decode(buffer)
            except json.JSONDecodeError:
                chunk = stream.read(chunk_size)
                if not chunk:
                    raise ValueError(f"Projection JSON is truncated or malformed: {path}")
                buffer += chunk
                continue
            if not isinstance(payload, dict):
                raise ValueError("Every epochs entry must be a JSON object")
            yield payload
            buffer = buffer[end:]


def projection_matrix(batch: dict) -> np.ndarray:
    samples = list(batch.values())
    if len(samples) < 2:
        raise ValueError("Clumping analysis needs at least two samples per batch")
    matrix = np.asarray([sample["projections"] for sample in samples], dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[1] < 1:
        raise ValueError(f"Expected a (samples, directions) matrix, got {matrix.shape}")
    if not np.isfinite(matrix).all():
        raise ValueError("Projection matrix contains non-finite values")
    return matrix


def direction_statistics(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return population variance, largest-gap ratio, and best 2-cluster gain."""
    sample_count = matrix.shape[0]
    ordered = np.sort(matrix, axis=0)
    variance = matrix.var(axis=0)

    ranges = ordered[-1] - ordered[0]
    largest_gaps = np.diff(ordered, axis=0).max(axis=0)
    gap_ratio = np.divide(
        largest_gaps,
        ranges,
        out=np.zeros_like(largest_gaps),
        where=ranges > 0,
    )

    cumulative = np.cumsum(ordered, axis=0)
    cumulative_sq = np.cumsum(ordered * ordered, axis=0)
    total_sum = cumulative[-1]
    total_sq = cumulative_sq[-1]
    total_sse = np.maximum(total_sq - total_sum * total_sum / sample_count, 0.0)
    split_sse = []
    for left_count in range(1, sample_count):
        right_count = sample_count - left_count
        left_sum = cumulative[left_count - 1]
        left_sq = cumulative_sq[left_count - 1]
        right_sum = total_sum - left_sum
        right_sq = total_sq - left_sq
        left_sse = left_sq - left_sum * left_sum / left_count
        right_sse = right_sq - right_sum * right_sum / right_count
        split_sse.append(np.maximum(left_sse + right_sse, 0.0))
    best_two_sse = np.min(np.stack(split_sse), axis=0)
    two_cluster_gain = np.divide(
        total_sse - best_two_sse,
        total_sse,
        out=np.zeros_like(total_sse),
        where=total_sse > 0,
    )
    return variance, gap_ratio, two_cluster_gain


@lru_cache(maxsize=None)
def gaussian_thresholds(
    sample_count: int,
    *,
    null_samples: int,
    percentile: float,
    seed: int,
) -> tuple[float, float]:
    rng = np.random.default_rng(seed + sample_count)
    null_matrix = rng.standard_normal((sample_count, null_samples))
    _, gaps, gains = direction_statistics(null_matrix)
    return (
        float(np.percentile(gaps, percentile)),
        float(np.percentile(gains, percentile)),
    )


def analyze_epoch(
    payload: dict,
    *,
    variance_eps: float,
    variance_floor: float,
    null_samples: int,
    null_percentile: float,
    seed: int,
) -> dict[str, float | int]:
    variances = []
    gaps = []
    gains = []
    gap_flags = []
    gain_flags = []
    batches = payload.get("batches", {})
    threshold_cache: dict[int, tuple[float, float]] = {}

    for batch in batches.values():
        matrix = projection_matrix(batch)
        variance, gap, gain = direction_statistics(matrix)
        thresholds = threshold_cache.get(matrix.shape[0])
        if thresholds is None:
            thresholds = gaussian_thresholds(
                matrix.shape[0],
                null_samples=null_samples,
                percentile=null_percentile,
                seed=seed,
            )
            threshold_cache[matrix.shape[0]] = thresholds
        gap_threshold, gain_threshold = thresholds
        variances.append(variance)
        gaps.append(gap)
        gains.append(gain)
        gap_flags.append(gap >= gap_threshold)
        gain_flags.append(gain >= gain_threshold)

    if not variances:
        raise ValueError(f"Epoch {payload.get('epoch')} contains no batches")

    variance = np.concatenate(variances)
    std = np.sqrt(variance + variance_eps)
    gap = np.concatenate(gaps)
    gain = np.concatenate(gains)
    gap_flag = np.concatenate(gap_flags)
    gain_flag = np.concatenate(gain_flags)
    healthy_std = std >= variance_floor
    healthy_count = int(healthy_std.sum())

    def percentage(mask: np.ndarray) -> float:
        return 100.0 * float(mask.mean())

    def healthy_percentage(mask: np.ndarray) -> float:
        if healthy_count == 0:
            return float("nan")
        return 100.0 * float(mask[healthy_std].mean())

    return {
        "epoch": int(payload["epoch"]),
        "batches": len(batches),
        "directions": int(std.size),
        "mean_std": float(std.mean()),
        "median_std": float(np.median(std)),
        "std_below_floor_pct": percentage(std < variance_floor),
        "mean_gap_ratio": float(gap.mean()),
        "gap_clumped_pct": percentage(gap_flag),
        "gap_clumped_among_std_ge_floor_pct": healthy_percentage(gap_flag),
        "mean_two_cluster_gain": float(gain.mean()),
        "two_cluster_clumped_pct": percentage(gain_flag),
        "two_cluster_clumped_among_std_ge_floor_pct": healthy_percentage(gain_flag),
    }


def analyze_file(
    path: str | Path,
    *,
    variance_eps: float = 1e-4,
    variance_floor: float = 1.0,
    null_samples: int = 100_000,
    null_percentile: float = 95.0,
    seed: int = 0,
) -> list[dict[str, float | int]]:
    rows = [
        analyze_epoch(
            payload,
            variance_eps=variance_eps,
            variance_floor=variance_floor,
            null_samples=null_samples,
            null_percentile=null_percentile,
            seed=seed,
        )
        for payload in iter_epochs(path)
    ]
    if not rows:
        raise ValueError(f"Projection JSON contains no epochs: {path}")
    return rows


def format_header() -> str:
    return (
        "epoch batches directions mean_std median_std below1% gap_mean "
        "gap_clumped% gap_clumped|std>=1% two_gain_mean two_clumped% "
        "two_clumped|std>=1%"
    )


def format_row(row: dict[str, float | int]) -> str:
    return (
        f"{row['epoch']:>5} {row['batches']:>7} {row['directions']:>10} "
        f"{row['mean_std']:>8.4f} {row['median_std']:>10.4f} "
        f"{row['std_below_floor_pct']:>7.2f} {row['mean_gap_ratio']:>8.4f} "
        f"{row['gap_clumped_pct']:>12.2f} "
        f"{row['gap_clumped_among_std_ge_floor_pct']:>19.2f} "
        f"{row['mean_two_cluster_gain']:>13.4f} "
        f"{row['two_cluster_clumped_pct']:>12.2f} "
        f"{row['two_cluster_clumped_among_std_ge_floor_pct']:>19.2f}"
    )


def print_rows(rows: list[dict[str, float | int]]) -> None:
    print(format_header())
    for row in rows:
        print(format_row(row))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("projections", type=Path, help="Path to projections.json")
    parser.add_argument("--output", type=Path, help="Optional output CSV path")
    parser.add_argument("--null-samples", type=int, default=100_000)
    parser.add_argument("--null-percentile", type=float, default=95.0)
    args = parser.parse_args()
    if args.null_samples < 1:
        parser.error("--null-samples must be positive")
    if not 0 < args.null_percentile < 100:
        parser.error("--null-percentile must be between 0 and 100")

    rows = analyze_file(
        args.projections,
        null_samples=args.null_samples,
        null_percentile=args.null_percentile,
    )
    print_rows(rows)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
