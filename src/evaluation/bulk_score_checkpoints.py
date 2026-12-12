"""Extract and score every top-level checkpoint in one directory."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from pathlib import Path

import score as score_module


CSV_FIELDS = (
    "checkpoint_path",
    "checkpoint_filename",
    "linear_alpha",
    "linear_zeta",
    "linear_score",
    "knn_alpha",
    "knn_zeta",
    "knn_score",
)


def discover_checkpoints(folder: Path) -> list[Path]:
    """Return only visible ``*.pt`` entries immediately inside ``folder``."""
    return sorted(
        (
            path.absolute()
            for path in folder.glob("*.pt")
            if not path.name.startswith(".") and path.is_file()
        ),
        key=lambda path: path.name,
    )


def parse_score_text(text: str) -> dict[str, float]:
    """Parse the numeric table row written by score.py."""
    for line in text.splitlines():
        tokens = line.split()
        if len(tokens) < 10:
            continue
        tail = tokens[-9:]
        try:
            int(tail[0])
            values = [float(value) for value in tail[1:8]]
            int(tail[8])
        except ValueError:
            continue
        return {
            "linear_alpha": values[0],
            "linear_zeta": values[1],
            "linear_score": values[2],
            "knn_alpha": values[4],
            "knn_zeta": values[5],
            "knn_score": values[6],
        }
    raise ValueError("Could not find a valid score table row")


def format_score_text(embedding_path: Path, data_dir: Path) -> tuple[str, dict[str, float]]:
    """Run the official scorer on validation and reproduce its table output."""
    (frames, dimensions), (penalty, linear), (neighbors, knn) = score_module.score(
        embedding_path,
        data_dir,
        split="val",
    )
    output = [
        "MSE on val",
        (
            f"{'file':<24} {'F':>2} {'linear α':>9} {'linear ζ':>9} "
            f"{'linear':>7} {'λ':>6} {'kNN α':>7} {'kNN ζ':>7} "
            f"{'kNN':>7} {'k':>3}"
        ),
        (
            f"{str(embedding_path):<24} {frames:2d} {linear[0]:9.4f} "
            f"{linear[1]:9.4f} {linear.mean():7.4f} {penalty:6g} "
            f"{knn[0]:7.4f} {knn[1]:7.4f} {knn.mean():7.4f} "
            f"{neighbors:3d}"
        ),
        "",
    ]
    text = "\n".join(output)
    return text, parse_score_text(text)


def is_validation_score(text: str) -> bool:
    """Reject legacy bulk files that were incorrectly computed on test."""
    return next((line.strip() for line in text.splitlines() if line.strip()), "") == "MSE on val"


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    temporary = path.with_suffix(f"{path.suffix}.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def evaluate_checkpoint(
    checkpoint: Path,
    *,
    data_dir: Path,
    device: str,
    workers: int,
    overwrite: bool,
) -> dict[str, object]:
    embedding = checkpoint.with_name(f"{checkpoint.stem}_embedding_bulk.npz")
    score_path = checkpoint.with_name(f"{checkpoint.stem}_score_bulk.txt")

    if overwrite or not embedding.is_file():
        print(f"Extracting embeddings: {checkpoint}", flush=True)
        subprocess.run(
            (
                sys.executable,
                "-m",
                "src.evaluation.extract_embeddings",
                str(checkpoint),
                "--data",
                str(data_dir),
                "--output",
                str(embedding),
                "--device",
                device,
                "--workers",
                str(workers),
            ),
            check=True,
        )
    else:
        print(f"Reusing embeddings: {embedding}", flush=True)

    metrics = None
    if not overwrite and score_path.is_file():
        try:
            existing_score = score_path.read_text(encoding="utf-8")
            if not is_validation_score(existing_score):
                raise ValueError("existing file is not a validation score")
            metrics = parse_score_text(existing_score)
            print(f"Reusing validation score: {score_path}", flush=True)
        except ValueError:
            print(
                f"Existing score is invalid or uses test; recomputing validation: {score_path}",
                flush=True,
            )

    if metrics is None:
        print(f"Scoring validation embeddings: {embedding}", flush=True)
        score_text, metrics = format_score_text(embedding, data_dir)
        score_path.write_text(score_text, encoding="utf-8")
        print(score_text, end="", flush=True)
        print(f"Wrote score: {score_path}", flush=True)

    return {
        "checkpoint_path": str(checkpoint),
        "checkpoint_filename": checkpoint.name,
        **{name: f"{metrics[name]:.4f}" for name in CSV_FIELDS[2:]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Folder whose top-level *.pt files are scored")
    parser.add_argument("--data", type=Path, required=True, help="Active-matter dataset folder")
    parser.add_argument("--output", type=Path, default=None, help="CSV path (default: FOLDER/score_bulk.csv)")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    folder = args.folder.absolute()
    if not folder.is_dir():
        parser.error(f"Folder not found: {folder}")
    if args.workers < 0:
        parser.error("--workers must be nonnegative")

    checkpoints = discover_checkpoints(folder)
    if not checkpoints:
        parser.error(f"No top-level *.pt checkpoints found in {folder}")

    print(f"Top-level checkpoint folder: {folder}")
    print(f"Considering {len(checkpoints)} checkpoint(s); nested folders are ignored:")
    for index, checkpoint in enumerate(checkpoints, start=1):
        print(f"  {index:>3}. {checkpoint}")
    print("", flush=True)

    output = args.output.absolute() if args.output else folder / "score_bulk.csv"
    rows: list[dict[str, object]] = []
    for index, checkpoint in enumerate(checkpoints, start=1):
        print(f"=== [{index}/{len(checkpoints)}] {checkpoint.name} ===", flush=True)
        rows.append(
            evaluate_checkpoint(
                checkpoint,
                data_dir=args.data.absolute(),
                device=args.device,
                workers=args.workers,
                overwrite=args.overwrite,
            )
        )
        write_csv(output, rows)
        print(f"Updated CSV: {output}\n", flush=True)

    print(f"Bulk evaluation complete: {output}")


if __name__ == "__main__":
    main()
