"""Export frozen encoder representations in the format required by score.py."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from omegaconf import OmegaConf

from src.config import load_config
from src.data import build_split_dataloaders
from src.models import build_jepa
from src.training import load_checkpoint
from src.training.trainer import default_device


def pool_embedding(embedding: torch.Tensor) -> torch.Tensor:
    """Average all spatial/temporal positions, retaining the channel dimension."""
    if embedding.ndim < 2:
        raise ValueError(f"Expected batched embeddings, got {embedding.shape}")
    if embedding.ndim == 2:
        return embedding
    return embedding.mean(dim=tuple(range(2, embedding.ndim)))


@torch.no_grad()
def extract_embeddings(model, loader, device):
    model.eval()
    embeddings = []
    labels = []
    sample_ids = []
    for batch in loader:
        inputs = batch["context"].to(device, non_blocking=True)
        embedding = pool_embedding(model.encode(inputs))
        embeddings.append(embedding.cpu().numpy())
        labels.append(batch["physical_params"].numpy())
        sample_ids.extend(batch["id"])
    return (
        np.concatenate(embeddings, axis=0),
        np.concatenate(labels, axis=0),
        np.asarray(sample_ids, dtype=str),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--config", type=Path, default=Path("train_activematter_fall26.yaml"))
    parser.add_argument("--data", type=Path, default=None, help="Path to the active_matter folder")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("checkpoints/baseline_embeddings.npz"),
    )
    parser.add_argument("--device", default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    if checkpoint.get("config") is not None:
        config = OmegaConf.create(checkpoint["config"])
    else:
        config = load_config(args.config)
    if args.data is None:
        well_root = os.environ.get("THE_WELL_DATA_DIR")
        if not well_root:
            parser.error("Pass --data or set THE_WELL_DATA_DIR")
        data_dir = Path(well_root) / "active_matter"
    else:
        data_dir = args.data

    device = torch.device(args.device) if args.device else default_device()
    model = build_jepa(config).to(device)
    load_checkpoint(args.checkpoint, model, map_location=device)
    loaders = build_split_dataloaders(
        data_dir,
        config,
        splits=("train", "val", "test"),
        training=False,
        num_workers=args.workers,
    )

    arrays = {"num_frames": np.asarray(int(config.dataset.num_frames))}
    for split, loader in loaders.items():
        embeddings, labels, sample_ids = extract_embeddings(model, loader, device)
        arrays[f"X_{split}"] = embeddings
        arrays[f"y_{split}"] = labels
        arrays[f"ids_{split}"] = sample_ids
        print(f"{split}: {embeddings.shape}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.output, **arrays)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
