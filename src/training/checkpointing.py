"""Serializable training checkpoints."""

from __future__ import annotations

from pathlib import Path

import torch
from omegaconf import OmegaConf


def save_checkpoint(
    path,
    *,
    model,
    optimizer,
    scheduler,
    epoch: int,
    global_step: int,
    config,
    best_val_loss: float | None = None,
    validation_loss: float | None = None,
):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": None if scheduler is None else scheduler.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "config": OmegaConf.to_container(config, resolve=True),
        "best_val_loss": best_val_loss,
        "validation_loss": validation_loss,
    }
    temporary_path = path.with_suffix(f"{path.suffix}.tmp")
    torch.save(payload, temporary_path)
    temporary_path.replace(path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, map_location="cpu"):
    checkpoint = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(checkpoint["model"])
    if optimizer is not None and checkpoint.get("optimizer") is not None:
        optimizer.load_state_dict(checkpoint["optimizer"])
    if scheduler is not None and checkpoint.get("scheduler") is not None:
        scheduler.load_state_dict(checkpoint["scheduler"])
    return checkpoint
