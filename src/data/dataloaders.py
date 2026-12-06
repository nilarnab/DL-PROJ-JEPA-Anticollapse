"""DataLoader construction kept separate from dataset I/O."""

from __future__ import annotations

import random
from collections.abc import Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, DistributedSampler

from .active_matter import ActiveMatterDataset


def _seed_worker(worker_id: int):
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def build_dataloader(
    dataset: ActiveMatterDataset,
    batch_size: int,
    shuffle: bool,
    drop_last: bool,
    num_workers: int = 4,
    seed: int = 42,
    rank: int = 0,
    world_size: int = 1,
):
    generator = torch.Generator().manual_seed(seed)
    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            seed=seed,
            drop_last=drop_last,
        )

    options = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle if sampler is None else False,
        "sampler": sampler,
        "drop_last": drop_last,
        "num_workers": num_workers,
        "worker_init_fn": _seed_worker,
        "generator": generator,
        "pin_memory": torch.cuda.is_available(),
        "persistent_workers": num_workers > 0,
    }
    if num_workers > 0:
        options["prefetch_factor"] = 2
    return DataLoader(**options)


def build_split_dataloaders(
    data_dir,
    config,
    splits=("train", "val"),
    *,
    training: bool = True,
    num_workers: int = 4,
) -> Mapping[str, DataLoader]:
    loaders = {}
    for split in splits:
        # The published baseline applies the configured augmentation to both
        # pretraining splits. Frozen embedding extraction always uses clean data.
        noise_std = float(config.train.noise_std) if training else 0.0
        dataset = ActiveMatterDataset(
            data_dir=data_dir,
            num_frames=int(config.dataset.num_frames),
            split=split,
            resolution=int(config.dataset.resolution),
            stride=int(config.dataset.offset),
            noise_std=noise_std,
            included_fields=config.dataset.get("included_fields"),
        )
        expected_channels = config.dataset.get("num_chans")
        if expected_channels is not None and dataset.channel_count != int(expected_channels):
            raise ValueError(
                f"Configured dataset.num_chans={expected_channels}, but selected fields "
                f"produce {dataset.channel_count} channels: {dataset.field_paths}"
            )
        # Batch-dependent distributional regularizers such as pooled SVReg
        # require train and validation batches to use comparable mixtures of
        # trajectories. Without shuffling, validation batches contain adjacent
        # windows from one trajectory and falsely look collapsed. Frozen
        # embedding extraction remains ordered because ``training`` is false.
        shuffle = training and split in {"train", "val", "valid"}
        loaders[split] = build_dataloader(
            dataset,
            batch_size=int(config.train.batch_size),
            shuffle=shuffle,
            drop_last=training and split == "train",
            num_workers=num_workers,
        )
    return loaders
