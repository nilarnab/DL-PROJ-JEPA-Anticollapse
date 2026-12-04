from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf
from torch.utils.data import RandomSampler, SequentialSampler

from src.data import ActiveMatterDataset, build_split_dataloaders


def _write_dataset(root: Path):
    for split in ("train", "valid", "test"):
        folder = root / "data" / split
        folder.mkdir(parents=True)
        with h5py.File(folder / "sample.h5", "w") as handle:
            fields = handle.create_group("t0_fields")
            values = np.arange(1 * 10 * 8 * 8, dtype=np.float32).reshape(1, 10, 8, 8)
            fields.create_dataset("concentration", data=values)
            scalars = handle.create_group("scalars")
            scalars.create_dataset("alpha", data=-3.0)
            scalars.create_dataset("zeta", data=7.0)


def test_active_matter_windows_and_ids(tmp_path):
    _write_dataset(tmp_path)
    dataset = ActiveMatterDataset(
        tmp_path,
        num_frames=4,
        split="train",
        resolution=8,
        stride=1,
    )

    assert len(dataset) == 3
    sample = dataset[2]
    assert sample["context"].shape == (1, 4, 8, 8)
    assert sample["target"].shape == (1, 4, 8, 8)
    assert sample["id"] == "sample.h5:0:2"
    np.testing.assert_allclose(sample["physical_params"].numpy(), [-3.0, 7.0])


def test_pretraining_mixes_validation_batches_but_extraction_stays_ordered(tmp_path):
    _write_dataset(tmp_path)
    config = OmegaConf.create(
        {
            "dataset": {"num_frames": 4, "resolution": 8, "offset": 1},
            "train": {"batch_size": 2, "noise_std": 0.0},
        }
    )

    training_loaders = build_split_dataloaders(
        tmp_path,
        config,
        splits=("train", "val"),
        training=True,
        num_workers=0,
    )
    extraction_loaders = build_split_dataloaders(
        tmp_path,
        config,
        splits=("train", "val", "test"),
        training=False,
        num_workers=0,
    )

    assert isinstance(training_loaders["train"].sampler, RandomSampler)
    assert isinstance(training_loaders["val"].sampler, RandomSampler)
    assert all(
        isinstance(loader.sampler, SequentialSampler)
        for loader in extraction_loaders.values()
    )
