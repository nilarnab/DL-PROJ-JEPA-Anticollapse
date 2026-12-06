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


def _write_multifield_dataset(root: Path):
    shape = (1, 10, 8, 8)
    for split in ("train", "valid", "test"):
        folder = root / "data" / split
        folder.mkdir(parents=True)
        with h5py.File(folder / "sample.h5", "w") as handle:
            t0 = handle.create_group("t0_fields")
            t0.create_dataset("concentration", data=np.ones(shape, dtype=np.float32))
            t1 = handle.create_group("t1_fields")
            velocity = np.stack(
                [np.full(shape, 2.0), np.full(shape, 3.0)], axis=-1
            ).astype(np.float32)
            t1.create_dataset("velocity", data=velocity)
            t2 = handle.create_group("t2_fields")
            orientation = np.stack(
                [np.full(shape, value) for value in (4.0, 5.0, 6.0, 7.0)],
                axis=-1,
            ).reshape(*shape, 2, 2).astype(np.float32)
            strain = np.stack(
                [np.full(shape, value) for value in (8.0, 9.0, 10.0, 11.0)],
                axis=-1,
            ).reshape(*shape, 2, 2).astype(np.float32)
            t2.create_dataset("D", data=orientation)
            t2.create_dataset("E", data=strain)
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


def test_velocity_orientation_field_selection_keeps_six_full_spatial_channels(tmp_path):
    _write_multifield_dataset(tmp_path)
    dataset = ActiveMatterDataset(
        tmp_path,
        num_frames=4,
        split="train",
        resolution=8,
        included_fields=("t1_fields/velocity", "t2_fields/D"),
    )

    sample = dataset[0]
    assert dataset.field_paths == ("t1_fields/velocity", "t2_fields/D")
    assert sample["context"].shape == (6, 4, 8, 8)
    np.testing.assert_allclose(
        sample["context"][:, 0, 0, 0].numpy(),
        [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
    )


def test_selected_field_channel_count_must_match_configuration(tmp_path):
    _write_multifield_dataset(tmp_path)
    config = OmegaConf.create(
        {
            "dataset": {
                "num_frames": 4,
                "resolution": 8,
                "offset": 1,
                "num_chans": 11,
                "included_fields": ["t1_fields/velocity", "t2_fields/D"],
            },
            "train": {"batch_size": 2, "noise_std": 0.0},
        }
    )

    with np.testing.assert_raises_regex(ValueError, "produce 6 channels"):
        build_split_dataloaders(
            tmp_path,
            config,
            splits=("train",),
            training=False,
            num_workers=0,
        )
