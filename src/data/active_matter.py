"""HDF5 loader for adjacent windows from The Well active-matter dataset."""

from __future__ import annotations

import json
import weakref
from collections import OrderedDict
from pathlib import Path

import h5py
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset


SPLIT_FOLDERS = {"train": "train", "val": "valid", "valid": "valid", "test": "test"}


class ActiveMatterDataset(Dataset):
    """Return context/target windows and scorer-compatible metadata.

    ``data_dir`` is the active-matter dataset directory containing
    ``data/train``, ``data/valid`` and ``data/test``.
    """

    def __init__(
        self,
        data_dir: str | Path,
        num_frames: int,
        split: str,
        resolution: int | tuple[int, int] | None = 224,
        stride: int = 1,
        noise_std: float = 0.0,
        subset_config_path: str | Path | None = None,
        included_fields: list[str] | tuple[str, ...] | None = None,
        max_open_files: int = 6,
        hdf5_cache_bytes: int = 512 * 1024**2,
    ):
        if split not in SPLIT_FOLDERS:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(SPLIT_FOLDERS)}")
        if num_frames < 1:
            raise ValueError("num_frames must be positive")
        if stride < 1:
            raise ValueError("stride must be positive")

        self.root = Path(data_dir)
        self.data_dir = self.root / "data" / SPLIT_FOLDERS[split]
        self.num_frames = int(num_frames)
        self.split = split
        self.resolution = (resolution, resolution) if isinstance(resolution, int) else resolution
        self.stride = int(stride)
        self.noise_std = float(noise_std)
        self.included_fields = None if included_fields is None else tuple(included_fields)
        self.max_open_files = int(max_open_files)
        self.hdf5_cache_bytes = int(hdf5_cache_bytes)
        self._open_files: OrderedDict[str, tuple[h5py.File, dict]] | None = None

        self.subset_indices = self._load_subset_indices(subset_config_path)
        self.paths = self._discover_files()
        self.index, self.labels_by_file = self._build_index()
        if not self.index:
            raise ValueError(
                f"No valid {split} windows found under {self.data_dir}. "
                f"Each trajectory needs at least {2 * self.num_frames} time steps."
            )
        self._build_field_schema(self.paths[self.index[0][0]])

    def _load_subset_indices(self, path):
        if path is None:
            return None
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Subset configuration not found: {path}")
        with path.open() as stream:
            indices = json.load(stream).get("subset_indices")
        return None if indices is None else [int(index) for index in indices]

    def _discover_files(self) -> dict[str, Path]:
        paths = sorted([*self.data_dir.rglob("*.h5"), *self.data_dir.rglob("*.hdf5")])
        by_name = {path.name: path for path in paths}
        if len(by_name) != len(paths):
            raise ValueError("Dataset contains duplicate HDF5 filenames; scorer IDs would be ambiguous")
        return by_name

    def _build_index(self):
        index: list[tuple[str, int, int]] = []
        labels: dict[str, np.ndarray] = {}
        for filename, path in sorted(self.paths.items()):
            with h5py.File(path, "r") as handle:
                first_field = handle["t0_fields"][next(iter(handle["t0_fields"]))]
                object_count, step_count = first_field.shape[:2]
                last_start = step_count - 2 * self.num_frames
                if last_start < 0:
                    continue
                labels[filename] = np.asarray(
                    [handle["scalars"]["alpha"][()], handle["scalars"]["zeta"][()]],
                    dtype=np.float32,
                )
                for object_index in range(object_count):
                    for start in range(0, last_start + 1, self.stride):
                        index.append((filename, object_index, start))
        return index, labels

    def _build_field_schema(self, sample_path: Path):
        field_paths: list[str] = []
        component_shapes: list[tuple[int, ...]] = []
        component_sizes: list[int] = []
        with h5py.File(sample_path, "r") as handle:
            for group in ("t0_fields", "t1_fields", "t2_fields"):
                if group not in handle:
                    continue
                for name, dataset in handle[group].items():
                    if not isinstance(dataset, h5py.Dataset):
                        continue
                    field_path = f"{group}/{name}"
                    if self.included_fields is not None and field_path not in self.included_fields:
                        continue
                    component_shape = tuple(dataset.shape[4:])
                    field_paths.append(field_path)
                    component_shapes.append(component_shape)
                    component_sizes.append(int(np.prod(component_shape) or 1))
            if not field_paths:
                raise ValueError(f"No physical fields found in {sample_path}")
            if self.included_fields is not None:
                missing = set(self.included_fields) - set(field_paths)
                if missing:
                    raise ValueError(
                        f"Requested fields are missing from {sample_path}: {sorted(missing)}"
                    )
            _, _, height, width = handle[field_paths[0]].shape[:4]
            dtype = handle[field_paths[0]].dtype

        self.field_paths = tuple(field_paths)
        self.component_shapes = tuple(component_shapes)
        self.component_sizes = tuple(component_sizes)
        self.channel_count = sum(component_sizes)
        self.spatial_shape = (height, width)
        self.dtype = dtype

    def __len__(self):
        return len(self.subset_indices) if self.subset_indices is not None else len(self.index)

    def __getitem__(self, item):
        actual_item = self.subset_indices[item] if self.subset_indices is not None else item
        filename, object_index, start = self.index[actual_item]
        frame_count = self.num_frames
        height, width = self.spatial_shape

        context = np.empty(
            (frame_count, height, width, self.channel_count),
            dtype=self.dtype,
        )
        target = np.empty_like(context)
        handle, state = self._open(filename)
        buffers = state.setdefault("buffers", {})

        channel_start = 0
        source_prefix = (object_index, slice(start, start + 2 * frame_count), slice(None), slice(None))
        for field_path, component_shape, component_size in zip(
            self.field_paths,
            self.component_shapes,
            self.component_sizes,
            strict=True,
        ):
            buffer_shape = (2 * frame_count, height, width) + component_shape
            buffer = buffers.get(component_shape)
            if buffer is None or buffer.shape != buffer_shape or buffer.dtype != self.dtype:
                buffer = np.empty(buffer_shape, dtype=self.dtype)
                buffers[component_shape] = buffer
            source = source_prefix + (slice(None),) * len(component_shape)
            handle[field_path].read_direct(buffer, source_sel=source)
            view = buffer.reshape(2 * frame_count, height, width, component_size)
            channel_end = channel_start + component_size
            context[..., channel_start:channel_end] = view[:frame_count]
            target[..., channel_start:channel_end] = view[frame_count:]
            channel_start = channel_end

        context_tensor = torch.from_numpy(context).permute(3, 0, 1, 2).contiguous()
        target_tensor = torch.from_numpy(target).permute(3, 0, 1, 2).contiguous()
        if self.resolution is not None and context_tensor.shape[-2:] != self.resolution:
            context_tensor = F.interpolate(
                context_tensor,
                size=self.resolution,
                mode="bilinear",
                align_corners=False,
            )
            target_tensor = F.interpolate(
                target_tensor,
                size=self.resolution,
                mode="bilinear",
                align_corners=False,
            )
        if self.noise_std > 0:
            context_tensor = context_tensor + torch.randn_like(context_tensor) * self.noise_std
            target_tensor = target_tensor + torch.randn_like(target_tensor) * self.noise_std

        return {
            "context": context_tensor,
            "target": target_tensor,
            "physical_params": torch.from_numpy(self.labels_by_file[filename].copy()),
            "id": f"{filename}:{object_index}:{start}",
        }

    def _ensure_open_files(self):
        if self._open_files is None:
            self._open_files = OrderedDict()
            weakref.finalize(self, self.close)

    def _open(self, filename: str):
        self._ensure_open_files()
        assert self._open_files is not None
        if filename in self._open_files:
            entry = self._open_files.pop(filename)
            self._open_files[filename] = entry
            return entry
        while len(self._open_files) >= self.max_open_files:
            _, (old_handle, _) = self._open_files.popitem(last=False)
            old_handle.close()
        handle = h5py.File(
            self.paths[filename],
            mode="r",
            libver="latest",
            swmr=True,
            rdcc_nbytes=self.hdf5_cache_bytes,
        )
        entry = (handle, {})
        self._open_files[filename] = entry
        return entry

    def close(self):
        if self._open_files:
            for handle, _ in self._open_files.values():
                handle.close()
            self._open_files.clear()

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_open_files"] = None
        return state
