"""Memory-mapped tensor dataset for large on-disk data."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class MmapTensorDataset(Dataset):
    """Dataset backed by numpy memory-mapped files.

    Useful for datasets too large to fit in memory. Data is stored as
    ``.npy`` files and accessed via ``np.memmap``.
    """

    def __init__(
        self,
        data_path: str,
        labels_path: str,
        dtype: np.dtype = np.float32,
        shape: Optional[Tuple[int, ...]] = None,
    ) -> None:
        self.data_path = data_path
        self.labels_path = labels_path

        self.data = np.load(data_path, mmap_mode="r")
        self.labels = np.load(labels_path, mmap_mode="r")

        if shape is not None and self.data.shape[1:] != shape[1:]:
            raise ValueError(
                f"Expected data shape suffix {shape[1:]}, got {self.data.shape[1:]}"
            )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        x = torch.from_numpy(self.data[idx].copy()).float()
        y = int(self.labels[idx])
        return x, y

    @staticmethod
    def create_from_tensors(
        data: np.ndarray,
        labels: np.ndarray,
        data_path: str,
        labels_path: str,
    ) -> "MmapTensorDataset":
        """Save tensors to disk as .npy and return a MmapTensorDataset."""
        Path(data_path).parent.mkdir(parents=True, exist_ok=True)
        np.save(data_path, data)
        np.save(labels_path, labels)
        return MmapTensorDataset(data_path, labels_path)
