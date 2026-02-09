"""Synthetic image dataset for benchmarking vision data-loading pipelines."""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

import torch
from torch.utils.data import Dataset


class SyntheticImageDataset(Dataset):
    """Random RGB images with optional simulated I/O delay.

    Each sample is a (image_tensor, label) pair. Images are generated once
    at construction time for reproducibility, or lazily per-access if
    ``generate_on_access`` is True.
    """

    def __init__(
        self,
        size: int = 10_000,
        image_size: Tuple[int, int, int] = (3, 224, 224),
        num_classes: int = 10,
        transform: Optional[Callable] = None,
        io_delay_ms: float = 0.0,
        generate_on_access: bool = False,
        seed: int = 42,
    ) -> None:
        self.size = size
        self.image_size = image_size
        self.num_classes = num_classes
        self.transform = transform
        self.io_delay_ms = io_delay_ms
        self.generate_on_access = generate_on_access
        self.seed = seed

        self._rng = torch.Generator().manual_seed(seed)
        self.labels = torch.randint(0, num_classes, (size,), generator=self._rng)

        if not generate_on_access:
            self.images = torch.randint(
                0, 256, (size, *image_size), dtype=torch.uint8, generator=self._rng
            )
        else:
            self.images = None

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        if self.io_delay_ms > 0:
            time.sleep(self.io_delay_ms / 1000.0)

        if self.generate_on_access:
            rng = torch.Generator().manual_seed(self.seed + idx)
            image = torch.randint(
                0, 256, self.image_size, dtype=torch.uint8, generator=rng
            )
        else:
            image = self.images[idx]

        image = image.float() / 255.0

        if self.transform is not None:
            image = self.transform(image)

        return image, int(self.labels[idx])
