#!/usr/bin/env python3
"""Benchmark: augmentation strategy comparison (serial vs workers vs pool)."""

from __future__ import annotations

import time

import torch
from torch.utils.data import DataLoader

from dataloader_opt.config import LoaderConfig
from dataloader_opt.datasets.synthetic_vision import SyntheticImageDataset
from dataloader_opt.augmentation.vision_transforms import (
    HeavyVisionTransform,
    LightVisionTransform,
)
from dataloader_opt.augmentation.parallel_augmentor import ParallelAugmentor
from dataloader_opt.profiling.timer import CPUTimer


def bench_serial(dataset: SyntheticImageDataset, config: LoaderConfig) -> dict:
    """Baseline: single-process DataLoader with heavy transforms."""
    loader = DataLoader(
        dataset, batch_size=config.batch_size, num_workers=0, shuffle=True
    )
    return _iterate_loader(loader, "Serial (num_workers=0)")


def bench_workers(dataset: SyntheticImageDataset, config: LoaderConfig) -> dict:
    """Multi-worker DataLoader (transforms run in worker processes)."""
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        persistent_workers=config.persistent_workers,
        shuffle=True,
    )
    return _iterate_loader(loader, f"Workers (num_workers={config.num_workers})")


def bench_parallel_augmentor(
    dataset_no_transform: SyntheticImageDataset,
    transform: HeavyVisionTransform,
    config: LoaderConfig,
) -> dict:
    """ParallelAugmentor applied batch-level after loading."""
    loader = DataLoader(
        dataset_no_transform,
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        pin_memory=config.pin_memory,
        persistent_workers=config.persistent_workers,
        shuffle=True,
    )
    augmentor = ParallelAugmentor(
        transform=transform, max_workers=config.augmentation_workers
    )

    timer = CPUTimer()
    timer.start()
    total_batches = 0

    for images, labels in loader:
        image_list = [images[i] for i in range(images.size(0))]
        augmented = augmentor.augment_batch(image_list)
        _ = torch.stack(augmented)
        total_batches += 1

    timer.stop()
    augmentor.shutdown()

    return {
        "name": f"ParallelAugmentor (workers={config.augmentation_workers})",
        "total_ms": timer.elapsed_ms,
        "batches": total_batches,
        "ms_per_batch": timer.elapsed_ms / max(total_batches, 1),
    }


def _iterate_loader(loader, name: str) -> dict:
    timer = CPUTimer()
    timer.start()
    total_batches = 0

    for batch in loader:
        total_batches += 1

    timer.stop()
    return {
        "name": name,
        "total_ms": timer.elapsed_ms,
        "batches": total_batches,
        "ms_per_batch": timer.elapsed_ms / max(total_batches, 1),
    }


def main() -> None:
    config = LoaderConfig(
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        augmentation_workers=4,
        dataset_size=1000,
    )

    heavy = HeavyVisionTransform(image_size=224)
    dataset_heavy = SyntheticImageDataset(
        size=config.dataset_size, transform=heavy
    )
    dataset_plain = SyntheticImageDataset(size=config.dataset_size)

    results = [
        bench_serial(dataset_heavy, config),
        bench_workers(dataset_heavy, config),
        bench_parallel_augmentor(dataset_plain, heavy, config),
    ]

    print(f"\n{'=' * 65}")
    print("  Vision Augmentation Strategy Comparison")
    print(f"{'=' * 65}")
    print(f"  {'Strategy':<45} {'Total (ms)':>10} {'ms/batch':>10}")
    print(f"  {'-' * 65}")
    for r in results:
        print(f"  {r['name']:<45} {r['total_ms']:>10.0f} {r['ms_per_batch']:>10.1f}")
    print(f"{'=' * 65}\n")


if __name__ == "__main__":
    main()
