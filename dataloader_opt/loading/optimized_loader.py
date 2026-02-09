"""Factory functions for creating naive and optimized DataLoaders."""

from __future__ import annotations

from typing import Any, Callable, Optional

import torch
from torch.utils.data import DataLoader, Dataset

from dataloader_opt.config import LoaderConfig
from dataloader_opt.batching.bucket_sampler import BucketBatchSampler
from dataloader_opt.batching.sorted_sampler import ApproximateSortedBatchSampler
from dataloader_opt.batching.collate import dynamic_pad_collate_fn
from dataloader_opt.loading.prefetcher import CUDAPrefetcher, BackgroundPrefetcher


def create_optimized_loader(
    dataset: Dataset,
    config: LoaderConfig,
    collate_fn: Optional[Callable] = None,
    lengths: Optional[Any] = None,
) -> Any:
    """Create an optimized DataLoader with smart batching and prefetching.

    For NLP datasets (when ``lengths`` is provided and bucket/sorted batching
    is enabled), uses BucketBatchSampler or ApproximateSortedBatchSampler.

    Wraps the DataLoader with CUDAPrefetcher when ``use_cuda_prefetch`` is True
    and CUDA is available.
    """
    loader_kwargs: dict = {
        "num_workers": config.num_workers,
        "pin_memory": config.pin_memory,
    }

    if config.num_workers > 0:
        loader_kwargs["persistent_workers"] = config.persistent_workers
        if config.prefetch_factor is not None:
            loader_kwargs["prefetch_factor"] = config.prefetch_factor

    batch_sampler = None

    if lengths is not None and config.use_bucket_batching:
        batch_sampler = BucketBatchSampler(
            lengths=lengths,
            batch_size=config.batch_size,
            num_buckets=config.num_buckets,
            bucket_boundaries=config.bucket_boundaries,
            drop_last=config.drop_last,
        )
    elif lengths is not None and config.use_sorted_batching:
        batch_sampler = ApproximateSortedBatchSampler(
            lengths=lengths,
            batch_size=config.batch_size,
            mega_batch_size=config.mega_batch_size,
            drop_last=config.drop_last,
        )

    if batch_sampler is not None:
        loader_kwargs["batch_sampler"] = batch_sampler
        if collate_fn is None:
            collate_fn = dynamic_pad_collate_fn
    else:
        loader_kwargs["batch_size"] = config.batch_size
        loader_kwargs["shuffle"] = True
        loader_kwargs["drop_last"] = config.drop_last

    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn

    loader = DataLoader(dataset, **loader_kwargs)

    # Wrap with prefetcher
    device = torch.device(config.device if torch.cuda.is_available() and config.device == "cuda" else "cpu")
    if config.use_cuda_prefetch:
        if device.type == "cuda":
            return CUDAPrefetcher(loader, device=device)
        else:
            return BackgroundPrefetcher(loader)

    return loader


def create_naive_loader(
    dataset: Dataset,
    config: LoaderConfig,
    collate_fn: Optional[Callable] = None,
) -> DataLoader:
    """Create a naive (unoptimized) DataLoader for baseline comparison."""
    naive_config = config.as_naive()

    loader_kwargs: dict = {
        "batch_size": naive_config.batch_size,
        "num_workers": 0,
        "pin_memory": False,
        "shuffle": True,
        "drop_last": naive_config.drop_last,
    }

    if collate_fn is not None:
        loader_kwargs["collate_fn"] = collate_fn

    return DataLoader(dataset, **loader_kwargs)
