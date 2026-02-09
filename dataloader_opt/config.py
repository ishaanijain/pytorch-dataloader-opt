"""Central configuration dataclass for all data-loading tuning knobs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


@dataclass
class LoaderConfig:
    """All tuning knobs for the optimized data-loading pipeline."""

    # DataLoader basics
    batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = True
    persistent_workers: bool = True
    prefetch_factor: int = 2
    drop_last: bool = False

    # Bucket batching (NLP)
    use_bucket_batching: bool = False
    num_buckets: int = 10
    bucket_boundaries: Optional[List[int]] = None  # auto-compute from quantiles if None

    # Sorted batching
    use_sorted_batching: bool = False
    mega_batch_size: int = 50  # for ApproximateSortedBatchSampler

    # CUDA prefetching
    use_cuda_prefetch: bool = True

    # Augmentation
    use_parallel_augmentation: bool = False
    augmentation_workers: int = 4

    # Profiling
    enable_profiling: bool = True

    # Dataset settings
    image_size: tuple = (3, 224, 224)
    vocab_size: int = 30_000
    max_seq_len: int = 512

    # Synthetic dataset sizes
    dataset_size: int = 10_000
    num_classes: int = 10

    # Benchmark
    num_epochs: int = 3
    warmup_batches: int = 5

    # Device
    device: str = "cuda"

    def as_naive(self) -> "LoaderConfig":
        """Return a copy configured as a naive (unoptimized) loader."""
        return LoaderConfig(
            batch_size=self.batch_size,
            num_workers=0,
            pin_memory=False,
            persistent_workers=False,
            prefetch_factor=None,
            drop_last=self.drop_last,
            use_bucket_batching=False,
            use_sorted_batching=False,
            use_cuda_prefetch=False,
            use_parallel_augmentation=False,
            enable_profiling=self.enable_profiling,
            image_size=self.image_size,
            vocab_size=self.vocab_size,
            max_seq_len=self.max_seq_len,
            dataset_size=self.dataset_size,
            num_classes=self.num_classes,
            num_epochs=self.num_epochs,
            warmup_batches=self.warmup_batches,
            device=self.device,
        )
