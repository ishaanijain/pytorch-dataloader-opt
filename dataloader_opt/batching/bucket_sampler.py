"""Bucket-based batch sampler that groups sequences by length to minimize padding."""

from __future__ import annotations

import math
from typing import Iterator, List, Optional, Sequence

import numpy as np
from torch.utils.data import Sampler


class BucketBatchSampler(Sampler[List[int]]):
    """Groups dataset indices into length buckets, then forms batches within buckets.

    This minimizes padding waste by ensuring sequences in the same batch have
    similar lengths. Bucket boundaries can be provided explicitly or auto-computed
    from quantiles of the length distribution.

    Per epoch: shuffles intra-bucket order, then shuffles the order of batches
    across buckets for randomness while preserving length locality within batches.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        num_buckets: int = 10,
        bucket_boundaries: Optional[List[int]] = None,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.num_buckets = num_buckets
        self.drop_last = drop_last
        self._rng = np.random.RandomState(seed)
        self._epoch = 0

        if bucket_boundaries is not None:
            self.bucket_boundaries = sorted(bucket_boundaries)
        else:
            quantiles = np.linspace(0, 100, num_buckets + 1)
            self.bucket_boundaries = list(np.percentile(self.lengths, quantiles))

        # Assign each index to a bucket
        self.buckets: List[List[int]] = [[] for _ in range(len(self.bucket_boundaries))]
        bucket_edges = self.bucket_boundaries
        for idx, length in enumerate(self.lengths):
            bucket_id = np.searchsorted(bucket_edges, length, side="right") - 1
            bucket_id = max(0, min(bucket_id, len(self.buckets) - 1))
            self.buckets[bucket_id].append(idx)

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.RandomState(self._rng.randint(0, 2**31) + self._epoch)
        batches: List[List[int]] = []

        for bucket in self.buckets:
            if len(bucket) == 0:
                continue
            indices = np.array(bucket)
            rng.shuffle(indices)

            for start in range(0, len(indices), self.batch_size):
                batch = indices[start : start + self.batch_size].tolist()
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)

        # Shuffle batch order across buckets
        rng.shuffle(batches)
        self._epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        total = 0
        for bucket in self.buckets:
            n_batches = len(bucket) // self.batch_size
            if not self.drop_last and len(bucket) % self.batch_size != 0:
                n_batches += 1
            total += n_batches
        return total

    def set_epoch(self, epoch: int) -> None:
        """Set epoch for deterministic shuffling."""
        self._epoch = epoch
