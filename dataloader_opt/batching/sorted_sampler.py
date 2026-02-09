"""Sorted batch samplers for maximum padding reduction."""

from __future__ import annotations

from typing import Iterator, List, Sequence

import numpy as np
from torch.utils.data import Sampler


class SortedBatchSampler(Sampler[List[int]]):
    """Sorts all samples by length, then creates sequential batches.

    Achieves maximum padding reduction but introduces no randomness —
    useful for evaluation or as a performance upper bound.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        drop_last: bool = False,
        descending: bool = True,
    ) -> None:
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.drop_last = drop_last
        self.sorted_indices = np.argsort(self.lengths)
        if descending:
            self.sorted_indices = self.sorted_indices[::-1]

    def __iter__(self) -> Iterator[List[int]]:
        for start in range(0, len(self.sorted_indices), self.batch_size):
            batch = self.sorted_indices[start : start + self.batch_size].tolist()
            if self.drop_last and len(batch) < self.batch_size:
                continue
            yield batch

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.sorted_indices) // self.batch_size
        return (len(self.sorted_indices) + self.batch_size - 1) // self.batch_size


class ApproximateSortedBatchSampler(Sampler[List[int]]):
    """Sort within mega-batches for a balance of randomness and padding reduction.

    Splits data into mega-batches of ``mega_batch_size * batch_size`` samples,
    shuffles mega-batch order, sorts within each mega-batch by length, then
    forms sequential batches.
    """

    def __init__(
        self,
        lengths: Sequence[int],
        batch_size: int,
        mega_batch_size: int = 50,
        drop_last: bool = False,
        seed: int = 42,
    ) -> None:
        self.lengths = np.asarray(lengths)
        self.batch_size = batch_size
        self.mega_batch_size = mega_batch_size
        self.drop_last = drop_last
        self._rng = np.random.RandomState(seed)
        self._epoch = 0

    def __iter__(self) -> Iterator[List[int]]:
        rng = np.random.RandomState(self._rng.randint(0, 2**31) + self._epoch)
        indices = np.arange(len(self.lengths))
        rng.shuffle(indices)

        mega_size = self.mega_batch_size * self.batch_size
        batches: List[List[int]] = []

        for mega_start in range(0, len(indices), mega_size):
            mega_batch = indices[mega_start : mega_start + mega_size]
            # Sort within this mega-batch by length
            sorted_order = np.argsort(self.lengths[mega_batch])[::-1]
            mega_batch = mega_batch[sorted_order]

            for start in range(0, len(mega_batch), self.batch_size):
                batch = mega_batch[start : start + self.batch_size].tolist()
                if self.drop_last and len(batch) < self.batch_size:
                    continue
                batches.append(batch)

        self._epoch += 1
        return iter(batches)

    def __len__(self) -> int:
        if self.drop_last:
            return len(self.lengths) // self.batch_size
        return (len(self.lengths) + self.batch_size - 1) // self.batch_size

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
