"""Parallel augmentation using ProcessPoolExecutor on a batch of samples."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import Any, Callable, List, Optional

import torch


def _apply_transform(args: tuple) -> Any:
    """Worker function for parallel transform application."""
    transform, data = args
    return transform(data)


class ParallelAugmentor:
    """Apply a transform to each element of a batch in parallel using processes.

    Useful for batch-level operations (MixUp, CutMix) or heavy per-sample
    transforms that benefit from parallelism beyond DataLoader num_workers.
    """

    def __init__(
        self,
        transform: Callable,
        max_workers: int = 4,
    ) -> None:
        self.transform = transform
        self.max_workers = max_workers
        self._executor: Optional[ProcessPoolExecutor] = None

    def _get_executor(self) -> ProcessPoolExecutor:
        if self._executor is None:
            self._executor = ProcessPoolExecutor(max_workers=self.max_workers)
        return self._executor

    def augment_batch(self, batch: List[Any]) -> List[Any]:
        """Apply transform to each element in parallel."""
        if len(batch) <= 1 or self.max_workers <= 1:
            return [self.transform(item) for item in batch]

        executor = self._get_executor()
        futures = []
        for item in batch:
            future = executor.submit(_apply_transform, (self.transform, item))
            futures.append(future)

        results = [None] * len(futures)
        for i, future in enumerate(futures):
            results[i] = future.result()
        return results

    def augment_batch_sync(self, batch: List[Any]) -> List[Any]:
        """Serial fallback — apply transform sequentially."""
        return [self.transform(item) for item in batch]

    def shutdown(self) -> None:
        if self._executor is not None:
            self._executor.shutdown(wait=False)
            self._executor = None

    def __del__(self) -> None:
        self.shutdown()
