"""CUDA and CPU prefetchers for overlapping data transfer with compute."""

from __future__ import annotations

import queue
import threading
from typing import Any, Dict, Iterator, Optional, Union

import torch


def _to_device(
    batch: Any, device: torch.device, non_blocking: bool = True
) -> Any:
    """Recursively move batch tensors to device."""
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=non_blocking)
    elif isinstance(batch, dict):
        return {k: _to_device(v, device, non_blocking) for k, v in batch.items()}
    elif isinstance(batch, (list, tuple)):
        moved = [_to_device(v, device, non_blocking) for v in batch]
        return type(batch)(moved)
    return batch


class CUDAPrefetcher:
    """Prefetches batches to GPU using a non-default CUDA stream.

    Overlaps H2D transfer with the current computation step. Falls back
    to BackgroundPrefetcher if CUDA is not available.
    """

    def __init__(
        self,
        loader: Any,
        device: Optional[torch.device] = None,
    ) -> None:
        self.loader = loader
        if device is None:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = device
        self._use_cuda = device.type == "cuda" and torch.cuda.is_available()

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator:
        if not self._use_cuda:
            # CPU fallback: just move to device synchronously
            for batch in self.loader:
                yield _to_device(batch, self.device, non_blocking=False)
            return

        stream = torch.cuda.Stream()
        iterator = iter(self.loader)

        # Prefetch first batch
        try:
            next_batch = next(iterator)
        except StopIteration:
            return

        with torch.cuda.stream(stream):
            next_batch = _to_device(next_batch, self.device)

        for batch in iterator:
            torch.cuda.current_stream().wait_stream(stream)
            current_batch = next_batch

            # Prefetch next batch
            with torch.cuda.stream(stream):
                next_batch = _to_device(batch, self.device)

            yield current_batch

        # Yield the last prefetched batch
        torch.cuda.current_stream().wait_stream(stream)
        yield next_batch


class BackgroundPrefetcher:
    """CPU-side prefetcher using a background thread and queue.

    Useful when CUDA is not available but you still want to overlap
    data loading with processing.
    """

    def __init__(
        self,
        loader: Any,
        buffer_size: int = 2,
    ) -> None:
        self.loader = loader
        self.buffer_size = buffer_size

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator:
        q: queue.Queue = queue.Queue(maxsize=self.buffer_size)
        sentinel = object()

        def _producer():
            try:
                for batch in self.loader:
                    q.put(batch)
            except Exception as e:
                q.put(e)
            finally:
                q.put(sentinel)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()

        while True:
            item = q.get()
            if item is sentinel:
                break
            if isinstance(item, Exception):
                raise item
            yield item

        thread.join(timeout=5)
