"""ProfiledDataLoader: wrapper that measures load, transfer, and compute times."""

from __future__ import annotations

from typing import Any, Callable, Dict, Iterator, Optional

import torch

from dataloader_opt.profiling.timer import CPUTimer, TimerAccumulator


class ProfiledDataLoader:
    """Wraps any iterable (DataLoader, prefetcher) and measures per-batch timing.

    Measures three phases per batch:
    - **data_loading**: time to get the next batch from the underlying iterator
    - **h2d_transfer**: time to move the batch to GPU (if a transfer_fn is provided)
    - **compute**: time for the user's compute step (if step_fn is provided)

    Uses composition, not inheritance, so it works with any iterable.
    """

    def __init__(
        self,
        loader: Any,
        device: Optional[torch.device] = None,
        transfer_fn: Optional[Callable] = None,
        warmup_batches: int = 3,
    ) -> None:
        self.loader = loader
        self.device = device
        self.transfer_fn = transfer_fn
        self.warmup_batches = warmup_batches

        self.load_timer = TimerAccumulator(name="data_loading")
        self.transfer_timer = TimerAccumulator(name="h2d_transfer")
        self.compute_timer = TimerAccumulator(name="compute")

    def reset(self) -> None:
        self.load_timer.reset()
        self.transfer_timer.reset()
        self.compute_timer.reset()

    def __len__(self) -> int:
        return len(self.loader)

    def __iter__(self) -> Iterator:
        """Iterate, measuring data_loading time per batch."""
        timer = CPUTimer()
        for i, batch in enumerate(self.loader):
            if i >= self.warmup_batches:
                self.load_timer.add(timer.elapsed_ms)

            # Measure transfer
            if self.transfer_fn is not None and i >= self.warmup_batches:
                t = CPUTimer()
                t.start()
                batch = self.transfer_fn(batch)
                t.stop()
                self.transfer_timer.add(t.elapsed_ms)
            elif self.transfer_fn is not None:
                batch = self.transfer_fn(batch)

            yield batch

            # Start timing the next data load
            timer.start()

    def record_compute(self, elapsed_ms: float) -> None:
        """Record a compute-phase timing measurement."""
        self.compute_timer.add(elapsed_ms)

    def get_timings(self) -> Dict[str, TimerAccumulator]:
        return {
            "data_loading": self.load_timer,
            "h2d_transfer": self.transfer_timer,
            "compute": self.compute_timer,
        }

    def get_summary(self) -> Dict[str, dict]:
        return {name: acc.summary() for name, acc in self.get_timings().items()}
