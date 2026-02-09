"""Timing utilities: CPU, CUDA, and accumulator for statistics."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np
import torch


class CPUTimer:
    """High-resolution CPU timer using perf_counter_ns, usable as a context manager."""

    def __init__(self) -> None:
        self._start: Optional[int] = None
        self.elapsed_ms: float = 0.0

    def start(self) -> None:
        self._start = time.perf_counter_ns()

    def stop(self) -> float:
        if self._start is None:
            return 0.0
        elapsed_ns = time.perf_counter_ns() - self._start
        self.elapsed_ms = elapsed_ns / 1e6
        self._start = None
        return self.elapsed_ms

    def __enter__(self) -> "CPUTimer":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()


class CUDATimer:
    """CUDA event-based timer for accurate GPU timing, usable as a context manager."""

    def __init__(self) -> None:
        self._start_event: Optional[torch.cuda.Event] = None
        self._end_event: Optional[torch.cuda.Event] = None
        self.elapsed_ms: float = 0.0

    def start(self) -> None:
        self._start_event = torch.cuda.Event(enable_timing=True)
        self._end_event = torch.cuda.Event(enable_timing=True)
        self._start_event.record()

    def stop(self) -> float:
        if self._start_event is None or self._end_event is None:
            return 0.0
        self._end_event.record()
        torch.cuda.synchronize()
        self.elapsed_ms = self._start_event.elapsed_time(self._end_event)
        return self.elapsed_ms

    def __enter__(self) -> "CUDATimer":
        self.start()
        return self

    def __exit__(self, *args) -> None:
        self.stop()


@dataclass
class TimerAccumulator:
    """Accumulates timing measurements and provides statistics."""

    name: str = ""
    measurements: List[float] = field(default_factory=list)

    def add(self, elapsed_ms: float) -> None:
        self.measurements.append(elapsed_ms)

    @property
    def count(self) -> int:
        return len(self.measurements)

    @property
    def total_ms(self) -> float:
        return sum(self.measurements) if self.measurements else 0.0

    @property
    def mean_ms(self) -> float:
        return float(np.mean(self.measurements)) if self.measurements else 0.0

    @property
    def std_ms(self) -> float:
        return float(np.std(self.measurements)) if len(self.measurements) > 1 else 0.0

    @property
    def p95_ms(self) -> float:
        return float(np.percentile(self.measurements, 95)) if self.measurements else 0.0

    @property
    def min_ms(self) -> float:
        return float(np.min(self.measurements)) if self.measurements else 0.0

    @property
    def max_ms(self) -> float:
        return float(np.max(self.measurements)) if self.measurements else 0.0

    def summary(self) -> dict:
        return {
            "name": self.name,
            "count": self.count,
            "total_ms": self.total_ms,
            "mean_ms": self.mean_ms,
            "std_ms": self.std_ms,
            "p95_ms": self.p95_ms,
            "min_ms": self.min_ms,
            "max_ms": self.max_ms,
        }

    def reset(self) -> None:
        self.measurements.clear()
