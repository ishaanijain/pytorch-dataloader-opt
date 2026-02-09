"""Tests for the profiling module: timers and ProfiledDataLoader."""

import time

import pytest
import torch

from dataloader_opt.profiling.timer import CPUTimer, TimerAccumulator
from dataloader_opt.profiling.dataloader_profiler import ProfiledDataLoader
from dataloader_opt.profiling.report import ProfilingReport


class TestCPUTimer:
    def test_context_manager(self):
        with CPUTimer() as t:
            time.sleep(0.01)
        assert t.elapsed_ms > 5  # at least 5ms for a 10ms sleep

    def test_start_stop(self):
        t = CPUTimer()
        t.start()
        time.sleep(0.01)
        elapsed = t.stop()
        assert elapsed > 5
        assert t.elapsed_ms == elapsed

    def test_stop_without_start(self):
        t = CPUTimer()
        assert t.stop() == 0.0


class TestTimerAccumulator:
    def test_basic_stats(self):
        acc = TimerAccumulator(name="test")
        for v in [10.0, 20.0, 30.0]:
            acc.add(v)

        assert acc.count == 3
        assert acc.total_ms == 60.0
        assert abs(acc.mean_ms - 20.0) < 1e-6
        assert acc.min_ms == 10.0
        assert acc.max_ms == 30.0
        assert acc.p95_ms >= 28.0

    def test_empty(self):
        acc = TimerAccumulator(name="empty")
        assert acc.count == 0
        assert acc.total_ms == 0.0
        assert acc.mean_ms == 0.0
        assert acc.std_ms == 0.0

    def test_summary(self):
        acc = TimerAccumulator(name="test")
        acc.add(5.0)
        s = acc.summary()
        assert s["name"] == "test"
        assert s["count"] == 1
        assert s["total_ms"] == 5.0

    def test_reset(self):
        acc = TimerAccumulator(name="test")
        acc.add(5.0)
        acc.reset()
        assert acc.count == 0


class TestProfiledDataLoader:
    def test_iterates_all_batches(self):
        fake_loader = [[1, 2], [3, 4], [5, 6]]
        profiled = ProfiledDataLoader(fake_loader, warmup_batches=0)
        batches = list(profiled)
        assert len(batches) == 3
        assert batches[0] == [1, 2]

    def test_timing_recorded(self):
        fake_loader = list(range(10))
        profiled = ProfiledDataLoader(fake_loader, warmup_batches=2)
        for batch in profiled:
            pass
        # After warmup, should have recorded load times
        timings = profiled.get_timings()
        # 10 batches total, 2 warmup, the first measurement starts after warmup
        assert timings["data_loading"].count > 0

    def test_record_compute(self):
        fake_loader = [1]
        profiled = ProfiledDataLoader(fake_loader, warmup_batches=0)
        for _ in profiled:
            pass
        profiled.record_compute(42.0)
        assert profiled.compute_timer.count == 1
        assert profiled.compute_timer.measurements[0] == 42.0


class TestProfilingReport:
    def test_report_json(self):
        report = ProfilingReport(name="Test Report")
        acc = TimerAccumulator(name="phase1")
        acc.add(10.0)
        report.add_section("section1", {"phase1": acc})
        json_str = report.to_json()
        assert "Test Report" in json_str
        assert "phase1" in json_str

    def test_time_breakdown(self):
        report = ProfilingReport()
        a = TimerAccumulator(name="a")
        a.add(30.0)
        b = TimerAccumulator(name="b")
        b.add(70.0)
        report.add_section("test", {"a": a, "b": b})
        breakdown = report.time_breakdown("test")
        assert abs(breakdown["a"] - 30.0) < 0.1
        assert abs(breakdown["b"] - 70.0) < 0.1
