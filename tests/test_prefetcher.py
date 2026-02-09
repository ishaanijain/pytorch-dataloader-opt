"""Tests for CUDAPrefetcher and BackgroundPrefetcher."""

import torch
import pytest

from dataloader_opt.loading.prefetcher import (
    CUDAPrefetcher,
    BackgroundPrefetcher,
    _to_device,
)


class TestToDevice:
    def test_tensor(self):
        t = torch.tensor([1, 2, 3])
        result = _to_device(t, torch.device("cpu"), non_blocking=False)
        assert torch.equal(result, t)

    def test_dict(self):
        batch = {"a": torch.tensor([1]), "b": torch.tensor([2])}
        result = _to_device(batch, torch.device("cpu"), non_blocking=False)
        assert torch.equal(result["a"], batch["a"])
        assert torch.equal(result["b"], batch["b"])

    def test_list(self):
        batch = [torch.tensor([1]), torch.tensor([2])]
        result = _to_device(batch, torch.device("cpu"), non_blocking=False)
        assert torch.equal(result[0], batch[0])
        assert isinstance(result, list)

    def test_tuple(self):
        batch = (torch.tensor([1]), torch.tensor([2]))
        result = _to_device(batch, torch.device("cpu"), non_blocking=False)
        assert isinstance(result, tuple)

    def test_non_tensor_passthrough(self):
        assert _to_device(42, torch.device("cpu")) == 42
        assert _to_device("hello", torch.device("cpu")) == "hello"


class TestBackgroundPrefetcher:
    def test_iterates_all(self):
        data = [torch.tensor([i]) for i in range(10)]
        prefetcher = BackgroundPrefetcher(data, buffer_size=3)
        results = list(prefetcher)
        assert len(results) == 10
        for i, r in enumerate(results):
            assert r.item() == i

    def test_empty_loader(self):
        prefetcher = BackgroundPrefetcher([], buffer_size=2)
        assert list(prefetcher) == []

    def test_len(self):
        data = list(range(5))
        prefetcher = BackgroundPrefetcher(data)
        assert len(prefetcher) == 5


class TestCUDAPrefetcher:
    def test_cpu_fallback(self):
        """On CPU-only machines, CUDAPrefetcher falls back to sync transfer."""
        data = [torch.tensor([i]) for i in range(5)]
        prefetcher = CUDAPrefetcher(data, device=torch.device("cpu"))
        results = list(prefetcher)
        assert len(results) == 5
        for i, r in enumerate(results):
            assert r.item() == i

    def test_empty(self):
        prefetcher = CUDAPrefetcher([], device=torch.device("cpu"))
        assert list(prefetcher) == []

    def test_dict_batch(self):
        data = [{"x": torch.tensor([i]), "y": torch.tensor([i * 2])} for i in range(3)]
        prefetcher = CUDAPrefetcher(data, device=torch.device("cpu"))
        results = list(prefetcher)
        assert len(results) == 3
        assert results[0]["x"].item() == 0
        assert results[2]["y"].item() == 4
