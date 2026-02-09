"""Tests for ParallelAugmentor."""

import torch
import pytest

from dataloader_opt.augmentation.parallel_augmentor import ParallelAugmentor


def _double(x):
    """Simple picklable transform for testing."""
    return x * 2


class TestParallelAugmentor:
    def test_augment_batch_sync(self):
        augmentor = ParallelAugmentor(transform=_double, max_workers=1)
        batch = [torch.tensor([1.0, 2.0]), torch.tensor([3.0, 4.0])]
        results = augmentor.augment_batch_sync(batch)
        assert len(results) == 2
        assert torch.equal(results[0], torch.tensor([2.0, 4.0]))
        assert torch.equal(results[1], torch.tensor([6.0, 8.0]))

    def test_augment_batch_single_item(self):
        """Single-item batches should use serial path."""
        augmentor = ParallelAugmentor(transform=_double, max_workers=4)
        batch = [torch.tensor([5.0])]
        results = augmentor.augment_batch(batch)
        assert len(results) == 1
        assert torch.equal(results[0], torch.tensor([10.0]))

    def test_augment_batch_parallel(self):
        augmentor = ParallelAugmentor(transform=_double, max_workers=2)
        batch = [torch.tensor([float(i)]) for i in range(8)]
        results = augmentor.augment_batch(batch)
        assert len(results) == 8
        for i, r in enumerate(results):
            assert r.item() == float(i) * 2
        augmentor.shutdown()

    def test_shutdown_idempotent(self):
        augmentor = ParallelAugmentor(transform=_double, max_workers=2)
        augmentor.shutdown()
        augmentor.shutdown()  # Should not raise

    def test_empty_batch(self):
        augmentor = ParallelAugmentor(transform=_double, max_workers=2)
        results = augmentor.augment_batch([])
        assert results == []
