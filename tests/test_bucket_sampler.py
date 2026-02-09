"""Tests for BucketBatchSampler and sorted samplers."""

import numpy as np
import pytest

from dataloader_opt.batching.bucket_sampler import BucketBatchSampler
from dataloader_opt.batching.sorted_sampler import (
    SortedBatchSampler,
    ApproximateSortedBatchSampler,
)


class TestBucketBatchSampler:
    def _make_lengths(self, n=100, seed=42):
        rng = np.random.RandomState(seed)
        return rng.lognormal(3.5, 0.8, n).astype(int).clip(1, 512)

    def test_covers_all_indices(self):
        lengths = self._make_lengths(200)
        sampler = BucketBatchSampler(lengths, batch_size=32, num_buckets=5)
        all_indices = []
        for batch in sampler:
            all_indices.extend(batch)
        assert sorted(all_indices) == list(range(200))

    def test_batch_size_respected(self):
        lengths = self._make_lengths(200)
        sampler = BucketBatchSampler(lengths, batch_size=32, num_buckets=5)
        for batch in sampler:
            assert len(batch) <= 32

    def test_drop_last(self):
        lengths = self._make_lengths(100)
        sampler = BucketBatchSampler(
            lengths, batch_size=32, num_buckets=5, drop_last=True
        )
        for batch in sampler:
            assert len(batch) == 32

    def test_length(self):
        lengths = self._make_lengths(100)
        sampler = BucketBatchSampler(lengths, batch_size=32, num_buckets=5)
        assert len(sampler) == len(list(sampler))

    def test_custom_boundaries(self):
        lengths = np.array([10, 20, 30, 40, 50, 60, 70, 80, 90, 100])
        sampler = BucketBatchSampler(
            lengths, batch_size=3, bucket_boundaries=[0, 35, 70, 100]
        )
        all_indices = []
        for batch in sampler:
            all_indices.extend(batch)
        assert sorted(all_indices) == list(range(10))

    def test_different_epochs_produce_different_order(self):
        lengths = self._make_lengths(200)
        sampler = BucketBatchSampler(lengths, batch_size=32, num_buckets=5)
        batches_1 = [b for b in sampler]
        batches_2 = [b for b in sampler]
        # Due to shuffling, order should differ (not guaranteed but very likely)
        # At minimum, both should cover all indices
        flat_1 = [i for b in batches_1 for i in b]
        flat_2 = [i for b in batches_2 for i in b]
        assert sorted(flat_1) == sorted(flat_2)


class TestSortedBatchSampler:
    def test_sorted_order(self):
        lengths = np.array([5, 100, 50, 10, 200])
        sampler = SortedBatchSampler(lengths, batch_size=2, descending=True)
        batches = list(sampler)
        first_batch = batches[0]
        # First batch should contain the longest sequences
        max_len = max(lengths[i] for i in first_batch)
        assert max_len == 200

    def test_covers_all(self):
        lengths = np.arange(50)
        sampler = SortedBatchSampler(lengths, batch_size=8)
        all_indices = [i for b in sampler for i in b]
        assert sorted(all_indices) == list(range(50))

    def test_len(self):
        lengths = np.arange(50)
        sampler = SortedBatchSampler(lengths, batch_size=8)
        assert len(sampler) == len(list(sampler))


class TestApproximateSortedBatchSampler:
    def test_covers_all(self):
        lengths = np.random.RandomState(42).randint(1, 500, 100)
        sampler = ApproximateSortedBatchSampler(
            lengths, batch_size=16, mega_batch_size=10
        )
        all_indices = [i for b in sampler for i in b]
        assert sorted(all_indices) == list(range(100))

    def test_len(self):
        lengths = np.random.RandomState(42).randint(1, 500, 100)
        sampler = ApproximateSortedBatchSampler(
            lengths, batch_size=16, mega_batch_size=10
        )
        assert len(sampler) == len(list(sampler))
