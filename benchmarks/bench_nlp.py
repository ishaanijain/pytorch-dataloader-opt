#!/usr/bin/env python3
"""Benchmark: batching strategy comparison (random vs sorted vs bucket)."""

from __future__ import annotations

import time

import torch
from torch.utils.data import DataLoader

from dataloader_opt.config import LoaderConfig
from dataloader_opt.datasets.synthetic_nlp import SyntheticTextDataset
from dataloader_opt.batching.bucket_sampler import BucketBatchSampler
from dataloader_opt.batching.sorted_sampler import (
    SortedBatchSampler,
    ApproximateSortedBatchSampler,
)
from dataloader_opt.batching.collate import dynamic_pad_collate_fn, compute_padding_waste
from dataloader_opt.profiling.timer import CPUTimer


def _run_strategy(loader, name: str) -> dict:
    timer = CPUTimer()
    timer.start()
    total_batches = 0
    total_waste = 0.0
    total_tokens = 0

    for batch in loader:
        waste = compute_padding_waste(batch)
        total_waste += waste
        total_tokens += batch["input_ids"].numel()
        total_batches += 1

    timer.stop()

    avg_waste = total_waste / max(total_batches, 1)
    return {
        "name": name,
        "total_ms": timer.elapsed_ms,
        "batches": total_batches,
        "ms_per_batch": timer.elapsed_ms / max(total_batches, 1),
        "avg_padding_waste": avg_waste,
        "total_tokens": total_tokens,
    }


def main() -> None:
    config = LoaderConfig(
        batch_size=64,
        num_workers=0,
        dataset_size=5000,
        num_buckets=10,
    )

    dataset = SyntheticTextDataset(
        size=config.dataset_size,
        vocab_size=config.vocab_size,
        max_seq_len=config.max_seq_len,
        num_classes=config.num_classes,
    )
    lengths = dataset.get_sequence_lengths()

    # 1. Random batching
    random_loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=dynamic_pad_collate_fn,
    )

    # 2. Sorted batching
    sorted_sampler = SortedBatchSampler(
        lengths=lengths, batch_size=config.batch_size
    )
    sorted_loader = DataLoader(
        dataset, batch_sampler=sorted_sampler, collate_fn=dynamic_pad_collate_fn
    )

    # 3. Approximate sorted batching
    approx_sampler = ApproximateSortedBatchSampler(
        lengths=lengths, batch_size=config.batch_size, mega_batch_size=50
    )
    approx_loader = DataLoader(
        dataset, batch_sampler=approx_sampler, collate_fn=dynamic_pad_collate_fn
    )

    # 4. Bucket batching
    bucket_sampler = BucketBatchSampler(
        lengths=lengths,
        batch_size=config.batch_size,
        num_buckets=config.num_buckets,
    )
    bucket_loader = DataLoader(
        dataset, batch_sampler=bucket_sampler, collate_fn=dynamic_pad_collate_fn
    )

    results = [
        _run_strategy(random_loader, "Random batching"),
        _run_strategy(sorted_loader, "Sorted batching"),
        _run_strategy(approx_loader, "Approx. sorted (mega=50)"),
        _run_strategy(bucket_loader, f"Bucket batching (k={config.num_buckets})"),
    ]

    print(f"\n{'=' * 80}")
    print("  NLP Batching Strategy Comparison")
    print(f"{'=' * 80}")
    print(f"  {'Strategy':<30} {'Total (ms)':>10} {'ms/batch':>10} "
          f"{'Pad waste':>10} {'Tokens':>12}")
    print(f"  {'-' * 75}")
    for r in results:
        print(
            f"  {r['name']:<30} {r['total_ms']:>10.0f} "
            f"{r['ms_per_batch']:>10.1f} {r['avg_padding_waste']:>9.1%} "
            f"{r['total_tokens']:>12,}"
        )
    print(f"{'=' * 80}\n")


if __name__ == "__main__":
    main()
