#!/usr/bin/env python3
"""Main benchmark: naive vs optimized data loading for vision and NLP."""

from __future__ import annotations

import time

import torch
import torch.nn as nn

from dataloader_opt.config import LoaderConfig
from dataloader_opt.datasets.synthetic_vision import SyntheticImageDataset
from dataloader_opt.datasets.synthetic_nlp import SyntheticTextDataset
from dataloader_opt.batching.collate import dynamic_pad_collate_fn, compute_padding_waste
from dataloader_opt.loading.optimized_loader import create_optimized_loader, create_naive_loader
from dataloader_opt.profiling.dataloader_profiler import ProfiledDataLoader
from dataloader_opt.profiling.report import ProfilingReport
from dataloader_opt.profiling.timer import CPUTimer


class SimpleCNN(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Linear(16 * 4 * 4, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x.view(x.size(0), -1))


class SimpleLSTM(nn.Module):
    def __init__(self, vocab_size: int = 30_000, embed_dim: int = 64,
                 hidden_dim: int = 128, num_classes: int = 10) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        x = self.embedding(input_ids)
        packed = nn.utils.rnn.pack_padded_sequence(
            x, lengths.cpu().clamp(min=1), batch_first=True, enforce_sorted=False
        )
        _, (h, _) = self.lstm(packed)
        return self.classifier(h.squeeze(0))


def _transfer_to_device(batch, device):
    if isinstance(batch, dict):
        return {k: v.to(device) if isinstance(v, torch.Tensor) else v
                for k, v in batch.items()}
    elif isinstance(batch, (list, tuple)):
        return [v.to(device) if isinstance(v, torch.Tensor) else v for v in batch]
    return batch


def run_vision_benchmark(config: LoaderConfig) -> dict:
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    dataset = SyntheticImageDataset(
        size=config.dataset_size,
        image_size=config.image_size,
        num_classes=config.num_classes,
    )
    model = SimpleCNN(num_classes=config.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

    results = {}

    for mode in ("naive", "optimized"):
        if mode == "naive":
            raw_loader = create_naive_loader(dataset, config)
        else:
            opt_config = LoaderConfig(
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                pin_memory=config.pin_memory,
                persistent_workers=config.persistent_workers,
                prefetch_factor=config.prefetch_factor,
                use_cuda_prefetch=config.use_cuda_prefetch,
                device=config.device,
                dataset_size=config.dataset_size,
                num_classes=config.num_classes,
                image_size=config.image_size,
            )
            raw_loader = create_optimized_loader(dataset, opt_config)

        profiled = ProfiledDataLoader(
            raw_loader, device=device, warmup_batches=config.warmup_batches,
        )

        model.train()
        total_start = time.perf_counter()

        for epoch in range(config.num_epochs):
            for batch_idx, batch in enumerate(profiled):
                if isinstance(batch, dict):
                    images, labels = batch["images"], batch["labels"]
                else:
                    images, labels = batch
                images = images.to(device)
                labels = labels.to(device)

                timer = CPUTimer()
                timer.start()
                output = model(images)
                loss = criterion(output, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                timer.stop()

                if batch_idx >= config.warmup_batches:
                    profiled.record_compute(timer.elapsed_ms)

        total_time = (time.perf_counter() - total_start) * 1000
        results[mode] = {
            "timings": profiled.get_timings(),
            "total_ms": total_time,
        }

    return results


def run_nlp_benchmark(config: LoaderConfig) -> dict:
    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    dataset = SyntheticTextDataset(
        size=config.dataset_size,
        vocab_size=config.vocab_size,
        max_seq_len=config.max_seq_len,
        num_classes=config.num_classes,
    )
    lengths = dataset.get_sequence_lengths()
    model = SimpleLSTM(
        vocab_size=config.vocab_size, num_classes=config.num_classes
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    results = {}

    for mode in ("naive", "optimized"):
        if mode == "naive":
            raw_loader = create_naive_loader(
                dataset, config, collate_fn=dynamic_pad_collate_fn
            )
        else:
            opt_config = LoaderConfig(
                batch_size=config.batch_size,
                num_workers=config.num_workers,
                pin_memory=config.pin_memory,
                persistent_workers=config.persistent_workers,
                prefetch_factor=config.prefetch_factor,
                use_cuda_prefetch=config.use_cuda_prefetch,
                use_bucket_batching=True,
                num_buckets=config.num_buckets,
                device=config.device,
                dataset_size=config.dataset_size,
                num_classes=config.num_classes,
                vocab_size=config.vocab_size,
                max_seq_len=config.max_seq_len,
            )
            raw_loader = create_optimized_loader(
                dataset, opt_config,
                collate_fn=dynamic_pad_collate_fn,
                lengths=lengths,
            )

        profiled = ProfiledDataLoader(
            raw_loader, device=device, warmup_batches=config.warmup_batches,
        )

        model.train()
        total_start = time.perf_counter()

        for epoch in range(config.num_epochs):
            for batch_idx, batch in enumerate(profiled):
                batch = _transfer_to_device(batch, device)
                input_ids = batch["input_ids"]
                batch_lengths = batch["lengths"]
                labels = batch["labels"]

                timer = CPUTimer()
                timer.start()
                output = model(input_ids, batch_lengths)
                loss = criterion(output, labels)
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                timer.stop()

                if batch_idx >= config.warmup_batches:
                    profiled.record_compute(timer.elapsed_ms)

        total_time = (time.perf_counter() - total_start) * 1000
        results[mode] = {
            "timings": profiled.get_timings(),
            "total_ms": total_time,
        }

    return results


def print_comparison(results: dict, workload: str) -> None:
    print(f"\n{'=' * 70}")
    print(f"  {workload} Benchmark: Naive vs Optimized")
    print(f"{'=' * 70}")
    print(f"  {'Metric':<30} {'Naive':>15} {'Optimized':>15}")
    print(f"  {'-' * 60}")

    for mode in ("naive", "optimized"):
        timings = results[mode]["timings"]
        total = results[mode]["total_ms"]
        load_pct = (timings["data_loading"].total_ms / total * 100) if total > 0 else 0
        print(f"  {'Total time (ms)':<30} " if mode == "naive" else "", end="")

    naive_total = results["naive"]["total_ms"]
    opt_total = results["optimized"]["total_ms"]
    print(f"  {'Total time (ms)':<30} {naive_total:>14.0f}  {opt_total:>14.0f}")

    naive_load = results["naive"]["timings"]["data_loading"].total_ms
    opt_load = results["optimized"]["timings"]["data_loading"].total_ms
    print(f"  {'Data loading (ms)':<30} {naive_load:>14.0f}  {opt_load:>14.0f}")

    naive_load_pct = naive_load / naive_total * 100 if naive_total > 0 else 0
    opt_load_pct = opt_load / opt_total * 100 if opt_total > 0 else 0
    print(f"  {'Data loading (%)':<30} {naive_load_pct:>13.1f}%  {opt_load_pct:>13.1f}%")

    naive_compute = results["naive"]["timings"]["compute"].total_ms
    opt_compute = results["optimized"]["timings"]["compute"].total_ms
    print(f"  {'Compute (ms)':<30} {naive_compute:>14.0f}  {opt_compute:>14.0f}")

    speedup = naive_total / opt_total if opt_total > 0 else float("inf")
    print(f"  {'Speedup':<30} {'':>15} {speedup:>14.2f}x")
    print(f"{'=' * 70}\n")


def main() -> None:
    config = LoaderConfig(
        batch_size=64,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        use_cuda_prefetch=True,
        num_buckets=10,
        dataset_size=2000,
        num_classes=10,
        num_epochs=2,
        warmup_batches=3,
    )

    print("Running Vision benchmark...")
    vision_results = run_vision_benchmark(config)
    print_comparison(vision_results, "Vision")

    print("Running NLP benchmark...")
    nlp_results = run_nlp_benchmark(config)
    print_comparison(nlp_results, "NLP")

    # Generate report
    report = ProfilingReport(name="Naive vs Optimized Comparison")
    for workload, results in [("Vision", vision_results), ("NLP", nlp_results)]:
        for mode in ("naive", "optimized"):
            report.add_section(
                f"{workload} ({mode})", results[mode]["timings"]
            )
    report.print_summary()


if __name__ == "__main__":
    main()
