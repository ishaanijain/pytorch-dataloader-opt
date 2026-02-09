#!/usr/bin/env python3
"""Full NLP training loop with bucket batching and profiling."""

from __future__ import annotations

import torch
import torch.nn as nn
from tqdm import tqdm

from dataloader_opt.config import LoaderConfig
from dataloader_opt.datasets.synthetic_nlp import SyntheticTextDataset
from dataloader_opt.batching.collate import dynamic_pad_collate_fn, compute_padding_waste
from dataloader_opt.loading.optimized_loader import create_optimized_loader
from dataloader_opt.profiling.dataloader_profiler import ProfiledDataLoader
from dataloader_opt.profiling.report import ProfilingReport
from dataloader_opt.profiling.timer import CPUTimer


class SmallTransformerClassifier(nn.Module):
    """Tiny transformer-based classifier for demo purposes."""

    def __init__(
        self,
        vocab_size: int = 30_000,
        embed_dim: int = 64,
        num_heads: int = 4,
        hidden_dim: int = 128,
        num_classes: int = 10,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=num_heads, dim_feedforward=hidden_dim,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=1)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.embedding(input_ids)
        # Convert attention_mask to key_padding_mask (True = ignore)
        key_padding_mask = attention_mask == 0
        x = self.encoder(x, src_key_padding_mask=key_padding_mask)
        # Pool over sequence dimension (mean of non-padding tokens)
        mask_expanded = attention_mask.unsqueeze(-1).float()
        x = (x * mask_expanded).sum(dim=1) / mask_expanded.sum(dim=1).clamp(min=1)
        return self.classifier(x)


def main() -> None:
    config = LoaderConfig(
        batch_size=64,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        use_cuda_prefetch=True,
        use_bucket_batching=True,
        num_buckets=10,
        dataset_size=5000,
        vocab_size=30_000,
        max_seq_len=512,
        num_classes=10,
        num_epochs=3,
        warmup_batches=3,
    )

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    dataset = SyntheticTextDataset(
        size=config.dataset_size,
        vocab_size=config.vocab_size,
        max_seq_len=config.max_seq_len,
        num_classes=config.num_classes,
    )
    lengths = dataset.get_sequence_lengths()

    loader = create_optimized_loader(
        dataset, config,
        collate_fn=dynamic_pad_collate_fn,
        lengths=lengths,
    )
    profiled = ProfiledDataLoader(
        loader, device=device, warmup_batches=config.warmup_batches
    )

    model = SmallTransformerClassifier(
        vocab_size=config.vocab_size, num_classes=config.num_classes
    ).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"\nTraining for {config.num_epochs} epochs on {len(dataset)} samples...")
    print(f"Using bucket batching with {config.num_buckets} buckets\n")

    total_padding_waste = 0.0
    total_batches_counted = 0

    for epoch in range(config.num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            profiled, desc=f"Epoch {epoch + 1}/{config.num_epochs}",
            total=len(profiled),
        )
        for batch_idx, batch in enumerate(pbar):
            # Move to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            batch_lengths = batch["lengths"]
            labels = batch["labels"].to(device)

            # Track padding waste
            waste = compute_padding_waste(batch)
            total_padding_waste += waste
            total_batches_counted += 1

            timer = CPUTimer()
            timer.start()

            output = model(input_ids, attention_mask)
            loss = criterion(output, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            timer.stop()
            if batch_idx >= config.warmup_batches:
                profiled.record_compute(timer.elapsed_ms)

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(
                loss=f"{running_loss / (batch_idx + 1):.3f}",
                acc=f"{100. * correct / total:.1f}%",
                pad_waste=f"{waste:.1%}",
            )

    avg_waste = total_padding_waste / max(total_batches_counted, 1)
    print(f"\nAverage padding waste: {avg_waste:.1%}")

    # Report
    report = ProfilingReport(name="NLP Training Profile (Bucket Batching)")
    report.add_section("Optimized NLP", profiled.get_timings())
    report.print_summary()


if __name__ == "__main__":
    main()
