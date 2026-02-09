#!/usr/bin/env python3
"""Full vision training loop with profiling and prefetching."""

from __future__ import annotations

import torch
import torch.nn as nn
from tqdm import tqdm

from dataloader_opt.config import LoaderConfig
from dataloader_opt.datasets.synthetic_vision import SyntheticImageDataset
from dataloader_opt.augmentation.vision_transforms import HeavyVisionTransform
from dataloader_opt.loading.optimized_loader import create_optimized_loader
from dataloader_opt.profiling.dataloader_profiler import ProfiledDataLoader
from dataloader_opt.profiling.report import ProfilingReport
from dataloader_opt.profiling.timer import CPUTimer


class SmallResNet(nn.Module):
    """Tiny residual network for demo purposes."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).flatten(1)
        return self.fc(x)


def main() -> None:
    config = LoaderConfig(
        batch_size=32,
        num_workers=4,
        pin_memory=True,
        persistent_workers=True,
        prefetch_factor=2,
        use_cuda_prefetch=True,
        dataset_size=2000,
        num_classes=10,
        num_epochs=3,
        warmup_batches=3,
    )

    device = torch.device(config.device if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    transform = HeavyVisionTransform(image_size=224)
    dataset = SyntheticImageDataset(
        size=config.dataset_size,
        image_size=config.image_size,
        num_classes=config.num_classes,
        transform=transform,
    )

    loader = create_optimized_loader(dataset, config)
    profiled = ProfiledDataLoader(
        loader, device=device, warmup_batches=config.warmup_batches
    )

    model = SmallResNet(num_classes=config.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print(f"\nTraining for {config.num_epochs} epochs on {len(dataset)} samples...")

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
            if isinstance(batch, (list, tuple)):
                images, labels = batch
            else:
                images, labels = batch["images"], batch["labels"]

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

            running_loss += loss.item()
            _, predicted = output.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            pbar.set_postfix(
                loss=f"{running_loss / (batch_idx + 1):.3f}",
                acc=f"{100. * correct / total:.1f}%",
            )

    # Report
    report = ProfilingReport(name="Vision Training Profile")
    report.add_section("Optimized Vision", profiled.get_timings())
    report.print_summary()


if __name__ == "__main__":
    main()
