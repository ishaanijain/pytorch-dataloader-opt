"""Vision augmentation pipelines: heavy vs light."""

from __future__ import annotations

import torch
import torchvision.transforms as T


class HeavyVisionTransform:
    """Expensive augmentation pipeline with multiple random transforms.

    Includes RandomResizedCrop, ColorJitter, GaussianBlur, random
    horizontal/vertical flips, and normalization.
    """

    def __init__(self, image_size: int = 224) -> None:
        self.transform = T.Compose([
            T.RandomResizedCrop(image_size, scale=(0.6, 1.0)),
            T.RandomHorizontalFlip(p=0.5),
            T.RandomVerticalFlip(p=0.1),
            T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return self.transform(image)


class LightVisionTransform:
    """Cheap augmentation pipeline: only resize, flip, and normalize."""

    def __init__(self, image_size: int = 224) -> None:
        self.transform = T.Compose([
            T.Resize(image_size),
            T.RandomHorizontalFlip(p=0.5),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return self.transform(image)
