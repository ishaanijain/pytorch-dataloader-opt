"""Synthetic variable-length text dataset for benchmarking NLP data-loading."""

from __future__ import annotations

from typing import Callable, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class SyntheticTextDataset(Dataset):
    """Variable-length token sequences drawn from a log-normal length distribution.

    Each sample is a (token_ids, label) pair where token_ids is a 1-D
    ``LongTensor`` of variable length.
    """

    def __init__(
        self,
        size: int = 10_000,
        vocab_size: int = 30_000,
        max_seq_len: int = 512,
        num_classes: int = 10,
        mean_log_len: float = 3.5,
        std_log_len: float = 0.8,
        transform: Optional[Callable] = None,
        seed: int = 42,
    ) -> None:
        self.size = size
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.num_classes = num_classes
        self.transform = transform

        rng = np.random.RandomState(seed)

        # Log-normal lengths, clipped to [1, max_seq_len]
        raw_lengths = rng.lognormal(mean=mean_log_len, sigma=std_log_len, size=size)
        self.lengths = np.clip(raw_lengths.astype(int), 1, max_seq_len)

        # Pre-generate all sequences
        self.sequences: List[torch.Tensor] = []
        for length in self.lengths:
            tokens = torch.from_numpy(
                rng.randint(1, vocab_size, size=(int(length),))
            ).long()
            self.sequences.append(tokens)

        self.labels = torch.from_numpy(rng.randint(0, num_classes, size=size)).long()

    def __len__(self) -> int:
        return self.size

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        tokens = self.sequences[idx]
        label = int(self.labels[idx])

        if self.transform is not None:
            tokens = self.transform(tokens)

        return tokens, label

    def get_sequence_lengths(self) -> np.ndarray:
        """Return array of sequence lengths (useful for bucket/sorted samplers)."""
        return self.lengths.copy()
