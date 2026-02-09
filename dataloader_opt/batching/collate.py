"""Collate functions for variable-length sequences with padding metrics."""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch


def pad_collate_fn(
    batch: List[Tuple[torch.Tensor, int]],
    pad_value: int = 0,
) -> Dict[str, torch.Tensor]:
    """Pad variable-length sequences to the longest in the batch.

    Returns dict with 'input_ids', 'lengths', and 'labels'.
    """
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    max_len = int(lengths.max())

    padded = torch.full((len(sequences), max_len), pad_value, dtype=torch.long)
    for i, seq in enumerate(sequences):
        padded[i, : len(seq)] = seq

    return {
        "input_ids": padded,
        "lengths": lengths,
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def dynamic_pad_collate_fn(
    batch: List[Tuple[torch.Tensor, int]],
    pad_value: int = 0,
) -> Dict[str, torch.Tensor]:
    """Like pad_collate_fn but also generates an attention_mask."""
    sequences, labels = zip(*batch)
    lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    max_len = int(lengths.max())

    padded = torch.full((len(sequences), max_len), pad_value, dtype=torch.long)
    attention_mask = torch.zeros(len(sequences), max_len, dtype=torch.long)

    for i, seq in enumerate(sequences):
        padded[i, : len(seq)] = seq
        attention_mask[i, : len(seq)] = 1

    return {
        "input_ids": padded,
        "attention_mask": attention_mask,
        "lengths": lengths,
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def compute_padding_waste(batch: Dict[str, torch.Tensor]) -> float:
    """Compute fraction of padding tokens in a padded batch.

    Returns value in [0, 1] where 0 means no waste (all real tokens).
    """
    if "lengths" not in batch or "input_ids" not in batch:
        return 0.0

    total_elements = batch["input_ids"].numel()
    real_elements = int(batch["lengths"].sum())

    if total_elements == 0:
        return 0.0

    return 1.0 - (real_elements / total_elements)
