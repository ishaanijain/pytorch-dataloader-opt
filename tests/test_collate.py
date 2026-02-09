"""Tests for collate functions and padding waste computation."""

import torch
import pytest

from dataloader_opt.batching.collate import (
    pad_collate_fn,
    dynamic_pad_collate_fn,
    compute_padding_waste,
)


class TestPadCollateFn:
    def test_basic_padding(self):
        batch = [
            (torch.tensor([1, 2, 3]), 0),
            (torch.tensor([4, 5]), 1),
            (torch.tensor([6, 7, 8, 9]), 2),
        ]
        result = pad_collate_fn(batch)
        assert result["input_ids"].shape == (3, 4)
        assert result["lengths"].tolist() == [3, 2, 4]
        assert result["labels"].tolist() == [0, 1, 2]

    def test_padding_values(self):
        batch = [
            (torch.tensor([10, 20]), 0),
            (torch.tensor([30]), 1),
        ]
        result = pad_collate_fn(batch, pad_value=0)
        assert result["input_ids"][0].tolist() == [10, 20]
        assert result["input_ids"][1].tolist() == [30, 0]

    def test_custom_pad_value(self):
        batch = [(torch.tensor([1]), 0), (torch.tensor([2, 3]), 1)]
        result = pad_collate_fn(batch, pad_value=-1)
        assert result["input_ids"][0, 1].item() == -1

    def test_equal_length(self):
        batch = [
            (torch.tensor([1, 2, 3]), 0),
            (torch.tensor([4, 5, 6]), 1),
        ]
        result = pad_collate_fn(batch)
        assert result["input_ids"].shape == (2, 3)


class TestDynamicPadCollateFn:
    def test_attention_mask(self):
        batch = [
            (torch.tensor([1, 2, 3]), 0),
            (torch.tensor([4, 5]), 1),
        ]
        result = dynamic_pad_collate_fn(batch)
        assert "attention_mask" in result
        assert result["attention_mask"][0].tolist() == [1, 1, 1]
        assert result["attention_mask"][1].tolist() == [1, 1, 0]

    def test_all_fields_present(self):
        batch = [(torch.tensor([1]), 0)]
        result = dynamic_pad_collate_fn(batch)
        assert "input_ids" in result
        assert "attention_mask" in result
        assert "lengths" in result
        assert "labels" in result


class TestComputePaddingWaste:
    def test_no_waste(self):
        batch = {
            "input_ids": torch.tensor([[1, 2, 3], [4, 5, 6]]),
            "lengths": torch.tensor([3, 3]),
        }
        assert compute_padding_waste(batch) == 0.0

    def test_half_waste(self):
        batch = {
            "input_ids": torch.tensor([[1, 2, 0, 0], [3, 4, 0, 0]]),
            "lengths": torch.tensor([2, 2]),
        }
        waste = compute_padding_waste(batch)
        assert abs(waste - 0.5) < 1e-6

    def test_high_waste(self):
        batch = {
            "input_ids": torch.tensor([[1, 0, 0, 0], [2, 3, 4, 5]]),
            "lengths": torch.tensor([1, 4]),
        }
        waste = compute_padding_waste(batch)
        # 5 real tokens out of 8 total = 3/8 waste
        assert abs(waste - 3 / 8) < 1e-6

    def test_missing_keys(self):
        assert compute_padding_waste({"foo": torch.tensor([1])}) == 0.0
