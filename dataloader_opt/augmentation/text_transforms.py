"""Text augmentation transforms for NLP benchmarking."""

from __future__ import annotations

import torch


class TextPreprocessor:
    """Basic text preprocessing: truncation and optional BOS/EOS tokens."""

    def __init__(
        self,
        max_len: int = 512,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        add_special_tokens: bool = False,
    ) -> None:
        self.max_len = max_len
        self.bos_token_id = bos_token_id
        self.eos_token_id = eos_token_id
        self.add_special_tokens = add_special_tokens

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        if self.add_special_tokens:
            effective_max = self.max_len - 2
            tokens = tokens[:effective_max]
            tokens = torch.cat([
                torch.tensor([self.bos_token_id], dtype=tokens.dtype),
                tokens,
                torch.tensor([self.eos_token_id], dtype=tokens.dtype),
            ])
        else:
            tokens = tokens[: self.max_len]
        return tokens


class HeavyTextTransform:
    """Expensive text augmentation: random token masking + insertion + n-gram shuffle.

    Simulates augmentation overhead for benchmarking.
    """

    def __init__(
        self,
        vocab_size: int = 30_000,
        mask_prob: float = 0.15,
        insert_prob: float = 0.05,
        mask_token_id: int = 103,
        seed: int = 42,
    ) -> None:
        self.vocab_size = vocab_size
        self.mask_prob = mask_prob
        self.insert_prob = insert_prob
        self.mask_token_id = mask_token_id

    def __call__(self, tokens: torch.Tensor) -> torch.Tensor:
        tokens = tokens.clone()

        # Random token masking
        mask = torch.rand(len(tokens)) < self.mask_prob
        tokens[mask] = self.mask_token_id

        # Random insertion
        n_insert = int(len(tokens) * self.insert_prob)
        if n_insert > 0:
            insert_positions = torch.randint(0, len(tokens), (n_insert,))
            insert_tokens = torch.randint(1, self.vocab_size, (n_insert,), dtype=tokens.dtype)
            for pos, tok in zip(
                sorted(insert_positions.tolist(), reverse=True), insert_tokens
            ):
                tokens = torch.cat([tokens[:pos], tok.unsqueeze(0), tokens[pos:]])

        # N-gram shuffle (swap random adjacent pairs)
        n_swaps = max(1, len(tokens) // 20)
        for _ in range(n_swaps):
            if len(tokens) < 2:
                break
            i = torch.randint(0, len(tokens) - 1, (1,)).item()
            tokens[i], tokens[i + 1] = tokens[i + 1].item(), tokens[i].item()

        return tokens
