"""Held-out perplexity for a SmallGPT, used to measure what training changed."""

from __future__ import annotations

import math
from typing import List, Optional

import torch
from torch.utils.data import DataLoader

from src.data.dataset import CausalLMDataset
from src.data.tokenizer import BPETokenizerWrapper

MAX_EVAL_BATCHES = 20


@torch.no_grad()
def perplexity_on_texts(
    model,
    tokenizer: BPETokenizerWrapper,
    texts: List[str],
    *,
    block_size: int,
    device: str,
    batch_size: int = 16,
) -> Optional[float]:
    """Average perplexity of `model` on `texts`, or None when there is nothing to score."""
    texts = [t for t in texts if t and t.strip()]
    if not texts:
        return None
    tokens = [tok for t in texts for tok in tokenizer.encode(t, add_special_tokens=True)]
    if len(tokens) < 2:
        return None
    loader = DataLoader(CausalLMDataset(tokens, block_size=block_size), batch_size=batch_size, shuffle=False)
    was_training = model.training
    model.eval()
    total, steps = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        _, loss, _ = model(x, targets=y)
        total += float(loss.item())
        steps += 1
        if steps >= MAX_EVAL_BATCHES:
            break
    if was_training:
        model.train()
    return round(math.exp(min(total / max(1, steps), 20.0)), 3)
