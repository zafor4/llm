"""Blend domain data with replay data so a specialized model keeps what it already knew."""

from __future__ import annotations

import random
from typing import List


def mix_corpus(primary: List[str], replay: List[str], ratio: float, seed: int = 42) -> List[str]:
    """Return `primary` plus replay samples so replay makes up `ratio` of the result.

    `ratio` is the share of the final corpus (0 = none, 0.5 = half). Replay samples are drawn
    without repeats until the pool is used up, then the pool is cycled. The result is shuffled.
    """
    if not 0.0 <= ratio < 1.0:
        raise ValueError("Replay share must be at least 0 and below 1.")
    if ratio == 0.0 or not replay or not primary:
        return list(primary)
    wanted = max(1, round(len(primary) * ratio / (1.0 - ratio)))
    rng = random.Random(seed)
    pool = list(replay)
    chosen: List[str] = []
    while len(chosen) < wanted:
        rng.shuffle(pool)
        chosen.extend(pool[: wanted - len(chosen)])
    mixed = list(primary) + chosen
    rng.shuffle(mixed)
    return mixed
