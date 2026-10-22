"""Forgetting events (Toneva et al., 2019) from a per-epoch correctness history."""

from __future__ import annotations

import numpy as np


def forgetting_events(correct: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Count 1→0 transitions per example.

    `correct` is (T, N) bool: was example n classified as its observed label at epoch t
    (train.py records this on the augmented minibatch, as in the original paper).
    Returns (counts, never_learned).
    """
    c = np.asarray(correct, dtype=bool)
    counts = np.sum(c[:-1] & ~c[1:], axis=0)
    never_learned = ~c.any(axis=0)
    return counts, never_learned


def forgetting_score(correct: np.ndarray) -> np.ndarray:
    """Counts with never-learned examples ranked as most forgettable (max count + 1)."""
    counts, never = forgetting_events(correct)
    score = counts.astype(np.float64)
    score[never] = (counts.max() if counts.size else 0) + 1
    return score


__all__ = ["forgetting_events", "forgetting_score"]
