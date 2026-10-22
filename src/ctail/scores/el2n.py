"""EL2N (Paul et al., 2021): ‖softmax(z) − onehot(y)‖₂ from early-training logits."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax


def el2n(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """EL2N per example. `logits` is (N, C) or (R, N, C); leading axes (runs, epochs) are averaged.

    Use the observed (possibly noisy) labels: the score is meant to be computable without
    clean labels, like SRS.
    """
    z = np.asarray(logits, dtype=np.float64)
    if z.ndim == 2:
        z = z[None]
    p = softmax(z, axis=-1)
    p[..., np.arange(z.shape[1]), labels] -= 1.0
    return np.linalg.norm(p, axis=-1).mean(axis=0)


__all__ = ["el2n"]
