"""Expected calibration error: 15 equal-width bins (primary) and equal-mass bins (check)."""

from __future__ import annotations

import numpy as np
from scipy.special import softmax


def _confidence(logits: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    p = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    return p.max(axis=1), (p.argmax(axis=1) == np.asarray(labels)).astype(np.float64)


def _ece(conf: np.ndarray, correct: np.ndarray, bin_ids: np.ndarray, n_bins: int) -> float:
    total = 0.0
    for b in range(n_bins):
        sel = bin_ids == b
        if sel.any():
            total += sel.mean() * abs(correct[sel].mean() - conf[sel].mean())
    return float(total)


def ece(logits: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf, correct = _confidence(logits, labels)
    bin_ids = np.clip(np.ceil(conf * n_bins).astype(int) - 1, 0, n_bins - 1)  # bins (k/B, (k+1)/B]
    return _ece(conf, correct, bin_ids, n_bins)


def adaptive_ece(logits: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> float:
    conf, correct = _confidence(logits, labels)
    order = np.argsort(conf, kind="stable")
    bin_ids = np.empty(len(conf), dtype=int)
    bin_ids[order] = np.minimum(np.arange(len(conf)) * n_bins // max(len(conf), 1), n_bins - 1)
    return _ece(conf, correct, bin_ids, n_bins)


__all__ = ["adaptive_ece", "ece"]
