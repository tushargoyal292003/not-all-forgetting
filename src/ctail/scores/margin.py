"""Output-space scores: logit margin, MSP, entropy, label margin, and margin-shrinkage flip odds.

Margin is the main baseline SRS must beat (Dutta et al., 2024). For multiclass outputs the
dense-model uncertainty criterion of Iofinova et al. (CVPR 2023, binary attributes: sigmoid
output in [0.1, 0.9]) reduces to MSP/margin, so it is covered here rather than reimplemented.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_softmax, softmax
from scipy.stats import norm


def top2_values(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """(top-1 class, runner-up class, top-1 logit, runner-up logit)."""
    z = np.asarray(logits, dtype=np.float64)
    order = np.argsort(-z, axis=1, kind="stable")
    i1, i2 = order[:, 0], order[:, 1]
    rows = np.arange(len(z))
    return i1, i2, z[rows, i1], z[rows, i2]


def logit_margin(logits: np.ndarray) -> np.ndarray:
    """Top-1 minus runner-up logit (≥ 0). Small margin = at risk."""
    _, _, v1, v2 = top2_values(logits)
    return v1 - v2


def msp(logits: np.ndarray) -> np.ndarray:
    """Maximum softmax probability."""
    return softmax(np.asarray(logits, dtype=np.float64), axis=1).max(axis=1)


def entropy(logits: np.ndarray) -> np.ndarray:
    logp = log_softmax(np.asarray(logits, dtype=np.float64), axis=1)
    return -(np.exp(logp) * logp).sum(axis=1)


def label_margin(logits: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """z_y − max_{j≠y} z_j for a given label (AUM-style; negative when y is not predicted)."""
    z = np.asarray(logits, dtype=np.float64).copy()
    rows = np.arange(len(z))
    zy = z[rows, labels]
    z[rows, labels] = -np.inf
    return zy - z.max(axis=1)


@dataclass(frozen=True)
class ShrinkageFit:
    slope: float    # c: surviving fraction of the dense margin
    offset: float   # b
    spread: float   # σ of the residuals


def pair_margin(logits: np.ndarray, first: np.ndarray, second: np.ndarray) -> np.ndarray:
    z = np.asarray(logits, dtype=np.float64)
    rows = np.arange(len(z))
    return z[rows, first] - z[rows, second]


def fit_margin_shrinkage(dense_logits: np.ndarray, comp_logits: np.ndarray) -> ShrinkageFit:
    """Fit m' ≈ c·m + b (+ N(0, σ²)) on a calibration set (Wu et al., arXiv 2608.06564).

    m is the dense top-1 vs. runner-up margin; m' is the compressed model's margin for the
    same class pair. Fit on validation/calibration examples, never on the evaluated set.
    """
    i1, i2, v1, v2 = top2_values(dense_logits)
    m = v1 - v2
    m_comp = pair_margin(comp_logits, i1, i2)
    design = np.stack([m, np.ones_like(m)], axis=1)
    (slope, offset), *_ = np.linalg.lstsq(design, m_comp, rcond=None)
    resid = m_comp - design @ np.array([slope, offset])
    spread = float(np.sqrt(np.sum(resid ** 2) / max(len(m) - 2, 1)))
    return ShrinkageFit(float(slope), float(offset), max(spread, 1e-12))


def shrinkage_flip_probability(dense_logits: np.ndarray, fit: ShrinkageFit) -> np.ndarray:
    """P(the dense top-2 pair reverses) = Φ(−(c·m + b)/σ). Ignores flips to a third class."""
    m = logit_margin(dense_logits)
    return norm.cdf(-(fit.slope * m + fit.offset) / fit.spread)


__all__ = [
    "ShrinkageFit", "entropy", "fit_margin_shrinkage", "label_margin", "logit_margin", "msp",
    "pair_margin", "shrinkage_flip_probability", "top2_values",
]
