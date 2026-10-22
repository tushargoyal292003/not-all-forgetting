"""E6 / H4: route at-risk inputs to the dense model, everything else to the compressed one.

A risk score ranks inputs (higher = defer first). Deferring a fraction f means the top-f
inputs get the dense prediction and the rest get the compressed prediction.

Baselines beyond the scores themselves:
- `oracle_risk`: harmful flips first, beneficial flips last (upper bound for any score).
- `certified_margin_threshold`: Zhou et al. (arXiv 2609.24322) show the top-1 survives when the
  gap exceeds twice the largest score perturbation; we estimate that perturbation on a
  calibration split and defer every input whose dense margin is below 2ε̂.
"""

from __future__ import annotations

import numpy as np

_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # numpy < 2 on some free-tier images


def deferral_curve(risk: np.ndarray, dense_pred: np.ndarray, comp_pred: np.ndarray,
                   labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(fraction deferred, system accuracy) at every deferral count 0..N."""
    y = np.asarray(labels)
    dense_ok = (np.asarray(dense_pred) == y).astype(np.float64)
    comp_ok = (np.asarray(comp_pred) == y).astype(np.float64)
    order = np.argsort(-np.asarray(risk, dtype=np.float64), kind="stable")
    gain = np.concatenate([[0.0], np.cumsum((dense_ok - comp_ok)[order])])
    n = len(y)
    return np.arange(n + 1) / n, (comp_ok.sum() + gain) / n


def accuracy_at(fractions: np.ndarray, accuracy: np.ndarray, at: float) -> float:
    return float(np.interp(at, fractions, accuracy))


def aurc(fractions: np.ndarray, accuracy: np.ndarray) -> float:
    """Area under the system-error vs. fraction-deferred curve (lower is better)."""
    return float(_trapezoid(1.0 - accuracy, fractions))


def oracle_risk(dense_pred: np.ndarray, comp_pred: np.ndarray, labels: np.ndarray) -> np.ndarray:
    y = np.asarray(labels)
    d_ok, c_ok = np.asarray(dense_pred) == y, np.asarray(comp_pred) == y
    return (d_ok & ~c_ok).astype(np.float64) - (~d_ok & c_ok).astype(np.float64)


def certified_margin_threshold(dense_logits_cal: np.ndarray, comp_logits_cal: np.ndarray,
                               quantile: float = 1.0) -> float:
    """2·ε̂, with ε̂ the `quantile` of ‖z̃ − z‖_∞ over calibration inputs."""
    delta = np.abs(np.asarray(comp_logits_cal, dtype=np.float64) - np.asarray(dense_logits_cal, dtype=np.float64))
    return 2.0 * float(np.quantile(delta.max(axis=1), quantile))


def deferral_summary(risk: np.ndarray, dense_pred: np.ndarray, comp_pred: np.ndarray, labels: np.ndarray,
                     at: tuple[float, ...] = (0.05, 0.10)) -> dict[str, float]:
    f, acc = deferral_curve(risk, dense_pred, comp_pred, labels)
    out = {"aurc": aurc(f, acc)}
    out.update({f"acc_at_{round(100 * a)}pct": accuracy_at(f, acc, a) for a in at})
    return out


__all__ = [
    "accuracy_at", "aurc", "certified_margin_threshold", "deferral_curve", "deferral_summary", "oracle_risk",
]
