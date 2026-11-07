"""E4: does a score predict which examples flip, and in which direction, beyond margin?

All scores are oriented "higher = more at risk" before evaluation. AUROC/AUPRC are
one-vs-rest for harmful and beneficial flips. Two analyses answer "SRS is just margin":
AUROC within margin deciles, and partial Spearman correlation given margin.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import rankdata, t as student_t
from sklearn.metrics import average_precision_score, roc_auc_score

# How each raw score maps to risk (+1: high raw = risky, −1: low raw = risky).
ORIENTATION = {
    "srs": +1, "srs_abs": +1, "margin": -1, "msp": -1, "entropy": +1, "el2n": +1,
    "forgetting": +1, "gradnorm": +1, "tail_residual": +1, "vim": +1, "fine": -1,
    "vog": +1, "shrinkage": +1, "random": +1, "counterfactual": +1,
    "head_disagrees": +1, "srs_x_head": +1,
}


def risk_scores(raw: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    return {name: ORIENTATION[name.split(":")[0]] * np.asarray(v, dtype=np.float64) for name, v in raw.items()}


def auroc_auprc(risk: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    t = np.asarray(target, dtype=bool)
    if t.all() or not t.any():
        return float("nan"), float("nan")
    return float(roc_auc_score(t, risk)), float(average_precision_score(t, risk))


def auroc_within_bins(risk: np.ndarray, target: np.ndarray, control: np.ndarray, n_bins: int = 10) -> dict[str, object]:
    """AUROC inside quantile bins of `control` (the margin); bins lacking both classes are skipped.

    Returns per-bin AUROCs and their positive-count-weighted mean.
    """
    t = np.asarray(target, dtype=bool)
    if t.size == 0:  # e.g. no memorized examples on clean data
        return {"per_bin": np.full(n_bins, np.nan), "weighted_mean": float("nan"), "n_bins_used": 0}
    edges = np.quantile(control, np.linspace(0, 1, n_bins + 1))
    bins = np.clip(np.searchsorted(edges, control, side="right") - 1, 0, n_bins - 1)
    per_bin, weights = [], []
    for b in range(n_bins):
        sel = bins == b
        auc, _ = auroc_auprc(risk[sel], t[sel])
        per_bin.append(auc)
        weights.append(t[sel].sum() if not np.isnan(auc) else 0)
    w = np.asarray(weights, dtype=np.float64)
    aucs = np.asarray(per_bin)
    mean = float(np.nansum(aucs * w) / w.sum()) if w.sum() > 0 else float("nan")
    return {"per_bin": aucs, "weighted_mean": mean, "n_bins_used": int(np.sum(w > 0))}


def partial_spearman(x: np.ndarray, y: np.ndarray, control: np.ndarray) -> tuple[float, float]:
    """Spearman correlation of x and y after linearly removing `control` from both ranks.

    Returns (rho, two-sided p) with n − 3 degrees of freedom.
    """
    rx, ry, rz = (rankdata(a) for a in (x, y, control))
    design = np.stack([rz, np.ones_like(rz)], axis=1)

    def resid(v):
        coef, *_ = np.linalg.lstsq(design, v, rcond=None)
        return v - design @ coef

    ex, ey = resid(rx), resid(ry)
    denom = np.sqrt((ex @ ex) * (ey @ ey))
    rho = float(ex @ ey / denom) if denom > 0 else float("nan")
    dof = len(x) - 3
    if np.isnan(rho) or dof <= 0:
        return rho, float("nan")
    if abs(rho) >= 1:
        return rho, 0.0
    tstat = rho * np.sqrt(dof / (1 - rho ** 2))
    return rho, float(2 * student_t.sf(abs(tstat), dof))


__all__ = ["ORIENTATION", "auroc_auprc", "auroc_within_bins", "partial_spearman", "risk_scores"]
