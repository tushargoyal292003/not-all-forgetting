"""Uncertainty: example-level bootstrap CIs and paired tests across seeds."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.stats import ttest_rel, wilcoxon


def bootstrap_ci(statistic: Callable[..., float], *arrays: np.ndarray, n_resamples: int = 1000,
                 alpha: float = 0.05, seed: int = 0) -> tuple[float, float, float]:
    """(point, lo, hi) percentile CI, resampling examples jointly across `arrays`."""
    arrays = tuple(np.asarray(a) for a in arrays)
    n = len(arrays[0])
    if any(len(a) != n for a in arrays):
        raise ValueError("all arrays must have the same length")
    g = np.random.default_rng(seed)
    point = float(statistic(*arrays))
    stats = np.empty(n_resamples)
    for i in range(n_resamples):
        idx = g.integers(0, n, n)
        stats[i] = statistic(*(a[idx] for a in arrays))
    lo, hi = np.nanpercentile(stats, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return point, float(lo), float(hi)


def paired_test(dense: np.ndarray, compressed: np.ndarray) -> dict[str, float]:
    """Dense vs. compressed metric paired by seed. With 3 seeds only the t-test is informative."""
    d, c = np.asarray(dense, dtype=np.float64), np.asarray(compressed, dtype=np.float64)
    out = {"mean_diff": float(np.mean(c - d)), "std_diff": float(np.std(c - d, ddof=1)) if len(d) > 1 else float("nan"),
           "p_ttest": float(ttest_rel(c, d).pvalue) if len(d) > 1 else float("nan")}
    out["p_wilcoxon"] = float(wilcoxon(c, d).pvalue) if len(d) >= 6 and np.any(c != d) else float("nan")
    return out


__all__ = ["bootstrap_ci", "paired_test"]
