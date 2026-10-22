"""Flip taxonomy (the project brief "Definitions") and the H1 statistics.

Test data (clean labels y), dense prediction d, compressed prediction c:
  stable-correct   d = y, c = y
  harmful          d = y, c ≠ y
  beneficial       d ≠ y, c = y
  wrong-changed    d ≠ y, c ≠ y, c ≠ d
  stable-wrong     d ≠ y, c = d

Noisy training data (observed ỹ, clean y*):
  memorized        ỹ ≠ y* and d = ỹ
  un-memorized     memorized and c = y*
  clean-correct    ỹ = y* and d = y*      (the population clean damage is measured on)
  clean damage     clean-correct and c ≠ y*
H1's key number: un-memorization rate (un-memorized / memorized) vs. clean-damage rate.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

TEST_TYPES = ("stable_correct", "harmful", "beneficial", "wrong_changed", "stable_wrong")


def classify_test_flips(labels: np.ndarray, dense_pred: np.ndarray, comp_pred: np.ndarray) -> np.ndarray:
    """Integer code per example, indexing TEST_TYPES."""
    y, d, c = (np.asarray(a) for a in (labels, dense_pred, comp_pred))
    codes = np.full(len(y), -1, dtype=np.int8)
    dense_ok, comp_ok = d == y, c == y
    codes[dense_ok & comp_ok] = 0
    codes[dense_ok & ~comp_ok] = 1
    codes[~dense_ok & comp_ok] = 2
    codes[~dense_ok & ~comp_ok & (c != d)] = 3
    codes[~dense_ok & ~comp_ok & (c == d)] = 4
    assert (codes >= 0).all()
    return codes


def flip_counts(labels: np.ndarray, dense_pred: np.ndarray, comp_pred: np.ndarray) -> dict[str, int]:
    codes = classify_test_flips(labels, dense_pred, comp_pred)
    counts = np.bincount(codes, minlength=len(TEST_TYPES))
    return {name: int(n) for name, n in zip(TEST_TYPES, counts)}


def flip_rates(labels: np.ndarray, dense_pred: np.ndarray, comp_pred: np.ndarray) -> dict[str, float]:
    counts = flip_counts(labels, dense_pred, comp_pred)
    n = sum(counts.values())
    rates = {f"rate_{k}": v / n for k, v in counts.items()}
    rates["churn"] = float(np.mean(np.asarray(dense_pred) != np.asarray(comp_pred)))
    return rates


@dataclass(frozen=True)
class TrainFlips:
    memorized: np.ndarray
    unmemorized: np.ndarray
    clean_correct: np.ndarray
    clean_damage: np.ndarray
    memorized_changed: np.ndarray   # memorized and c ≠ d (to y* or elsewhere)

    @property
    def unmemorization_rate(self) -> float:
        return _rate(self.unmemorized, self.memorized)

    @property
    def clean_damage_rate(self) -> float:
        return _rate(self.clean_damage, self.clean_correct)

    @property
    def to_true_share(self) -> float:
        """Of memorized examples the compressed model moves, the share that lands on y*."""
        return _rate(self.unmemorized, self.memorized_changed)


def _rate(num: np.ndarray, den: np.ndarray) -> float:
    n = int(den.sum())
    return float(num.sum() / n) if n else float("nan")


def train_flips(y_obs: np.ndarray, y_clean: np.ndarray, dense_pred: np.ndarray, comp_pred: np.ndarray) -> TrainFlips:
    yo, yc, d, c = (np.asarray(a) for a in (y_obs, y_clean, dense_pred, comp_pred))
    noisy = yo != yc
    memorized = noisy & (d == yo)
    clean_correct = ~noisy & (d == yc)
    return TrainFlips(
        memorized=memorized,
        unmemorized=memorized & (c == yc),
        clean_correct=clean_correct,
        clean_damage=clean_correct & (c != yc),
        memorized_changed=memorized & (c != d),
    )


def h1_summary(flips: TrainFlips, num_classes: int) -> dict[str, float]:
    """H1 numbers plus two tests.

    p_perm: one-sided exact permutation test that memorized examples change prediction more
            often than clean-correct ones (group labels permuted within their union; for
            binary outcomes the permutation distribution is hypergeometric, so it is exact).
    p_to_true: one-sided binomial test that, among memorized examples that changed, the share
               landing on y* exceeds the chance rate 1/(C − 1) of a uniformly random new class.
    """
    from scipy.stats import binomtest

    changed_mem = flips.memorized_changed[flips.memorized]
    changed_clean = flips.clean_damage[flips.clean_correct]
    n_changed = int(flips.memorized_changed.sum())
    return {
        "n_memorized": int(flips.memorized.sum()),
        "n_clean_correct": int(flips.clean_correct.sum()),
        "unmemorization_rate": flips.unmemorization_rate,
        "clean_damage_rate": flips.clean_damage_rate,
        "memorized_change_rate": float(changed_mem.mean()) if changed_mem.size else float("nan"),
        "to_true_share": flips.to_true_share,
        "p_perm": exact_rate_test(changed_mem, changed_clean),
        "p_to_true": (binomtest(int(flips.unmemorized.sum()), n_changed, 1.0 / (num_classes - 1),
                                alternative="greater").pvalue if n_changed else float("nan")),
    }


def exact_rate_test(a: np.ndarray, b: np.ndarray) -> float:
    """One-sided p-value for P(a) > P(b) with boolean outcomes: the exact permutation test."""
    from scipy.stats import hypergeom

    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    if a.size == 0 or b.size == 0:
        return float("nan")
    total, successes = a.size + b.size, int(a.sum() + b.sum())
    return float(hypergeom.sf(int(a.sum()) - 1, total, successes, a.size))


def permutation_test(a: np.ndarray, b: np.ndarray, n_permutations: int = 10_000, seed: int = 0) -> float:
    """One-sided p-value for mean(a) > mean(b), permuting group membership."""
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if a.size == 0 or b.size == 0:
        return float("nan")
    pooled = np.concatenate([a, b])
    observed = a.mean() - b.mean()
    g = np.random.default_rng(seed)
    hits = 0
    for _ in range(n_permutations):
        perm = g.permutation(pooled)
        hits += (perm[: a.size].mean() - perm[a.size :].mean()) >= observed - 1e-15
    return (hits + 1) / (n_permutations + 1)


__all__ = [
    "TEST_TYPES", "TrainFlips", "classify_test_flips", "exact_rate_test", "flip_counts", "flip_rates",
    "h1_summary", "permutation_test", "train_flips",
]
