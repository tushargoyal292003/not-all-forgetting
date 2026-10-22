"""CIFAR-100-LT: exponential class profile built from our 45k train split.

Class c keeps floor(n_max · ir^(−c/(C−1))) examples (Cao et al., 2019; standard class-index
ordering). Our n_max is 450, not 500, because the profile is built from the 45k train split.
Val and test stay balanced.

Subsets are **nested**. Each class gets one seeded permutation and every imbalance ratio takes
a prefix of it, so ir100 ⊂ ir10 ⊂ train. Comparisons across ratios then differ only in how many
examples were removed, not in which ones.
"""

from __future__ import annotations

import numpy as np

from ctail.utils.seed import rng


def lt_class_counts(imbalance_ratio: float, n_max: int, num_classes: int = 100) -> np.ndarray:
    c = np.arange(num_classes)
    counts = np.floor(n_max * float(imbalance_ratio) ** (-c / (num_classes - 1)) + 1e-9).astype(np.int64)
    return counts


def make_lt_subset(train_idx: np.ndarray, clean_labels: np.ndarray, imbalance_ratio: float,
                   seed: int, num_classes: int = 100) -> np.ndarray:
    """Return sorted pool indices of the LT subset of `train_idx` (selected by clean label)."""
    y = clean_labels[train_idx]
    per_class = np.bincount(y, minlength=num_classes)
    if not np.all(per_class == per_class[0]):
        raise ValueError("LT builder expects a class-balanced train split")
    counts = lt_class_counts(imbalance_ratio, int(per_class[0]), num_classes)
    g = rng(seed)
    keep = []
    for c in range(num_classes):
        order = g.permutation(train_idx[y == c])  # same permutation for every ratio → nested subsets
        keep.append(order[: counts[c]])
    return np.sort(np.concatenate(keep))


def class_groups(num_classes: int = 100) -> dict[str, np.ndarray]:
    """Head / mid / tail classes by the LT profile's ordering: 33 / 33 / 34 classes.

    The same sets are used at every imbalance ratio (including ir=1), so tail accuracy is
    comparable across the E2 grid. "Tail" is the bottom third of classes by train count.
    """
    third = num_classes // 3
    c = np.arange(num_classes)
    return {"head": c[:third], "mid": c[third: 2 * third], "tail": c[2 * third:]}


def class_group_of(labels: np.ndarray, num_classes: int = 100) -> np.ndarray:
    """Map class labels to group names ('head' / 'mid' / 'tail')."""
    lookup = np.empty(num_classes, dtype=object)
    for name, classes in class_groups(num_classes).items():
        lookup[classes] = name
    return lookup[labels]
