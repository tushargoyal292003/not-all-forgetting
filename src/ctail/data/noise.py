"""Symmetric label noise over the official 50k train pool.

Flips are stratified by group (our train and val splits). Each group gets exactly
round(rate · n) flipped labels, and every flip goes to a uniformly random *different* class.

Realizations are **nested across rates**. Each group gets one seeded permutation and one seeded
offset per example, and a rate flips a prefix of that permutation. So the 20% flipped set is a
subset of the 40% set, with the same wrong labels. The noisy labels live in one pool-level
array per rate, which means an image has the same observed label at every imbalance ratio.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ctail.utils.seed import rng


def symmetric_noise(clean_labels: np.ndarray, rate: float, seed: int, groups: Sequence[np.ndarray],
                    num_classes: int = 100) -> np.ndarray:
    """Return a full-pool noisy-label array. Pool indices outside `groups` keep their clean label."""
    if not 0.0 <= rate < 1.0:
        raise ValueError(f"noise rate must be in [0, 1), got {rate}")
    noisy = np.array(clean_labels, dtype=np.int64, copy=True)
    for gi, members in enumerate(groups):
        g = rng([seed, gi])
        order = g.permutation(np.asarray(members))
        offsets = g.integers(1, num_classes, size=len(order))  # 1..C-1 → never the clean class
        n_flip = int(round(rate * len(order)))
        flip = order[:n_flip]
        noisy[flip] = (clean_labels[flip] + offsets[:n_flip]) % num_classes
    return noisy
