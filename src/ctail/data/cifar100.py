"""Official CIFAR-100 pools (50k train, 10k test) as uint8 arrays.

`pool="train"` is the official 50k training set, which we split 45k/5k into our train and
val (see `splits.py`). `pool="test"` is the official 10k test set. Use `build.build_dataset`
rather than this module directly: it applies the splits, the noise and the test-set guard.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np

from ctail.utils.paths import DATA_DIR

NUM_CLASSES = 100
POOL_SIZES = {"train": 50_000, "test": 10_000}
# Per-channel statistics of the official training set (standard values).
MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


@lru_cache(maxsize=2)
def _load(pool: str, root: str, download: bool) -> tuple[np.ndarray, np.ndarray]:
    from torchvision.datasets import CIFAR100

    ds = CIFAR100(root=root, train=(pool == "train"), download=download)
    images = np.ascontiguousarray(ds.data)  # (N, 32, 32, 3) uint8
    labels = np.asarray(ds.targets, dtype=np.int64)
    assert images.shape == (POOL_SIZES[pool], 32, 32, 3) and images.dtype == np.uint8
    images.setflags(write=False)
    labels.setflags(write=False)
    return images, labels


def load_pool(
    pool: Literal["train", "test"], root: Path | str | None = None, download: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """Return (images uint8 (N,32,32,3), clean labels int64 (N,)) for an official pool. Read-only."""
    if pool not in POOL_SIZES:
        raise ValueError(f"pool must be 'train' or 'test', got {pool!r}")
    return _load(pool, str(root or DATA_DIR), download)
