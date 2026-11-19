"""CIFAR-10 pools and CIFAR-10N human labels (Wei et al., ICLR 2022), added for the paper (Nov 18).

CIFAR-10N gives several human label sets for the 50k CIFAR-10 training images. We use three:
  aggre    majority vote of three annotators (about 9% wrong)
  random1  the first annotator's label (about 17% wrong)
  worst    a wrong label whenever any annotator gave one (about 40% wrong)
The file is fetched from the CIFAR-N repo at the same pinned commit as CIFAR-100N, checked against a pinned
sha256, and loaded with `weights_only=True` allowlisting only NumPy array globals, so loading cannot run code.
"""

from __future__ import annotations

import hashlib
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Literal

import numpy as np
import torch

from ctail.utils.paths import DATA_DIR

NUM_CLASSES = 10
POOL_SIZES = {"train": 50_000, "test": 10_000}
URL = ("https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/"
       "199b91536bd17e56274a3a7277dfe586f65fc1df/data/CIFAR-10_human.pt")
SHA256 = "873e69c39cb9b5e97fb6bae2d60bb59b38a5cbc31d2b868f7903dcb2b9dd2310"
FILENAME = "CIFAR-10_human.pt"
LABEL_SETS = {"aggre": "aggre_label", "random1": "random_label1", "worst": "worse_label"}


@lru_cache(maxsize=2)
def _load(pool: str, root: str, download: bool) -> tuple[np.ndarray, np.ndarray]:
    from torchvision.datasets import CIFAR10

    ds = CIFAR10(root=root, train=(pool == "train"), download=download)
    images = np.ascontiguousarray(ds.data)
    labels = np.asarray(ds.targets, dtype=np.int64)
    assert images.shape == (POOL_SIZES[pool], 32, 32, 3) and images.dtype == np.uint8
    images.setflags(write=False)
    labels.setflags(write=False)
    return images, labels


def load_pool(pool: Literal["train", "test"], root: Path | str | None = None,
              download: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """(images uint8 (N,32,32,3), clean labels int64 (N,)) for an official CIFAR-10 pool."""
    if pool not in POOL_SIZES:
        raise ValueError(f"pool must be 'train' or 'test', got {pool!r}")
    return _load(pool, str(root or DATA_DIR), download)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(root: Path | str | None = None) -> Path:
    path = Path(root or DATA_DIR) / "cifar10n" / FILENAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(path)
    digest = _sha256(path)
    if digest != SHA256:
        raise RuntimeError(f"{path} sha256 {digest} != pinned {SHA256}; delete it and re-download")
    return path


def load_cifar10n(root: Path | str | None = None) -> dict[str, np.ndarray]:
    """{'clean_label', 'aggre', 'random1', 'worst'} as int64 arrays over the official 50k train pool."""
    path = download(root)
    try:
        from numpy._core.multiarray import _reconstruct
    except ImportError:  # numpy < 2
        from numpy.core.multiarray import _reconstruct
    allow = [(_reconstruct, "numpy.core.multiarray._reconstruct"), np.ndarray, np.dtype,
             *{type(np.dtype(t)) for t in ("i8", "i4", "u1")}]
    with torch.serialization.safe_globals(allow):
        raw = torch.load(path, weights_only=True)
    out = {"clean_label": np.asarray(raw["clean_label"], dtype=np.int64)}
    out.update({k: np.asarray(raw[v], dtype=np.int64) for k, v in LABEL_SETS.items()})
    for v in out.values():
        assert v.shape == (50_000,)
        v.setflags(write=False)
    return out


__all__ = ["LABEL_SETS", "NUM_CLASSES", "load_cifar10n", "load_pool"]
