"""CIFAR-100N human labels (Wei et al., ICLR 2022), `noisy_fine` = the `noisy_label` key.

The file is downloaded from the CIFAR-N repo at a pinned commit and checked against a pinned
sha256. It is a torch pickle, so it is loaded with `weights_only=True`, allowlisting only the
numpy-array globals it actually references. That way loading can never execute code.
"""

from __future__ import annotations

import codecs
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import torch

from ctail.utils.paths import DATA_DIR

URL = ("https://raw.githubusercontent.com/UCSC-REAL/cifar-10-100n/"
       "199b91536bd17e56274a3a7277dfe586f65fc1df/data/CIFAR-100_human.pt")
SHA256 = "bd2d80409754d420292d622e15e25248ba21e37d27429efac49c8da723f44394"
FILENAME = "CIFAR-100_human.pt"


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def download(root: Path | str | None = None) -> Path:
    path = Path(root or DATA_DIR) / "cifar100n" / FILENAME
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(URL, tmp)
        tmp.rename(path)
    digest = _sha256(path)
    if digest != SHA256:
        raise RuntimeError(f"{path} sha256 {digest} != pinned {SHA256}; delete it and re-download")
    return path


def load_cifar100n(root: Path | str | None = None, download_if_missing: bool = True) -> dict[str, np.ndarray]:
    """Return {'clean_label', 'noisy_label'} as int64 arrays over the official 50k train pool."""
    path = Path(root or DATA_DIR) / "cifar100n" / FILENAME
    if not path.exists() and not download_if_missing:
        raise FileNotFoundError(f"{path} missing; run `python scripts/make_splits.py`")
    path = download(root)  # fetches if missing; always verifies the pinned sha256
    allow = [
        (np._core.multiarray._reconstruct, "numpy.core.multiarray._reconstruct"),
        np.ndarray, np.dtype, np.dtypes.Int64DType, codecs.encode,
    ]
    with torch.serialization.safe_globals(allow):
        raw = torch.load(path, weights_only=True)
    out = {k: np.asarray(raw[k], dtype=np.int64) for k in ("clean_label", "noisy_label")}
    for v in out.values():
        assert v.shape == (50_000,)
        v.setflags(write=False)
    return out
