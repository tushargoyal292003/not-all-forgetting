"""ImageNetV2 matched-frequency (Recht et al., ICML 2019): 10 images for each of the 1000 ImageNet classes.

E5 runs CLIP zero-shot on it (inference only). There is no training, so the 10k images are split per
class into fit / val / test = 4 / 3 / 3 (seed 0, committed under splits/imagenetv2/):
  fit   the dense model's feature covariance (SRS basis), W8A8 calibration and certified-margin ε̂;
        it plays the role "train" plays for the CIFAR runs and is dumped under that name
  val   all E5 analysis (labels are clean)
  test  dumped but never read before final evaluation (rule 1)

The archive is downloaded once (scripts/make_splits.py --imagenetv2 checks its sha256) and unpacked to
data/imagenetv2/imagenetv2-matched-frequency-format-val/<class index>/<hash>.jpeg. Images are indexed by
their position in `file_list()`: sorted by (class, file name), so the order never depends on the filesystem.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from ctail.utils.paths import DATA_DIR
from ctail.utils.seed import rng

URL = "https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz"
ARCHIVE = "imagenetv2-matched-frequency.tar.gz"
FOLDER = "imagenetv2-matched-frequency-format-val"
NUM_CLASSES = 1000
PER_CLASS = {"fit": 4, "val": 3, "test": 3}
SPLIT_SEED = 0


def root(data_dir: Path | str | None = None) -> Path:
    return Path(data_dir or DATA_DIR) / "imagenetv2" / FOLDER


def file_list(data_dir: Path | str | None = None) -> tuple[list[str], np.ndarray]:
    """(relative paths, labels), sorted by (class index, file name)."""
    base = root(data_dir)
    if not base.is_dir():
        raise FileNotFoundError(f"{base} missing: download {URL} and unpack it into {base.parent}")
    items = sorted((int(p.parent.name), p.name) for p in base.glob("*/*.jpeg"))
    if not items:
        raise FileNotFoundError(f"no images under {base}")
    return [f"{c}/{name}" for c, name in items], np.array([c for c, _ in items], dtype=np.int64)


def file_list_sha256(paths: list[str]) -> str:
    """Identity of the image set and its order (recorded in splits/manifest.json)."""
    return hashlib.sha256("\n".join(paths).encode()).hexdigest()


def make_splits(labels: np.ndarray, seed: int = SPLIT_SEED) -> dict[str, np.ndarray]:
    """Stratified fit/val/test positions into `file_list()`, PER_CLASS images of every class each, sorted."""
    g = rng(seed)
    out = {name: [] for name in PER_CLASS}
    need = sum(PER_CLASS.values())
    for c in range(NUM_CLASSES):
        idx = np.flatnonzero(labels == c)
        if len(idx) != need:
            raise ValueError(f"class {c} has {len(idx)} images, expected {need}")
        idx = g.permutation(idx)
        start = 0
        for name, n in PER_CLASS.items():
            out[name].append(idx[start:start + n])
            start += n
    return {name: np.sort(np.concatenate(parts)) for name, parts in out.items()}


class ImageNetV2(Dataset):
    """Images at `positions` of `file_list()`, passed through `transform` (e.g. CLIP's preprocess)."""

    def __init__(self, positions: np.ndarray, transform, data_dir: Path | str | None = None):
        paths, labels = file_list(data_dir)
        self.base = root(data_dir)
        self.paths = [paths[i] for i in positions]
        self.labels = labels[np.asarray(positions)]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        with Image.open(self.base / self.paths[i]) as im:
            return self.transform(im.convert("RGB")), int(self.labels[i])


__all__ = ["ARCHIVE", "FOLDER", "ImageNetV2", "NUM_CLASSES", "PER_CLASS", "URL", "file_list", "file_list_sha256",
           "make_splits", "root"]
