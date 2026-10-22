"""Committed split/label files under `splits/`, verified against `splits/manifest.json`.

Every file is a `.npy` int64 array. The manifest records its sha256, shape, seed and how it
was generated, and `load_split` refuses a file whose hash has drifted. Split files are
generated once by `scripts/make_splits.py` and then never regenerated in place.
"""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
from typing import Any

import numpy as np

from ctail.utils.paths import SPLITS_DIR
from ctail.utils.seed import rng

MANIFEST = "manifest.json"
PER_CLASS_TRAIN = 450
PER_CLASS_VAL = 50


class SplitIntegrityError(RuntimeError):
    pass


def array_sha256(arr: np.ndarray) -> str:
    """Hash of the exact `.npy` bytes `np.save` would write (dtype and shape included)."""
    buf = io.BytesIO()
    np.save(buf, np.ascontiguousarray(arr), allow_pickle=False)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def read_manifest(splits_dir: Path = SPLITS_DIR) -> dict[str, Any]:
    path = Path(splits_dir) / MANIFEST
    if not path.exists():
        return {"files": {}}
    return json.loads(path.read_text())


def write_manifest(manifest: dict[str, Any], splits_dir: Path = SPLITS_DIR) -> None:
    path = Path(splits_dir) / MANIFEST
    path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")


def save_split(name: str, arr: np.ndarray, meta: dict[str, Any], manifest: dict[str, Any],
               splits_dir: Path = SPLITS_DIR) -> None:
    """Write `splits/<name>` and record it in `manifest` (caller writes the manifest)."""
    arr = np.ascontiguousarray(arr, dtype=np.int64)
    path = Path(splits_dir) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, arr, allow_pickle=False)
    manifest["files"][name] = {"sha256": array_sha256(arr), "shape": list(arr.shape), "dtype": "int64", **meta}


def load_split(name: str, splits_dir: Path = SPLITS_DIR) -> np.ndarray:
    """Load a committed split file and verify its hash against the manifest."""
    entry = read_manifest(splits_dir)["files"].get(name)
    path = Path(splits_dir) / name
    if entry is None or not path.exists():
        raise FileNotFoundError(f"split {name!r} missing; run `python scripts/make_splits.py`")
    arr = np.load(path, allow_pickle=False)
    if array_sha256(arr) != entry["sha256"]:
        raise SplitIntegrityError(f"{name} does not match splits/manifest.json; split files must not change")
    arr.setflags(write=False)
    return arr


def make_train_val_split(labels: np.ndarray, seed: int, per_class_val: int = PER_CLASS_VAL,
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Stratified split of the official 50k train pool into (train_idx, val_idx), both sorted."""
    g = rng(seed)
    train, val = [], []
    for c in np.unique(labels):
        idx = g.permutation(np.flatnonzero(labels == c))
        val.append(idx[:per_class_val])
        train.append(idx[per_class_val:])
    return np.sort(np.concatenate(train)), np.sort(np.concatenate(val))
