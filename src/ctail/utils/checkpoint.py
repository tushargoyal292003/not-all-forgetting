"""Load training checkpoints without unpickling arbitrary code.

`last.pt` holds tensors, plain containers and NumPy arrays (the data loader's RNG state). Checkpoints
are also downloaded from Kaggle outputs, so they are loaded with `weights_only=True`, allowlisting only
the NumPy globals those arrays need; anything else in the file makes the load fail instead of running.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

try:
    from numpy._core.multiarray import _reconstruct
except ImportError:  # numpy < 2
    from numpy.core.multiarray import _reconstruct

SAFE_GLOBALS = [np.ndarray, np.dtype, _reconstruct, *{type(np.dtype(t)) for t in ("u4", "u8", "i8", "f8", "f4", "b1")}]


def load_checkpoint(path: Path | str, map_location="cpu") -> dict:
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        return torch.load(path, map_location=map_location, weights_only=True)


__all__ = ["SAFE_GLOBALS", "load_checkpoint"]
