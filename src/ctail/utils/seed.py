"""Seeding and determinism."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    """Seed python, numpy and torch (all devices). Optionally force deterministic kernels.

    `warn_only=True` keeps ops without a deterministic implementation usable; they are
    reported once instead of crashing a long free-tier run.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)  # also seeds CUDA and MPS
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)


def rng(seed: int) -> np.random.Generator:
    """Independent numpy generator for data construction (splits, LT subsets, noise)."""
    return np.random.default_rng(seed)
