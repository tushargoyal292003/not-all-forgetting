"""Repo-relative paths, overridable by environment variables for Kaggle/Colab."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]

# Downloaded datasets (gitignored). On Kaggle/Colab point this at persistent or input storage.
DATA_DIR = Path(os.environ.get("CTAIL_DATA_DIR", REPO_ROOT / "data"))
# Committed split/index files. Never overridden: every machine must use the same splits.
SPLITS_DIR = REPO_ROOT / "splits"
# Tracked CSVs live here; logits/checkpoints go under subfolders that are gitignored.
RESULTS_DIR = Path(os.environ.get("CTAIL_RESULTS_DIR", REPO_ROOT / "results"))
