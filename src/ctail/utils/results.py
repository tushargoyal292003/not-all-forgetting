"""Append-only results CSV with the schema fixed in the project brief (one row per metric)."""

from __future__ import annotations

import csv
import fcntl
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from ctail.utils.paths import RESULTS_DIR
from ctail.utils.runlog import git_info, utc_now

RESULTS_COLUMNS = (
    "run_id", "dataset", "condition", "model", "seed", "compression", "level",
    "calib_seed", "split", "metric", "value", "git_commit", "timestamp",
)


def append_results(rows: Iterable[Mapping[str, Any]], path: Path | str | None = None) -> Path:
    """Append rows; fill `git_commit`/`timestamp` if missing. Unknown or missing columns raise.

    An exclusive file lock makes concurrent runs on one machine (e.g. several jobs on the
    48 GB GPU) safe to share a CSV.
    """
    path = Path(path) if path is not None else RESULTS_DIR / "metrics.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    commit, now = git_info()["git_commit"], utc_now()

    prepared = []
    for row in rows:
        row = {"git_commit": commit, "timestamp": now, **row}
        extra = set(row) - set(RESULTS_COLUMNS)
        missing = set(RESULTS_COLUMNS) - set(row)
        if extra or missing:
            raise ValueError(f"results row schema mismatch: extra={sorted(extra)} missing={sorted(missing)}")
        prepared.append(row)

    with open(path, "a", newline="") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        try:
            writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
            if f.tell() == 0:
                writer.writeheader()
            writer.writerows(prepared)
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
    return path
