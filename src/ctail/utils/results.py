"""Append-only results CSV with the schema fixed in the project brief (one row per metric).

A path ending in `.gz` is written gzip-compressed: each append adds one gzip member, and
gzip, pandas and `read_rows` read the concatenated members as one CSV. Used for the large
E4 table, which outgrew GitHub's 50 MB recommended limit as plain text (Nov 18).
"""

from __future__ import annotations

import csv
import fcntl
import gzip
import io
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

    with open(path, "ab") as raw:
        fcntl.flock(raw, fcntl.LOCK_EX)
        try:
            fresh = raw.tell() == 0
            sink = gzip.GzipFile(fileobj=raw, mode="ab") if path.suffix == ".gz" else raw
            f = io.TextIOWrapper(sink, encoding="utf-8", newline="")
            writer = csv.DictWriter(f, fieldnames=RESULTS_COLUMNS)
            if fresh:
                writer.writeheader()
            writer.writerows(prepared)
            f.flush()
            f.detach()  # leave `raw` open for the unlock below
            if sink is not raw:
                sink.close()  # writes this member's gzip trailer; does not close `raw`
            raw.flush()
        finally:
            fcntl.flock(raw, fcntl.LOCK_UN)
    return path


def read_rows(path: Path | str) -> list[dict[str, str]]:
    """All rows of a results CSV (plain or `.gz`) as dicts; [] if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return []
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
