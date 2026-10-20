import csv

import numpy as np
import pytest
import torch

from ctail.utils.results import RESULTS_COLUMNS, append_results
from ctail.utils.runlog import RunClock, run_metadata
from ctail.utils.seed import seed_everything


def _row(**overrides):
    row = dict(
        run_id="r0", dataset="cifar100", condition="ir1_clean", model="resnet18_cifar", seed=0,
        compression="none", level="", calib_seed="", split="val", metric="top1", value=0.5,
    )
    row.update(overrides)
    return row


def test_append_results_schema_and_append(tmp_path):
    path = tmp_path / "metrics.csv"
    append_results([_row()], path)
    append_results([_row(metric="ece", value=0.1)], path)
    with open(path) as f:
        rows = list(csv.DictReader(f))
    assert tuple(rows[0].keys()) == RESULTS_COLUMNS
    assert [r["metric"] for r in rows] == ["top1", "ece"]
    assert all(r["git_commit"] and r["timestamp"] for r in rows)


def test_append_results_rejects_bad_schema(tmp_path):
    with pytest.raises(ValueError, match="extra"):
        append_results([_row(bogus=1)], tmp_path / "m.csv")
    bad = _row()
    del bad["metric"]
    with pytest.raises(ValueError, match="missing"):
        append_results([bad], tmp_path / "m.csv")


def test_seed_everything_reproducible():
    seed_everything(123)
    a = (torch.rand(3), np.random.rand(3))
    seed_everything(123)
    b = (torch.rand(3), np.random.rand(3))
    assert torch.equal(a[0], b[0]) and np.array_equal(a[1], b[1])


def test_run_metadata_has_provenance():
    meta = run_metadata({"x": 1}, seed=7)
    for key in ("seed", "git_commit", "git_dirty", "versions", "device", "gpu_name", "config", "started_at"):
        assert key in meta
    assert meta["versions"]["torch"] != "not-installed"


def test_run_clock_resumes_offset():
    assert RunClock(elapsed=100.0).elapsed >= 100.0
