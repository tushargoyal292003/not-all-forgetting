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


def test_append_results_gzip_members_read_as_one_csv(tmp_path):
    import pandas as pd

    from ctail.utils.results import read_rows

    path = tmp_path / "e4.csv.gz"
    append_results([_row()], path)
    append_results([_row(metric="ece", value=0.1), _row(metric="nll", value=2.0)], path)
    assert [r["metric"] for r in read_rows(path)] == ["top1", "ece", "nll"]
    df = pd.read_csv(path)
    assert tuple(df.columns) == RESULTS_COLUMNS and df.metric.tolist() == ["top1", "ece", "nll"]
    plain = tmp_path / "m.csv"
    append_results([_row()], plain)
    assert read_rows(plain)[0]["metric"] == "top1" and read_rows(tmp_path / "missing.csv") == []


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


class _NotAllowed:
    pass


def test_load_checkpoint_allows_numpy_state_and_refuses_other_objects(tmp_path):
    from ctail.utils.checkpoint import load_checkpoint

    ok = tmp_path / "ok.pt"
    rng_state = np.random.default_rng(0).bit_generator.state["state"]
    torch.save({"model": {"w": torch.ones(2)}, "loader": np.arange(3, dtype=np.uint32), "epoch": 5,
                "rng": {"state": rng_state}}, ok)
    state = load_checkpoint(ok)
    assert state["epoch"] == 5 and np.array_equal(state["loader"], np.arange(3))
    bad = tmp_path / "bad.pt"
    torch.save({"x": _NotAllowed()}, bad)
    with pytest.raises(Exception):
        load_checkpoint(bad)
