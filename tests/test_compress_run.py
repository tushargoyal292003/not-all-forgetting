import csv

import numpy as np
import pytest
from hydra import compose, initialize_config_dir

import ctail.compress_run as crun
import ctail.train as train_mod
from ctail.data.build import DataView
from ctail.utils.paths import REPO_ROOT

pytestmark = [pytest.mark.data, pytest.mark.slow]
N_EVAL = 300
BASE = ["device=cpu", "data=cifar100n", "train.epochs=1", "train.limit_train=256", "train.batch_size=64",
        "train.el2n_epochs=[]"]


def _small(real):
    """Wrap build_dataset so val/test hold N_EVAL images (CPU smoke runs)."""
    def build(data_cfg, final=False):
        views = real(data_cfg, final=final)
        for split in ("val", "test"):
            v = views[split]
            views[split] = DataView(split, v.pool_idx[:N_EVAL], v.images[:N_EVAL], v._y_obs[:N_EVAL],
                                    v._y_clean[:N_EVAL], v.locked)
        return views
    return build


REAL_BUILD = train_mod.build_dataset


@pytest.fixture(autouse=True)
def small_eval_views(monkeypatch):
    monkeypatch.setattr(train_mod, "build_dataset", _small(REAL_BUILD))
    monkeypatch.setattr(crun, "build_dataset", _small(REAL_BUILD))


def _cfg(*overrides):
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base="1.3"):
        return compose("config", overrides=[*BASE, *overrides])


@pytest.fixture(scope="module")
def dense_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("results")
    mp = pytest.MonkeyPatch()
    mp.setattr(train_mod, "build_dataset", _small(REAL_BUILD))
    train_mod.train(_cfg(), results_dir=out)
    mp.undo()
    return out


def _rows(results_dir, compression):
    with open(results_dir / "metrics.csv") as f:
        return {r["metric"] + "@" + r["split"]: float(r["value"]) for r in csv.DictReader(f) if r["compression"] == compression}


def test_identity_compression_has_no_flips(dense_dir):
    tag = crun.run(_cfg("compress=none"), results_dir=dense_dir)
    assert tag == "dense"
    rows = _rows(dense_dir, "none")
    assert rows["churn@train"] == 0.0 and rows["churn_clean@val"] == 0.0


@pytest.mark.parametrize("overrides,compression", [
    (["compress=ptq_w", "compress.level=4"], "ptq_w"),
    (["compress=ptq_w8a8", "compress.calib_size=64"], "ptq_w8a8:n64"),
    (["compress=prune_global", "compress.level=0.9", "compress.finetune_epochs=1"], "prune_global+ft1"),
    (["compress=prune_channel", "compress.level=0.5"], "prune_channel"),
    (["compress=svd", "compress.level=0.25", "compress.layers=late3"], "svd:late3"),
])
def test_compression_runs_write_dumps_and_h1_rows(dense_dir, overrides, compression):
    tag = crun.run(_cfg(*overrides), results_dir=dense_dir)
    run_dir = next((dense_dir / "logits").iterdir())
    out = run_dir / tag
    assert np.load(out / "train_logits.npy").shape == (256, 100)
    assert np.load(out / "val_features.npy").shape == (N_EVAL, 512)
    assert not (out / "train_features.npy").exists()
    rows = _rows(dense_dir, compression)
    for key in ("unmemorization_rate@train", "clean_damage_rate@train", "p_perm@train", "top1_clean@val",
                "rate_harmful_clean@val", "model_bytes@train"):
        assert key in rows
    assert not any(k.endswith("@test") for k in rows)  # rule 1
    if compression.startswith("prune_global"):
        assert abs(rows["sparsity@train"] - 0.9) < 1e-3  # fine-tuning kept the masks
