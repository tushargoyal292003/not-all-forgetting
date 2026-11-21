import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir

import ctail.train as train_mod
from ctail.data.build import DataView
from ctail.utils.paths import REPO_ROOT

pytestmark = [pytest.mark.data, pytest.mark.slow]
N_EVAL = 300


@pytest.fixture(autouse=True)
def small_eval_views(monkeypatch):
    """Keep val/test to N_EVAL images so CPU smoke runs take seconds, not minutes."""
    real = train_mod.build_dataset

    def build(data_cfg, final=False):
        views = real(data_cfg, final=final)
        for split in ("val", "test"):
            v = views[split]
            views[split] = DataView(split, v.pool_idx[:N_EVAL], v.images[:N_EVAL], v._y_obs[:N_EVAL],
                                    v._y_clean[:N_EVAL], v.locked)
        return views

    monkeypatch.setattr(train_mod, "build_dataset", build)


def _cfg(*overrides):
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base="1.3"):
        return compose("config", overrides=["device=cpu", "data=cifar100n", "train.epochs=2", "train.ckpt_every=1",
                                            "train.limit_train=256", "train.batch_size=64", "train.el2n_epochs=[1]",
                                            *overrides])


def test_smoke_run_dumps_everything(tmp_path):
    run_id = train_mod.train(_cfg(), results_dir=tmp_path)
    dump = tmp_path / "logits" / run_id / "dense"
    for split, n in (("train", 256), ("val", N_EVAL), ("test", N_EVAL)):
        logits, feats = np.load(dump / f"{split}_logits.npy"), np.load(dump / f"{split}_features.npy")
        assert logits.shape == (n, 100) and feats.shape == (n, 512) and logits.dtype == np.float16
    head = np.load(dump / "head.npz")
    feats = np.load(dump / "val_features.npy").astype(np.float32)
    recon = feats @ head["weight"].T + head["bias"]
    assert np.mean(recon.argmax(1) == np.load(dump / "val_logits.npy").argmax(1)) > 0.99  # head is linear
    assert np.load(dump / "train_correct_history.npy").shape == (2, 256)
    assert (dump / "train_logits_ep1.npy").exists()
    labels = np.load(dump / "labels.npz")
    assert "test_y_clean" not in labels.files  # test labels stay locked (rule 1)
    rows = (tmp_path / "metrics.csv").read_text()
    assert "fit_noisy_observed" in rows and ",test," not in rows
    assert ",val,acc_tail_clean," in rows and ",val,ece_clean," in rows  # pairs with compress_run rows


def test_resume_is_exact(tmp_path):
    straight = tmp_path / "straight"
    run_id = train_mod.train(_cfg(), results_dir=straight)

    resumed = tmp_path / "resumed"
    real_epoch = train_mod.train_one_epoch
    calls = {"n": 0}

    def crash_on_second_epoch(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt("simulated Kaggle timeout")
        return real_epoch(*args, **kwargs)

    train_mod.train_one_epoch = crash_on_second_epoch
    try:
        with pytest.raises(KeyboardInterrupt):
            train_mod.train(_cfg(), results_dir=resumed)
    finally:
        train_mod.train_one_epoch = real_epoch
    assert torch.load(resumed / "checkpoints" / run_id / "last.pt", weights_only=False)["epoch"] == 1
    train_mod.train(_cfg(), results_dir=resumed)  # picks up at epoch 2

    a = torch.load(straight / "checkpoints" / run_id / "last.pt", weights_only=False)
    b = torch.load(resumed / "checkpoints" / run_id / "last.pt", weights_only=False)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])
    assert np.array_equal(a["correct_history"], b["correct_history"])


def test_early_stop_tracking_leaves_training_unchanged(tmp_path):
    plain = tmp_path / "plain"
    run_id = train_mod.train(_cfg(), results_dir=plain)
    tracked = tmp_path / "tracked"
    train_mod.train(_cfg("train.epochs=3", "+train.eval_val_every=1"), results_dir=tracked)

    a = torch.load(plain / "checkpoints" / run_id / "last.pt", weights_only=False)
    b = torch.load(tracked / "checkpoints" / run_id / "last.pt", weights_only=False)
    hist = b["history"]  # val metrics every epoch; best = first epoch with the top noisy-label val accuracy
    assert all("val_acc_observed" in h and "val_top1_clean" in h for h in hist)
    best_epoch = 1 + int(np.argmax([h["val_acc_observed"] for h in hist]))
    assert b["best"]["epoch"] == best_epoch
    es = tracked / "logits" / run_id / "early_stop"
    assert np.load(es / "train_logits.npy").shape == (256, 100) and not (es / "test_logits.npy").exists()
    rows = (tracked / "metrics.csv").read_text()
    assert f",early_stop,{best_epoch},,val,top1_clean," in rows

    same = tmp_path / "same"
    train_mod.train(_cfg("+train.eval_val_every=1"), results_dir=same)  # same 2-epoch schedule as `plain`
    c = torch.load(same / "checkpoints" / run_id / "last.pt", weights_only=False)
    assert all(torch.equal(a["model"][k], c["model"][k]) for k in a["model"])  # evaluation changes nothing
    best = torch.load(same / "checkpoints" / run_id / "best.pt", weights_only=False)
    if c["best"]["epoch"] == 2:
        assert all(torch.equal(best[k], c["model"][k]) for k in best)


def test_finished_run_is_skipped_not_duplicated(tmp_path):
    train_mod.train(_cfg(), results_dir=tmp_path)
    before = (tmp_path / "metrics.csv").read_text()
    train_mod.train(_cfg(), results_dir=tmp_path)  # e.g. a Kaggle notebook rerun after a timeout
    assert (tmp_path / "metrics.csv").read_text() == before


def test_resume_refuses_changed_config(tmp_path):
    train_mod.train(_cfg(), results_dir=tmp_path)
    with pytest.raises(RuntimeError, match="different config"):
        train_mod.train(_cfg("train.lr=0.05"), results_dir=tmp_path)


def test_recalibrate_bn_matches_data_statistics():
    import numpy as np
    import torch
    from torch import nn

    from ctail.data.gpu_loader import GPUBatches
    from ctail.train import recalibrate_bn

    torch.manual_seed(0)
    model = nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4))
    images = np.random.default_rng(0).integers(0, 256, (200, 32, 32, 3), dtype=np.uint8)
    model[1].running_mean.fill_(5.0)  # stale statistics
    recalibrate_bn(model, images, torch.device("cpu"), batch_size=50)
    assert not model.training and model[1].momentum == 0.1
    x = torch.cat([xb for xb, _, _ in GPUBatches(images, None, 200, "cpu", shuffle=False, augment=False)])
    with torch.no_grad():
        z = model[0](x)
    torch.testing.assert_close(model[1].running_mean, z.mean(dim=(0, 2, 3)), rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(model[1].running_var, z.var(dim=(0, 2, 3)), rtol=2e-2, atol=1e-4)


def test_early_stop_script_scores_against_the_dense_run(tmp_path):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "scripts"))
    import early_stop

    results, session = tmp_path / "results", tmp_path / "results_early_stop"
    run_id = train_mod.train(_cfg(), results_dir=results)
    train_mod.train(_cfg("+train.eval_val_every=1"), results_dir=session)
    assert early_stop.import_session(session, results) == [run_id]
    rows = early_stop.score_run(run_id, results, "cifar100")
    get = {(r["compression"], r["split"], r["metric"]): r for r in rows}
    assert get["dense_rerun", "train", "agreement_with_dense"]["value"] == 1.0  # same seed and recipe: same model
    assert get["dense_rerun", "val", "agreement_with_dense"]["value"] == 1.0
    best = get["early_stop", "train", "unmemorization_rate"]["level"]
    assert best in (1, 2) and 0.0 <= get["early_stop", "train", "unmemorization_rate"]["value"] <= 1.0
    assert sum(r["compression"] == "early_stop_curve" for r in rows) == 2 * 2  # 2 epochs x 2 metrics
    if best == 2:  # the early-stopped model is the final one: nothing changes
        assert get["early_stop", "train", "unmemorization_rate"]["value"] == 0.0
        assert get["early_stop", "val", "top1_clean"]["value"] == get["dense", "val", "top1_clean"]["value"]
