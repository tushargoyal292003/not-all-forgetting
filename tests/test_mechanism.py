"""scripts/mechanism_controls.py: the Shrink & Perturb arm and the --test scoring (CPU, synthetic data)."""

import sys

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from ctail.data import build
from ctail.data.build import DataView
from ctail.models import build_model
from ctail.utils.paths import REPO_ROOT

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import mechanism_controls as mc  # noqa: E402

CFG = OmegaConf.create({"name": "resnet18_cifar", "num_classes": 10})


def test_shrink_arm_is_seeded_and_leaves_the_global_rng_alone():
    torch.manual_seed(0)
    model = build_model(CFG)
    torch.manual_seed(123)
    expected_next = torch.rand(3)
    torch.manual_seed(123)
    a, masks = mc.perturb(model, "shrink", 0.4, seed=2, model_cfg=CFG)
    assert masks is None and torch.equal(torch.rand(3), expected_next)  # fresh init drew from a forked RNG
    b, _ = mc.perturb(model, "shrink", 0.4, seed=2, model_cfg=CFG)
    assert all(torch.equal(x, y) for x, y in zip(a.parameters(), b.parameters()))
    torch.manual_seed(2 + 30_000)
    fresh = build_model(CFG)
    for p, q, f in zip(model.parameters(), a.parameters(), fresh.parameters()):
        torch.testing.assert_close(q, 0.4 * p + mc.SP_NOISE * f)


def _view(split, n, rng, locked=False):
    y = rng.integers(0, 10, n)
    y_obs = np.where(rng.random(n) < 0.3, (y + 1) % 10, y)
    return DataView(split, np.arange(n), rng.integers(0, 256, (n, 32, 32, 3), dtype=np.uint8), y_obs, y, locked)


def test_score_adds_test_metrics_only_when_test_predictions_are_given():
    rng = np.random.default_rng(0)
    views = {"train": _view("train", 16, rng), "val": _view("val", 8, rng), "test": _view("test", 8, rng)}
    torch.manual_seed(0)
    model = build_model(CFG).eval()
    dev = torch.device("cpu")
    dense = {s: mc.predict(model, views[s].images, dev)[0].argmax(1) for s in ("train", "val", "test")}
    plain = mc.score(model, views, {k: dense[k] for k in ("train", "val")}, dev)
    assert not any(split == "test" for split, _ in plain)
    with_test = mc.score(model, views, dense, dev)
    assert with_test[("test", "top1_clean")] == pytest.approx(np.mean(dense["test"] == views["test"].y_clean))
    assert with_test[("test", "rate_harmful_clean")] == 0.0 and with_test[("test", "rate_beneficial_clean")] == 0.0
    views["test"] = _view("test", 8, rng, locked=True)  # a locked split can never be scored by accident
    with pytest.raises(build.TestSetLockedError):
        mc.score(model, views, dense, dev)


def test_label_pull_matches_torch():
    rng = np.random.default_rng(1)
    z, y = rng.normal(size=(50, 10)).astype(np.float32) * 3, rng.integers(0, 10, 50)
    mask = rng.random(50) < 0.6
    loss, conf, grad = mc.label_pull(z, y, mask)
    zt, yt = torch.from_numpy(z[mask]).double().requires_grad_(), torch.from_numpy(y[mask])
    ce = torch.nn.functional.cross_entropy(zt, yt, reduction="none")
    (g,) = torch.autograd.grad(ce.sum(), zt)  # per-example gradient of the loss w.r.t. its logits
    assert loss == pytest.approx(ce.mean().item())
    assert conf == pytest.approx(torch.exp(-ce).mean().item())
    assert grad == pytest.approx(g.norm(dim=1).mean().item())
    assert all(np.isnan(v) for v in mc.label_pull(z, y, np.zeros(50, bool)))


def test_split_shrink_arms_touch_complementary_parameters():
    torch.manual_seed(0)
    model = build_model(CFG)
    full, _ = mc.perturb(model, "shrink", 0.3, seed=1, model_cfg=CFG)
    conv, _ = mc.perturb(model, "shrinkconv", 0.3, seed=1, model_cfg=CFG)
    affine, _ = mc.perturb(model, "shrinkaffine", 0.3, seed=1, model_cfg=CFG)
    for (name, p), f, c, a in zip(model.named_parameters(), full.parameters(), conv.parameters(), affine.parameters()):
        changed, kept = (c, a) if p.ndim == 4 else (a, c)
        assert torch.equal(changed, f) and torch.equal(kept, p), name
    assert {n for n, p in model.named_parameters() if p.ndim < 4} >= {"fc.weight", "fc.bias"}


def test_conv_weights_are_scale_invariant_so_shrinking_them_only_moves_the_effective_lr():
    from ctail.compress.prune import shrink_perturb

    torch.manual_seed(0)
    model = build_model(CFG)
    x = torch.randn(16, 3, 32, 32)
    shrunk = shrink_perturb(model, build_model(CFG), 0.3, 0.0, only=mc.scale_invariant)
    model.train(), shrunk.train()  # batch statistics, as in the fine-tune's forward passes
    with torch.no_grad():
        torch.testing.assert_close(shrunk(x), model(x), rtol=1e-3, atol=1e-3)
    assert mc.sinv_lr_factor(model, shrunk) == pytest.approx(1 / 0.3**2)
    assert mc.sinv_lr_factor(model, model) == pytest.approx(1.0)


def test_score_records_noisy_val_accuracy_and_label_pull():
    rng = np.random.default_rng(0)
    views = {"train": _view("train", 16, rng), "val": _view("val", 8, rng)}
    torch.manual_seed(0)
    model = build_model(CFG).eval()
    dev = torch.device("cpu")
    dense = {s: mc.predict(model, views[s].images, dev)[0].argmax(1) for s in ("train", "val")}
    s = mc.score(model, views, dense, dev)
    assert s[("val", "acc_observed")] == pytest.approx(np.mean(dense["val"] == views["val"].y_obs))
    for k in ("mem_loss_observed", "mem_p_observed", "mem_grad_norm", "clean_loss_observed", "mem_p_clean", "logit_norm"):
        assert ("train", k) in s
