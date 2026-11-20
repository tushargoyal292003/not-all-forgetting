"""Small ViT (the paper's second architecture): model interface, every compressor, the AdamW recipe, and
CPU smoke runs of training (with exact resume) and compression."""

import copy
import csv
import math

import numpy as np
import pytest
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch import nn

from ctail.compress.graph import conv_bn_pairs, mlp_pairs, weighted_layers
from ctail.compress.prune import (
    MaskEnforcer, global_magnitude_masks, matched_noise, mlp_unit_l1_masks, prune_channels, prune_global,
    random_masks, weight_sparsity,
)
from ctail.compress.quant import first_and_last, quantize_w8a8, quantize_weights
from ctail.compress.svd import default_svd_layers, svd_truncate
from ctail.data.build import overrides_for_run
from ctail.models import ViTSmall
from ctail.train import cosine_schedule, decay_groups, make_optimizer, recalibrate_bn
from ctail.utils.paths import REPO_ROOT


@pytest.fixture(scope="module")
def vit():
    torch.manual_seed(0)
    model = ViTSmall(num_classes=10)
    with torch.no_grad():  # non-trivial LayerNorm affine parameters and biases
        for m in model.modules():
            if isinstance(m, nn.LayerNorm):
                m.weight.uniform_(0.5, 1.5)
                m.bias.uniform_(-0.2, 0.2)
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                m.bias.uniform_(-0.05, 0.05)
    return model.eval()


@pytest.fixture(scope="module")
def images():
    return torch.randn(8, 3, 32, 32, generator=torch.Generator().manual_seed(1))


# ------------------------------------------------------------------ model interface

def test_vit_lite_shape_and_interface(vit, images):
    assert not any(isinstance(m, nn.modules.batchnorm._BatchNorm) for m in vit.modules())
    n_params = sum(p.numel() for p in ViTSmall(num_classes=100).parameters())
    assert 3.1e6 < n_params < 3.3e6  # ViT-Lite-6/4 (Hassani et al. 2021): 3.19M
    with torch.no_grad():
        h = vit.forward_features(images)
        assert h.shape == (8, 256)
        torch.testing.assert_close(vit.fc(h), vit(images))  # logits = W h + b, as SRS assumes
    names = [n for n, _ in weighted_layers(vit)]
    assert len(names) == 1 + 6 * 4 + 1  # patch embedding, 4 Linear layers per block, head
    assert first_and_last(vit) == ("patch_embed", "fc")
    assert len(mlp_pairs(vit)) == 6 and mlp_pairs(vit)[0] == ("blocks.0.mlp.fc1", "blocks.0.mlp.fc2")
    assert conv_bn_pairs(vit) == []
    torch.fx.symbolic_trace(vit)
    with pytest.raises(ValueError):
        ViTSmall(dim=250, heads=4)


def test_recalibrate_bn_is_a_no_op_without_batchnorm(vit, images):
    m = recalibrate_bn(copy.deepcopy(vit), images.numpy().transpose(0, 2, 3, 1), torch.device("cpu"))
    assert not m.training
    with torch.no_grad():
        torch.testing.assert_close(m(images), vit(images))


# ------------------------------------------------------------------ compressors

def test_weight_ptq_quantizes_every_matmul_and_nothing_else(vit, images):
    q = quantize_weights(vit, 4)
    for name, layer in weighted_layers(q):
        levels = layer.weight.flatten(1)[0].unique()
        assert len(levels) <= 16, name
    for name in ("pos_embed", "cls_token", "norm.weight", "blocks.0.norm1.bias", "fc.bias"):
        assert torch.equal(q.get_parameter(name), vit.get_parameter(name)), name
    with torch.no_grad():
        torch.testing.assert_close(quantize_weights(vit, 16)(images), vit(images), atol=1e-3, rtol=1e-3)


def test_w8a8_hooks_every_layer_input(vit, images):
    qmodel, qparams = quantize_w8a8(vit, [images[:4], images[4:]], w_bits=8, a_bits=8)
    assert set(qparams) == {n for n, _ in weighted_layers(vit)}
    with torch.no_grad():
        out, ref = qmodel(images), vit(images)
    assert (out.argmax(1) == ref.argmax(1)).float().mean() >= 0.75
    assert not torch.equal(out, ref)


@pytest.mark.parametrize("sparsity", [0.5, 0.9])
def test_global_pruning_exact_sparsity(vit, sparsity):
    pruned, _ = prune_global(vit, sparsity)
    total = sum(m.weight.numel() for _, m in weighted_layers(vit))
    assert weight_sparsity(pruned) == round(sparsity * total) / total


def test_structured_pruning_removes_mlp_hidden_units(vit, images):
    pruned, masks = prune_channels(vit, 0.5)
    assert set(masks) == set(mlp_unit_l1_masks(vit, 0.25))
    hidden = {}
    for i, block in enumerate(pruned.blocks):
        block.mlp.fc1.register_forward_hook(lambda m, inp, out, i=i: hidden.setdefault(i, out))
    with torch.no_grad():
        pruned(images)
    for i, block in enumerate(pruned.blocks):
        dead = block.mlp.fc1.weight.abs().sum(1) == 0
        assert dead.sum().item() == 256  # half of the 512 hidden units
        assert torch.all(block.mlp.fc1.bias[dead] == 0) and torch.all(block.mlp.fc2.weight[:, dead] == 0)
        assert torch.all(hidden[i][..., dead] == 0)  # so GELU(0) = 0 and the unit contributes nothing
        l1 = vit.blocks[i].mlp.fc1.weight.abs().sum(1)
        assert l1[dead].max() <= l1[~dead].min()  # smallest L1 norms went first
        assert torch.equal(block.attn.qkv.weight, vit.blocks[i].attn.qkv.weight)  # attention untouched
    assert torch.equal(pruned.patch_embed.weight, vit.patch_embed.weight)


def test_mask_enforcer_survives_adamw_finetuning(vit, images):
    model = copy.deepcopy(vit).train()
    for masks in (global_magnitude_masks(model, 0.9), mlp_unit_l1_masks(model, 0.5)):
        enforce = MaskEnforcer(model, masks)
        enforce()
        opt = torch.optim.AdamW(decay_groups(model, 0.05), lr=1e-3)
        for _ in range(2):
            opt.zero_grad()
            nn.functional.cross_entropy(model(images), torch.zeros(len(images), dtype=torch.long)).backward()
            opt.step()
            enforce()
        params = dict(model.named_parameters())
        assert all(torch.all(params[n][~m] == 0) for n, m in masks.items())


def test_svd_on_vit(vit, images):
    layers = default_svd_layers(vit)
    assert len(layers) == 24 and "patch_embed" not in layers and "fc" not in layers
    full = svd_truncate(vit, 1.0)
    with torch.no_grad():
        torch.testing.assert_close(full(images), vit(images), atol=1e-4, rtol=1e-4)
    half = svd_truncate(vit, 0.5)
    w = half.blocks[2].mlp.fc1.weight  # 512 × 256
    assert torch.linalg.matrix_rank(w.double(), atol=1e-4) == 128


def test_mechanism_perturbations_on_vit(vit):
    m_mag = global_magnitude_masks(vit, 0.7)
    m_rand = random_masks(vit, 0.7, seed=0)
    assert sum(int((~m).sum()) for m in m_rand.values()) == sum(int((~m).sum()) for m in m_mag.values())
    noisy = matched_noise(vit, 0.7, seed=0)
    for n, m in weighted_layers(vit):
        delta = noisy.get_submodule(n).weight - m.weight
        removed = torch.linalg.vector_norm(m.weight[~m_mag[f"{n}.weight"]])
        torch.testing.assert_close(torch.linalg.vector_norm(delta), removed, rtol=1e-4, atol=1e-6)


# ------------------------------------------------------------------ training recipe

def test_adamw_decay_groups_skip_1d_and_embeddings(vit):
    decay, no_decay = decay_groups(vit, 0.05)
    by_id = {id(p): n for n, p in vit.named_parameters()}
    skipped = {by_id[id(p)] for p in no_decay["params"]}
    assert {"cls_token", "pos_embed", "norm.weight", "fc.bias", "blocks.0.attn.qkv.bias"} <= skipped
    assert all(vit.get_parameter(by_id[id(p)]).dim() >= 2 for p in decay["params"])
    assert "fc.weight" not in skipped and decay["weight_decay"] == 0.05 and no_decay["weight_decay"] == 0.0
    tcfg = OmegaConf.create({"optimizer": "adamw", "lr": 1e-3, "betas": [0.9, 0.999], "weight_decay": 0.05})
    opt = make_optimizer(vit, tcfg, lr=1e-4)
    assert isinstance(opt, torch.optim.AdamW) and opt.param_groups[0]["lr"] == 1e-4


def test_cosine_schedule_with_warmup():
    def factors(total, warmup):
        opt = torch.optim.SGD([nn.Parameter(torch.zeros(1))], lr=1.0)
        sched = cosine_schedule(opt, total, warmup)
        out = []
        for _ in range(total + 1):
            out.append(opt.param_groups[0]["lr"])
            opt.step()
            sched.step()
        return out

    plain = factors(20, 0)
    assert plain == [0.5 * (1 + math.cos(math.pi * s / 20)) for s in range(21)]  # unchanged for the ResNet
    warm = factors(20, 5)
    assert warm[:5] == pytest.approx([0.2, 0.4, 0.6, 0.8, 1.0]) and warm[5] == pytest.approx(1.0)
    assert warm[20] == pytest.approx(0.0, abs=1e-12) and all(a >= b for a, b in zip(warm[5:], warm[6:]))


def test_run_ids_rebuild_the_vit_config():
    assert overrides_for_run("ir1_c100n__vit_small__s2") == ["data=cifar100n", "seed=2", "model=vit_small",
                                                            "train=vit_adamw"]
    assert overrides_for_run("ir1_c100n__resnet18_cifar__s2") == ["data=cifar100n", "seed=2"]
    with pytest.raises(ValueError, match="training recipe"):
        overrides_for_run("ir1_c100n__unknown_net__s0")
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base="1.3"):
        cfg = compose("config", overrides=overrides_for_run("c10n_worst__vit_small__s1"))
    assert (cfg.model.name, cfg.train.optimizer, cfg.data.num_classes, cfg.model.num_classes) == ("vit_small", "adamw", 10, 10)


# ------------------------------------------------------------------ CPU smoke runs (data needed)

N_EVAL = 200
SMOKE = ["device=cpu", "data=cifar100n", "model=vit_small", "train=vit_adamw", "train.epochs=2",
         "train.warmup_epochs=1", "train.ckpt_every=1", "train.limit_train=256", "train.batch_size=64",
         "train.el2n_epochs=[1]", "train.vog_epochs=[]"]


@pytest.fixture
def small_views(monkeypatch):
    import ctail.compress_run as crun
    import ctail.train as train_mod
    from ctail.data.build import DataView

    real = train_mod.build_dataset

    def build(data_cfg, final=False):
        views = real(data_cfg, final=final)
        for split in ("val", "test"):
            v = views[split]
            views[split] = DataView(split, v.pool_idx[:N_EVAL], v.images[:N_EVAL], v._y_obs[:N_EVAL],
                                    v._y_clean[:N_EVAL], v.locked)
        return views

    monkeypatch.setattr(train_mod, "build_dataset", build)
    monkeypatch.setattr(crun, "build_dataset", build)
    return train_mod, crun


def _cfg(*overrides):
    with initialize_config_dir(config_dir=str(REPO_ROOT / "configs"), version_base="1.3"):
        return compose("config", overrides=[*SMOKE, *overrides])


@pytest.mark.data
@pytest.mark.slow
def test_vit_smoke_train_resume_and_compress(tmp_path, small_views):
    train_mod, crun = small_views
    straight = tmp_path / "straight"
    run_id = train_mod.train(_cfg(), results_dir=straight)
    assert run_id == "ir1_c100n__vit_small__s0"
    dump = straight / "logits" / run_id / "dense"
    feats, logits = np.load(dump / "val_features.npy"), np.load(dump / "val_logits.npy")
    assert feats.shape == (N_EVAL, 256) and logits.shape == (N_EVAL, 100)
    head = np.load(dump / "head.npz")
    recon = feats.astype(np.float32) @ head["weight"].T + head["bias"]
    assert np.mean(recon.argmax(1) == logits.argmax(1)) > 0.99

    # exact resume through the warmup/cosine schedule and AdamW state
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
    train_mod.train(_cfg(), results_dir=resumed)
    a = torch.load(straight / "checkpoints" / run_id / "last.pt", weights_only=False)
    b = torch.load(resumed / "checkpoints" / run_id / "last.pt", weights_only=False)
    assert all(torch.equal(a["model"][k], b["model"][k]) for k in a["model"])

    for overrides, compression in [(["compress=ptq_w", "compress.level=4"], "ptq_w"),
                                   (["compress=ptq_w8a8", "compress.calib_size=64"], "ptq_w8a8:n64"),
                                   (["compress=prune_global", "compress.level=0.9", "compress.finetune_epochs=1"],
                                    "prune_global+ft1"),
                                   (["compress=prune_channel", "compress.level=0.5"], "prune_channel"),
                                   (["compress=svd", "compress.level=0.5"], "svd")]:
        tag = crun.run(_cfg(*overrides), results_dir=straight)
        assert np.load(dump.parent / tag / "val_features.npy").shape == (N_EVAL, 256)
        with open(straight / "metrics.csv") as f:
            rows = {r["metric"] for r in csv.DictReader(f) if r["compression"] == compression and r["model"] == "vit_small"}
        assert {"unmemorization_rate", "clean_damage_rate", "top1_clean", "model_bytes"} <= rows, compression
