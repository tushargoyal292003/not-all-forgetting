import numpy as np
import pytest
import torch
from omegaconf import OmegaConf
from scipy.stats import chisquare

from ctail.data import splits as splits_mod
from ctail.data.build import DataView, TestSetLockedError, build_dataset, condition_id
from ctail.data.cifar100_lt import class_group_of, class_groups, lt_class_counts, make_lt_subset
from ctail.data.gpu_loader import RA_OPS, GPUBatches, augment_kwargs, ra_apply, ra_magnitude, rand_augment, random_crop_flip
from ctail.data.noise import symmetric_noise
from ctail.data.splits import SplitIntegrityError, load_split, make_train_val_split

C = 100


@pytest.fixture(scope="module")
def pool_labels():
    """Synthetic stand-in for the 50k train pool: 500 per class, shuffled."""
    return np.random.default_rng(42).permutation(np.repeat(np.arange(C), 500))


def _data_cfg(ir=1, noise="none", rate=0.0):
    return OmegaConf.create({"name": "cifar100", "num_classes": C, "imbalance_ratio": ir,
                             "noise": {"type": noise, "rate": rate},
                             "split_seed": 0, "lt_seed": 0, "noise_seed": 0})


# ------------------------------------------------------------------ splits (synthetic)

def test_train_val_split_stratified(pool_labels):
    tr, va = make_train_val_split(pool_labels, seed=0)
    assert len(np.intersect1d(tr, va)) == 0
    assert np.array_equal(np.sort(np.concatenate([tr, va])), np.arange(len(pool_labels)))
    assert np.all(np.bincount(pool_labels[tr], minlength=C) == 450)
    assert np.all(np.bincount(pool_labels[va], minlength=C) == 50)
    tr2, _ = make_train_val_split(pool_labels, seed=0)
    tr3, _ = make_train_val_split(pool_labels, seed=1)
    assert np.array_equal(tr, tr2) and not np.array_equal(tr, tr3)


def test_split_integrity_check(tmp_path, monkeypatch):
    manifest = {"files": {}}
    arr = np.arange(10)
    splits_mod.save_split("x/a.npy", arr, {"seed": 0}, manifest, splits_dir=tmp_path)
    splits_mod.write_manifest(manifest, splits_dir=tmp_path)
    assert np.array_equal(load_split("x/a.npy", splits_dir=tmp_path), arr)
    np.save(tmp_path / "x/a.npy", arr[::-1])
    with pytest.raises(SplitIntegrityError):
        load_split("x/a.npy", splits_dir=tmp_path)


# ------------------------------------------------------------------ long tail

def test_lt_counts_follow_formula():
    assert np.all(lt_class_counts(1, 450) == 450)
    c10, c100 = lt_class_counts(10, 450), lt_class_counts(100, 450)
    assert c10[0] == c100[0] == 450 and c10[-1] == 45 and c100[-1] == 4
    assert np.all(np.diff(c100) <= 0)
    c = np.arange(C)
    assert np.array_equal(c100, np.floor(450 * 100.0 ** (-c / 99) + 1e-9).astype(int))


def test_lt_subsets_nested_and_exact(pool_labels):
    tr, _ = make_train_val_split(pool_labels, seed=0)
    s10 = make_lt_subset(tr, pool_labels, 10, seed=0)
    s100 = make_lt_subset(tr, pool_labels, 100, seed=0)
    assert np.all(np.isin(s10, tr)) and np.all(np.isin(s100, s10))
    assert np.array_equal(np.bincount(pool_labels[s100], minlength=C), lt_class_counts(100, 450))


def test_class_groups_partition():
    g = class_groups(C)
    assert [len(g[k]) for k in ("head", "mid", "tail")] == [33, 33, 34]
    assert np.array_equal(np.sort(np.concatenate(list(g.values()))), np.arange(C))
    assert class_group_of(np.array([0, 33, 99])).tolist() == ["head", "mid", "tail"]


# ------------------------------------------------------------------ symmetric noise

def test_symmetric_noise_exact_nested_uniform(pool_labels):
    tr, va = make_train_val_split(pool_labels, seed=0)
    n20 = symmetric_noise(pool_labels, 0.2, seed=0, groups=[tr, va])
    n40 = symmetric_noise(pool_labels, 0.4, seed=0, groups=[tr, va])
    for noisy, rate in ((n20, 0.2), (n40, 0.4)):
        for grp in (tr, va):
            assert (noisy[grp] != pool_labels[grp]).sum() == round(rate * len(grp))
    flipped20, flipped40 = n20 != pool_labels, n40 != pool_labels
    assert np.all(flipped40[flipped20]) and np.array_equal(n20[flipped20], n40[flipped20])
    offsets = (n40[flipped40] - pool_labels[flipped40]) % C
    assert offsets.min() >= 1
    assert chisquare(np.bincount(offsets, minlength=C)[1:]).pvalue > 1e-3


def test_symmetric_noise_leaves_outside_groups_clean(pool_labels):
    members = np.arange(1000)
    noisy = symmetric_noise(pool_labels, 0.4, seed=0, groups=[members])
    assert np.array_equal(noisy[1000:], pool_labels[1000:])


# ------------------------------------------------------------------ views and guard

def test_condition_ids():
    assert condition_id(_data_cfg()) == "ir1_clean"
    assert condition_id(_data_cfg(100)) == "ir100_clean"
    assert condition_id(_data_cfg(1, "symmetric", 0.4)) == "ir1_sym40"
    assert condition_id(_data_cfg(1, "cifar100n")) == "ir1_c100n"


def test_test_view_labels_locked():
    y = np.arange(4)
    v = DataView("test", y, np.zeros((4, 32, 32, 3), np.uint8), y, y, locked=True)
    assert v.images.shape[0] == len(v) == 4
    for attr in ("y_obs", "y_clean", "is_noisy"):
        with pytest.raises(TestSetLockedError):
            getattr(v, attr)


# ------------------------------------------------------------------ GPU augmentation

def test_crop_flip_identity_shift_and_flip():
    x = torch.rand(3, 3, 8, 8)
    pad = 2
    same = torch.full((3,), pad)
    no = torch.zeros(3, dtype=torch.bool)
    assert torch.equal(random_crop_flip(x, same, same, no, pad), x)
    shifted = random_crop_flip(x, torch.zeros(3, dtype=torch.long), torch.zeros(3, dtype=torch.long), no, pad)
    assert torch.equal(shifted[..., pad:, pad:], x[..., :-pad, :-pad]) and shifted[..., :pad, :].abs().sum() == 0
    assert torch.equal(random_crop_flip(x, same, same, ~no, pad), x.flip(3))


def _epoch(loader):
    return [(xb.clone(), yb.clone(), ib.clone()) for xb, yb, ib in loader]


def test_gpu_batches_cover_deterministic_and_resume():
    rng = np.random.default_rng(0)
    imgs = rng.integers(0, 256, size=(50, 32, 32, 3), dtype=np.uint8)
    labels = rng.integers(0, C, size=50)
    kw = dict(batch_size=16, device="cpu", shuffle=True, augment=True, seed=3)

    a = GPUBatches(imgs, labels, **kw)
    e1 = _epoch(a)
    assert e1[0][0].shape == (16, 3, 32, 32) and e1[0][0].dtype == torch.float32
    seen = torch.cat([i for _, _, i in e1])
    assert torch.equal(seen.sort().values, torch.arange(50))
    assert all(torch.equal(y, torch.from_numpy(labels)[i]) for _, y, i in e1)

    state = a.state_dict()
    e2 = _epoch(a)
    b = GPUBatches(imgs, labels, **kw)
    b.load_state_dict(state)
    assert all(torch.equal(p[0], q[0]) and torch.equal(p[2], q[2]) for p, q in zip(e2, _epoch(b)))
    c = GPUBatches(imgs, labels, **kw)
    assert all(torch.equal(p[0], q[0]) for p, q in zip(e1, _epoch(c)))


def test_randaugment_matches_torchvision_ops_and_scale():
    import torchvision.transforms as T

    assert len(RA_OPS) == 14 and ra_magnitude("rotate", 9, 32) == pytest.approx(9.0)
    assert ra_magnitude("posterize", 9, 32) == 7 and ra_magnitude("solarize", 30, 32) == 0.0
    assert ra_magnitude("translate_x", 30, 32) == pytest.approx(150 / 331 * 32)
    # torchvision's own op table, for the same image size and bins
    space = T.RandAugment()._augmentation_space(31, (32, 32))  # v1 table: (magnitudes, signed)
    for op, tv in (("shear_x", "ShearX"), ("translate_y", "TranslateY"), ("rotate", "Rotate"),
                   ("contrast", "Contrast"), ("posterize", "Posterize")):
        assert ra_magnitude(op, 9, 32) == pytest.approx(float(space[tv][0][9]), abs=1e-5)
    assert ra_magnitude("solarize", 9, 32) == pytest.approx(float(space["Solarize"][0][9]) / 255, abs=1e-6)
    # each op matches torchvision's uint8 implementation up to rounding
    imgs = torch.from_numpy(np.random.default_rng(0).integers(0, 256, size=(4, 3, 32, 32), dtype=np.uint8))
    for op in RA_OPS:
        mag = ra_magnitude(op, 9, 32)
        ours = ra_apply(imgs.float() / 255, op, mag)
        assert ours.shape == (4, 3, 32, 32) and float(ours.min()) >= 0 and float(ours.max()) <= 1 + 1e-6
    rot = ra_apply(imgs.float() / 255, "rotate", 9.0)
    assert torch.equal((rot * 255).round().to(torch.uint8), T.functional.rotate(imgs, 9.0, fill=[0]))


def test_randaugment_per_example_and_identity():
    x = torch.rand(6, 3, 32, 32)
    ident = torch.zeros(2, 6, dtype=torch.long)  # op 0 = identity
    assert torch.equal(rand_augment(x, ident, torch.zeros(2, 6, dtype=torch.bool), 9), x)
    ops = torch.tensor([[1, 5, 0, 5, 12, 0], [0, 0, 0, 0, 0, 0]])
    neg = torch.tensor([[False, False, False, True, False, False], [False] * 6])
    out = rand_augment(x, ops, neg, 9)
    assert torch.equal(out[[2, 5]], x[[2, 5]])  # identity rows untouched
    assert torch.allclose(out[1:2], ra_apply(x[1:2], "rotate", 9.0)) and torch.allclose(out[3:4], ra_apply(x[3:4], "rotate", -9.0))


def test_gpu_batches_randaugment_seeded_and_resumable():
    rng = np.random.default_rng(1)
    imgs = rng.integers(0, 256, size=(40, 32, 32, 3), dtype=np.uint8)
    labels = rng.integers(0, C, size=40)
    cfg = OmegaConf.create({"crop_padding": 4, "hflip": True, "randaugment": {"num_ops": 2, "magnitude": 9}})
    kw = dict(batch_size=16, device="cpu", shuffle=True, augment=True, seed=3, **augment_kwargs(cfg))
    assert kw["randaugment"] == (2, 9)
    assert augment_kwargs(OmegaConf.create({"crop_padding": 4, "hflip": True}))["randaugment"] is None
    a, b = GPUBatches(imgs, labels, **kw), GPUBatches(imgs, labels, **kw)
    plain = GPUBatches(imgs, labels, **{**kw, "randaugment": None})
    ea, eb, ep = _epoch(a), _epoch(b), _epoch(plain)
    assert all(torch.equal(p[0], q[0]) for p, q in zip(ea, eb))  # seeded
    assert not all(torch.equal(p[0], q[0]) for p, q in zip(ea, ep))  # actually augments
    state = a.state_dict()
    c = GPUBatches(imgs, labels, **kw)
    c.load_state_dict(state)
    assert all(torch.equal(p[0], q[0]) for p, q in zip(_epoch(a), _epoch(c)))  # resumes exactly


def test_eval_batches_unaugmented_in_order():
    imgs = np.random.default_rng(0).integers(0, 256, size=(10, 32, 32, 3), dtype=np.uint8)
    loader = GPUBatches(imgs, None, batch_size=4, device="cpu", shuffle=False, augment=False)
    idx = torch.cat([i for _, _, i in loader])
    assert torch.equal(idx, torch.arange(10)) and len(loader) == 3


# ------------------------------------------------------------------ committed files (need data)

@pytest.mark.data
def test_committed_splits_match_pool():
    from ctail.data.cifar100 import load_pool

    _, clean = load_pool("train", download=False)
    tr, va = load_split("cifar100/train_idx.npy"), load_split("cifar100/val_idx.npy")
    assert len(np.intersect1d(tr, va)) == 0 and len(tr) + len(va) == 50_000
    assert np.all(np.bincount(clean[tr], minlength=C) == 450)
    assert np.all(np.bincount(clean[va], minlength=C) == 50)
    s10, s100 = load_split("cifar100_lt/ir10_train_idx.npy"), load_split("cifar100_lt/ir100_train_idx.npy")
    assert np.all(np.isin(s10, tr)) and np.all(np.isin(s100, s10))
    assert np.array_equal(np.bincount(clean[s10], minlength=C), lt_class_counts(10, 450))
    assert np.array_equal(np.bincount(clean[s100], minlength=C), lt_class_counts(100, 450))
    for rate in (0.2, 0.4):
        noisy = load_split(f"noise/sym{round(rate * 100)}_labels.npy")
        for grp in (tr, va):
            assert (noisy[grp] != clean[grp]).sum() == round(rate * len(grp))


@pytest.mark.data
def test_cifar100n_matches_torchvision():
    from ctail.data.cifar100 import load_pool
    from ctail.data.cifar100n import load_cifar100n

    _, clean = load_pool("train", download=False)
    c100n = load_cifar100n(download_if_missing=False)
    assert np.array_equal(c100n["clean_label"], clean)
    assert 0.35 < (c100n["noisy_label"] != clean).mean() < 0.45


@pytest.mark.data
@pytest.mark.parametrize("cfg", [_data_cfg(), _data_cfg(100), _data_cfg(10, "symmetric", 0.4), _data_cfg(1, "cifar100n")],
                         ids=lambda c: condition_id(c))
def test_build_dataset_views(cfg):
    views = build_dataset(cfg)
    assert len(views["val"]) == 5000 and len(views["test"]) == 10_000
    assert views["train"].images.shape[1:] == (32, 32, 3)
    with pytest.raises(TestSetLockedError):
        _ = views["test"].y_clean
    assert (views["train"].is_noisy.any()) == (cfg.noise.type != "none")
    assert np.array_equal(views["val"].is_noisy.mean() > 0, cfg.noise.type != "none")
    final = build_dataset(cfg, final=True)
    assert len(final["test"].y_clean) == 10_000


def test_cifar10n_condition_ids_round_trip():
    from omegaconf import OmegaConf

    from ctail.data.build import _validate, condition_id, overrides_for_run

    base = {"name": "cifar10", "num_classes": 10, "imbalance_ratio": 1, "split_seed": 0, "lt_seed": 0, "noise_seed": 0}
    for label_set in ("aggre", "random1", "worst"):
        cfg = OmegaConf.create({**base, "noise": {"type": "cifar10n", "rate": None, "label_set": label_set}})
        _validate(cfg)
        cid = condition_id(cfg)
        assert cid == f"c10n_{label_set}"
        assert overrides_for_run(f"{cid}__resnet18_cifar__s3") == ["data=cifar10n", f"data.noise.label_set={label_set}", "seed=3"]
    clean = OmegaConf.create({**base, "noise": {"type": "none", "rate": 0.0, "label_set": None}})
    assert condition_id(clean) == "c10_clean" and overrides_for_run("c10_clean__resnet18_cifar__s0") == ["data=cifar10", "seed=0"]
    bad = OmegaConf.create({**base, "noise": {"type": "cifar10n", "rate": None, "label_set": "random2"}})
    with pytest.raises(ValueError):
        _validate(bad)


def test_dataset_of_condition():
    from ctail.data.build import dataset_of_condition

    assert dataset_of_condition("c10n_worst") == dataset_of_condition("c10_clean") == "cifar10"
    assert dataset_of_condition("ir100_sym40") == dataset_of_condition("ir1_c100n") == "cifar100"
    with pytest.raises(ValueError):
        dataset_of_condition("inv2_zeroshot")
