"""Assemble train / val / test views for a data config (one E1/E2 condition).

Observed labels are what training and tuning see. For val they inherit the training noise.
Clean labels are for analysis only. The test view always has its images, so a dense or
compressed model can dump test logits, but its labels are locked unless `final=True` (rule 1).
"""

from __future__ import annotations

import re

from dataclasses import dataclass, field

import numpy as np

from ctail.data import cifar10n as c10
from ctail.data.cifar100 import NUM_CLASSES, load_pool
from ctail.data.cifar100n import load_cifar100n
from ctail.data.splits import load_split

IMBALANCE_RATIOS = (1, 10, 100)
SYMMETRIC_RATES = (0.2, 0.4)


class TestSetLockedError(RuntimeError):
    """Raised when test labels are read outside final evaluation."""

    __test__ = False  # not a pytest class despite the name


@dataclass(frozen=True)
class DataView:
    split: str                 # "train" | "val" | "test"
    pool_idx: np.ndarray       # indices into the official pool (train pool for train/val, test pool for test)
    images: np.ndarray         # (N, 32, 32, 3) uint8
    _y_obs: np.ndarray = field(repr=False)
    _y_clean: np.ndarray = field(repr=False)
    locked: bool = False

    def __len__(self) -> int:
        return len(self.pool_idx)

    def _check(self) -> None:
        if self.locked:
            raise TestSetLockedError("test labels are locked until final evaluation (eval.final=true)")

    @property
    def y_obs(self) -> np.ndarray:
        self._check()
        return self._y_obs

    @property
    def y_clean(self) -> np.ndarray:
        self._check()
        return self._y_clean

    @property
    def is_noisy(self) -> np.ndarray:
        self._check()
        return self._y_obs != self._y_clean


def _noise_tag(noise) -> str:
    if noise.type == "none":
        return "clean"
    if noise.type == "symmetric":
        return f"sym{round(float(noise.rate) * 100)}"
    if noise.type == "cifar100n":
        return "c100n"
    if noise.type == "cifar10n":
        return str(noise.label_set)
    raise ValueError(f"unknown noise type {noise.type!r}")


def condition_id(data_cfg) -> str:
    """e.g. 'ir100_clean', 'ir1_sym40', 'ir1_c100n'; CIFAR-10: 'c10_clean', 'c10n_aggre', 'c10n_worst'."""
    if data_cfg.name == "cifar10":
        tag = _noise_tag(data_cfg.noise)
        return "c10_clean" if tag == "clean" else f"c10n_{tag}"
    return f"ir{int(data_cfg.imbalance_ratio)}_{_noise_tag(data_cfg.noise)}"


def _validate(data_cfg) -> None:
    if data_cfg.name == "cifar10":  # paper (Nov 18): balanced, clean or CIFAR-10N human labels only
        if int(data_cfg.imbalance_ratio) != 1 or data_cfg.noise.type not in ("none", "cifar10n"):
            raise NotImplementedError("CIFAR-10 runs are balanced, with no noise or CIFAR-10N labels")
        if data_cfg.noise.type == "cifar10n" and data_cfg.noise.label_set not in c10.LABEL_SETS:
            raise ValueError(f"CIFAR-10N label_set must be one of {sorted(c10.LABEL_SETS)}")
        if data_cfg.split_seed != 0:
            raise NotImplementedError("only the seed-0 CIFAR-10 split is committed")
        return
    if data_cfg.name != "cifar100":
        raise NotImplementedError(f"dataset {data_cfg.name!r} not built yet")
    if int(data_cfg.imbalance_ratio) not in IMBALANCE_RATIOS:
        raise ValueError(f"imbalance_ratio must be one of {IMBALANCE_RATIOS}")
    if data_cfg.noise.type == "symmetric" and float(data_cfg.noise.rate) not in SYMMETRIC_RATES:
        raise ValueError(f"symmetric noise rate must be one of {SYMMETRIC_RATES} (committed realizations)")
    if (data_cfg.split_seed, data_cfg.lt_seed, data_cfg.noise_seed) != (0, 0, 0):
        raise NotImplementedError("only seed-0 split, LT and noise files are committed")


def train_pool_indices(data_cfg) -> np.ndarray:
    if data_cfg.name == "cifar10":
        return load_split("cifar10/train_idx.npy")
    ir = int(data_cfg.imbalance_ratio)
    return load_split("cifar100/train_idx.npy") if ir == 1 else load_split(f"cifar100_lt/ir{ir}_train_idx.npy")


def observed_pool_labels(data_cfg, clean: np.ndarray) -> np.ndarray:
    """Observed labels over the whole 50k train pool for this condition's noise model."""
    noise = data_cfg.noise
    if noise.type == "none":
        return clean
    if noise.type == "symmetric":
        return load_split(f"noise/sym{round(float(noise.rate) * 100)}_labels.npy")
    if noise.type == "cifar100n":
        return load_cifar100n()["noisy_label"]
    if noise.type == "cifar10n":
        return c10.load_cifar10n()[str(noise.label_set)]
    raise ValueError(f"unknown noise type {noise.type!r}")


def build_dataset(data_cfg, final: bool = False) -> dict[str, DataView]:
    _validate(data_cfg)
    pools = c10.load_pool if data_cfg.name == "cifar10" else load_pool
    train_images, train_clean = pools("train")
    test_images, test_clean = pools("test")
    observed = observed_pool_labels(data_cfg, train_clean)
    val_idx = load_split("cifar10/val_idx.npy" if data_cfg.name == "cifar10" else "cifar100/val_idx.npy")

    views = {}
    for split, idx in (("train", train_pool_indices(data_cfg)), ("val", val_idx)):
        views[split] = DataView(split, idx, train_images[idx], observed[idx], train_clean[idx])
    test_idx = np.arange(len(test_clean))
    views["test"] = DataView("test", test_idx, test_images, test_clean, test_clean, locked=not final)
    return views


__all__ = ["DataView", "TestSetLockedError", "build_dataset", "condition_id", "dataset_of_condition", "overrides_for_run", "NUM_CLASSES"]


def dataset_of_condition(condition: str) -> str:
    """Dataset name (the results' `dataset` column) for a condition id from `condition_id`."""
    if re.fullmatch(r"c10_clean|c10n_\w+", condition):
        return "cifar10"
    if re.fullmatch(r"ir\d+_(clean|c100n|sym\d+)", condition):
        return "cifar100"
    raise ValueError(f"unknown condition {condition!r}")


DEFAULT_MODEL = "resnet18_cifar"
TRAIN_RECIPE = {"vit_small": "vit_adamw"}  # model -> its `train` config group option (default model: resnet_sgd)


def overrides_for_run(run_id: str) -> list[str]:
    """Hydra overrides that rebuild a run's data, model and seed from its id, e.g. ir100_clean__resnet18_cifar__s2.

    The default model adds no override; any other (e.g. vit_small) adds `model=<name>` and its training recipe."""
    parts = run_id.split("__")
    if len(parts) == 3 and parts[1] != DEFAULT_MODEL:
        if parts[1] not in TRAIN_RECIPE:
            raise ValueError(f"no training recipe known for model {parts[1]!r}")
        return _data_overrides(run_id) + [f"model={parts[1]}", f"train={TRAIN_RECIPE[parts[1]]}"]
    return _data_overrides(run_id)


def _data_overrides(run_id: str) -> list[str]:
    c = re.fullmatch(r"(c10_clean|c10n_(\w+?))__\w+__s(\d+)", run_id)
    if c is not None:
        return (["data=cifar10"] if c[2] is None else ["data=cifar10n", f"data.noise.label_set={c[2]}"]) + [f"seed={c[3]}"]
    m = re.fullmatch(r"ir(\d+)_(clean|c100n|sym(\d+))__\w+__s(\d+)", run_id)
    if m is None:
        raise ValueError(f"cannot rebuild the data config for {run_id}")
    ir, noise, rate, seed = int(m[1]), m[2], m[3], m[4]
    if noise == "c100n":
        if ir != 1:
            raise ValueError("CIFAR-100N runs are balanced")
        return ["data=cifar100n", f"seed={seed}"]
    if noise == "clean":
        return (["data=cifar100"] if ir == 1 else ["data=cifar100_lt", f"data.imbalance_ratio={ir}"]) + [f"seed={seed}"]
    if ir == 1:
        return ["data=cifar100_sym", f"data.noise.rate={int(rate) / 100}", f"seed={seed}"]
    return ["data=cifar100_lt", f"data.imbalance_ratio={ir}", "data.noise.type=symmetric",
            f"data.noise.rate={int(rate) / 100}", f"seed={seed}"]
