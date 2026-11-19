"""Download CIFAR-100 and the CIFAR-100N labels; generate every committed split file.

    python scripts/make_splits.py           # first time: write splits/ + manifest
    python scripts/make_splits.py           # afterwards: regenerate in memory and verify only
    python scripts/make_splits.py --force   # overwrite (never needed once splits are committed)
    python scripts/make_splits.py --imagenetv2   # add (or verify) the E5 ImageNetV2 splits only
    python scripts/make_splits.py --cifar10      # add (or verify) the CIFAR-10 / CIFAR-10N splits only (paper)

Seeds are fixed at 0. Outputs (all int64 .npy, recorded in splits/manifest.json):
  cifar100/train_idx.npy, cifar100/val_idx.npy   stratified 450/50 per class of the 50k pool
  cifar100_lt/ir{10,100}_train_idx.npy           nested exponential subsets of train_idx
  noise/sym{20,40}_labels.npy                    nested symmetric noise over the 50k pool
  imagenetv2/{fit,val,test}_idx.npy              4/3/3 per class of ImageNetV2 (positions in file_list())
  cifar10/train_idx.npy, cifar10/val_idx.npy     stratified 4500/500 per class of the CIFAR-10 50k pool
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

from ctail.data.cifar100 import NUM_CLASSES, load_pool
from ctail.data.cifar100_lt import lt_class_counts, make_lt_subset
from ctail.data import cifar10n as c10
from ctail.data import imagenetv2
from ctail.data.cifar100n import SHA256 as C100N_SHA256, URL as C100N_URL, load_cifar100n
from ctail.data.noise import symmetric_noise
from ctail.data.splits import (PER_CLASS_TRAIN, PER_CLASS_VAL, array_sha256, make_train_val_split,
                               read_manifest, save_split, write_manifest)
from ctail.utils.runlog import git_info, utc_now

SPLIT_SEED = LT_SEED = NOISE_SEED = 0
IMBALANCE_RATIOS = (10, 100)
NOISE_RATES = (0.2, 0.4)


def generate() -> dict[str, tuple[np.ndarray, dict]]:
    _, clean = load_pool("train")
    load_pool("test")  # download now so later runs never hit the network

    c100n = load_cifar100n()
    if not np.array_equal(c100n["clean_label"], clean):
        sys.exit("CIFAR-100N clean_label does not match torchvision CIFAR-100 train order; aborting")

    train_idx, val_idx = make_train_val_split(clean, SPLIT_SEED)
    out = {
        "cifar100/train_idx.npy": (train_idx, {
            "seed": SPLIT_SEED, "description": f"stratified {PER_CLASS_TRAIN}/class train split of the official 50k pool"}),
        "cifar100/val_idx.npy": (val_idx, {
            "seed": SPLIT_SEED, "description": f"stratified {PER_CLASS_VAL}/class val split of the official 50k pool"}),
    }
    for ir in IMBALANCE_RATIOS:
        idx = make_lt_subset(train_idx, clean, ir, LT_SEED)
        counts = lt_class_counts(ir, PER_CLASS_TRAIN, NUM_CLASSES)
        out[f"cifar100_lt/ir{ir}_train_idx.npy"] = (idx, {
            "seed": LT_SEED, "imbalance_ratio": ir, "n_max": int(counts[0]), "n_min": int(counts[-1]),
            "description": f"exponential LT subset of train_idx, floor(450*{ir}^(-c/99)); nested across ratios"})
    for rate in NOISE_RATES:
        noisy = symmetric_noise(clean, rate, NOISE_SEED, groups=[train_idx, val_idx], num_classes=NUM_CLASSES)
        out[f"noise/sym{round(rate * 100)}_labels.npy"] = (noisy, {
            "seed": NOISE_SEED, "rate": rate,
            "description": "observed labels over the 50k pool; exactly round(rate*n) flips within train and within val, "
                           "each to a uniform different class; nested across rates"})
    return out


IMAGENETV2_SHA256 = "f0c37fdf925916b19ea1323cd9a2208cdb6959ba2c32eef2a7fc393835c9ca7c"  # archive, Nov 18


def add_imagenetv2() -> None:
    """Write the ImageNetV2 split files if absent, or verify them; the CIFAR splits are not touched."""
    paths, labels = imagenetv2.file_list()
    listing = imagenetv2.file_list_sha256(paths)
    manifest = read_manifest()
    known = manifest.get("external", {}).get("imagenetv2")
    if known and known["file_list_sha256"] != listing:
        sys.exit("ImageNetV2 file list differs from splits/manifest.json; check the unpacked archive")
    wrote = False
    for name, idx in imagenetv2.make_splits(labels).items():
        key = f"imagenetv2/{name}_idx.npy"
        entry = manifest["files"].get(key)
        if entry is not None:
            if entry["sha256"] != array_sha256(idx):
                sys.exit(f"MISMATCH with committed {key}; splits are frozen")
            continue
        save_split(key, idx, {"seed": imagenetv2.SPLIT_SEED, "description":
                              f"{imagenetv2.PER_CLASS[name]}/class {name} split of ImageNetV2 matched-frequency, "
                              "positions in ctail.data.imagenetv2.file_list()"}, manifest)
        print(f"wrote splits/{key}  shape={idx.shape}")
        wrote = True
    manifest.setdefault("external", {})["imagenetv2"] = {
        "url": imagenetv2.URL, "sha256": IMAGENETV2_SHA256, "file_list_sha256": listing,
        "note": "downloaded, not committed; unpacked to data/imagenetv2/"}
    write_manifest(manifest)
    print("wrote splits/manifest.json" if wrote else "OK: ImageNetV2 splits reproduce splits/manifest.json")


def add_cifar10() -> None:
    """Write the CIFAR-10 split files if absent, or verify them; nothing else is touched."""
    _, clean = c10.load_pool("train")
    c10.load_pool("test")  # download now so later runs never hit the network
    lab = c10.load_cifar10n()
    if not np.array_equal(lab["clean_label"], clean):
        sys.exit("CIFAR-10N clean_label does not match torchvision CIFAR-10 train order; aborting")
    train_idx, val_idx = make_train_val_split(clean, SPLIT_SEED, per_class_val=500)
    manifest = read_manifest()
    wrote = False
    for name, idx, desc in (("cifar10/train_idx.npy", train_idx, "stratified 4500/class train split of the CIFAR-10 50k pool"),
                            ("cifar10/val_idx.npy", val_idx, "stratified 500/class val split of the CIFAR-10 50k pool")):
        entry = manifest["files"].get(name)
        if entry is not None:
            if entry["sha256"] != array_sha256(idx):
                sys.exit(f"MISMATCH with committed {name}; splits are frozen")
            continue
        save_split(name, idx, {"seed": SPLIT_SEED, "description": desc}, manifest)
        print(f"wrote splits/{name}  shape={idx.shape}")
        wrote = True
    manifest.setdefault("external", {})["cifar10n"] = {
        "url": c10.URL, "sha256": c10.SHA256,
        "note": "downloaded, not committed; label sets aggre/random1/worst = aggre_label/random_label1/worse_label"}
    write_manifest(manifest)
    print("wrote splits/manifest.json" if wrote else "OK: CIFAR-10 splits reproduce splits/manifest.json")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="overwrite existing split files")
    ap.add_argument("--imagenetv2", action="store_true", help="only add or verify the ImageNetV2 splits")
    ap.add_argument("--cifar10", action="store_true", help="only add or verify the CIFAR-10 splits")
    args = ap.parse_args()
    if args.imagenetv2:
        add_imagenetv2()
        return
    if args.cifar10:
        add_cifar10()
        return

    generated = generate()
    manifest = read_manifest()

    if manifest["files"] and not args.force:
        bad = [name for name, (arr, _) in generated.items()
               if manifest["files"].get(name, {}).get("sha256") != array_sha256(arr)]
        missing = [n for n in manifest["files"] if n not in generated and not n.startswith(("imagenetv2/", "cifar10/"))]
        if bad or missing:
            sys.exit(f"MISMATCH with committed splits: {bad + missing}. Splits are frozen; investigate, do not --force.")
        print(f"OK: {len(generated)} split files reproduce splits/manifest.json exactly")
        return

    manifest = {
        "files": {},
        "generator": {"script": "scripts/make_splits.py", "created_at": utc_now(), "numpy": np.__version__,
                      **git_info()},
        "external": {"cifar100n": {"url": C100N_URL, "sha256": C100N_SHA256,
                                   "note": "downloaded, not committed; noisy_label = CIFAR-100N noisy_fine"}},
    }
    for name, (arr, meta) in generated.items():
        save_split(name, arr, meta, manifest)
        print(f"wrote splits/{name}  shape={arr.shape}")
    write_manifest(manifest)
    print("wrote splits/manifest.json")


if __name__ == "__main__":
    main()
