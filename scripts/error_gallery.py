"""Error-analysis image galleries per flip type (reads dumps and train-pool images; never test).

    python scripts/error_gallery.py --run ir1_c100n__resnet18_cifar__s0 --tag prune_global_0.9_ft1 --kind unmem
    python scripts/error_gallery.py --run ir100_clean__resnet18_cifar__s0 --tag ptq_w_4 --kind harmful --group tail

Kinds:
  unmem         train: memorized wrong label (dense predicts the observed label) and the compressed
                model predicts the clean label
  still_mem     train: memorized and the compressed model still predicts the observed label
  clean_damage  train: correct observed label, dense right, compressed wrong
  harmful       val (clean labels): dense right, compressed wrong
A seeded random sample is shown, not the most extreme cases, so the gallery is representative.
Writes results/figures/gallery_<kind>[_<group>]_<run>_<tag>.png.
"""

from __future__ import annotations

import argparse
import pickle
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ctail.data.cifar100 import load_pool
from ctail.data.cifar100_lt import class_group_of
from ctail.utils.paths import DATA_DIR, RESULTS_DIR


def class_names(root: Path = DATA_DIR) -> list[str]:
    with open(root / "cifar-100-python" / "meta", "rb") as f:
        return pickle.load(f, encoding="latin1")["fine_label_names"]


def select(run_dir: Path, tag: str, kind: str, group: str | None = None) -> dict[str, np.ndarray]:
    """Rows of the chosen flip type: pool index, observed/clean label, dense and compressed prediction."""
    dense, comp = run_dir / "dense", run_dir / tag
    labels = np.load(dense / "labels.npz")
    split = "val" if kind == "harmful" else "train"
    y_obs, y = labels[f"{split}_y_obs"], labels[f"{split}_y_clean"]
    d = np.load(dense / f"{split}_logits.npy").argmax(1)
    c = np.load(comp / f"{split}_logits.npy").argmax(1)
    memorized = (y_obs != y) & (d == y_obs)
    mask = {"unmem": memorized & (c == y), "still_mem": memorized & (c == y_obs),
            "clean_damage": (y_obs == y) & (d == y) & (c != y), "harmful": (d == y) & (c != y)}[kind]
    if group is not None:
        mask &= class_group_of(y) == group
    rows = np.flatnonzero(mask)
    return {"pool_idx": np.load(dense / f"{split}_pool_idx.npy")[rows], "y_obs": y_obs[rows], "y": y[rows],
            "dense": d[rows], "comp": c[rows], "n_total": np.array(mask.size)}


def gallery(sel: dict[str, np.ndarray], kind: str, title: str, out: Path, n: int = 24, seed: int = 0) -> int:
    images, _ = load_pool("train")  # train and val both come from the official training pool
    names = class_names()
    pick = np.random.default_rng(seed).permutation(len(sel["y"]))[:n]
    cols = 6
    fig, axes = plt.subplots(int(np.ceil(max(len(pick), 1) / cols)), cols, figsize=(cols * 1.9, 2.25 * np.ceil(max(len(pick), 1) / cols)),
                             squeeze=False)
    for ax in axes.flat:
        ax.axis("off")
    for ax, i in zip(axes.flat, pick):
        ax.imshow(images[sel["pool_idx"][i]], interpolation="nearest")
        if kind in ("unmem", "still_mem"):
            text = f"label: {names[sel['y_obs'][i]]}\nclean: {names[sel['y'][i]]}\ncompr.: {names[sel['comp'][i]]}"
        else:
            text = f"true: {names[sel['y'][i]]}\ncompr.: {names[sel['comp'][i]]}"
        ax.set_title(text, fontsize=7, loc="left")
    fig.suptitle(f"{title}  ({len(sel['y'])} of {int(sel['n_total'])} examples; random sample of {len(pick)})", fontsize=9)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return len(pick)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--kind", choices=["unmem", "still_mem", "clean_damage", "harmful"], required=True)
    ap.add_argument("--group", choices=["head", "mid", "tail"])
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    sel = select(RESULTS_DIR / "logits" / args.run, args.tag, args.kind, args.group)
    suffix = f"_{args.group}" if args.group else ""
    out = RESULTS_DIR / "figures" / f"gallery_{args.kind}{suffix}_{args.run}_{args.tag}.png"
    shown = gallery(sel, args.kind, f"{args.kind}{suffix}: {args.run} / {args.tag}", out, args.n, args.seed)
    print(f"wrote {out} ({shown} shown of {len(sel['y'])})")


if __name__ == "__main__":
    main()
