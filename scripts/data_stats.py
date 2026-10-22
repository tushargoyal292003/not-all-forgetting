"""Dataset statistics for every E1/E2 condition, computed from the committed split files only.

    python scripts/data_stats.py

Writes to results/data_stats/:
  conditions.csv           one row per condition: sizes, realized imbalance, realized noise rates
                           (overall; by clean-label group; by observed-label group = contamination)
  class_counts.csv         per condition and class: clean count, observed count, mislabeled among observed
  cifar100n_confusions.csv top clean→noisy pairs in CIFAR-100N (train + val)
  class_profiles.{png,pdf} train class-count profiles and observed-label contamination

Test labels are never read (rule 1).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from omegaconf import OmegaConf

from ctail.data.build import condition_id, observed_pool_labels, train_pool_indices
from ctail.data.cifar100 import NUM_CLASSES, load_pool
from ctail.data.cifar100_lt import class_group_of, class_groups
from ctail.data.splits import load_split
from ctail.utils.paths import REPO_ROOT, RESULTS_DIR

OUT = RESULTS_DIR / "data_stats"
BASE = OmegaConf.load(REPO_ROOT / "configs/data/cifar100.yaml")
NOISES = [("none", 0.0), ("symmetric", 0.2), ("symmetric", 0.4)]
CONDITIONS = [(ir, t, r) for ir in (1, 10, 100) for t, r in NOISES] + [(1, "cifar100n", None)]

# Reference categorical palette (dataviz skill), slots 1-3: validated all-pairs, light mode.
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"


def make_cfg(ir, noise_type, rate):
    return OmegaConf.merge(BASE, {"imbalance_ratio": ir, "noise": {"type": noise_type, "rate": rate}})


def group_rates(y_clean, y_obs, by):
    """Noise rate per head/mid/tail group, grouping by clean or observed label."""
    groups = class_group_of(y_clean if by == "clean" else y_obs)
    wrong = y_obs != y_clean
    return {g: float(wrong[groups == g].mean()) if (groups == g).any() else float("nan") for g in class_groups()}


def condition_stats(cfg, clean, val_idx):
    tr = train_pool_indices(cfg)
    obs = observed_pool_labels(cfg, clean)
    yc, yo = clean[tr], obs[tr]
    n_clean = np.bincount(yc, minlength=NUM_CLASSES)
    n_obs = np.bincount(yo, minlength=NUM_CLASSES)
    n_obs_wrong = np.bincount(yo[yo != yc], minlength=NUM_CLASSES)
    contamination = np.divide(n_obs_wrong, n_obs, out=np.zeros(NUM_CLASSES), where=n_obs > 0)
    tail = class_groups()["tail"]

    row = {
        "condition": condition_id(cfg),
        "n_train": len(tr), "n_val": len(val_idx), "n_test": 10_000,
        "n_max": int(n_clean.max()), "n_min": int(n_clean.min()),
        "realized_ir": n_clean.max() / n_clean.min(),
        "observed_ir": n_obs.max() / max(n_obs.min(), 1),
        "noise_train": float((yo != yc).mean()),
        "noise_val": float((obs[val_idx] != clean[val_idx]).mean()),
        "memorizable_train": int((yo != yc).sum()),
    }
    row.update({f"noise_{g}_by_clean": v for g, v in group_rates(yc, yo, "clean").items()})
    row.update({f"contam_{g}_by_obs": v for g, v in group_rates(yc, yo, "observed").items()})
    row["contam_tail_class_max"] = float(contamination[tail].max())
    per_class = pd.DataFrame({
        "condition": row["condition"], "class": np.arange(NUM_CLASSES),
        "group": class_group_of(np.arange(NUM_CLASSES)),
        "n_clean": n_clean, "n_observed": n_obs, "n_observed_mislabeled": n_obs_wrong,
        "contamination": contamination,
    })
    return row, per_class


def cifar100n_confusions(clean, train_idx, val_idx, class_names, top=20):
    from ctail.data.cifar100n import load_cifar100n

    noisy = load_cifar100n(download_if_missing=False)["noisy_label"]
    idx = np.concatenate([train_idx, val_idx])
    wrong = idx[noisy[idx] != clean[idx]]
    pairs = pd.Series(list(zip(clean[wrong], noisy[wrong]))).value_counts().head(top)
    return pd.DataFrame([
        {"clean": class_names[c], "noisy": class_names[n], "count": int(k),
         "share_of_clean_class": k / 500} for (c, n), k in pairs.items()
    ])


def plot_profiles(per_class: pd.DataFrame, path_stem):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK_2, "axes.labelcolor": INK_2,
                         "xtick.color": INK_2, "ytick.color": INK_2, "text.color": INK})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), constrained_layout=True)
    x = np.arange(NUM_CLASSES)

    def end_label(ax, text, y):
        # Direct label just outside the plot's right edge, so it never sits on a (noisy) line.
        ax.annotate(text, (x[-1], y), xytext=(6, 0), textcoords="offset points", ha="left", va="center",
                    color=INK_2, fontsize=8, annotation_clip=False)

    ax = axes[0]
    for color, ir in zip(SERIES, (1, 10, 100)):
        n = per_class.loc[per_class["condition"] == f"ir{ir}_clean", "n_clean"].to_numpy()
        ax.plot(x, n, color=color, lw=2, solid_capstyle="round")
        end_label(ax, f"ir={ir}\nn_min={n[-1]}", n[-1])
    ax.set_yscale("log")
    ax.set_title("Train examples per class (clean)", loc="left", color=INK, fontsize=10, pad=14)
    ax.set_xlabel("class index (LT order)")

    ax = axes[1]
    for color, (tag, label) in zip(SERIES, (("clean", "clean"), ("sym20", "20% sym"), ("sym40", "40% sym"))):
        c = per_class.loc[per_class["condition"] == f"ir100_{tag}", "contamination"].to_numpy()
        ax.plot(x, c, color=color, lw=2)
        end_label(ax, label, c[-10:].mean())  # anchor on the last 10 classes: the line is jagged there
    ax.set_ylim(0, 1)
    ax.set_title("ir=100: share of each observed class that is mislabeled", loc="left", color=INK, fontsize=10, pad=14)
    ax.set_xlabel("class index (LT order)")

    groups = class_groups()
    for ax in axes:
        ax.grid(axis="y", color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
        for edge in (groups["mid"][0], groups["tail"][0]):
            ax.axvline(edge - 0.5, color=INK_2, lw=0.8, ls=(0, (2, 3)))
        ax.set_xlim(-1, NUM_CLASSES)
        for name, classes in groups.items():
            ax.text(classes.mean(), 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    color=INK_2, fontsize=8)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path_stem}.{ext}", dpi=200)
    plt.close(fig)


def main():
    from torchvision.datasets import CIFAR100

    from ctail.utils.paths import DATA_DIR

    OUT.mkdir(parents=True, exist_ok=True)
    _, clean = load_pool("train", download=False)
    train_idx, val_idx = load_split("cifar100/train_idx.npy"), load_split("cifar100/val_idx.npy")
    class_names = CIFAR100(root=str(DATA_DIR), train=True, download=False).classes

    rows, per_class = [], []
    for ir, t, r in CONDITIONS:
        row, pc = condition_stats(make_cfg(ir, t, r), clean, val_idx)
        rows.append(row)
        per_class.append(pc)
    table = pd.DataFrame(rows)
    per_class = pd.concat(per_class, ignore_index=True)
    conf = cifar100n_confusions(clean, train_idx, val_idx, class_names)

    table.to_csv(OUT / "conditions.csv", index=False, float_format="%.6g")
    per_class.to_csv(OUT / "class_counts.csv", index=False, float_format="%.6g")
    conf.to_csv(OUT / "cifar100n_confusions.csv", index=False, float_format="%.6g")
    plot_profiles(per_class, OUT / "class_profiles")

    cols = ["condition", "n_train", "n_val", "n_max", "n_min", "realized_ir", "noise_train", "noise_val",
            "noise_tail_by_clean", "contam_tail_by_obs", "contam_tail_class_max"]
    print(table[cols].to_markdown(index=False, floatfmt=".3f"))
    print("\nCIFAR-100N top confusions (train+val):")
    print(conf.head(10).to_markdown(index=False, floatfmt=".3f"))
    print(f"\nwrote {OUT.relative_to(REPO_ROOT)}/{{conditions,class_counts,cifar100n_confusions}}.csv, class_profiles.png/pdf")


if __name__ == "__main__":
    main()
