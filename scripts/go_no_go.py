"""Go/no-go check (the project brief, decided Oct 22): val split with clean labels, analysis only.

    python scripts/go_no_go.py

Criterion 1 (CIFAR-100N, from results/metrics.csv): some compression setting keeps val accuracy
(clean labels) within 2 points of dense, and its un-memorization rate's 95% CI sits above the
clean-damage rate's 95% CI, in every seed.
Criterion 2 (clean CIFAR-100-LT, from the val dumps): harmful val flips concentrate in tail
classes, i.e. the harmful-flip rate among dense-correct tail examples exceeds the head rate.
Never reads test dumps (rule 1). Writes results/go_no_go/criterion{1,2}.csv. Uses training seeds 0-2 only
(--seeds) and the sweep's compressed models only (no ablation variants), as when the decision was taken, so
later paper seeds and ablations leave its record unchanged.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from ctail.compress.apply import is_sweep_tag
from ctail.data.cifar100_lt import class_group_of
from ctail.utils.paths import RESULTS_DIR


def wilson(k: np.ndarray, n: np.ndarray, z: float = 1.96) -> tuple[np.ndarray, np.ndarray]:
    k, n = np.asarray(k, dtype=np.float64), np.asarray(n, dtype=np.float64)
    p = np.divide(k, n, out=np.zeros_like(k), where=n > 0)
    centre = (p + z ** 2 / (2 * n)) / (1 + z ** 2 / n)
    half = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / (1 + z ** 2 / n)
    return centre - half, centre + half


MODEL = "resnet18_cifar"  # the go/no-go was decided on the ResNet; other architectures are paper-only


def criterion1(metrics: pd.DataFrame, condition: str = "ir1_c100n", max_drop: float = 0.02) -> pd.DataFrame:
    """One row per (compression, level, seed); W8A8 calibration seeds are averaged within a seed."""
    m = metrics[(metrics.run_id.str.split("__").str[0] == condition) & (metrics.run_id.str.split("__").str[1] == MODEL)].copy()
    m["level"] = m.level.fillna(-1)
    dense = m[(m.compression == "none") & (m.split == "val") & (m.metric == "top1_clean")].groupby("run_id").value.last()
    c = m[m.compression != "none"]
    keys = ["compression", "level", "run_id", "seed"]
    wide = pd.concat([
        c[(c.split == "val") & (c.metric == "top1_clean")].groupby(keys).value.mean().rename("top1"),
        *(c[(c.split == "train") & (c.metric == k)].groupby(keys).value.mean().rename(k)
          for k in ("unmemorization_rate", "clean_damage_rate", "n_memorized", "n_clean_correct")),
    ], axis=1).reset_index()
    wide["d_top1"] = wide.top1 - wide.run_id.map(dense)
    wide["unmem_lo"], wide["unmem_hi"] = wilson(wide.unmemorization_rate * wide.n_memorized, wide.n_memorized)
    wide["dmg_lo"], wide["dmg_hi"] = wilson(wide.clean_damage_rate * wide.n_clean_correct, wide.n_clean_correct)
    wide["passes"] = (wide.d_top1 >= -max_drop) & (wide.unmem_lo > wide.dmg_hi)
    return wide.drop(columns="top1")


def criterion2(logits_root: Path, condition: str = "ir100_clean") -> pd.DataFrame:
    """Harmful val flips (dense right, compressed wrong) per class group, per run and tag."""
    rows = []
    for run in sorted(p for p in logits_root.glob(f"{condition}__{MODEL}__*") if (p / "dense" / "val_logits.npy").exists()):
        y = np.load(run / "dense" / "labels.npz")["val_y_clean"]
        group = class_group_of(y)
        dense_right = np.load(run / "dense" / "val_logits.npy").argmax(1) == y
        for tag in sorted(p for p in run.iterdir() if p.name != "dense" and (p / "val_logits.npy").exists()):
            comp_right = np.load(tag / "val_logits.npy").argmax(1) == y
            harmful = dense_right & ~comp_right
            row = {"run_id": run.name, "seed": int(run.name.rsplit("__s", 1)[-1]), "tag": tag.name,
                   "d_top1": float(comp_right.mean() - dense_right.mean())}
            for g in ("head", "mid", "tail"):
                sel = dense_right & (group == g)
                row[f"n_{g}"], row[f"harm_{g}"] = int(sel.sum()), int(harmful[sel].sum())
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    for g in ("head", "mid", "tail"):
        df[f"rate_{g}"] = df[f"harm_{g}"] / df[f"n_{g}"]
    df["tail_share_of_harm"] = df.harm_tail / (df.harm_head + df.harm_mid + df.harm_tail).replace(0, np.nan)
    df["tail_share_of_correct"] = df.n_tail / (df.n_head + df.n_mid + df.n_tail)
    df["tail_over_head"] = df.rate_tail / df.rate_head.replace(0, np.nan)
    return df


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metrics", type=Path, default=RESULTS_DIR / "metrics.csv")
    ap.add_argument("--logits", type=Path, default=RESULTS_DIR / "logits")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "go_no_go")
    ap.add_argument("--seeds", default="0,1,2", help="training seeds to use (the go/no-go was decided on 0-2)")
    args = ap.parse_args()
    seed_set = {int(x) for x in args.seeds.split(",")}
    args.out.mkdir(parents=True, exist_ok=True)
    pd.set_option("display.width", 200)

    metrics = pd.read_csv(args.metrics)
    sweep = ~metrics.compression.astype(str).str.contains(r":(?:keepfl|n\d+)$")  # ablation labels (W8A8 :percentile is the sweep)
    c1 = criterion1(metrics[metrics.seed.isin(seed_set) & sweep])
    c1.to_csv(args.out / "criterion1.csv", index=False)
    seeds = c1.seed.nunique()
    by = c1.groupby(["compression", "level"]).agg(
        seeds=("seed", "nunique"), d_top1_pts=("d_top1", lambda s: 100 * s.mean()),
        unmem_pct=("unmemorization_rate", lambda s: 100 * s.mean()), dmg_pct=("clean_damage_rate", lambda s: 100 * s.mean()),
        passes_all=("passes", "all"))
    print(f"Criterion 1 (CIFAR-100N, {seeds} seeds): settings passing in every seed")
    print(by[by.passes_all].round(2).to_string() if by.passes_all.any() else "  none")
    print("  MET" if by.passes_all.any() and seeds >= 3 else "  NOT MET (or fewer than 3 seeds)")

    c2 = criterion2(args.logits)
    c2 = c2[c2.seed.isin(seed_set) & c2.tag.map(is_sweep_tag)] if len(c2) else c2
    if c2.empty:
        print("Criterion 2: TODO(result) (no clean CIFAR-100-LT val dumps)")
        return
    c2.to_csv(args.out / "criterion2.csv", index=False)
    s2 = c2.groupby("tag").agg(seeds=("seed", "nunique"), rate_head=("rate_head", "mean"), rate_mid=("rate_mid", "mean"),
                               rate_tail=("rate_tail", "mean"), tail_over_head=("tail_over_head", "mean"),
                               tail_higher_all=("tail_over_head", lambda s: bool((s > 1).all())))
    print(f"\nCriterion 2 (CIFAR-100-LT ir100, {c2.seed.nunique()} seeds): harmful-flip rate per dense-correct val example")
    print(s2.round(3).to_string())
    print(f"  tail rate > head rate in every seed for {int(s2.tail_higher_all.sum())} of {len(s2)} settings")


if __name__ == "__main__":
    main()
