"""E4: how well does each dense-only score predict compression flips? Reads dumps only (rule 4).

    python scripts/e4_flip_prediction.py                                   # every run under results/logits
    python scripts/e4_flip_prediction.py --run ir1_c100n__resnet18_cifar__s0

Per dense run, the scores are computed once and cached in results/logits/<run>/dense/scores.npz.
Per compressed model (each tag directory next to dense/), the targets are:
  train  unmem        un-memorized, among memorized examples (H1's beneficial forgetting)
  train  clean_damage among clean-correct examples (H1's harmful forgetting)
  train  changed      any prediction change
  val    harmful / beneficial / changed, with clean val labels (analysis only)
  test   the same three, with --split test, only after scripts/final_eval.py --final has added test labels
Statistics: auroc, auprc, auroc_in_margin_deciles (weighted mean), pspearman_given_margin.
The margin-shrinkage flip probability is fitted on val (2-fold cross-fitted for val targets, all of val for test).
Rows go to results/e4_flip_prediction.csv.gz with metric = "<target>:<stat>:<score>".
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ctail.compress.apply import is_sweep_tag
from ctail.eval.flip_prediction import ORIENTATION, auroc_auprc, auroc_within_bins, partial_spearman
from ctail.eval.flips import classify_test_flips, train_flips
from ctail.scores.compute import dense_scores, load_scores, save_scores
from ctail.scores.margin import fit_margin_shrinkage, shrinkage_flip_probability
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results, read_rows

SCORES = [k for k in ORIENTATION if k != "shrinkage"]


def scores_for(dense_dir: Path, tau: float) -> dict:
    cache = dense_dir / f"scores_tau{tau}.npz"
    if cache.exists():
        return load_scores(cache)
    scores = dense_scores(dense_dir, tau=tau)
    save_scores(scores, cache)
    return scores


def evaluate(risk: dict[str, np.ndarray], target: np.ndarray, margin: np.ndarray, mask: np.ndarray) -> list[tuple[str, str, float]]:
    if not mask.any():
        return []  # nothing to predict, e.g. un-memorization on clean data
    rows = []
    t, m = target[mask], margin[mask]
    for name, r in risk.items():
        r = r[mask]
        auc, ap = auroc_auprc(r, t)
        within = auroc_within_bins(r, t, m)["weighted_mean"]
        rho, _ = partial_spearman(r, t.astype(np.float64), m) if t.any() and not t.all() else (np.nan, np.nan)
        rows += [("auroc", name, auc), ("auprc", name, ap), ("auroc_in_margin_deciles", name, within),
                 ("pspearman_given_margin", name, rho)]
    rows.append(("base_rate", "-", float(t.mean()) if t.size else np.nan))
    return rows


def shrinkage_risk(dense_val: np.ndarray, comp_val: np.ndarray, dense_eval: np.ndarray, crossfit: bool) -> np.ndarray:
    if not crossfit:
        return shrinkage_flip_probability(dense_eval, fit_margin_shrinkage(dense_val, comp_val))
    n = len(dense_val)
    fold = np.arange(n) % 2
    out = np.empty(n)
    for k in (0, 1):
        fit = fit_margin_shrinkage(dense_val[fold != k], comp_val[fold != k])
        out[fold == k] = shrinkage_flip_probability(dense_val[fold == k], fit)
    return out


def done_keys(out_csv: Path, split: str = "val") -> set[tuple[str, str]]:
    """(run_id, compression) pairs already scored for this mode (val: train+val rows; test: test rows)."""
    splits = {"test"} if split == "test" else {"train", "val"}
    return {(r["run_id"], r["compression"]) for r in read_rows(out_csv) if r["split"] in splits}


def train_rows(scores: dict, labels, dense_logits: dict, comp: dict) -> list[tuple[str, str, float]]:
    """H1 targets on train: un-memorization, clean damage, any change."""
    tr = scores["train"]
    d_tr, c_tr = dense_logits["train"].argmax(1), comp["train"].argmax(1)
    f = train_flips(labels["train_y_obs"], labels["train_y_clean"], d_tr, c_tr)
    risk = {k: ORIENTATION[k] * tr[k] for k in SCORES if k in tr}
    risk["shrinkage"] = shrinkage_risk(dense_logits["val"], comp["val"], dense_logits["train"], crossfit=False)
    everyone = np.ones(len(d_tr), dtype=bool)
    rows = []
    for target, arr, mask in (("unmem", f.unmemorized, f.memorized), ("clean_damage", f.clean_damage, f.clean_correct),
                              ("changed", c_tr != d_tr, everyone)):
        rows += [("train", f"{target}:{stat}:{name}", v) for stat, name, v in evaluate(risk, arr, tr["margin"], mask)]
    return rows


def heldout_rows(split: str, scores: dict, labels, dense_logits: dict, comp: dict) -> list[tuple[str, str, float]]:
    """Harmful / beneficial / changed targets on val or test (clean labels). The margin-shrinkage fit uses
    val: cross-fitted for val targets, fitted on all of val for test targets."""
    sc = scores[split]
    d, c = dense_logits[split].argmax(1), comp[split].argmax(1)
    y = labels[f"{split}_y_clean"]
    codes = classify_test_flips(y, d, c)
    risk = {k: ORIENTATION[k] * sc[k] for k in SCORES if k in sc}
    risk["shrinkage"] = shrinkage_risk(dense_logits["val"], comp["val"], dense_logits[split], crossfit=split == "val")
    dense_right = d == y
    rows = []
    for target, arr, mask in (("harmful", codes == 1, dense_right), ("beneficial", codes == 2, ~dense_right),
                              ("changed", c != d, np.ones(len(d), dtype=bool))):
        rows += [(split, f"{target}:{stat}:{name}", v) for stat, name, v in evaluate(risk, arr, sc["margin"], mask)]
    return rows


def run_one(run_dir: Path, tau: float, out_csv: Path, done: set[tuple[str, str]] = frozenset(),
            split: str = "val") -> int:
    dense_dir = run_dir / "dense"
    scores = scores_for(dense_dir, tau)
    labels = np.load(dense_dir / "labels.npz")
    if split == "test" and "test_y_clean" not in labels:
        raise RuntimeError(f"{dense_dir}: no test labels; they are added only by scripts/final_eval.py --final")
    used = ("train", "val") if split == "val" else ("val", "test")
    dense_logits = {s: np.load(dense_dir / f"{s}_logits.npy").astype(np.float64) for s in used}
    n_rows = 0
    for tag_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name != "dense"):
        if not (tag_dir / "meta.json").exists() or (run_dir.name, tag_dir.name) in done or not is_sweep_tag(tag_dir.name):
            continue  # unfinished compress run, or already scored
        meta = json.loads((tag_dir / "meta.json").read_text())
        ccfg = meta["config"]["compress"]
        comp = {s: np.load(tag_dir / f"{s}_logits.npy").astype(np.float64) for s in used}
        base = {"run_id": run_dir.name, "dataset": meta["config"]["data"]["name"],
                "condition": run_dir.name.split("__")[0], "model": meta["config"]["model"]["name"],
                "seed": meta["seed"], "compression": meta["tag"], "level": str(ccfg["level"]),
                "calib_seed": str(ccfg.get("calib_seed", "")) if ccfg["name"] == "ptq_w8a8" else ""}
        if split == "test":
            rows = heldout_rows("test", scores, labels, dense_logits, comp)
        else:
            rows = train_rows(scores, labels, dense_logits, comp) + heldout_rows("val", scores, labels, dense_logits, comp)
        append_results([{**base, "split": s, "metric": m, "value": v} for s, m, v in rows], out_csv)
        n_rows += len(rows)
    return n_rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", help="run_id(s); default: all")
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "e4_flip_prediction.csv.gz")
    ap.add_argument("--overwrite", action="store_true", help="rescore tags already in --out (appends new rows)")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="held-out targets; test needs the labels scripts/final_eval.py --final adds")
    args = ap.parse_args()
    done = set() if args.overwrite else done_keys(args.out, args.split)
    root = RESULTS_DIR / "logits"
    runs = [root / r for r in args.run] if args.run else sorted(p for p in root.iterdir() if (p / "dense").is_dir())
    for run_dir in runs:
        n = run_one(run_dir, args.tau, args.out, done, args.split)
        print(f"{run_dir.name}: {n} rows")


if __name__ == "__main__":
    main()
