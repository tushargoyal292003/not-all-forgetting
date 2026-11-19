"""Simple task baselines (handout rule): majority class, a linear model on raw pixels, and a linear
probe on the dense ResNet's frozen penultimate features.

    python scripts/task_baselines.py                 # every dense run under results/logits
    python scripts/task_baselines.py --skip-pixels   # probes and majority only (fast)

All three train on the train split with *observed* labels, pick the L2 strength C on val accuracy
against *observed* (noisy) val labels (tuning never sees clean labels), and report val metrics
against clean labels (analysis only). Test stays locked (rule 1). The majority and pixel baselines
depend only on the condition, so they run once per condition; the probe runs per dense seed.
Rows go to results/baselines.csv in the results schema; finished (run_id, model) pairs are skipped.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ctail.data.cifar100 import load_pool
from ctail.eval.metrics import task_metrics
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results

C_GRID = (0.01, 0.1, 1.0)
PIXEL_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1)  # the first run picked 0.01, the bottom of C_GRID
PIXEL_MAX_ITER = 2000


def fit_linear(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va_obs: np.ndarray,
               c_grid=C_GRID, max_iter: int = 300, x_te: np.ndarray | None = None):
    """Multinomial logistic regression; C chosen by val accuracy on observed labels.

    Returns (val preds, C, whether the chosen fit converged within max_iter), plus the chosen model's
    predictions on `x_te` as a fourth element when `x_te` is given (final evaluation only).
    """
    scaler = StandardScaler().fit(x_tr)
    x_tr, x_va = scaler.transform(x_tr), scaler.transform(x_va)
    best = (-1.0, None, None, None, None)
    for c in c_grid:
        model = LogisticRegression(C=c, max_iter=max_iter).fit(x_tr, y_tr)
        pred = model.predict(x_va)
        acc = float(np.mean(pred == y_va_obs))
        if acc > best[0]:
            best = (acc, pred, c, bool(np.all(model.n_iter_ < max_iter)), model)
    if x_te is None:
        return best[1], best[2], best[3]
    return best[1], best[2], best[3], best[4].predict(scaler.transform(x_te))


def majority(y_tr: np.ndarray, n_val: int) -> np.ndarray:
    return np.full(n_val, np.bincount(y_tr).argmax())


def rows_for(run_id: str, condition: str, model: str, seed: int, pred: np.ndarray, y_va_obs: np.ndarray,
             y_va: np.ndarray, extra: dict[str, float]) -> list[dict]:
    m = {f"{k}_clean": v for k, v in task_metrics(y_va, pred).items()}
    m["acc_observed"] = float(np.mean(pred == y_va_obs))
    m.update(extra)
    base = {"run_id": run_id, "dataset": "cifar100", "condition": condition, "model": model, "seed": seed,
            "compression": "none", "level": "", "calib_seed": "", "split": "val"}
    return [{**base, "metric": k, "value": v} for k, v in m.items()]


def test_rows(run_id: str, condition: str, model: str, seed: int, pred: np.ndarray, y_te: np.ndarray) -> list[dict]:
    """Final-evaluation rows (split test, clean labels; same names as ctail.train under eval.final=true)."""
    base = {"run_id": run_id, "dataset": "cifar100", "condition": condition, "model": model, "seed": seed,
            "compression": "none", "level": "", "calib_seed": "", "split": "test"}
    return [{**base, "metric": k, "value": v} for k, v in task_metrics(y_te, pred).items()]


def done_keys(out: Path, split: str = "val") -> set[tuple[str, str]]:
    if not out.exists():
        return set()
    with open(out) as f:
        return {(r["run_id"], r["model"]) for r in csv.DictReader(f) if r["split"] == split}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--logits", type=Path, default=RESULTS_DIR / "logits")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "baselines.csv")
    ap.add_argument("--skip-pixels", action="store_true")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="test: refit with the same val-chosen C and score the test split (after scripts/final_eval.py)")
    args = ap.parse_args()
    done = done_keys(args.out, args.split)
    on_val = done_keys(args.out, "val")  # test mode scores exactly the baselines already scored on val
    test_images = None
    images = None
    for dense in sorted(args.logits.glob("*/dense")):
        run, condition = dense.parent.name, dense.parent.name.split("__")[0]
        seed = int(run.rsplit("__s", 1)[-1])
        lab = np.load(dense / "labels.npz")
        y_tr, y_va_obs, y_va = lab["train_y_obs"], lab["val_y_obs"], lab["val_y_clean"]
        if args.split == "test" and "test_y_clean" not in lab:
            raise SystemExit(f"{dense}: no test labels; run scripts/final_eval.py --final first")
        y_te = lab["test_y_clean"] if args.split == "test" else None
        jobs = [(f"{condition}__majority", "majority"), (f"{condition}__linear_pixels", "linear_pixels"),
                (run, "linear_probe")]
        for run_id, model in jobs:
            if (run_id, model) in done or (model == "linear_pixels" and args.skip_pixels):
                continue
            if args.split == "test" and (run_id, model) not in on_val:
                continue
            test = args.split == "test"
            if model == "majority":
                pred, extra = majority(y_tr, len(y_te) if test else len(y_va)), {}
            elif model == "linear_pixels":
                if images is None:
                    images, _ = load_pool("train")  # train and val come from the official training pool
                if test and test_images is None:
                    test_images, _ = load_pool("test")
                flat = lambda split: (test_images if split == "test" else images)[
                    np.load(dense / f"{split}_pool_idx.npy")].reshape(-1, 32 * 32 * 3) / 255.0
                out = fit_linear(flat("train"), y_tr, flat("val"), y_va_obs, PIXEL_C_GRID, PIXEL_MAX_ITER,
                                 x_te=flat("test") if test else None)
                pred, c, ok = (out[3], out[1], out[2]) if test else out
                extra = {"C": c, "converged": float(ok)}
            else:
                feats = lambda split: np.load(dense / f"{split}_features.npy").astype(np.float64)
                out = fit_linear(feats("train"), y_tr, feats("val"), y_va_obs, x_te=feats("test") if test else None)
                pred, c, ok = (out[3], out[1], out[2]) if test else out
                extra = {"C": c, "converged": float(ok)}
            s = seed if model == "linear_probe" else 0
            rows = (test_rows(run_id, condition, model, s, pred, y_te) if test
                    else rows_for(run_id, condition, model, s, pred, y_va_obs, y_va, extra))
            append_results(rows, args.out)
            done.add((run_id, model))
            print(f"{run_id} {model}: top1_clean={rows[0]['value']:.4f}" + (f" C={extra['C']}" if extra else ""), flush=True)


if __name__ == "__main__":
    main()
