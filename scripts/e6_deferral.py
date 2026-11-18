"""E6 / H4: defer at-risk inputs to the dense model, the rest to the compressed one. Reads dumps only (rule 4).

    python scripts/e6_deferral.py                       # every run under results/logits
    python scripts/e6_deferral.py --run ir1_c100n__resnet18_cifar__s0

Per compressed model (each tag directory next to dense/), every val input gets the compressed prediction
unless a dense-only risk score defers it to the dense model. System accuracy uses the clean val labels
(analysis only; nothing is tuned on it). With --split test the same is done on the test split, once
scripts/final_eval.py --final has added its labels.

Risk scores from the dense model alone (computable before compressing, as H4 asks): margin, MSP,
entropy, |SRS| (the spectral score H4 was built on). From the compressed model alone (what a deployed
model can compute without calling the dense one; selective-prediction baselines): comp_margin, comp_msp.
Plus random, and the oracle upper bound (harmful flips first, beneficial flips last). The
margin-shrinkage flip probability (Wu et al.) is a monotone transform of margin within one compressed
model, so its curve equals margin's and it is left out; EL2N and forgetting events need training
dynamics, so they cannot score new inputs.

The certified-margin rule (Zhou et al.) defers every input whose dense logit margin is below 2ε̂, with
ε̂ the q-quantile of ‖z̃ − z‖∞ on the train split (the calibration data; q = 1 and 0.99). It is one
operating point on the margin curve, reported as the fraction deferred, system accuracy, and the share
of val prediction changes and harmful flips that it defers (the certificate holds if change recall = 1).

Rows go to results/e6_deferral.csv.gz with compression = tag (as in E4) and metric = "<stat>:<score>":
aurc, acc_at_5pct, acc_at_10pct, curve points acc_at:<pct>, plus "base:<stat>" rows (dense and compressed
accuracy, harmful and beneficial flip rates) and "cert<q>:<stat>" rows. Finished (run, tag) pairs are skipped.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ctail.compress.apply import is_sweep_tag
from ctail.eval.deferral import accuracy_at, certified_margin_threshold, deferral_curve, deferral_summary, oracle_risk
from ctail.scores.compute import load_scores
from ctail.scores.margin import logit_margin, msp
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results, read_rows

RISK = {"margin": -1, "msp": -1, "entropy": +1, "srs_abs": +1, "random": +1}  # higher risk = defer first
CURVE_PCT = tuple(range(0, 31, 2)) + (40, 50)
CERT_QUANTILES = {"cert100": 1.0, "cert99": 0.99}


def done_keys(out: Path, split: str = "val") -> set[tuple[str, str]]:
    return {(r["run_id"], r["compression"]) for r in read_rows(out) if r["split"] == split}


def model_rows(risk: dict[str, np.ndarray], dense_val: np.ndarray, comp_val: np.ndarray, y: np.ndarray,
               dense_cal: np.ndarray, comp_cal: np.ndarray) -> list[tuple[str, float]]:
    """All E6 metrics for one compressed model; `*_cal` are train-split logits (calibration only)."""
    d, c = dense_val.argmax(1), comp_val.argmax(1)
    harmful, changed = (d == y) & (c != y), d != c
    rows = [("base:dense_acc", float(np.mean(d == y))), ("base:comp_acc", float(np.mean(c == y))),
            ("base:harmful_rate", float(harmful.mean())), ("base:beneficial_rate", float(np.mean((d != y) & (c == y))))]
    own = {"comp_margin": -logit_margin(comp_val), "comp_msp": -msp(comp_val)}
    for name, r in {**risk, **own, "oracle": oracle_risk(d, c, y)}.items():
        rows += [(f"{stat}:{name}", v) for stat, v in deferral_summary(r, d, c, y).items()]
        f, acc = deferral_curve(r, d, c, y)
        rows += [(f"acc_at:{p}:{name}", accuracy_at(f, acc, p / 100)) for p in CURVE_PCT]
    margin = logit_margin(dense_val)
    for key, q in CERT_QUANTILES.items():
        defer = margin < certified_margin_threshold(dense_cal, comp_cal, q)
        system = np.where(defer, d, c)
        rows += [(f"{key}:frac_deferred", float(defer.mean())), (f"{key}:acc", float(np.mean(system == y))),
                 (f"{key}:change_recall", float(defer[changed].mean()) if changed.any() else np.nan),
                 (f"{key}:harmful_recall", float(defer[harmful].mean()) if harmful.any() else np.nan)]
    return rows


def run_one(run_dir: Path, tau: float, out: Path, done: set[tuple[str, str]], split: str = "val") -> int:
    dense_dir = run_dir / "dense"
    cache = dense_dir / f"scores_tau{tau}.npz"
    if not cache.exists():
        raise FileNotFoundError(f"{cache} missing: run scripts/e4_flip_prediction.py first (it caches the scores)")
    sc = load_scores(cache)[split]
    risk = {k: sign * np.asarray(sc[k], dtype=np.float64) for k, sign in RISK.items()}
    labels = np.load(dense_dir / "labels.npz")
    if f"{split}_y_clean" not in labels:
        raise RuntimeError(f"{dense_dir}: no {split} labels (test labels are added only by scripts/final_eval.py --final)")
    y = labels[f"{split}_y_clean"]
    dense = {s: np.load(dense_dir / f"{s}_logits.npy").astype(np.float64) for s in ("train", split)}
    n = 0
    for tag_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name != "dense"):
        if not (tag_dir / "meta.json").exists() or (run_dir.name, tag_dir.name) in done or not is_sweep_tag(tag_dir.name):
            continue
        meta = json.loads((tag_dir / "meta.json").read_text())
        ccfg = meta["config"]["compress"]
        comp = {s: np.load(tag_dir / f"{s}_logits.npy").astype(np.float64) for s in ("train", split)}
        base = {"run_id": run_dir.name, "dataset": meta["config"]["data"]["name"],
                "condition": run_dir.name.split("__")[0], "model": meta["config"]["model"]["name"],
                "seed": meta["seed"], "compression": meta["tag"], "level": str(ccfg["level"]),
                "calib_seed": str(ccfg.get("calib_seed", "")) if ccfg["name"] == "ptq_w8a8" else "", "split": split}
        rows = model_rows(risk, dense[split], comp[split], y, dense["train"], comp["train"])
        append_results([{**base, "metric": m, "value": v} for m, v in rows], out)
        n += len(rows)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", help="run_id(s); default: all")
    ap.add_argument("--tau", type=float, default=0.95, help="SRS subspace threshold (selects the cached scores)")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "e6_deferral.csv.gz")
    ap.add_argument("--split", choices=["val", "test"], default="val",
                    help="evaluation split; test needs the labels scripts/final_eval.py --final adds")
    args = ap.parse_args()
    done = done_keys(args.out, args.split)
    root = RESULTS_DIR / "logits"
    runs = [root / r for r in args.run] if args.run else sorted(p for p in root.iterdir() if (p / "dense").is_dir())
    for run_dir in runs:
        print(f"{run_dir.name}: {run_one(run_dir, args.tau, args.out, done, args.split)} rows", flush=True)


if __name__ == "__main__":
    main()
