"""E3: is the tail subspace the cause? Feature-space interventions on saved dense features (rule 4).

    python scripts/e3_subspace.py                                    # every run under results/logits
    python scripts/e3_subspace.py --run ir1_c100n__resnet18_cifar__s0 --noise-scales 0.25 0.5 1.0

Interventions at the penultimate layer (the head is linear, so logits = W h' + b):
  truncate_tail   h' = μ + P_H (h − μ)                pure causal control (removes the tail)
  truncate_head   h' = μ + P_T (h − μ)                the converse
  noise_tail@s    Gaussian noise in P_T only, ‖ε‖ = s · ‖h − μ‖
  noise_head@s    the same norm, in P_H only           (matched total norm → fair comparison)
Each perturbed prediction is compared with the dense one, exactly as a compressed model would be:
train H1 rates (un-memorization, clean damage) and val flip rates against clean labels.
Rows go to results/e3_subspace.csv (results schema; compression = intervention, level = scale).
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from ctail.compress.subspace import head_logits, project_features, subspace_noise
from ctail.data.build import dataset_of_condition
from ctail.eval.flips import flip_rates, h1_summary, train_flips
from ctail.scores.srs import fit_basis
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results


def interventions(feats: np.ndarray, basis, scales: list[float], n_draws: int, seed: int):
    yield "truncate_tail", "", 0, project_features(feats, basis, keep="head")
    yield "truncate_head", "", 0, project_features(feats, basis, keep="tail")
    radius = np.linalg.norm(feats - basis.mean, axis=1)
    for s in scales:
        for draw in range(n_draws):
            for which in ("tail", "head"):
                rng = np.random.default_rng([seed, draw, int(1000 * s), which == "tail"])
                yield f"noise_{which}", str(s), draw, subspace_noise(feats, basis, which, s * radius, rng)


def run_one(run_dir: Path, tau: float, scales: list[float], n_draws: int, out_csv: Path) -> int:
    dense = run_dir / "dense"
    head = np.load(dense / "head.npz")
    W, b = head["weight"].astype(np.float64), head["bias"].astype(np.float64)
    labels = np.load(dense / "labels.npz")
    feats = {s: np.load(dense / f"{s}_features.npy").astype(np.float64) for s in ("train", "val")}
    basis = fit_basis(feats["train"], tau)
    num_classes = W.shape[0]
    dense_pred = {s: head_logits(f, W, b).argmax(1) for s, f in feats.items()}
    condition, model, seed = run_dir.name.split("__")
    base = {"run_id": run_dir.name, "dataset": dataset_of_condition(condition), "condition": condition, "model": model,
            "seed": int(seed.lstrip("s")), "calib_seed": ""}
    rows = []
    paired = zip(interventions(feats["train"], basis, scales, n_draws, seed=7),  # generators: one perturbed
                 interventions(feats["val"], basis, scales, n_draws, seed=7))    # copy in memory at a time
    for (name, level, draw, h_tr), (_, _, _, h_va) in paired:
        tag = {**base, "compression": f"{name}#{draw}", "level": level}
        p_tr = head_logits(h_tr, W, b).argmax(1)
        f = train_flips(labels["train_y_obs"], labels["train_y_clean"], dense_pred["train"], p_tr)
        for k, v in h1_summary(f, num_classes).items():
            rows.append({**tag, "split": "train", "metric": k, "value": float(v)})
        rows.append({**tag, "split": "train", "metric": "churn", "value": float(np.mean(p_tr != dense_pred["train"]))})
        p_va = head_logits(h_va, W, b).argmax(1)
        for k, v in flip_rates(labels["val_y_clean"], dense_pred["val"], p_va).items():
            rows.append({**tag, "split": "val", "metric": f"{k}_clean", "value": float(v)})
    rows.append({**base, "compression": "basis", "level": str(tau), "split": "train", "metric": "head_dim_k",
                 "value": float(basis.k)})
    append_results(rows, out_csv)
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append", help="run_id(s); default: all")
    ap.add_argument("--tau", type=float, default=0.95)
    ap.add_argument("--noise-scales", type=float, nargs="+", default=[0.1, 0.25, 0.5, 1.0])
    ap.add_argument("--draws", type=int, default=3)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "e3_subspace.csv")
    ap.add_argument("--overwrite", action="store_true", help="redo runs already in --out (appends new rows)")
    args = ap.parse_args()
    done = set()
    if args.out.exists() and not args.overwrite:  # the "basis" row is written last, so it marks a finished run
        with open(args.out) as f:
            done = {r["run_id"] for r in csv.DictReader(f) if r["compression"] == "basis"}
    root = RESULTS_DIR / "logits"
    runs = [root / r for r in args.run] if args.run else sorted(p for p in root.iterdir() if (p / "dense").is_dir())
    for run_dir in runs:
        if run_dir.name in done:
            print(f"{run_dir.name}: already in {args.out}, skipping")
            continue
        print(f"{run_dir.name}: {run_one(run_dir, args.tau, args.noise_scales, args.draws, args.out)} rows")


if __name__ == "__main__":
    main()
