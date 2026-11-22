"""Early-stopping baseline for the H5 controls (paper): does pruning + fine-tuning beat stopping training early?

    python scripts/early_stop.py <kaggle output>/results_early_stop    # import session H, then score
    python scripts/make_tables.py early_stop --scope paper              # comparison table

Kaggle session H retrains the dense runs behind the mechanism controls with +train.eval_val_every=1: val accuracy
on the *observed* (noisy) labels is checked every epoch and the best epoch is kept (best.pt; selection never sees
clean labels, rule 1). This script copies the early-stopped dumps to results/logits/<run_id>/early_stop/ and the
retrained final model's to results/logits/<run_id>/dense_rerun/ (both gitignored), then scores the early-stopped
model the way the controls score a perturbed one: against the fully trained model *of the same run* (the rerun's
memorized set; train flips, clean labels, analysis only) and on val with clean labels. The rerun is the reference
because it shares the early-stopped model's trajectory; the original dense run is the same model only when Kaggle's
CUDA/cuDNN stack is unchanged (the agreement rows say). Rows go to results/early_stop.csv.gz:

  compression early_stop        level = best epoch   train unmemorization_rate, clean_damage_rate, still_memorized_rate
                                                     (vs. the rerun); val top1_clean, acc_observed
  compression dense             level = final epoch  val top1_clean, acc_observed (original dumps: the controls' start)
  compression dense_rerun       level = final epoch  train/val agreement with the original dense predictions
                                                     (is the retrained run the same model?), val top1_clean, acc_observed
  compression early_stop_curve  level = epoch        val acc_observed, top1_clean (the whole training run)

Runs already in the CSV are skipped (append-only).
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from ctail.eval.flips import train_flips
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results, read_rows

OUT = RESULTS_DIR / "early_stop.csv.gz"
LOGITS = ("train_logits.npy", "val_logits.npy", "labels.npz")


def import_session(src: Path, results: Path) -> list[str]:
    """Copy session H's dumps and histories into results/ (gitignored places). Returns the run ids found."""
    runs = []
    for meta_path in sorted((src / "runs").glob("*/meta.json")):
        run_id = meta_path.parent.name
        for kind, dest in (("early_stop", "early_stop"), ("dense", "dense_rerun")):
            d = results / "logits" / run_id / dest
            d.mkdir(parents=True, exist_ok=True)
            for f in LOGITS:
                shutil.copy2(src / "logits" / run_id / kind / f, d / f)
        hist = results / "runs" / run_id / "meta_early_stop.json"
        hist.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(meta_path, hist)
        runs.append(run_id)
    return runs


def score_run(run_id: str, results: Path, dataset: str) -> list[dict]:
    logits = results / "logits" / run_id
    lab = np.load(logits / "dense" / "labels.npz")
    keys = [k for k in lab.files if k.startswith(("train_", "val_"))]  # the original may also hold test labels
    for kind in ("early_stop", "dense_rerun"):
        other = np.load(logits / kind / "labels.npz")
        assert all(np.array_equal(lab[k], other[k]) for k in keys), f"{run_id}/{kind}: labels differ"
    pred = {(kind, split): np.load(logits / kind / f"{split}_logits.npy").astype(np.float32).argmax(1)
            for kind in ("dense", "early_stop", "dense_rerun") for split in ("train", "val")}
    meta = json.loads((results / "runs" / run_id / "meta_early_stop.json").read_text())
    best, history = meta["early_stop"]["epoch"], meta["history"]
    final = history[-1]["epoch"]

    flips = train_flips(lab["train_y_obs"], lab["train_y_clean"], pred["dense_rerun", "train"], pred["early_stop", "train"])
    n_mem, n_clean = flips.memorized.sum(), flips.clean_correct.sum()
    yv_obs, yv_clean = lab["val_y_obs"], lab["val_y_clean"]
    condition, model, seed = run_id.split("__")
    base = {"run_id": run_id, "dataset": dataset, "condition": condition, "model": model, "seed": int(seed[1:]),
            "calib_seed": ""}

    def row(compression, level, split, metric, value):
        return {**base, "compression": compression, "level": level, "split": split, "metric": metric,
                "value": float(value)}

    rows = [row("early_stop", best, "train", "unmemorization_rate", flips.unmemorized.sum() / n_mem),
            row("early_stop", best, "train", "clean_damage_rate", flips.clean_damage.sum() / n_clean),
            row("early_stop", best, "train", "still_memorized_rate",
                np.mean(pred["early_stop", "train"][flips.memorized] == lab["train_y_obs"][flips.memorized]))]
    for kind, comp, level in (("early_stop", "early_stop", best), ("dense", "dense", final),
                              ("dense_rerun", "dense_rerun", final)):
        rows += [row(comp, level, "val", "top1_clean", np.mean(pred[kind, "val"] == yv_clean)),
                 row(comp, level, "val", "acc_observed", np.mean(pred[kind, "val"] == yv_obs))]
    rows += [row("dense_rerun", final, split, "agreement_with_dense",
                 np.mean(pred["dense_rerun", split] == pred["dense", split])) for split in ("train", "val")]
    for h in history:
        rows += [row("early_stop_curve", h["epoch"], "val", "acc_observed", h["val_acc_observed"]),
                 row("early_stop_curve", h["epoch"], "val", "top1_clean", h["val_top1_clean"])]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("session", type=Path, nargs="?", help="session H's results_early_stop/ (omit to rescore)")
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = ap.parse_args()
    if args.session is not None:
        print("imported", ", ".join(import_session(args.session, args.results)))
    out = args.results / OUT.name
    done = {r["run_id"] for r in read_rows(out)}
    datasets = {r["run_id"]: r["dataset"] for r in read_rows(args.results / "metrics.csv") if r["compression"] == "none"}
    todo = sorted(p.parent.parent.name for p in (args.results / "logits").glob("*/early_stop/val_logits.npy"))
    for run_id in todo:
        if run_id in done:
            continue
        rows = score_run(run_id, args.results, datasets[run_id])
        append_results(rows, out)
        get = {(r["compression"], r["metric"], r["split"]): r["value"] for r in rows}
        print(f"{run_id}: stop at epoch {rows[0]['level']}, un-mem {100 * get['early_stop', 'unmemorization_rate', 'train']:.1f}%, "
              f"clean damage {100 * get['early_stop', 'clean_damage_rate', 'train']:.1f}%, val top-1 "
              f"{100 * get['early_stop', 'top1_clean', 'val']:.1f}% vs its full run {100 * get['dense_rerun', 'top1_clean', 'val']:.1f}% "
              f"(original dense {100 * get['dense', 'top1_clean', 'val']:.1f}%); "
              f"rerun agrees with dense on {100 * get['dense_rerun', 'agreement_with_dense', 'val']:.1f}% of val", flush=True)


if __name__ == "__main__":
    main()
