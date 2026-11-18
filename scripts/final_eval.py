"""Final evaluation (rule 1): open the test sets once and score every saved model on them, from the dumps.

    python scripts/final_eval.py --final

Nothing is retrained or re-run: test logits were dumped next to train/val for every dense and compressed
model, and their labels stayed locked. This script
  1. records the opening in results/final_eval/opened.json (date, git commit, the models scored);
  2. adds the clean test labels to each run's dense/labels.npz as `test_y_clean`, as `ctail.train` does
     under eval.final=true, so the E4/E6 scripts can score the test split (`--split test`);
  3. appends split=test rows to results/metrics.csv with the names `ctail.train` / `compress_run` use under
     eval.final=true: top1, macro_acc, acc_head/mid/tail, ece, and for compressed models the flip rates
     (rate_harmful, rate_beneficial, churn, ...). CLIP (ImageNetV2) adds delta_top1, rate_harmful and
     rate_beneficial with 95% example-bootstrap CIs, since zero-shot has no training seeds.

The CIFAR dumps are float16. Recomputing the val metrics from them reproduces the float32 val rows to
within 0.06 points of top-1 and 0.12 points of churn (Nov 18, 828 models), so the test numbers are
computed the same way. Hyperparameters, settings and figures were all fixed before this ran; nothing
downstream may be tuned on its output.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

from ctail.compress.apply import results_label
from ctail.data.cifar100 import load_pool
from ctail.eval.bootstrap import bootstrap_ci
from ctail.eval.calibration import ece
from ctail.eval.flips import flip_rates
from ctail.eval.metrics import macro_accuracy, task_metrics, top1
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results
from ctail.utils.runlog import git_info, utc_now

CLIP_RUN = "inv2_zeroshot__clip_vit_b32__s0"


def add_test_labels(dense_dir: Path, y_test: np.ndarray) -> None:
    path = dense_dir / "labels.npz"
    labels = dict(np.load(path))
    if "test_y_clean" in labels and not np.array_equal(labels["test_y_clean"], y_test):
        raise RuntimeError(f"{path} already holds different test labels")
    labels["test_y_clean"] = y_test
    np.savez(path, **labels)


def test_labels(run_dir: Path) -> np.ndarray:
    idx = np.load(run_dir / "dense" / "test_pool_idx.npy")
    if run_dir.name == CLIP_RUN:
        from ctail.data.imagenetv2 import file_list

        return file_list()[1][idx]
    return load_pool("test")[1][idx]


def run_rows(run_dir: Path, y: np.ndarray) -> tuple[list[dict], list[str]]:
    clip = run_dir.name == CLIP_RUN
    num_classes = 1000 if clip else 100
    dense_logits = np.load(run_dir / "dense" / "test_logits.npy").astype(np.float64)
    d = dense_logits.argmax(1)
    tags = sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name != "dense" and (p / "meta.json").exists())
    meta0 = json.loads((tags[0] / "meta.json").read_text())
    base0 = {"run_id": run_dir.name, "dataset": meta0["config"]["data"]["name"], "condition": run_dir.name.split("__")[0],
             "model": meta0["config"]["model"]["name"], "seed": meta0["seed"], "split": "test"}

    def metrics(logits: np.ndarray) -> dict[str, float]:
        pred = logits.argmax(1)
        if clip:  # 1000 balanced classes: no head/mid/tail groups
            return {"top1": top1(y, pred), "macro_acc": macro_accuracy(y, pred, num_classes), "ece": ece(logits, y)}
        return {**task_metrics(y, pred, num_classes), "ece": ece(logits, y)}

    rows = [{**base0, "compression": "none", "level": "", "calib_seed": "", "metric": k, "value": v}
            for k, v in metrics(dense_logits).items()]
    for tag in tags:
        meta = json.loads((tag / "meta.json").read_text())
        ccfg = meta["config"]["compress"]
        logits = np.load(tag / "test_logits.npy").astype(np.float64)
        c = logits.argmax(1)
        m = {**metrics(logits), **flip_rates(y, d, c)}
        if clip:
            stats = {"delta_top1": lambda yy, dd, cc: np.mean(cc == yy) - np.mean(dd == yy),
                     "rate_harmful": lambda yy, dd, cc: np.mean((dd == yy) & (cc != yy)),
                     "rate_beneficial": lambda yy, dd, cc: np.mean((dd != yy) & (cc == yy))}
            for name, f in stats.items():
                point, lo, hi = bootstrap_ci(f, y, d, c, n_resamples=1000, seed=0)
                m.update({name: point, f"{name}_ci_lo": lo, f"{name}_ci_hi": hi})
            comp, level, calib = ccfg["name"], str(ccfg["level"]), ""
        else:
            comp, level = results_label(OmegaConf.create(ccfg)), str(ccfg["level"])
            calib = str(ccfg.get("calib_seed", "")) if ccfg["name"] == "ptq_w8a8" else ""
        rows += [{**base0, "compression": comp, "level": level, "calib_seed": calib, "metric": k, "value": float(v)}
                 for k, v in m.items()]
    return rows, [t.name for t in tags]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true", help="required: confirms this is the final evaluation")
    args = ap.parse_args()
    if not args.final:
        sys.exit("refusing to open the test sets without --final (rule 1)")
    out = RESULTS_DIR / "final_eval" / "opened.json"
    if out.exists():
        print(f"note: the test sets were already opened ({json.loads(out.read_text())['opened_at']}); rows are re-appended")
    record = {"opened_at": utc_now(), **git_info(), "runs": {}}
    for run_dir in sorted(p for p in (RESULTS_DIR / "logits").iterdir() if (p / "dense" / "test_logits.npy").exists()):
        y = test_labels(run_dir)
        add_test_labels(run_dir / "dense", y)
        rows, tags = run_rows(run_dir, y)
        append_results(rows, RESULTS_DIR / "metrics.csv")
        record["runs"][run_dir.name] = {"n_test": int(len(y)), "models": ["dense", *tags]}
        print(f"{run_dir.name}: {len(tags)} compressed models, {len(rows)} rows", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        record["first_opened_at"] = json.loads(out.read_text()).get("first_opened_at", json.loads(out.read_text())["opened_at"])
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
