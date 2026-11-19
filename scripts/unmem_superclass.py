"""Which memorized wrong labels does compression fix? Blatant ones (noisy and clean label in different
CIFAR-100 superclasses) vs. confusable ones (same superclass). Reads train dumps only (rule 4).

    python scripts/unmem_superclass.py

For every noisy-label run and every compressed model of the E1/E2 sweep, among memorized training
examples (observed label wrong, dense model predicts it), the un-memorization rate (compressed model
predicts the clean label) is computed separately for cross-superclass and same-superclass wrong labels.
Rows go to results/unmem_superclass.csv in the results schema (split train): n_memorized_cross,
n_memorized_same, unmem_rate_cross, unmem_rate_same. Superclasses are CIFAR-100's 20 coarse labels.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np

from ctail.compress.apply import is_sweep_tag
from ctail.data.build import dataset_of_condition
from ctail.utils.paths import DATA_DIR, RESULTS_DIR
from ctail.utils.results import append_results, read_rows


def fine_to_coarse(root: Path = DATA_DIR) -> np.ndarray:
    with open(root / "cifar-100-python" / "train", "rb") as f:
        d = pickle.load(f, encoding="latin1")
    fine, coarse = np.asarray(d["fine_labels"]), np.asarray(d["coarse_labels"])
    table = np.full(100, -1)
    table[fine] = coarse
    if (table < 0).any() or not np.array_equal(table[fine], coarse):
        raise RuntimeError("CIFAR-100 fine→coarse map is not a function")
    return table


def rows_for_run(run_dir: Path, coarse: np.ndarray, done: set[tuple[str, str]]) -> list[dict]:
    lab = np.load(run_dir / "dense" / "labels.npz")
    y_obs, y = lab["train_y_obs"], lab["train_y_clean"]
    d = np.load(run_dir / "dense" / "train_logits.npy").astype(np.float32).argmax(1)
    memorized = (y_obs != y) & (d == y_obs)
    if not memorized.any():
        return []
    cross = memorized & (coarse[y_obs] != coarse[y])
    same = memorized & (coarse[y_obs] == coarse[y])
    rows = []
    for tag in sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name != "dense"):
        if not (tag / "meta.json").exists() or not is_sweep_tag(tag.name) or (run_dir.name, tag.name) in done:
            continue
        meta = json.loads((tag / "meta.json").read_text())
        ccfg = meta["config"]["compress"]
        c = np.load(tag / "train_logits.npy").astype(np.float32).argmax(1)
        base = {"run_id": run_dir.name, "dataset": meta["config"]["data"]["name"], "condition": run_dir.name.split("__")[0],
                "model": meta["config"]["model"]["name"], "seed": meta["seed"], "compression": tag.name,
                "level": str(ccfg["level"]), "calib_seed": str(ccfg.get("calib_seed", "")) if ccfg["name"] == "ptq_w8a8" else "",
                "split": "train"}
        m = {"n_memorized_cross": int(cross.sum()), "n_memorized_same": int(same.sum()),
             "unmem_rate_cross": float(np.mean(c[cross] == y[cross])) if cross.any() else float("nan"),
             "unmem_rate_same": float(np.mean(c[same] == y[same])) if same.any() else float("nan")}
        rows += [{**base, "metric": k, "value": v} for k, v in m.items()]
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "unmem_superclass.csv")
    args = ap.parse_args()
    coarse = fine_to_coarse()
    done = {(r["run_id"], r["compression"]) for r in read_rows(args.out)}
    for run_dir in sorted(p for p in (RESULTS_DIR / "logits").iterdir() if (p / "dense" / "train_logits.npy").exists()):
        condition = run_dir.name.split("__")[0]
        if condition.startswith("inv2") or dataset_of_condition(condition) != "cifar100":
            continue  # superclasses exist for CIFAR-100 only (CLIP and CIFAR-10 runs are skipped)
        rows = rows_for_run(run_dir, coarse, done)
        if rows:
            append_results(rows, args.out)
            print(f"{run_dir.name}: {len(rows)} rows", flush=True)


if __name__ == "__main__":
    main()
