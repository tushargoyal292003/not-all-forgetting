"""E6b: test the deferral proposition (docs/deferral_theory.md) from the dumps (rule 4).

    python scripts/deferral_bins.py

For every compressed model of the E1/E2 sweep: bin val inputs by the dense model's maximum softmax probability
(BINS quantile bins, edges from val), and per bin record p (dense accuracy), φ (flip rate), ρ (share of flips of
wrong dense predictions that land on the true label) and g (mean of 1[harmful] − 1[beneficial]), on val and, with
the val edges, on test; φ is also split into φ_c and φ_w, the flip rates of correct and of wrong dense
predictions, since g = p·φ_c − (1 − p)·φ_w·ρ exactly. Then the "fitted" rule: score each test input by its bin's val estimate of g (ties broken
at random, seeded) and defer the top 10%; it uses only the dense model's outputs at test time. Its gain over the
compressed model alone is reported next to random deferral, dense margin, the compressed model's margin and the
oracle, on the same test inputs. Needs the test labels added by scripts/final_eval.py --final.

Rows go to results/deferral_bins.csv.gz: compression = tag; metric = bin<k>:<p|phi|phi_c|phi_w|rho|g|n> (split val/test)
and gain10:<rule> (split test).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ctail.compress.apply import is_sweep_tag
from ctail.eval.deferral import accuracy_at, deferral_curve, oracle_risk
from ctail.scores.margin import logit_margin, msp
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results, read_rows

BINS = 10
AT = 0.10


def bin_stats(conf: np.ndarray, edges: np.ndarray, d: np.ndarray, c: np.ndarray, y: np.ndarray) -> dict[str, float]:
    k = np.clip(np.searchsorted(edges, conf, side="right") - 1, 0, BINS - 1)
    out = {}
    for b in range(BINS):
        m = k == b
        n = int(m.sum())
        flip = m & (c != d)
        wrong_flip = flip & (d != y)
        out[f"bin{b}:n"] = n
        out[f"bin{b}:p"] = float(np.mean(d[m] == y[m])) if n else np.nan
        out[f"bin{b}:phi"] = float(flip.sum() / n) if n else np.nan
        right, wrong = m & (d == y), m & (d != y)
        out[f"bin{b}:phi_c"] = float(np.mean(c[right] != d[right])) if right.any() else np.nan
        out[f"bin{b}:phi_w"] = float(np.mean(c[wrong] != d[wrong])) if wrong.any() else np.nan
        out[f"bin{b}:rho"] = float(np.mean(c[wrong_flip] == y[wrong_flip])) if wrong_flip.any() else np.nan
        out[f"bin{b}:g"] = float(np.mean(((d == y) & (c != y))[m]) - np.mean(((d != y) & (c == y))[m])) if n else np.nan
    return out


def gain_at(risk: np.ndarray, d: np.ndarray, c: np.ndarray, y: np.ndarray) -> float:
    f, acc = deferral_curve(risk, d, c, y)
    return 100 * (accuracy_at(f, acc, AT) - float(np.mean(c == y)))


def model_rows(dense: dict, comp: dict, y: dict, seed: int = 0) -> list[tuple[str, str, float]]:
    conf = {s: msp(dense[s]) for s in ("val", "test")}
    d = {s: dense[s].argmax(1) for s in ("val", "test")}
    c = {s: comp[s].argmax(1) for s in ("val", "test")}
    edges = np.quantile(conf["val"], np.linspace(0, 1, BINS + 1))
    rows = []
    stats = {s: bin_stats(conf[s], edges, d[s], c[s], y[s]) for s in ("val", "test")}
    for s, st in stats.items():
        rows += [(s, k, v) for k, v in st.items()]
    g_val = np.array([stats["val"][f"bin{b}:g"] for b in range(BINS)])
    k_test = np.clip(np.searchsorted(edges, conf["test"], side="right") - 1, 0, BINS - 1)
    jitter = np.random.default_rng(seed).random(len(k_test)) * 1e-9
    yt, dt, ct = y["test"], d["test"], c["test"]
    risks = {"fitted": np.nan_to_num(g_val[k_test], nan=-1.0) + jitter,
             "margin": -logit_margin(dense["test"]), "comp_margin": -logit_margin(comp["test"]),
             "oracle": oracle_risk(dt, ct, yt)}
    rows += [("test", f"gain10:{name}", gain_at(r, dt, ct, yt)) for name, r in risks.items()]
    rows.append(("test", "gain10:random_expected", 100 * AT * (float(np.mean(dt == yt)) - float(np.mean(ct == yt)))))
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "deferral_bins.csv.gz")
    args = ap.parse_args()
    done = {(r["run_id"], r["compression"]) for r in read_rows(args.out)}
    for run_dir in sorted(p for p in (RESULTS_DIR / "logits").iterdir() if (p / "dense" / "test_logits.npy").exists()):
        lab = np.load(run_dir / "dense" / "labels.npz")
        if "test_y_clean" not in lab:
            continue
        y = {"val": lab["val_y_clean"], "test": lab["test_y_clean"]}
        dense = {s: np.load(run_dir / "dense" / f"{s}_logits.npy").astype(np.float64) for s in ("val", "test")}
        n = 0
        for tag in sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name != "dense"):
            if not (tag / "meta.json").exists() or not is_sweep_tag(tag.name) or (run_dir.name, tag.name) in done:
                continue
            meta = json.loads((tag / "meta.json").read_text())
            ccfg = meta["config"]["compress"]
            comp = {s: np.load(tag / f"{s}_logits.npy").astype(np.float64) for s in ("val", "test")}
            base = {"run_id": run_dir.name, "dataset": meta["config"]["data"]["name"], "condition": run_dir.name.split("__")[0],
                    "model": meta["config"]["model"]["name"], "seed": meta["seed"], "compression": tag.name,
                    "level": str(ccfg["level"]), "calib_seed": str(ccfg.get("calib_seed", "")) if ccfg["name"] == "ptq_w8a8" else ""}
            rows = model_rows(dense, comp, y, seed=int(meta["seed"]))
            append_results([{**base, "split": s, "metric": m, "value": v} for s, m, v in rows], args.out)
            n += len(rows)
        print(f"{run_dir.name}: {n} rows", flush=True)


if __name__ == "__main__":
    main()
