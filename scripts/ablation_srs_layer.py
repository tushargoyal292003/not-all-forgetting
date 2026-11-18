"""Ablation: SRS at earlier layers (the project brief, H2). Does tail reliance before the penultimate layer predict flips?

    python scripts/ablation_srs_layer.py               # every run with a dense checkpoint in results/checkpoints
    python scripts/ablation_srs_layer.py --run ir1_c100n__resnet18_cifar__s0

For each dense run, pooled features of layer2 (128-d) and layer3 (256-d) are extracted on train and val
(the one step that needs the checkpoint; everything after reads saved arrays). A linear probe per layer
(multinomial logistic regression on standardized features, folded back into a head on raw features) is
trained on train with observed labels; its L2 strength is chosen on val accuracy against *observed*
labels, as everywhere else. SRS is then the probe's tail-margin share, with the head/tail split of the
train-feature covariance at τ = 0.95, exactly as at the penultimate layer.

Targets are the flips of the E1/E2 sweep's compressed models already on disk (train un-memorization and clean
damage; val harmful and beneficial against clean labels, analysis only). Each score's AUROC is reported
overall and within deciles of the dense model's margin (the baseline SRS must beat). Rows go to
results/ablation_srs_layer.csv.gz in E4's format (metric = "<target>:<stat>:<score>"); layer features are
cached under results/logits/<run>/dense/layer{2,3}_{train,val}_features.npy.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
from pathlib import Path

import numpy as np
import torch
from torch import nn

from ctail.compress.apply import is_sweep_tag
from ctail.eval.flip_prediction import ORIENTATION
from ctail.eval.flips import classify_test_flips, train_flips
from ctail.scores.compute import load_scores
from ctail.scores.srs import fit_basis, margin_decomposition
from ctail.utils.paths import REPO_ROOT, RESULTS_DIR
from ctail.utils.results import append_results, read_rows

LAYERS = ("layer2", "layer3")
L2_GRID = (1e-5, 1e-4, 1e-3)
TAU = 0.95

_spec = importlib.util.spec_from_file_location("e4", REPO_ROOT / "scripts" / "e4_flip_prediction.py")
e4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(e4)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


@torch.no_grad()
def layer_features(model: nn.Module, images: np.ndarray, dev: torch.device, batch_size: int = 1000) -> dict[str, np.ndarray]:
    """Global-average-pooled outputs of LAYERS, in input order (eval mode, no augmentation)."""
    from ctail.data.gpu_loader import GPUBatches

    store: dict[str, list] = {name: [] for name in LAYERS}
    hooks = [getattr(model, name).register_forward_hook(
        lambda _m, _i, out, name=name: store[name].append(out.float().mean(dim=(2, 3)).cpu())) for name in LAYERS]
    try:
        for xb, _, _ in GPUBatches(images, None, batch_size, dev, shuffle=False, augment=False):
            model(xb)
    finally:
        for h in hooks:
            h.remove()
    return {name: torch.cat(v).numpy() for name, v in store.items()}


def data_overrides(run_id: str) -> list[str]:
    """Hydra overrides that rebuild a run's data and seed from its id, e.g. ir100_clean__resnet18_cifar__s2."""
    m = re.fullmatch(r"ir(\d+)_(clean|c100n|sym(\d+))__\w+__s(\d+)", run_id)
    if m is None:
        raise ValueError(f"cannot rebuild the data config for {run_id}")
    ir, noise, rate, seed = int(m[1]), m[2], m[3], m[4]
    if noise == "c100n":
        if ir != 1:
            raise ValueError("CIFAR-100N runs are balanced")
        return ["data=cifar100n", f"seed={seed}"]
    if noise == "clean":
        return (["data=cifar100"] if ir == 1 else ["data=cifar100_lt", f"data.imbalance_ratio={ir}"]) + [f"seed={seed}"]
    if ir == 1:
        return ["data=cifar100_sym", f"data.noise.rate={int(rate) / 100}", f"seed={seed}"]
    return ["data=cifar100_lt", f"data.imbalance_ratio={ir}", "data.noise.type=symmetric",
            f"data.noise.rate={int(rate) / 100}", f"seed={seed}"]


def extract(run_dir: Path) -> None:
    """Cache layer features for train and val (needs results/checkpoints/<run>/last.pt and the data)."""
    dense_dir = run_dir / "dense"
    if all((dense_dir / f"{l}_{s}_features.npy").exists() for l in LAYERS for s in ("train", "val")):
        return
    from hydra import compose, initialize_config_dir

    from ctail.compress_run import load_dense
    from ctail.data.build import build_dataset

    with initialize_config_dir(str(REPO_ROOT / "configs"), version_base=None):
        cfg = compose("config", overrides=data_overrides(run_dir.name))
    views = build_dataset(cfg.data, final=False)
    dev = device()
    model = load_dense(cfg, RESULTS_DIR, dev)
    for split in ("train", "val"):
        pool = np.load(dense_dir / f"{split}_pool_idx.npy")
        if not np.array_equal(pool, views[split].pool_idx[:len(pool)]):
            raise RuntimeError(f"{run_dir.name}: {split} order differs from the dumps")
        for name, f in layer_features(model, views[split].images[:len(pool)], dev).items():
            np.save(dense_dir / f"{name}_{split}_features.npy", f.astype(np.float32))


def fit_probe(x_tr: np.ndarray, y_tr: np.ndarray, x_va: np.ndarray, y_va_obs: np.ndarray,
              dev: torch.device) -> tuple[np.ndarray, np.ndarray, float]:
    """Multinomial logistic regression (full-batch L-BFGS on standardized features), λ by observed val accuracy.

    Returns (W, b) acting on *raw* features (the standardization is folded in) and the chosen λ.
    """
    mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
    xt = torch.tensor((x_tr - mu) / sd, dtype=torch.float32, device=dev)
    xv = torch.tensor((x_va - mu) / sd, dtype=torch.float32, device=dev)
    yt = torch.tensor(y_tr, device=dev)
    k = int(max(y_tr.max(), y_va_obs.max()) + 1)
    best = (-1.0, None, None, None)
    for lam in L2_GRID:
        torch.manual_seed(0)
        lin = nn.Linear(xt.shape[1], k).to(dev)
        opt = torch.optim.LBFGS(lin.parameters(), lr=1.0, max_iter=300, history_size=20, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            loss = nn.functional.cross_entropy(lin(xt), yt) + lam * lin.weight.pow(2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        with torch.no_grad():
            acc = float((lin(xv).argmax(1).cpu().numpy() == y_va_obs).mean())
        if acc > best[0]:
            best = (acc, lin.weight.detach().cpu().double().numpy(), lin.bias.detach().cpu().double().numpy(), lam)
    _, w, b, lam = best
    W = w / sd
    return W, b - W @ mu, lam


def layer_scores(run_dir: Path, dev: torch.device) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, float]]:
    dense_dir = run_dir / "dense"
    lab = np.load(dense_dir / "labels.npz")
    out: dict[str, dict[str, np.ndarray]] = {"train": {}, "val": {}}
    info = {}
    for name in LAYERS:
        f = {s: np.load(dense_dir / f"{name}_{s}_features.npy").astype(np.float64) for s in ("train", "val")}
        W, b, lam = fit_probe(f["train"], lab["train_y_obs"], f["val"], lab["val_y_obs"], dev)
        basis = fit_basis(f["train"], TAU)
        info.update({f"{name}:probe_l2": lam, f"{name}:basis_k": basis.k, f"{name}:dim": f["train"].shape[1],
                     f"{name}:probe_val_acc_observed": float(np.mean((f["val"] @ W.T + b).argmax(1) == lab["val_y_obs"]))})
        for s in ("train", "val"):
            parts = margin_decomposition(f[s], W, b, basis)
            out[s][f"srs@{name}"] = parts.srs
            out[s][f"srs_abs@{name}"] = np.abs(parts.srs)
    return out, info


def run_one(run_dir: Path, out_csv: Path, done: set[tuple[str, str]], dev: torch.device) -> int:
    extract(run_dir)
    dense_dir = run_dir / "dense"
    penult = load_scores(dense_dir / f"scores_tau{TAU}.npz")
    layer, info = layer_scores(run_dir, dev)
    lab = np.load(dense_dir / "labels.npz")
    d = {s: np.load(dense_dir / f"{s}_logits.npy").astype(np.float64).argmax(1) for s in ("train", "val")}
    n = 0
    meta_any = None
    for tag_dir in sorted(p for p in run_dir.iterdir() if p.is_dir() and p.name != "dense"):
        if not (tag_dir / "meta.json").exists() or (run_dir.name, tag_dir.name) in done or not is_sweep_tag(tag_dir.name):
            continue
        meta = json.loads((tag_dir / "meta.json").read_text())
        meta_any = meta
        ccfg = meta["config"]["compress"]
        c = {s: np.load(tag_dir / f"{s}_logits.npy").astype(np.float64).argmax(1) for s in ("train", "val")}
        base = {"run_id": run_dir.name, "dataset": meta["config"]["data"]["name"], "condition": run_dir.name.split("__")[0],
                "model": meta["config"]["model"]["name"], "seed": meta["seed"], "compression": meta["tag"],
                "level": str(ccfg["level"]), "calib_seed": str(ccfg.get("calib_seed", "")) if ccfg["name"] == "ptq_w8a8" else ""}
        rows = []
        risk = {s: {**{k: v for k, v in layer[s].items()},
                    "srs@penultimate": ORIENTATION["srs"] * penult[s]["srs"],
                    "srs_abs@penultimate": ORIENTATION["srs_abs"] * penult[s]["srs_abs"],
                    "margin": ORIENTATION["margin"] * penult[s]["margin"], "random": penult[s]["random"]}
                for s in ("train", "val")}
        f = train_flips(lab["train_y_obs"], lab["train_y_clean"], d["train"], c["train"])
        for target, arr, mask in (("unmem", f.unmemorized, f.memorized), ("clean_damage", f.clean_damage, f.clean_correct)):
            rows += [("train", f"{target}:{st}:{nm}", v) for st, nm, v in e4.evaluate(risk["train"], arr, penult["train"]["margin"], mask)]
        codes = classify_test_flips(lab["val_y_clean"], d["val"], c["val"])
        right = d["val"] == lab["val_y_clean"]
        for target, arr, mask in (("harmful", codes == 1, right), ("beneficial", codes == 2, ~right)):
            rows += [("val", f"{target}:{st}:{nm}", v) for st, nm, v in e4.evaluate(risk["val"], arr, penult["val"]["margin"], mask)]
        append_results([{**base, "split": s, "metric": m, "value": v} for s, m, v in rows], out_csv)
        n += len(rows)
    if meta_any is not None:
        base = {"run_id": run_dir.name, "dataset": meta_any["config"]["data"]["name"], "condition": run_dir.name.split("__")[0],
                "model": meta_any["config"]["model"]["name"], "seed": meta_any["seed"], "compression": "none", "level": "",
                "calib_seed": "", "split": "train"}
        append_results([{**base, "metric": f"probe:{k}", "value": v} for k, v in info.items()], out_csv)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append")
    ap.add_argument("--out", type=Path, default=RESULTS_DIR / "ablation_srs_layer.csv.gz")
    args = ap.parse_args()
    done = {(r["run_id"], r["compression"]) for r in read_rows(args.out)}
    runs = args.run or sorted(p.name for p in (RESULTS_DIR / "checkpoints").iterdir() if (p / "last.pt").exists())
    dev = device()
    for run in runs:
        print(f"{run}: {run_one(RESULTS_DIR / 'logits' / run, args.out, done, dev)} rows", flush=True)


if __name__ == "__main__":
    main()
