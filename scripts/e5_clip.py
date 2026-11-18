"""E5: CLIP ViT-B/32 zero-shot on ImageNetV2, dense vs. weight-only PTQ of the image tower (8/6/4/3 bits).

    python scripts/e5_clip.py            # inference + dumps + metric rows (laptop MPS: a few minutes)
    python scripts/e5_clip.py --analyse  # only the metric and spectral rows, from the dumps (rule 4)

Inference writes dumps in the CIFAR runs' layout, so scripts/e4_flip_prediction.py and
scripts/e6_deferral.py score them unchanged:
  results/logits/inv2_zeroshot__clip_vit_b32__s0/{dense,ptq_w_8,ptq_w_6,ptq_w_4,ptq_w_3}/
    {train,val,test}_{features,logits}.npy   "train" = the fit split (see ctail.data.imagenetv2)
    dense/head.npz (zero-shot head), dense/labels.npz (fit and val labels only), meta.json
Features and logits are float32 here (the CIFAR dumps use float16): 8-bit CLIP changes logits by
less than float16 resolves, which would turn rounding into flips. Test features are dumped but never
read before final evaluation (rule 1); their labels are not written.

Metric rows (results/metrics.csv, split val, clean labels): top1_clean, macro_acc_clean, flip rates,
ece_clean, and model_bytes; for each compressed model also delta_top1_clean, rate_harmful_clean and
rate_beneficial_clean with 95% example-bootstrap CIs (<metric>_ci_lo / _ci_hi, 1,000 paired resamples). Spectral rows (results/e5_spectral.csv.gz), Bouguerra et al.'s protocol on
the dense model's fit-split feature basis: energy:<rank> per eigen-direction for every model, sqnr:<rank>
for every compressed model, and band_acc:<lo>_<hi> (top-1 from directions [lo, hi) only, plus the mean).
CLIP zero-shot has no training seed, so there is one run; uncertainty comes from example bootstraps.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from ctail.data.imagenetv2 import NUM_CLASSES, ImageNetV2, file_list
from ctail.data.splits import load_split
from ctail.eval.bootstrap import bootstrap_ci
from ctail.eval.calibration import ece
from ctail.eval.flips import flip_rates
from ctail.eval.metrics import macro_accuracy, top1
from ctail.eval.spectral import band_accuracy, rank_energy, rank_sqnr
from ctail.models.clip import ARCH, PRETRAINED, image_features, load_clip, quantize_visual, weight_bytes, zero_shot_head
from ctail.scores.srs import fit_basis
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results
from ctail.utils.runlog import run_metadata

RUN_ID = "inv2_zeroshot__clip_vit_b32__s0"
BITS = (8, 6, 4, 3)
SPLITS = {"train": "fit", "val": "val", "test": "test"}  # dump name → ImageNetV2 split
BANDS = [(0, 16), (16, 64), (64, 128), (128, 256), (256, 512), (0, 64), (0, 128), (0, 256), (0, 512)]


def tag(bits: int | None) -> str:
    return "dense" if bits is None else f"ptq_w_{bits}"


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def infer(run_dir: Path, batch_size: int, workers: int) -> None:
    from open_clip.zero_shot_metadata import IMAGENET_CLASSNAMES, OPENAI_IMAGENET_TEMPLATES

    dev = device()
    t0 = time.time()
    model, preprocess, tokenizer = load_clip(dev)
    dense_dir = run_dir / "dense"
    dense_dir.mkdir(parents=True, exist_ok=True)
    head = dense_dir / "head.npz"
    if not head.exists():
        W, b = zero_shot_head(model, tokenizer, list(IMAGENET_CLASSNAMES), OPENAI_IMAGENET_TEMPLATES, dev)
        np.savez(head, weight=W.astype(np.float32), bias=b.astype(np.float32))
    W = np.load(head)["weight"].astype(np.float64)
    visuals = {None: model.visual, **{b: quantize_visual(model.visual, b) for b in BITS}}
    labels = {}
    for name, split in SPLITS.items():
        idx = load_split(f"imagenetv2/{split}_idx.npy")
        ds = ImageNetV2(idx, preprocess)
        feats = {b: [] for b in visuals}
        loader = DataLoader(ds, batch_size=batch_size, num_workers=workers, persistent_workers=False)
        for x, _ in loader:
            x = x.to(dev)
            for b, v in visuals.items():
                feats[b].append(image_features(v, x).cpu().numpy())
        for b in visuals:
            out = run_dir / tag(b)
            out.mkdir(exist_ok=True)
            f = np.concatenate(feats[b]).astype(np.float32)
            np.save(out / f"{name}_features.npy", f)
            np.save(out / f"{name}_logits.npy", (f.astype(np.float64) @ W.T).astype(np.float32))
        np.save(dense_dir / f"{name}_pool_idx.npy", idx)
        if name != "test":
            labels[f"{name}_y_obs"] = labels[f"{name}_y_clean"] = ds.labels
        print(f"{name}: {len(ds)} images, {time.time() - t0:.0f}s", flush=True)
    np.savez(dense_dir / "labels.npz", **labels)
    elapsed = time.time() - t0
    for b, v in visuals.items():
        cfg = {"data": {"name": "imagenetv2", "num_classes": NUM_CLASSES},
               "model": {"name": "clip_vit_b32", "arch": ARCH, "pretrained": PRETRAINED},
               "compress": {"name": "none" if b is None else "ptq_w", "level": b if b is not None else ""}}
        meta = run_metadata(cfg, seed=0)
        meta.update(run_id=RUN_ID, tag=tag(b), wall_clock_s=elapsed, model_bytes=weight_bytes(v, b))
        (run_dir / tag(b) / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    metric_rows(run_dir)


def base_row(b: int | None) -> dict:
    return {"run_id": RUN_ID, "dataset": "imagenetv2", "condition": RUN_ID.split("__")[0], "model": "clip_vit_b32",
            "seed": 0, "compression": "none" if b is None else "ptq_w", "level": "" if b is None else str(b),
            "calib_seed": "", "split": "val"}


def metric_rows(run_dir: Path) -> None:
    y = np.load(run_dir / "dense" / "labels.npz")["val_y_clean"]
    dense = np.load(run_dir / "dense" / "val_logits.npy").astype(np.float64)
    rows = []
    for b in (None, *BITS):
        logits = np.load(run_dir / tag(b) / "val_logits.npy").astype(np.float64)
        pred = logits.argmax(1)
        m = {"top1_clean": top1(y, pred), "macro_acc_clean": macro_accuracy(y, pred, NUM_CLASSES),
             "ece_clean": ece(logits, y)}
        if b is not None:
            d = dense.argmax(1)
            m.update({f"{k}_clean": v for k, v in flip_rates(y, d, pred).items()})
            stats = {"delta_top1_clean": lambda yy, dd, cc: np.mean(cc == yy) - np.mean(dd == yy),
                     "rate_harmful_clean": lambda yy, dd, cc: np.mean((dd == yy) & (cc != yy)),
                     "rate_beneficial_clean": lambda yy, dd, cc: np.mean((dd != yy) & (cc == yy))}
            for name, f in stats.items():
                point, lo, hi = bootstrap_ci(f, y, d, pred, n_resamples=1000, seed=0)
                m.update({name: point, f"{name}_ci_lo": lo, f"{name}_ci_hi": hi})
        meta = json.loads((run_dir / tag(b) / "meta.json").read_text())
        rows += [{**base_row(b), "metric": k, "value": v} for k, v in m.items()]
        rows.append({**base_row(b), "split": "train", "metric": "model_bytes", "value": meta["model_bytes"]})
    append_results(rows, RESULTS_DIR / "metrics.csv")


def spectral_rows(run_dir: Path, out: Path) -> None:
    dense_dir = run_dir / "dense"
    basis = fit_basis(np.load(dense_dir / "train_features.npy").astype(np.float64))
    head = np.load(dense_dir / "head.npz")
    W, bias = head["weight"].astype(np.float64), head["bias"].astype(np.float64)
    y = np.load(dense_dir / "labels.npz")["val_y_clean"]
    dense = np.load(dense_dir / "val_features.npy").astype(np.float64)
    rows = []
    for b in (None, *BITS):
        f = np.load(run_dir / tag(b) / "val_features.npy").astype(np.float64)
        m = {f"energy:{r}": v for r, v in enumerate(rank_energy(f, basis))}
        if b is not None:
            m.update({f"sqnr:{r}": v for r, v in enumerate(rank_sqnr(dense, f, basis))})
        m.update({k.replace("band_", "band_acc:"): v for k, v in band_accuracy(f, W, bias, basis, y, BANDS).items()})
        rows += [{**base_row(b), "metric": k, "value": float(v)} for k, v in m.items()]
    rows += [{**base_row(None), "split": "train", "metric": "basis_k_tau0.95", "value": basis.k}]
    append_results(rows, out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--analyse", action="store_true", help="skip inference; only write the spectral rows")
    ap.add_argument("--batch-size", type=int, default=100)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--spectral-out", type=Path, default=RESULTS_DIR / "e5_spectral.csv.gz")
    args = ap.parse_args()
    file_list()  # fail early if the images are missing
    run_dir = RESULTS_DIR / "logits" / RUN_ID
    if args.analyse:
        metric_rows(run_dir)
    else:
        infer(run_dir, args.batch_size, args.workers)
    spectral_rows(run_dir, args.spectral_out)
    print(f"wrote dumps under {run_dir} and rows to results/metrics.csv, {args.spectral_out}")


if __name__ == "__main__":
    main()
