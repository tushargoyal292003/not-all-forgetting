"""Compress a trained dense run, optionally fine-tune, dump logits, and score flips against the dense model.

    python -m ctail.compress_run data=cifar100n seed=0 compress=ptq_w compress.level=4
    python -m ctail.compress_run data=cifar100n seed=0 compress=prune_global compress.level=0.9 compress.finetune_epochs=1
    python -m ctail.compress_run -m data=cifar100n seed=0,1,2 compress=ptq_w compress.level=8,6,4,3   # sweep

Reads results/checkpoints/<run_id>/last.pt and the dense dumps written by `ctail.train`.
Writes results/logits/<run_id>/<tag>/{split}_logits.npy (all splits, float16), val/test features
(float16; train features only with eval.dump_train_features=true), and metric rows:
  train  H1: un-memorization rate, clean-damage rate, exact permutation and binomial tests, churn
  val    accuracy (observed and clean), head/mid/tail accuracy, flip rates vs. clean labels, ECE
  test   only with eval.final=true (rule 1)
"""

from __future__ import annotations

import json
from pathlib import Path

import hydra
import numpy as np
import torch
from omegaconf import DictConfig, OmegaConf

from ctail.compress.apply import compress, compression_tag, model_bytes, results_label
from ctail.compress.prune import MaskEnforcer
from ctail.compress.quant import calibration_indices
from ctail.data.build import DataView, build_dataset, condition_id
from ctail.data.gpu_loader import GPUBatches
from ctail.eval.calibration import ece
from ctail.eval.flips import flip_rates, h1_summary, train_flips
from ctail.eval.metrics import task_metrics
from ctail.models import build_model
from ctail.train import (
    cosine_schedule, finished, make_optimizer, predict, resolve_device, run_dirs, run_id_for, train_one_epoch,
)
from ctail.utils.checkpoint import load_checkpoint
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results
from ctail.utils.runlog import RunClock, run_metadata
from ctail.utils.seed import seed_everything


def load_dense(cfg: DictConfig, results_dir: Path, device: torch.device) -> torch.nn.Module:
    ckpt = run_dirs(run_id_for(cfg), results_dir)["ckpt"] / "last.pt"
    if not ckpt.exists():
        raise FileNotFoundError(f"no dense checkpoint at {ckpt}; run `python -m ctail.train` first")
    state = load_checkpoint(ckpt, map_location="cpu")
    if state["epoch"] != int(state["config"]["train"]["epochs"]):
        raise RuntimeError(f"dense run {ckpt} is unfinished ({state['epoch']} epochs)")
    model = build_model(cfg.model)
    model.load_state_dict(state["model"])
    return model.to(device).eval()


def finetune(model, masks, view: DataView, cfg: DictConfig, device: torch.device, epochs: int):
    tcfg = cfg.train
    loader = GPUBatches(view.images, view.y_obs, int(tcfg.batch_size), device, shuffle=True, augment=True,
                        crop_padding=int(tcfg.augment.crop_padding), hflip=bool(tcfg.augment.hflip),
                        seed=int(cfg.seed) + 10_000)
    optimizer = make_optimizer(model, tcfg, lr=float(tcfg.finetune.lr))
    scheduler = cosine_schedule(optimizer, epochs * len(loader))
    amp = bool(tcfg.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    enforce = MaskEnforcer(model, masks) if masks else None
    for _ in range(epochs):
        train_one_epoch(model, loader, optimizer, scheduler, scaler, device, amp, False, after_step=enforce,
                        grad_clip=tcfg.get("grad_clip"))
    return model.eval()


def compressed_metrics(views, dense, comp, num_classes: int, final: bool) -> list[tuple[str, str, float]]:
    rows = []
    tr = views["train"]
    d_tr, c_tr = dense["train"].argmax(1), comp["train"].argmax(1)
    rows += [("train", k, float(v)) for k, v in
             h1_summary(train_flips(tr.y_obs, tr.y_clean, d_tr, c_tr), num_classes).items()]
    rows += [("train", "acc_observed", float(np.mean(c_tr == tr.y_obs))),
             ("train", "churn", float(np.mean(c_tr != d_tr)))]
    va = views["val"]
    c_va = comp["val"].argmax(1)
    rows += [("val", "acc_observed", float(np.mean(c_va == va.y_obs)))]
    rows += [("val", f"{k}_clean", v) for k, v in task_metrics(va.y_clean, c_va, num_classes).items()]
    rows += [("val", f"{k}_clean", v) for k, v in flip_rates(va.y_clean, dense["val"].argmax(1), c_va).items()]
    rows += [("val", "ece_clean", ece(comp["val"], va.y_clean))]
    if final:
        te = views["test"]
        c_te = comp["test"].argmax(1)
        rows += [("test", k, v) for k, v in task_metrics(te.y_clean, c_te, num_classes).items()]
        rows += [("test", k, v) for k, v in flip_rates(te.y_clean, dense["test"].argmax(1), c_te).items()]
        rows += [("test", "ece", ece(comp["test"], te.y_clean))]
    return rows


def run(cfg: DictConfig, results_dir: Path | None = None) -> str:
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    seed_everything(int(cfg.seed), deterministic=bool(cfg.train.deterministic))
    device = resolve_device(cfg.device)
    final = bool(cfg.eval.final)
    run_id = run_id_for(cfg)
    ccfg = cfg.compress
    tag = compression_tag(ccfg)
    clock = RunClock()
    dense_dir = run_dirs(run_id, results_dir)["dump"]
    if finished(dense_dir.parent / tag / "meta.json", cfg):  # sweeps rerun after a timeout skip done tags
        print(f"{run_id}/{tag}: already finished, skipping", flush=True)
        return tag

    views = build_dataset(cfg.data, final=final)
    model = load_dense(cfg, results_dir, device)
    n_train = len(np.load(dense_dir / "train_pool_idx.npy"))
    if n_train < len(views["train"]):  # dense run was a smoke run on a train prefix
        v = views["train"]
        views["train"] = DataView("train", v.pool_idx[:n_train], v.images[:n_train], v.y_obs[:n_train], v.y_clean[:n_train])

    calib = None
    if ccfg.name == "ptq_w8a8":
        idx = calibration_indices(len(views["train"]), min(int(ccfg.calib_size), len(views["train"])), int(ccfg.calib_seed))
        calib = [xb for xb, _, _ in GPUBatches(views["train"].images[idx], None, 128, device, shuffle=False, augment=False)]
    cmodel, masks, info = compress(model, ccfg, calib, device)
    cmodel = cmodel.to(device)
    ft_epochs = int(ccfg.get("finetune_epochs", 0) or 0)
    if ft_epochs:
        cmodel = finetune(cmodel, masks, views["train"], cfg, device, ft_epochs)

    out_dir = dense_dir.parent / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    dense, comp = {}, {}
    for split, view in views.items():
        logits, feats = predict(cmodel, view.images, device)
        comp[split] = logits
        dense[split] = predict(model, view.images, device)[0]  # float32, so near-ties don't count as flips
        np.save(out_dir / f"{split}_logits.npy", logits.astype(np.float16))
        if split != "train" or bool(cfg.eval.get("dump_train_features", False)):
            np.save(out_dir / f"{split}_features.npy", feats.astype(np.float16))

    num_classes = int(cfg.data.num_classes)
    base = {"run_id": run_id, "dataset": cfg.data.name, "condition": condition_id(cfg.data), "model": cfg.model.name,
            "seed": int(cfg.seed), "compression": results_label(ccfg),
            "level": str(ccfg.level),
            "calib_seed": str(ccfg.calib_seed) if ccfg.name == "ptq_w8a8" else ""}
    rows = [{**base, "split": s, "metric": m, "value": v}
            for s, m, v in compressed_metrics(views, dense, comp, num_classes, final)]
    rows += [{**base, "split": "train", "metric": "model_bytes", "value": model_bytes(cmodel, ccfg)},
             {**base, "split": "train", "metric": "wall_clock_s", "value": clock.elapsed}]
    if "sparsity" in info:
        rows.append({**base, "split": "train", "metric": "sparsity", "value": info["sparsity"]})
    append_results(rows, results_dir / "metrics.csv")

    meta = run_metadata(OmegaConf.to_container(cfg, resolve=True), int(cfg.seed))
    meta.update(run_id=run_id, tag=tag, wall_clock_s=clock.elapsed,
                info={k: v for k, v in info.items() if k != "act_qparams"},
                act_qparams=info.get("act_qparams"))
    (out_dir / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return tag


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    run(cfg)


if __name__ == "__main__":
    main()
