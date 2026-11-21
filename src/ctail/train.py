"""Dense training on one data condition, with AMP, exact resume and per-example dumps.

    python -m ctail.train data=cifar100n seed=1
    python -m ctail.train data=cifar100_lt train.epochs=2 train.limit_train=512   # smoke run

run_id = "<condition>__<model>__s<seed>". Heavy outputs are gitignored:
  results/checkpoints/<run_id>/last.pt     model, optimizer, scheduler, scaler, loader RNG, clock, history
  results/checkpoints/<run_id>/snapshot_ep<e>.pt   model-only snapshots at train.vog_epochs (for VoG)
  results/checkpoints/<run_id>/best.pt     with +train.eval_val_every=K only (paper: early-stopping baseline):
                                           model at the epoch with the best val accuracy on the *observed*
                                           (noisy) labels, checked every K epochs; dumped to logits/<run_id>/early_stop/
  results/logits/<run_id>/dense/           {split}_logits.npy and {split}_features.npy (float16, eval mode,
                                           no augmentation), head.npz (W, b), labels.npz (train/val only),
                                           train_logits_ep<e>.npy (EL2N), train_correct_history.npy
                                           ((epochs, N) bool on the augmented minibatch, for forgetting events)
  results/runs/<run_id>/meta.json          run_metadata (rule 3) + wall-clock + per-epoch history
Tracked: rows appended to results/metrics.csv. Test labels are never read unless eval.final=true.
"""

from __future__ import annotations

import json
import math
import os
from contextlib import nullcontext
from pathlib import Path

import hydra
import numpy as np
import torch
import torch.nn.functional as F
from omegaconf import DictConfig, OmegaConf
from torch import nn

from ctail.data.build import DataView, build_dataset, condition_id
from ctail.data.gpu_loader import GPUBatches
from ctail.eval.calibration import ece
from ctail.eval.metrics import task_metrics
from ctail.models import build_model
from ctail.utils.checkpoint import load_checkpoint
from ctail.utils.paths import RESULTS_DIR
from ctail.utils.results import append_results
from ctail.utils.runlog import RunClock, run_metadata
from ctail.utils.seed import seed_everything


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def run_id_for(cfg: DictConfig) -> str:
    return f"{condition_id(cfg.data)}__{cfg.model.name}__s{int(cfg.seed)}"


def run_dirs(run_id: str, results_dir: Path) -> dict[str, Path]:
    return {"ckpt": results_dir / "checkpoints" / run_id, "dump": results_dir / "logits" / run_id / "dense",
            "meta": results_dir / "runs" / run_id}


def cosine_schedule(optimizer: torch.optim.Optimizer, total_steps: int,
                    warmup_steps: int = 0) -> torch.optim.lr_scheduler.LambdaLR:
    """Per-step cosine decay to 0 (stepping per iteration keeps resume exact mid-schedule), after an optional
    linear warmup from lr/warmup_steps to lr. With no warmup the factor is exactly the original cosine."""
    if warmup_steps <= 0:
        return torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda step: 0.5 * (1.0 + math.cos(math.pi * min(step, total_steps) / max(total_steps, 1))))
    decay = max(total_steps - warmup_steps, 1)

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        return 0.5 * (1.0 + math.cos(math.pi * min(step - warmup_steps, decay) / decay))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def decay_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """AdamW parameter groups: no weight decay on 1-D parameters (biases, LayerNorm) or on the names the model
    lists in `no_weight_decay()` (a ViT's class token and positional embedding)."""
    skip = set(model.no_weight_decay()) if hasattr(model, "no_weight_decay") else set()
    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.dim() < 2 or name in skip else decay).append(p)
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def make_optimizer(model: nn.Module, tcfg: DictConfig, lr: float | None = None) -> torch.optim.Optimizer:
    lr = float(lr if lr is not None else tcfg.lr)
    if tcfg.optimizer == "sgd":
        return torch.optim.SGD(model.parameters(), lr=lr, momentum=float(tcfg.momentum),
                               nesterov=bool(tcfg.nesterov), weight_decay=float(tcfg.weight_decay))
    if tcfg.optimizer == "adamw":
        return torch.optim.AdamW(decay_groups(model, float(tcfg.weight_decay)), lr=lr,
                                 betas=tuple(float(b) for b in tcfg.betas))
    raise NotImplementedError(f"optimizer {tcfg.optimizer!r}")


def warmup_steps_for(tcfg: DictConfig, steps_per_epoch: int) -> int:
    return int(round(float(tcfg.get("warmup_epochs", 0) or 0) * steps_per_epoch))


def _autocast(device: torch.device, amp: bool):
    return torch.autocast("cuda", dtype=torch.float16) if amp and device.type == "cuda" else nullcontext()


def train_one_epoch(model: nn.Module, loader: GPUBatches, optimizer: torch.optim.Optimizer,
                    scheduler, scaler: torch.amp.GradScaler, device: torch.device, amp: bool,
                    channels_last: bool, record: np.ndarray | None = None,
                    after_step=None, grad_clip: float | None = None) -> dict[str, float]:
    """One pass over `loader`. `record[i]` gets whether example i was right on its augmented view.
    `grad_clip` clips the global gradient norm (after unscaling under AMP)."""
    model.train()
    loss_sum = correct = seen = 0.0
    for xb, yb, idx in loader:
        if channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)
        with _autocast(device, amp):
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if grad_clip:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        if after_step is not None:
            after_step()
        hit = logits.detach().argmax(1) == yb
        if record is not None:
            record[idx.cpu().numpy()] = hit.cpu().numpy()
        loss_sum += loss.item() * len(yb)
        correct += hit.sum().item()
        seen += len(yb)
    return {"loss": loss_sum / seen, "acc": correct / seen}


@torch.no_grad()
def predict(model: nn.Module, images: np.ndarray, device: torch.device, batch_size: int = 1000,
            channels_last: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Eval-mode (logits, penultimate features) as float32, no augmentation, input order."""
    model.eval()
    loader = GPUBatches(images, None, batch_size, device, shuffle=False, augment=False)
    logits, feats = [], []
    for xb, _, _ in loader:
        if channels_last:
            xb = xb.contiguous(memory_format=torch.channels_last)
        h = model.forward_features(xb)
        logits.append(model.fc(h).float().cpu())
        feats.append(h.float().cpu())
    return torch.cat(logits).numpy(), torch.cat(feats).numpy()


@torch.no_grad()
def recalibrate_bn(model: nn.Module, images: np.ndarray, device: torch.device, batch_size: int = 1000, *,
                   augment: bool = False, crop_padding: int = 4, hflip: bool = True, seed: int = 0) -> nn.Module:
    """Re-estimate every BatchNorm's running statistics on `images`, with no gradient steps.

    Running stats are reset and accumulated as a cumulative average over the batches (momentum None), so they
    no longer depend on the stale statistics of the weights before a perturbation. Pass `augment=True` (with the
    training crop and flip) to estimate them on the distribution the model was trained on: statistics from
    un-augmented images differ enough to change a trained model's predictions by themselves. Returns the model
    in eval mode.
    """
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    saved = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None
    model.train()
    for xb, _, _ in GPUBatches(images, None, batch_size, device, shuffle=augment, augment=augment,
                               crop_padding=crop_padding, hflip=hflip, seed=seed):
        model(xb)
    for m, mom in zip(bns, saved):
        m.momentum = mom
    return model.eval()


def save_atomic(obj, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def dump_predictions(dump_dir: Path, model: nn.Module, views: dict[str, DataView], device: torch.device,
                     channels_last: bool, final: bool) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    dump_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for split, view in views.items():
        logits, feats = predict(model, view.images, device, channels_last=channels_last)
        np.save(dump_dir / f"{split}_logits.npy", logits.astype(np.float16))
        np.save(dump_dir / f"{split}_features.npy", feats.astype(np.float16))
        np.save(dump_dir / f"{split}_pool_idx.npy", view.pool_idx)
        out[split] = (logits, feats)
    np.savez(dump_dir / "head.npz", weight=model.fc.weight.detach().float().cpu().numpy(),
             bias=model.fc.bias.detach().float().cpu().numpy())
    labels = {f"{s}_{k}": getattr(views[s], k) for s in ("train", "val") for k in ("y_obs", "y_clean")}
    if final:
        labels["test_y_clean"] = views["test"].y_clean
    np.savez(dump_dir / "labels.npz", **labels)
    return out


def dense_metrics(views: dict[str, DataView], preds: dict[str, tuple[np.ndarray, np.ndarray]],
                  final: bool, num_classes: int = 100) -> list[tuple[str, str, float]]:
    """(split, metric, value). Clean-label numbers are analysis only, never used for tuning."""
    rows = []
    for split in ("train", "val"):
        pred = preds[split][0].argmax(1)
        v = views[split]
        noisy = v.is_noisy
        rows += [(split, "acc_observed", float(np.mean(pred == v.y_obs))),
                 (split, "acc_clean", float(np.mean(pred == v.y_clean)))]
        if noisy.any():
            rows += [(split, "fit_noisy_observed", float(np.mean(pred[noisy] == v.y_obs[noisy]))),
                     (split, "fit_noisy_clean", float(np.mean(pred[noisy] == v.y_clean[noisy])))]
    # Same val/test metric names as compress_run.py, so "change vs. dense" pairs up by name.
    va = views["val"]
    rows += [("val", f"{k}_clean", v) for k, v in task_metrics(va.y_clean, preds["val"][0].argmax(1), num_classes).items()]
    rows.append(("val", "ece_clean", ece(preds["val"][0], va.y_clean)))
    if final:
        te = views["test"]
        rows += [("test", k, v) for k, v in task_metrics(te.y_clean, preds["test"][0].argmax(1), num_classes).items()]
        rows.append(("test", "ece", ece(preds["test"][0], te.y_clean)))
    return rows


def finished(meta_path: Path, cfg: DictConfig) -> bool:
    """True if this exact run already completed (meta.json is written last). A finished run with a
    different config under the same id is an error, never a silent skip or overwrite."""
    if not meta_path.exists() or bool(cfg.eval.get("overwrite", False)):
        return False
    if json.loads(meta_path.read_text())["config"] != OmegaConf.to_container(cfg, resolve=True):
        raise RuntimeError(f"{meta_path} was written with a different config (eval.overwrite=true to redo)")
    return True


def train(cfg: DictConfig, results_dir: Path | None = None) -> str:
    results_dir = Path(results_dir) if results_dir is not None else RESULTS_DIR
    tcfg = cfg.train
    seed_everything(int(cfg.seed), deterministic=bool(tcfg.deterministic))
    device = resolve_device(cfg.device)
    run_id = run_id_for(cfg)
    dirs = run_dirs(run_id, results_dir)
    final = bool(cfg.eval.final)
    if finished(dirs["meta"] / "meta.json", cfg):
        print(f"{run_id}: already finished, skipping (eval.overwrite=true redoes it)", flush=True)
        return run_id

    views = build_dataset(cfg.data, final=final)
    train_view = views["train"]
    n_train = len(train_view) if tcfg.limit_train is None else min(int(tcfg.limit_train), len(train_view))
    images, y_obs = train_view.images[:n_train], train_view.y_obs[:n_train]
    if n_train < len(train_view):  # smoke runs only; recorded in the config
        views = {**views, "train": DataView("train", train_view.pool_idx[:n_train], images, y_obs,
                                            train_view.y_clean[:n_train])}

    model = build_model(cfg.model).to(device)
    channels_last = bool(tcfg.channels_last) and device.type == "cuda"
    if channels_last:
        model = model.to(memory_format=torch.channels_last)
    loader = GPUBatches(images, y_obs, int(tcfg.batch_size), device, shuffle=True, augment=True,
                        crop_padding=int(tcfg.augment.crop_padding), hflip=bool(tcfg.augment.hflip),
                        seed=int(cfg.seed))
    epochs = int(tcfg.epochs)
    optimizer = make_optimizer(model, tcfg)
    scheduler = cosine_schedule(optimizer, epochs * len(loader), warmup_steps_for(tcfg, len(loader)))
    amp = bool(tcfg.amp) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ckpt_path = dirs["ckpt"] / "last.pt"
    start_epoch, history = 0, []
    # Early-stopping baseline (paper): selection uses the noisy val labels only (rule 1); clean val accuracy
    # is logged for analysis. Evaluation consumes no training randomness, so the run's weights are unchanged.
    eval_every = int(tcfg.get("eval_val_every") or 0)
    best = {"epoch": 0, "val_acc_observed": -1.0}
    correct_hist = np.zeros((epochs, n_train), dtype=bool)
    clock = RunClock()
    if ckpt_path.exists():
        state = load_checkpoint(ckpt_path, map_location=device)
        if state["config"] != OmegaConf.to_container(cfg, resolve=True):
            raise RuntimeError(f"checkpoint {ckpt_path} was written with a different config")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        scaler.load_state_dict(state["scaler"])
        loader.load_state_dict(state["loader"])
        torch.set_rng_state(state["torch_rng"])
        start_epoch, history = state["epoch"], state["history"]
        correct_hist = state["correct_history"]
        best = state.get("best", best)
        clock = RunClock(state["elapsed"])

    dirs["dump"].mkdir(parents=True, exist_ok=True)
    el2n_epochs = {int(e) for e in tcfg.el2n_epochs}
    vog_epochs = {int(e) for e in tcfg.get("vog_epochs", [])}
    for epoch in range(start_epoch, epochs):
        stats = train_one_epoch(model, loader, optimizer, scheduler, scaler, device, amp, channels_last,
                                record=correct_hist[epoch], grad_clip=tcfg.get("grad_clip"))
        stats.update(epoch=epoch + 1, lr=optimizer.param_groups[0]["lr"], elapsed=clock.elapsed)
        if epoch + 1 in el2n_epochs:
            logits, _ = predict(model, images, device, channels_last=channels_last)
            np.save(dirs["dump"] / f"train_logits_ep{epoch + 1}.npy", logits.astype(np.float16))
        if epoch + 1 in vog_epochs:
            save_atomic(model.state_dict(), dirs["ckpt"] / f"snapshot_ep{epoch + 1}.pt")
        if eval_every and (epoch + 1) % eval_every == 0:
            val = views["val"]
            pred = predict(model, val.images, device, channels_last=channels_last)[0].argmax(1)
            stats.update(val_acc_observed=float(np.mean(pred == val.y_obs)),
                         val_top1_clean=float(np.mean(pred == val.y_clean)))
            if stats["val_acc_observed"] > best["val_acc_observed"]:
                best = {"epoch": epoch + 1, "val_acc_observed": stats["val_acc_observed"]}
                save_atomic(model.state_dict(), dirs["ckpt"] / "best.pt")
        history.append(stats)
        print(json.dumps(stats), flush=True)
        if (epoch + 1) % int(tcfg.ckpt_every) == 0 or epoch + 1 == epochs:
            save_atomic({"config": OmegaConf.to_container(cfg, resolve=True), "epoch": epoch + 1,
                         "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "scaler": scaler.state_dict(),
                         "loader": loader.state_dict(), "torch_rng": torch.get_rng_state(),
                         "history": history, "correct_history": correct_hist, "elapsed": clock.elapsed,
                         "best": best},
                        ckpt_path)

    np.save(dirs["dump"] / "train_correct_history.npy", correct_hist)
    preds = dump_predictions(dirs["dump"], model, views, device, channels_last, final)
    rows = [{"run_id": run_id, "dataset": cfg.data.name, "condition": condition_id(cfg.data),
             "model": cfg.model.name, "seed": int(cfg.seed), "compression": "none", "level": "",
             "calib_seed": "", "split": split, "metric": metric, "value": value}
            for split, metric, value in dense_metrics(views, preds, final, int(cfg.data.num_classes))]
    rows.append({**rows[0], "split": "train", "metric": "wall_clock_s", "value": clock.elapsed})
    if eval_every:
        model.load_state_dict(load_checkpoint(dirs["ckpt"] / "best.pt", map_location=device))
        es_views = {s: views[s] for s in ("train", "val")}
        es_preds = dump_predictions(dirs["dump"].parent / "early_stop", model, es_views, device, channels_last, False)
        rows += [{**rows[0], "compression": "early_stop", "level": best["epoch"], "split": split, "metric": metric,
                  "value": value}
                 for split, metric, value in dense_metrics(es_views, es_preds, False, int(cfg.data.num_classes))]
    append_results(rows, results_dir / "metrics.csv")
    meta = run_metadata(OmegaConf.to_container(cfg, resolve=True), int(cfg.seed))
    meta.update(run_id=run_id, wall_clock_s=clock.elapsed, history=history, n_train=n_train)
    if eval_every:
        meta.update(early_stop=best)
    dirs["meta"].mkdir(parents=True, exist_ok=True)
    (dirs["meta"] / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    return run_id


@hydra.main(config_path="../../configs", config_name="config", version_base="1.3")
def main(cfg: DictConfig) -> None:
    train(cfg)


if __name__ == "__main__":
    main()
