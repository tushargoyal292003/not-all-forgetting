"""Mechanism controls (paper, H5): why does pruning + a short fine-tune un-memorize wrong labels?

    python scripts/mechanism_controls.py --run ir1_c100n__resnet18_cifar__s0
    python scripts/mechanism_controls.py            # every run with a dense checkpoint and noisy labels

Hypothesis (early-learning re-entry): any large enough disruption of the memorized solution, followed by a
short fine-tune on the noisy labels, first re-learns the clean signal (wrong labels fall back to their true
class) and only later re-memorizes. Arms, each followed by the fine-tune used in the sweep (SGD, lr 0.01,
cosine, the same augmentation and loader seed as compress_run.py):
  dense      no perturbation (sparsity column 0): does fine-tuning alone un-memorize?
  magnitude  global magnitude pruning (the sweep's method; its 1-epoch endpoint reproduces prune_global+ft1)
  random     random pruning of exactly as many weights: does it matter which weights go?
  noise      Gaussian weight noise with each layer's norm equal to what magnitude pruning removes:
             disruption without loss of capacity; noiseK scales that norm by K (dose–response)
  shrink     Shrink & Perturb (Ash & Adams 2020), level = shrink factor λ: every learnable parameter becomes
             λθ + 0.01·θ_fresh, θ_fresh a freshly initialized network (their practical form; noise scale 0.01 as
             in their Fig. 7). Not in the default arms: rows go to results/mechanism_sp.csv.gz, so the course
             figure built from mechanism.csv.gz is unchanged
Two fine-tune budgets (cosine over 1 and over 5 epochs) are run separately, and train/val predictions are
scored at points along each (fractions of an epoch for the 1-epoch budget, whole epochs for the 5-epoch one).
Flips are measured against the dense model's predictions recomputed on this device, so device differences
never count as flips. Analysis only: train un-memorization / clean damage and val metrics with clean labels.

Right after the perturbation (step 0, 1-epoch budget) the model is also scored after re-estimating its
BatchNorm statistics on the train images, with the training augmentation and no gradient steps (metrics
prefixed bn_): this separates the damage the perturbation does from stale normalization statistics, which the
fine-tune's first steps fix anyway. (Un-augmented images would shift the dense model's own predictions.)

Rows go to results/mechanism.csv.gz: compression = mech_<arm>_b<budget>, level = sparsity (λ for shrink), metric =
<name>@<epochs fine-tuned>. Finished (run, compression, level) triples are skipped; a finished 1-epoch
triple without bn_ rows gets only those.

--test (paper, after the final evaluation): also score the test split with clean labels, for settings already
singled out on val (e.g. random 70% + 5 epochs); nothing is tuned on it. Rows go to results/mechanism_test.csv.gz,
so the val rows they repeat can be checked against mechanism.csv.gz (the same seeds give the same models).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
import torch

from ctail.compress.prune import (MaskEnforcer, apply_masks, global_magnitude_masks, matched_noise, random_masks,
                                  shrink_perturb)
from ctail.data.build import build_dataset, overrides_for_run
from ctail.data.gpu_loader import GPUBatches, augment_kwargs
from ctail.eval.flips import train_flips
from ctail.train import cosine_schedule, make_optimizer, predict, recalibrate_bn
from ctail.utils.paths import REPO_ROOT, RESULTS_DIR
from ctail.utils.results import append_results, read_rows
from ctail.utils.seed import seed_everything

ARMS = ("dense", "magnitude", "random", "noise")
SPARSITIES = (0.5, 0.7, 0.9)
BUDGETS = {1: (0.0, 0.125, 0.25, 0.5, 1.0), 5: (1.0, 2.0, 3.0, 4.0, 5.0)}
SP_NOISE = 0.01  # Shrink & Perturb noise scale (Ash & Adams 2020, Fig. 7)


def device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def noise_scale(arm: str) -> float | None:
    """'noise' -> 1.0, 'noise4' -> 4.0, any other arm -> None."""
    if not arm.startswith("noise"):
        return None
    return float(arm[len("noise"):] or 1)


def perturb(model, arm: str, sparsity: float, seed: int, model_cfg=None):
    """(perturbed copy, masks to enforce while fine-tuning or None). `sparsity` is λ for the shrink arm."""
    import copy

    if arm == "shrink":
        from ctail.models import build_model

        with torch.random.fork_rng(devices=[]):  # the fresh network's init must not move the global RNG
            torch.manual_seed(seed + 30_000)
            fresh = build_model(model_cfg)
        return shrink_perturb(model, fresh, sparsity, SP_NOISE), None
    if arm == "dense":
        return copy.deepcopy(model), None
    if arm == "magnitude":
        m = copy.deepcopy(model)
        masks = global_magnitude_masks(m, sparsity)
        return apply_masks(m, masks), masks
    if arm == "random":
        m = copy.deepcopy(model)
        masks = random_masks(m, sparsity, seed=seed)
        return apply_masks(m, masks), masks
    if noise_scale(arm) is not None:
        return matched_noise(model, sparsity, seed=seed, scale=noise_scale(arm)), None
    raise ValueError(arm)


def score(model, views, dense_pred: dict, dev) -> dict[tuple[str, str], float]:
    tr, va = views["train"], views["val"]
    c_tr = predict(model, tr.images, dev)[0].argmax(1)
    c_va = predict(model, va.images, dev)[0].argmax(1)
    f = train_flips(tr.y_obs, tr.y_clean, dense_pred["train"], c_tr)
    noisy = tr.y_obs != tr.y_clean
    d_va = dense_pred["val"]
    test = {}
    if "test" in dense_pred:  # --test only: the split's labels are unlocked
        te, d_te = views["test"], dense_pred["test"]
        c_te = predict(model, te.images, dev)[0].argmax(1)
        test = {("test", "top1_clean"): float(np.mean(c_te == te.y_clean)),
                ("test", "rate_harmful_clean"): float(np.mean((d_te == te.y_clean) & (c_te != te.y_clean))),
                ("test", "rate_beneficial_clean"): float(np.mean((d_te != te.y_clean) & (c_te == te.y_clean)))}
    return {**test, ("train", "unmemorization_rate"): f.unmemorization_rate,
            ("train", "clean_damage_rate"): float(f.clean_damage.sum() / max(f.clean_correct.sum(), 1)),
            ("train", "still_memorized_rate"): float(np.mean(c_tr[f.memorized] == tr.y_obs[f.memorized])) if f.memorized.any() else np.nan,
            ("train", "churn"): float(np.mean(c_tr != dense_pred["train"])),
            ("train", "fit_noisy_observed"): float(np.mean(c_tr[noisy] == tr.y_obs[noisy])) if noisy.any() else np.nan,
            ("train", "acc_observed"): float(np.mean(c_tr == tr.y_obs)),
            ("val", "top1_clean"): float(np.mean(c_va == va.y_clean)),
            ("val", "rate_harmful_clean"): float(np.mean((d_va == va.y_clean) & (c_va != va.y_clean))),
            ("val", "rate_beneficial_clean"): float(np.mean((d_va != va.y_clean) & (c_va == va.y_clean)))}


def bn_score(model, views, dense_pred: dict, dev, cfg) -> dict[tuple[str, str], float]:
    """score() of a copy whose BatchNorm statistics are re-estimated on augmented train images, keys prefixed bn_."""
    import copy

    aug = cfg.train.augment
    m = recalibrate_bn(copy.deepcopy(model), views["train"].images, dev, augment=True,
                       crop_padding=int(aug.crop_padding), hflip=bool(aug.hflip), seed=int(cfg.seed) + 20_000)
    return {(s, f"bn_{k}"): v for (s, k), v in score(m, views, dense_pred, dev).items()}


def fine_tune_with_evals(model, masks, views, cfg, dev, budget: int, at: tuple[float, ...], dense_pred):
    """compress_run.finetune with scoring at fractions of the budget; returns {epochs: metrics}."""
    tcfg = cfg.train
    tr = views["train"]
    loader = GPUBatches(tr.images, tr.y_obs, int(tcfg.batch_size), dev, shuffle=True, augment=True,
                        **augment_kwargs(tcfg.augment),
                        seed=int(cfg.seed) + 10_000)
    steps_per_epoch = len(loader)
    optimizer = make_optimizer(model, tcfg, lr=float(tcfg.finetune.lr))
    scheduler = cosine_schedule(optimizer, budget * steps_per_epoch)
    enforce = MaskEnforcer(model, masks) if masks else None
    targets = {round(a * steps_per_epoch): a for a in at}
    out, step = {}, 0
    if 0 in targets:
        out[targets[0]] = score(model, views, dense_pred, dev)
        out[targets[0]].update(bn_score(model, views, dense_pred, dev, cfg))
    model.train()
    for _ in range(budget):
        for xb, yb, _ in loader:
            model.train()
            logits = model(xb)
            loss = torch.nn.functional.cross_entropy(logits, yb)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if tcfg.get("grad_clip"):
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg.grad_clip))
            optimizer.step()
            scheduler.step()
            if enforce is not None:
                enforce()
            step += 1
            if step in targets:
                out[targets[step]] = score(model, views, dense_pred, dev)
    return out


def run_one(run_id: str, out: Path, arms, sparsities, budgets, dev, final: bool = False) -> int:
    from hydra import compose, initialize_config_dir

    from ctail.compress_run import load_dense

    with initialize_config_dir(str(REPO_ROOT / "configs"), version_base=None):
        cfg = compose("config", overrides=overrides_for_run(run_id))
    seed_everything(int(cfg.seed), deterministic=False)
    views = build_dataset(cfg.data, final=final)
    if not (views["train"].y_obs != views["train"].y_clean).any():
        print(f"{run_id}: no noisy labels, skipped")
        return 0
    dense = load_dense(cfg, RESULTS_DIR, dev)
    dense_pred = {s: predict(dense, views[s].images, dev)[0].argmax(1) for s in ("train", "val") + ("test",) * final}
    rows_done = read_rows(out)
    done = {(r["run_id"], r["compression"], r["level"]) for r in rows_done if r["metric"] == "wall_clock_s"}
    bn_done = {(r["run_id"], r["compression"], r["level"]) for r in rows_done if r["metric"].startswith("bn_")}
    base = {"run_id": run_id, "dataset": cfg.data.name, "condition": run_id.split("__")[0], "model": cfg.model.name,
            "seed": int(cfg.seed), "calib_seed": ""}
    n = 0
    for budget in budgets:
        for arm in arms:
            for sp in ((0.0,) if arm == "dense" else sparsities):
                comp, level = f"mech_{arm}_b{budget}", f"{sp:g}"
                key = (run_id, comp, level)
                if key in done and (0.0 not in BUDGETS[budget] or key in bn_done):
                    continue
                t0 = time.time()
                torch.manual_seed(int(cfg.seed))
                model, masks = perturb(dense, arm, sp, seed=int(cfg.seed), model_cfg=cfg.model)
                if key in done:  # finished before bn_ scores existed: add only those
                    bn = bn_score(model.to(dev), views, dense_pred, dev, cfg)
                    append_results([{**base, "compression": comp, "level": level, "split": s, "metric": f"{m}@0",
                                     "value": v} for (s, m), v in bn.items()], out)
                    print(f"{run_id} {comp} {level}: bn-recalibrated churn {100 * bn[('train', 'bn_churn')]:.1f}% "
                          f"val {100 * bn[('val', 'bn_top1_clean')]:.1f}% ({time.time() - t0:.0f}s)", flush=True)
                    continue
                evals = fine_tune_with_evals(model.to(dev), masks, views, cfg, dev, budget, BUDGETS[budget], dense_pred)
                rows = [{**base, "compression": comp, "level": level, "split": s, "metric": f"{m}@{ep:g}", "value": v}
                        for ep, metrics in evals.items() for (s, m), v in metrics.items()]
                rows.append({**base, "compression": comp, "level": level, "split": "train", "metric": "wall_clock_s",
                             "value": time.time() - t0})
                append_results(rows, out)
                n += len(rows)
                last = evals[max(evals)]
                print(f"{run_id} {comp} {level}: unmem {100 * last[('train', 'unmemorization_rate')]:.1f}% "
                      f"damage {100 * last[('train', 'clean_damage_rate')]:.1f}% val {100 * last[('val', 'top1_clean')]:.1f}%"
                      + (f" test {100 * last[('test', 'top1_clean')]:.1f}%" if final else "")
                      + f" ({time.time() - t0:.0f}s)", flush=True)
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", action="append")
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--sparsities", default=",".join(f"{s:g}" for s in SPARSITIES))
    ap.add_argument("--budgets", default="1,5")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/mechanism.csv.gz; mechanism_sp.csv.gz for --arms shrink; "
                         "mechanism_test.csv.gz with --test")
    ap.add_argument("--test", action="store_true", help="also score the test split (settings chosen on val only)")
    args = ap.parse_args()
    arms = args.arms.split(",")
    if args.out is None and "shrink" in arms and arms != ["shrink"]:
        ap.error("run --arms shrink on its own (or pass --out): its rows go to mechanism_sp.csv.gz")
    out = args.out or RESULTS_DIR / ("mechanism_test.csv.gz" if args.test else
                                     "mechanism_sp.csv.gz" if arms == ["shrink"] else "mechanism.csv.gz")
    runs = args.run or sorted(p.name for p in (RESULTS_DIR / "checkpoints").iterdir() if (p / "last.pt").exists())
    dev = device()
    for run in runs:
        run_one(run, out, arms, [float(s) for s in args.sparsities.split(",")],
                [int(b) for b in args.budgets.split(",")], dev, final=args.test)


if __name__ == "__main__":
    main()
