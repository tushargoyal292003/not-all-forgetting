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
  shrinkconv / shrinkaffine  Shrink & Perturb split in two (BatchNorm models): only the conv weights, which
             every BatchNorm makes scale-invariant (shrinking them leaves the function unchanged once the BatchNorm
             statistics are re-estimated, but multiplies their effective learning rate by about 1/λ²), or only the
             other parameters (BatchNorm affine and the head: the logits shrink about λ² and the softmax flattens,
             with no change in effective learning rate). Rows go to results/mechanism_sp_split.csv.gz
Two fine-tune budgets (cosine over 1 and over 5 epochs) are run separately, and train/val predictions are
scored at points along each (fractions of an epoch for the 1-epoch budget, whole epochs for the 5-epoch one).
Flips are measured against the dense model's predictions recomputed on this device, so device differences
never count as flips. Analysis only: train un-memorization / clean damage and val metrics with clean labels.

Right after the perturbation (step 0, 1-epoch budget) the model is also scored after re-estimating its
BatchNorm statistics on the train images, with the training augmentation and no gradient steps (metrics
prefixed bn_): this separates the damage the perturbation does from stale normalization statistics, which the
fine-tune's first steps fix anyway. (Un-augmented images would shift the dense model's own predictions.)

Besides flips, every scoring point records how hard the noisy labels still pull (train, observed labels): on the
memorized examples and on the clean, correctly predicted ones, the mean cross-entropy, the probability of the
observed label and the norm of the loss gradient with respect to the logits (‖softmax − onehot‖, what an example
contributes to the next step); mem_p_clean is the memorized examples' probability of their true class; logit_norm
is the mean logit norm. val acc_observed is accuracy on the noisy val labels, so a setting can be chosen without
clean labels.

--step0 (no fine-tune): only those step-0 scores, raw and bn_, plus sinv_lr_factor, the factor by which the
perturbation multiplies the effective learning rate of the BatchNorm-scale-invariant (conv) weights,
‖θ_dense‖² / ‖θ‖² summed over them (NaN without BatchNorm). compression = mech_<arm>_b0; rows go to
results/mechanism_step0.csv.gz. It asks whether a disruption's size is better measured by the loss on the
memorized labels than by the predictions it changes (Shrink & Perturb changes almost none, yet un-memorizes most).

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


def scale_invariant(name: str, p: torch.nn.Parameter) -> bool:
    """Conv weights: in the CIFAR ResNet-18 every conv feeds a BatchNorm and has no bias."""
    return p.ndim == 4


# Shrink & Perturb arms -> which parameters they touch (None: all)
SHRINK_ARMS = {"shrink": None, "shrinkconv": scale_invariant,
               "shrinkaffine": lambda name, p: not scale_invariant(name, p)}


def has_batchnorm(model) -> bool:
    return any(isinstance(m, torch.nn.modules.batchnorm._BatchNorm) for m in model.modules())


def sinv_lr_factor(dense, model) -> float:
    """‖θ_dense‖² / ‖θ‖² over the scale-invariant weights: the perturbation's effect on their effective learning rate."""
    if not has_batchnorm(dense):
        return float("nan")
    norm2 = lambda m: sum(float(p.detach().cpu().double().pow(2).sum()) for n, p in m.named_parameters() if scale_invariant(n, p))
    return norm2(dense) / norm2(model)


def label_pull(logits: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> tuple[float, float, float]:
    """Over `mask`: mean cross-entropy, probability of `labels` and ‖softmax − onehot(labels)‖ (the logit gradient)."""
    if not mask.any():
        return (np.nan,) * 3
    z = logits[mask].astype(np.float64)
    z -= z.max(1, keepdims=True)
    logp = z - np.log(np.exp(z).sum(1, keepdims=True))
    y, i = labels[mask], np.arange(int(mask.sum()))
    p = np.exp(logp)
    conf = p[i, y].copy()
    p[i, y] -= 1.0
    return float(-logp[i, y].mean()), float(conf.mean()), float(np.linalg.norm(p, axis=1).mean())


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

    if arm in SHRINK_ARMS:
        from ctail.models import build_model

        if arm != "shrink" and not has_batchnorm(model):
            raise ValueError(f"{arm} splits the parameters by BatchNorm scale invariance: the model has no BatchNorm")
        with torch.random.fork_rng(devices=[]):  # the fresh network's init must not move the global RNG
            torch.manual_seed(seed + 30_000)
            fresh = build_model(model_cfg)
        return shrink_perturb(model, fresh, sparsity, SP_NOISE, only=SHRINK_ARMS[arm]), None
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
    z_tr = predict(model, tr.images, dev)[0]
    c_tr = z_tr.argmax(1)
    c_va = predict(model, va.images, dev)[0].argmax(1)
    f = train_flips(tr.y_obs, tr.y_clean, dense_pred["train"], c_tr)
    pull = {}
    for group, mask in (("mem", f.memorized), ("clean", f.clean_correct)):
        loss, conf, grad = label_pull(z_tr, tr.y_obs, mask)
        pull.update({("train", f"{group}_loss_observed"): loss, ("train", f"{group}_p_observed"): conf,
                     ("train", f"{group}_grad_norm"): grad})
    pull[("train", "mem_p_clean")] = label_pull(z_tr, tr.y_clean, f.memorized)[1]
    pull[("train", "logit_norm")] = float(np.linalg.norm(z_tr, axis=1).mean())
    noisy = tr.y_obs != tr.y_clean
    d_va = dense_pred["val"]
    test = {}
    if "test" in dense_pred:  # --test only: the split's labels are unlocked
        te, d_te = views["test"], dense_pred["test"]
        c_te = predict(model, te.images, dev)[0].argmax(1)
        test = {("test", "top1_clean"): float(np.mean(c_te == te.y_clean)),
                ("test", "rate_harmful_clean"): float(np.mean((d_te == te.y_clean) & (c_te != te.y_clean))),
                ("test", "rate_beneficial_clean"): float(np.mean((d_te != te.y_clean) & (c_te == te.y_clean)))}
    return {**test, **pull, ("train", "unmemorization_rate"): f.unmemorization_rate,
            ("train", "clean_damage_rate"): float(f.clean_damage.sum() / max(f.clean_correct.sum(), 1)),
            ("train", "still_memorized_rate"): float(np.mean(c_tr[f.memorized] == tr.y_obs[f.memorized])) if f.memorized.any() else np.nan,
            ("train", "churn"): float(np.mean(c_tr != dense_pred["train"])),
            ("train", "fit_noisy_observed"): float(np.mean(c_tr[noisy] == tr.y_obs[noisy])) if noisy.any() else np.nan,
            ("train", "acc_observed"): float(np.mean(c_tr == tr.y_obs)),
            ("val", "acc_observed"): float(np.mean(c_va == va.y_obs)),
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


def run_one(run_id: str, out: Path, arms, sparsities, budgets, dev, final: bool = False, step0: bool = False) -> int:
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
    for budget in ((0,) if step0 else budgets):
        for arm in arms:
            for sp in ((0.0,) if arm == "dense" else sparsities):
                comp, level = f"mech_{arm}_b{budget}", f"{sp:g}"
                key = (run_id, comp, level)
                if step0:
                    if key in done:
                        continue
                    t0 = time.time()
                    torch.manual_seed(int(cfg.seed))  # the same perturbed model as the fine-tuned arms start from
                    model, _ = perturb(dense, arm, sp, seed=int(cfg.seed), model_cfg=cfg.model)
                    model = model.to(dev)
                    s0 = {**score(model, views, dense_pred, dev), **bn_score(model, views, dense_pred, dev, cfg),
                          ("train", "sinv_lr_factor"): sinv_lr_factor(dense, model)}
                    rows = [{**base, "compression": comp, "level": level, "split": s, "metric": f"{m}@0", "value": v}
                            for (s, m), v in s0.items()]
                    rows.append({**base, "compression": comp, "level": level, "split": "train", "metric": "wall_clock_s",
                                 "value": time.time() - t0})
                    append_results(rows, out)
                    n += len(rows)
                    print(f"{run_id} {arm} {level}: bn churn {100 * s0[('train', 'bn_churn')]:.1f}% "
                          f"memorized loss {s0[('train', 'bn_mem_loss_observed')]:.2f} "
                          f"p(obs) {s0[('train', 'bn_mem_p_observed')]:.2f} "
                          f"grad {s0[('train', 'bn_mem_grad_norm')]:.2f} "
                          f"lr x{s0[('train', 'sinv_lr_factor')]:.2f} ({time.time() - t0:.0f}s)", flush=True)
                    continue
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
                         "mechanism_sp_split.csv.gz for shrinkconv/shrinkaffine; mechanism_test.csv.gz with --test; "
                         "mechanism_step0.csv.gz with --step0")
    ap.add_argument("--test", action="store_true", help="also score the test split (settings chosen on val only)")
    ap.add_argument("--step0", action="store_true", help="step-0 scores of each perturbation only, no fine-tune")
    args = ap.parse_args()
    arms = args.arms.split(",")
    if args.test and args.step0:
        ap.error("--step0 scores train and val only")
    out = args.out
    if out is None and args.test:
        out = RESULTS_DIR / "mechanism_test.csv.gz"
    elif out is None and args.step0:
        out = RESULTS_DIR / "mechanism_step0.csv.gz"
    elif out is None:  # each family has its own file, so the figures built from the others are unchanged
        files = {"mechanism_sp.csv.gz" if a == "shrink" else "mechanism_sp_split.csv.gz" if a in SHRINK_ARMS
                 else "mechanism.csv.gz" for a in arms}
        if len(files) > 1:
            ap.error(f"these arms write to different files ({', '.join(sorted(files))}): run them separately or pass --out")
        out = RESULTS_DIR / files.pop()
    runs = args.run or sorted(p.name for p in (RESULTS_DIR / "checkpoints").iterdir() if (p / "last.pt").exists())
    dev = device()
    for run in runs:
        run_one(run, out, arms, [float(s) for s in args.sparsities.split(",")],
                [int(b) for b in args.budgets.split(",")], dev, final=args.test, step0=args.step0)


if __name__ == "__main__":
    main()
