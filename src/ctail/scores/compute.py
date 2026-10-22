"""Compute every dense-only score for one run from its dumps (rule 4: no re-inference).

Labels used by label-dependent scores:
- train: the observed label ỹ (no clean labels; the scores must be computable in deployment)
- val/test: the dense prediction ŷ as a pseudo-label (FINE alignment, gradient norm)
EL2N and forgetting events exist for train only. VoG needs model snapshots and is computed
separately (`scores.vog`) when `train.vog_epochs` snapshots exist.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ctail.compress.subspace import project_features
from ctail.scores.el2n import el2n
from ctail.scores.fine import class_principal_directions, fine_alignment
from ctail.scores.forgetting import forgetting_score
from ctail.scores.gradnorm import last_layer_grad_norm
from ctail.scores.margin import entropy, logit_margin, msp
from ctail.scores.srs import counterfactual_tail_flip, fit_basis, margin_decomposition
from ctail.scores.vim import ViM, tail_residual_norm


def load_dump(dump_dir: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    return (np.load(dump_dir / f"{split}_logits.npy").astype(np.float64),
            np.load(dump_dir / f"{split}_features.npy").astype(np.float64))


def dense_scores(dump_dir: Path | str, tau: float = 0.95, splits: tuple[str, ...] = ("train", "val", "test"),
                 seed: int = 0) -> dict[str, dict[str, np.ndarray]]:
    """{split: {score name: array}}. Logits are recomputed from the saved features and the head,
    so every score sees the same float64 numbers the SRS decomposition does."""
    dump_dir = Path(dump_dir)
    head = np.load(dump_dir / "head.npz")
    W, b = head["weight"].astype(np.float64), head["bias"].astype(np.float64)
    labels = np.load(dump_dir / "labels.npz")
    _, train_feats = load_dump(dump_dir, "train")
    basis = fit_basis(train_feats, tau)
    num_classes = W.shape[0]
    fine_dirs = class_principal_directions(train_feats, labels["train_y_obs"], num_classes)
    vim = ViM(W, b, dim=basis.k).fit(train_feats)
    rng = np.random.default_rng(seed)

    out = {}
    for split in splits:
        _, feats = load_dump(dump_dir, split)
        logits = feats @ W.T + b
        parts = margin_decomposition(feats, W, b, basis)
        pseudo = labels["train_y_obs"] if split == "train" else parts.pred
        s = {
            "srs": parts.srs, "srs_abs": np.abs(parts.srs), "head_share": parts.head_share,
            "margin": logit_margin(logits), "msp": msp(logits), "entropy": entropy(logits),
            "counterfactual": counterfactual_tail_flip(feats, W, b, basis).astype(np.float64),
            "tail_residual": tail_residual_norm(feats, basis), "vim": vim.score(feats),
            "fine": fine_alignment(feats, pseudo, num_classes, directions=fine_dirs),
            "gradnorm": last_layer_grad_norm(logits, feats, pseudo),
            "random": rng.random(len(feats)),
            "pred": parts.pred.astype(np.float64), "runner_up": parts.runner_up.astype(np.float64),
        }
        if split == "train":
            early = sorted(dump_dir.glob("train_logits_ep*.npy"))
            if early:
                s["el2n"] = el2n(np.stack([np.load(p).astype(np.float64) for p in early]), labels["train_y_obs"])
            hist = dump_dir / "train_correct_history.npy"
            if hist.exists():
                s["forgetting"] = forgetting_score(np.load(hist))
        # Head vote (open question "H2 direction"): where the prediction lands once the tail is damped.
        head_pred = (project_features(feats, basis, keep="head") @ W.T + b).argmax(axis=1)
        s["head_pred"] = head_pred.astype(np.float64)
        s["head_disagrees"] = (head_pred != pseudo).astype(np.float64)  # train: vs ỹ; val/test: vs ŷ
        s["srs_x_head"] = parts.srs * (1.0 + s["head_disagrees"])       # tail-reliant AND head says otherwise
        out[split] = s
    out["_basis"] = {"k": np.array(basis.k), "eigvals": basis.eigvals, "tau": np.array(tau)}
    return out


def save_scores(scores: dict[str, dict[str, np.ndarray]], path: Path | str) -> None:
    flat = {f"{split}/{name}": v for split, d in scores.items() for name, v in d.items()}
    np.savez_compressed(path, **flat)


def load_scores(path: Path | str) -> dict[str, dict[str, np.ndarray]]:
    data = np.load(path)
    out: dict[str, dict[str, np.ndarray]] = {}
    for key in data.files:
        split, name = key.split("/", 1)
        out.setdefault(split, {})[name] = data[key]
    return out


__all__ = ["dense_scores", "load_dump", "load_scores", "save_scores"]
