"""Variance of Gradients (Agarwal, D'souza & Hooker, CVPR 2022).

For checkpoints t = 1..K, S_t is the gradient of the pre-softmax logit of class p with
respect to the input, averaged over color channels. VoG = mean over pixels of the variance
of S_t across checkpoints, then standardized within each class. The paper prints the
variance with √(1/K) in front, which looks like a typo; we use the ordinary population
variance (1/K), which only rescales the score.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch


def input_gradient_maps(model: torch.nn.Module, inputs: torch.Tensor, classes: torch.Tensor,
                        batch_size: int = 256, device: str | torch.device = "cpu") -> torch.Tensor:
    """(N, H, W) gradient of logit[class] w.r.t. the input, channel-averaged. Eval mode."""
    model = model.to(device).eval()
    maps = []
    for start in range(0, len(inputs), batch_size):
        x = inputs[start : start + batch_size].to(device).float().requires_grad_(True)
        y = classes[start : start + batch_size].to(device)
        logits = model(x)
        selected = logits.gather(1, y[:, None]).sum()
        (g,) = torch.autograd.grad(selected, x)
        maps.append(g.mean(dim=1).detach().cpu())
    return torch.cat(maps)


def vog(checkpoints: Sequence[torch.nn.Module], inputs: torch.Tensor, classes: torch.Tensor,
        class_normalize: bool = True, batch_size: int = 256,
        device: str | torch.device = "cpu") -> np.ndarray:
    """VoG per example. `classes` is the observed label (train) or dense prediction (test)."""
    count, mean, m2 = 0, None, None
    for model in checkpoints:  # Welford: never holds K gradient copies
        s = input_gradient_maps(model, inputs, classes, batch_size, device).double()
        count += 1
        if mean is None:
            mean, m2 = s.clone(), torch.zeros_like(s)
            continue
        delta = s - mean
        mean += delta / count
        m2 += delta * (s - mean)
    if count < 2:
        raise ValueError("VoG needs at least two checkpoints")
    score = (m2 / count).flatten(1).mean(dim=1).numpy()
    if class_normalize:
        labels = classes.cpu().numpy()
        out = np.empty_like(score)
        for k in np.unique(labels):
            sel = labels == k
            mu, sd = score[sel].mean(), score[sel].std()
            out[sel] = (score[sel] - mu) / (sd if sd > 0 else 1.0)
        score = out
    return score


__all__ = ["input_gradient_maps", "vog"]
