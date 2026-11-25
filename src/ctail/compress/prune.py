"""From-scratch pruning: global unstructured magnitude pruning and L1 structured channel pruning.

Masks are dicts {parameter name: bool tensor, True = keep}. One representation covers both
families: channel pruning also masks the following BatchNorm's γ and β so a pruned channel is
exactly zero after BN and ReLU. On the ViT, structured pruning removes MLP hidden units instead
(fc1 rows and biases, by L1 norm, and the matching fc2 columns), so a pruned unit is exactly zero
after GELU and contributes nothing. `MaskEnforcer` re-applies masks after each optimizer step
during post-pruning fine-tuning (0 / 1 / 5 epochs on observed labels).
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Sequence

import torch
from torch import nn

from ctail.compress.graph import conv_bn_pairs, mlp_pairs, weighted_layers

Masks = dict[str, torch.Tensor]


@torch.no_grad()
def global_magnitude_masks(model: nn.Module, sparsity: float, exclude: Sequence[str] = ()) -> Masks:
    """Zero exactly round(sparsity · N) of the smallest-|w| Conv2d/Linear weights, pooled globally.

    Ties are broken by position, so the realized sparsity is exact.
    """
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    layers = [(f"{n}.weight", m.weight) for n, m in weighted_layers(model) if n not in exclude]
    flat = torch.cat([w.detach().abs().flatten().float().cpu() for _, w in layers])
    n_prune = int(round(sparsity * flat.numel()))
    keep = torch.ones(flat.numel(), dtype=torch.bool)
    keep[torch.argsort(flat, stable=True)[:n_prune]] = False
    masks, start = {}, 0
    for name, w in layers:
        masks[name] = keep[start : start + w.numel()].reshape(w.shape).to(w.device)
        start += w.numel()
    return masks


@torch.no_grad()
def channel_l1_masks(model: nn.Module, fraction: float, skip_first: bool = True) -> Masks:
    """Per conv layer, mask the `fraction` of output channels with the smallest L1 weight norm.

    The stem conv is skipped by default; Linear layers are never channel-pruned.
    """
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    bn_of = dict(conv_bn_pairs(model))
    convs = [(n, m) for n, m in weighted_layers(model) if isinstance(m, nn.Conv2d)]
    if skip_first:
        convs = convs[1:]
    masks = {}
    for name, conv in convs:
        out = conv.out_channels
        n_prune = int(round(fraction * out))
        keep = torch.ones(out, dtype=torch.bool, device=conv.weight.device)
        keep[torch.argsort(conv.weight.detach().abs().flatten(1).sum(1), stable=True)[:n_prune]] = False
        masks[f"{name}.weight"] = keep.reshape(-1, 1, 1, 1).expand_as(conv.weight).clone()
        if conv.bias is not None:
            masks[f"{name}.bias"] = keep.clone()
        if name in bn_of and model.get_submodule(bn_of[name]).affine:
            masks[f"{bn_of[name]}.weight"] = keep.clone()
            masks[f"{bn_of[name]}.bias"] = keep.clone()
    return masks


@torch.no_grad()
def mlp_unit_l1_masks(model: nn.Module, fraction: float) -> Masks:
    """Per transformer MLP, mask the `fraction` of hidden units whose fc1 weight row has the smallest L1 norm:
    the unit's fc1 row and bias (so its pre-activation is 0 and GELU(0) = 0) and its fc2 input column."""
    if not 0.0 <= fraction < 1.0:
        raise ValueError(f"fraction must be in [0, 1), got {fraction}")
    masks = {}
    for fc1_name, fc2_name in mlp_pairs(model):
        fc1, fc2 = model.get_submodule(fc1_name), model.get_submodule(fc2_name)
        hidden = fc1.out_features
        keep = torch.ones(hidden, dtype=torch.bool, device=fc1.weight.device)
        keep[torch.argsort(fc1.weight.detach().abs().sum(1), stable=True)[:int(round(fraction * hidden))]] = False
        masks[f"{fc1_name}.weight"] = keep.reshape(-1, 1).expand_as(fc1.weight).clone()
        if fc1.bias is not None:
            masks[f"{fc1_name}.bias"] = keep.clone()
        masks[f"{fc2_name}.weight"] = keep.reshape(1, -1).expand_as(fc2.weight).clone()
    return masks


@torch.no_grad()
def apply_masks(model: nn.Module, masks: Masks) -> nn.Module:
    params = dict(model.named_parameters())
    for name, keep in masks.items():
        params[name].mul_(keep.to(params[name].device, params[name].dtype))
    return model


class MaskEnforcer:
    """Call after every `optimizer.step()` while fine-tuning a pruned model."""

    def __init__(self, model: nn.Module, masks: Masks):
        self.model, self.masks = model, masks

    def __call__(self) -> None:
        apply_masks(self.model, self.masks)


def prune_global(model: nn.Module, sparsity: float, exclude: Sequence[str] = ()) -> tuple[nn.Module, Masks]:
    pruned = copy.deepcopy(model)
    masks = global_magnitude_masks(pruned, sparsity, exclude)
    return apply_masks(pruned, masks), masks


def prune_channels(model: nn.Module, fraction: float, skip_first: bool = True) -> tuple[nn.Module, Masks]:
    """Structured pruning: conv output channels (ResNet) and transformer MLP hidden units (ViT), each by L1 norm.
    A model has one kind or the other, so the two mask sets never overlap."""
    pruned = copy.deepcopy(model)
    masks = {**channel_l1_masks(pruned, fraction, skip_first), **mlp_unit_l1_masks(pruned, fraction)}
    return apply_masks(pruned, masks), masks


def weight_sparsity(model: nn.Module) -> float:
    """Fraction of exactly-zero Conv2d/Linear weights."""
    zeros = total = 0
    for _, m in weighted_layers(model):
        zeros += int((m.weight == 0).sum())
        total += m.weight.numel()
    return zeros / max(total, 1)


__all__ = [
    "MaskEnforcer", "Masks", "apply_masks", "channel_l1_masks", "global_magnitude_masks", "mlp_unit_l1_masks",
    "prune_channels", "prune_global", "weight_sparsity",
]


# ------------------------------------------------------------------ mechanism controls (paper, Nov 18)

@torch.no_grad()
def random_masks(model: nn.Module, sparsity: float, seed: int = 0, exclude: Sequence[str] = ()) -> Masks:
    """Like `global_magnitude_masks` (same layers, same exact count) but the pruned weights are chosen
    uniformly at random: the control that separates "which weights" from "how many"."""
    if not 0.0 <= sparsity < 1.0:
        raise ValueError(f"sparsity must be in [0, 1), got {sparsity}")
    layers = [(f"{n}.weight", m.weight) for n, m in weighted_layers(model) if n not in exclude]
    total = sum(w.numel() for _, w in layers)
    n_prune = int(round(sparsity * total))
    g = torch.Generator().manual_seed(seed)
    keep = torch.ones(total, dtype=torch.bool)
    keep[torch.randperm(total, generator=g)[:n_prune]] = False
    masks, start = {}, 0
    for name, w in layers:
        masks[name] = keep[start : start + w.numel()].reshape(w.shape).to(w.device)
        start += w.numel()
    return masks


@torch.no_grad()
def matched_noise(model: nn.Module, sparsity: float, seed: int = 0, exclude: Sequence[str] = (),
                  scale: float = 1.0) -> nn.Module:
    """Copy of `model` with Gaussian noise added to every Conv2d/Linear weight, scaled so that each layer's
    noise has `scale` times the Frobenius norm of the weights global magnitude pruning at `sparsity` removes
    from that layer. Nothing is zeroed: the control that perturbs as much as pruning does (scale 1) without
    removing capacity; larger scales give a dose–response in disruption."""
    noisy = copy.deepcopy(model)
    masks = global_magnitude_masks(noisy, sparsity, exclude)
    g = torch.Generator().manual_seed(seed)
    for n, m in weighted_layers(noisy):
        key = f"{n}.weight"
        if key not in masks:
            continue
        removed = torch.linalg.vector_norm(m.weight[~masks[key]].float())
        eps = torch.randn(m.weight.shape, generator=g).to(m.weight.device, m.weight.dtype)
        norm = torch.linalg.vector_norm(eps.float())
        if removed > 0 and norm > 0:
            m.weight.add_(eps * (scale * removed / norm))
    return noisy


@torch.no_grad()
def shrink_perturb(model: nn.Module, fresh: nn.Module, shrink: float, noise: float,
                   only: Callable[[str, nn.Parameter], bool] | None = None) -> nn.Module:
    """Shrink & Perturb (Ash & Adams 2020): copy of `model` with every learnable parameter set to
    shrink * theta + noise * theta_fresh, where `fresh` is a freshly initialized network of the same architecture
    (their practical form of the N(0, sigma^2) perturbation). Buffers (BatchNorm running statistics) are kept.
    `only(name, param)` restricts it to the parameters it selects; the others are copied unchanged.
    shrink=1, noise=0 returns an identical copy."""
    out = copy.deepcopy(model)
    fresh_params = dict(fresh.named_parameters())
    for name, p in out.named_parameters():
        f = fresh_params[name]
        if f.shape != p.shape:
            raise ValueError(f"{name}: fresh network has shape {tuple(f.shape)}, model {tuple(p.shape)}")
        if only is None or only(name, p):
            p.mul_(shrink).add_(f.to(p.device, p.dtype), alpha=noise)
    return out
