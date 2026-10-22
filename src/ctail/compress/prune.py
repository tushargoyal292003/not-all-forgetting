"""From-scratch pruning: global unstructured magnitude pruning and L1 structured channel pruning.

Masks are dicts {parameter name: bool tensor, True = keep}. One representation covers both
families: channel pruning also masks the following BatchNorm's γ and β so a pruned channel is
exactly zero after BN and ReLU. `MaskEnforcer` re-applies masks after each optimizer step
during post-pruning fine-tuning (0 / 1 / 5 epochs on observed labels).
"""

from __future__ import annotations

import copy
from collections.abc import Sequence

import torch
from torch import nn

from ctail.compress.graph import conv_bn_pairs, weighted_layers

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
    pruned = copy.deepcopy(model)
    masks = channel_l1_masks(pruned, fraction, skip_first)
    return apply_masks(pruned, masks), masks


def weight_sparsity(model: nn.Module) -> float:
    """Fraction of exactly-zero Conv2d/Linear weights."""
    zeros = total = 0
    for _, m in weighted_layers(model):
        zeros += int((m.weight == 0).sum())
        total += m.weight.numel()
    return zeros / max(total, 1)


__all__ = [
    "MaskEnforcer", "Masks", "apply_masks", "channel_l1_masks", "global_magnitude_masks",
    "prune_channels", "prune_global", "weight_sparsity",
]
