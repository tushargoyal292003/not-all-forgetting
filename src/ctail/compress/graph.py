"""Module-graph helpers shared by the compressors: which layers to touch, and conv → BN pairs."""

from __future__ import annotations

import torch
from torch import nn
from torch.fx import symbolic_trace

WEIGHTED = (nn.Conv2d, nn.Linear)


def weighted_layers(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """(name, module) for every Conv2d/Linear, in registration order (first = stem, last = head)."""
    return [(n, m) for n, m in model.named_modules() if isinstance(m, WEIGHTED)]


def conv_bn_pairs(model: nn.Module) -> list[tuple[str, str]]:
    """(conv_name, bn_name) where a BatchNorm2d consumes a Conv2d output used by nothing else."""
    modules = dict(model.named_modules())
    graph = symbolic_trace(model).graph
    pairs = []
    for node in graph.nodes:
        if node.op != "call_module" or not isinstance(modules.get(node.target), nn.BatchNorm2d):
            continue
        src = node.args[0]
        if (isinstance(src, torch.fx.Node) and src.op == "call_module"
                and isinstance(modules.get(src.target), nn.Conv2d) and len(src.users) == 1):
            pairs.append((src.target, node.target))
    return pairs


def set_submodule(model: nn.Module, name: str, new: nn.Module) -> None:
    parent_name, _, child = name.rpartition(".")
    parent = model.get_submodule(parent_name) if parent_name else model
    setattr(parent, child, new)


__all__ = ["WEIGHTED", "conv_bn_pairs", "set_submodule", "weighted_layers"]
