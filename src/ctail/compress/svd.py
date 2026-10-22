"""Weight SVD truncation: the spectral compression family (and E2's LASER-style arm).

Each selected Conv2d/Linear weight is reshaped to (out, in·kh·kw), replaced by its best rank-r
approximation with r = ceil(rank_fraction · min(out, in·kh·kw)), and reshaped back. Weights are
replaced in place on a copy; the factorized form only matters for the bytes/latency report.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Sequence

import torch
from torch import nn

from ctail.compress.graph import weighted_layers


def truncated_rank(shape: torch.Size, rank_fraction: float) -> int:
    full = min(shape[0], math.prod(shape[1:]))
    return max(1, min(full, math.ceil(rank_fraction * full)))


def low_rank(w: torch.Tensor, rank: int) -> torch.Tensor:
    mat = w.detach().reshape(w.shape[0], -1).double()
    u, s, vh = torch.linalg.svd(mat, full_matrices=False)
    approx = (u[:, :rank] * s[:rank]) @ vh[:rank]
    return approx.reshape(w.shape).to(w.dtype)


def default_svd_layers(model: nn.Module) -> list[str]:
    """Every Conv2d/Linear except the stem and the classifier head."""
    return [n for n, _ in weighted_layers(model)][1:-1]


def late_layers(model: nn.Module, n: int) -> list[str]:
    """The last `n` layers before the head: LASER found its gains in late layers."""
    return default_svd_layers(model)[-n:]


@torch.no_grad()
def svd_truncate(model: nn.Module, rank_fraction: float, layers: Sequence[str] | None = None) -> nn.Module:
    if not 0.0 < rank_fraction <= 1.0:
        raise ValueError(f"rank_fraction must be in (0, 1], got {rank_fraction}")
    out = copy.deepcopy(model)
    names = set(default_svd_layers(out) if layers is None else layers)
    for name, layer in weighted_layers(out):
        if name in names:
            layer.weight.copy_(low_rank(layer.weight, truncated_rank(layer.weight.shape, rank_fraction)))
    return out


__all__ = ["default_svd_layers", "late_layers", "low_rank", "svd_truncate", "truncated_rank"]
