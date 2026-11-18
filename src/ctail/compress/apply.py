"""Dispatch a `compress` config to the from-scratch compressors.

Every method returns (compressed model, masks or None, info). Masks are returned for pruning
so `compress_run.py` can fine-tune with them enforced.
"""

from __future__ import annotations

import re

import math
from collections.abc import Iterable

import torch
from torch import nn

from ctail.compress.graph import weighted_layers
from ctail.compress.prune import prune_channels, prune_global, weight_sparsity
from ctail.compress.quant import first_and_last, quantize_w8a8, quantize_weights
from ctail.compress.svd import default_svd_layers, late_layers, svd_truncate, truncated_rank

METHODS = ("none", "ptq_w", "ptq_w8a8", "prune_global", "prune_channel", "svd")


def compression_tag(ccfg) -> str:
    """Directory/run suffix that identifies a compressed model, e.g. 'ptq_w8a8_8_minmax_c0'."""
    name = ccfg.name
    if name == "none":
        return "dense"
    tag = f"{name}_{ccfg.level}"
    if name == "ptq_w8a8":
        tag += f"_{ccfg.calib_method}_n{ccfg.calib_size}_c{ccfg.calib_seed}"
    if name.startswith("prune"):
        tag += f"_ft{ccfg.finetune_epochs}"
    if name == "svd" and ccfg.layers != "all":
        tag += f"_{ccfg.layers}"
    if ccfg.get("skip_first_last", False):
        tag += "_keepfl"
    return tag


def is_sweep_tag(tag: str) -> bool:
    """True for the E1/E2 sweep's compressed models; False for ablation variants (first/last layer kept in
    float, W8A8 calibration sets other than 512 images, SVD on a layer subset), which E4/E6 leave out."""
    if "_keepfl" in tag:
        return False
    if re.search(r"_n\d+_", tag) and "_n512_" not in tag:
        return False
    if tag.startswith("svd_") and re.fullmatch(r"svd_[\d.]+", tag) is None:
        return False
    return True


def results_label(ccfg) -> str:
    """Value for the results-schema `compression` column.

    Default settings keep the bare family name (what the figures key on); fine-tuning adds
    "+ft<e>", and every non-default ablation setting adds a ":<variant>" suffix, so no two
    settings share a (compression, level, calib_seed) key.
    """
    label = ccfg.name
    ft = int(ccfg.get("finetune_epochs", 0) or 0)
    if ft:
        label += f"+ft{ft}"
    variants = []
    if ccfg.name == "ptq_w8a8":
        if ccfg.calib_method != "minmax":
            variants.append(str(ccfg.calib_method))
        if int(ccfg.calib_size) != 512:
            variants.append(f"n{ccfg.calib_size}")
    if ccfg.name == "svd" and ccfg.layers != "all":
        variants.append(str(ccfg.layers))
    if ccfg.get("skip_first_last", False):
        variants.append("keepfl")
    return ":".join([label, *variants])


def svd_layer_selection(model: nn.Module, spec: str) -> list[str]:
    if spec == "all":
        return default_svd_layers(model)
    if spec.startswith("late"):
        return late_layers(model, int(spec[4:]))
    raise ValueError(f"svd layers must be 'all' or 'late<n>', got {spec!r}")


def compress(model: nn.Module, ccfg, calib_batches: Iterable[torch.Tensor] | None = None,
             device: str | torch.device = "cpu"):
    name = ccfg.name
    if name not in METHODS:
        raise ValueError(f"unknown compression {name!r}; expected one of {METHODS}")
    model = model.eval()
    skip = first_and_last(model) if ccfg.get("skip_first_last", False) else ()
    if name == "none":
        return model, None, {}
    if name == "ptq_w":
        return quantize_weights(model, int(ccfg.level), skip=skip), None, {"weight_bits": int(ccfg.level)}
    if name == "ptq_w8a8":
        if calib_batches is None:
            raise ValueError("ptq_w8a8 needs calibration batches")
        qmodel, qparams = quantize_w8a8(model, calib_batches, method=ccfg.calib_method,
                                        percentile=float(ccfg.percentile), w_bits=int(ccfg.level),
                                        a_bits=int(ccfg.level), skip=skip, seed=int(ccfg.calib_seed), device=device)
        return qmodel, None, {"weight_bits": int(ccfg.level), "act_qparams": qparams}
    if name == "prune_global":
        pruned, masks = prune_global(model, float(ccfg.level))
        return pruned, masks, {"sparsity": weight_sparsity(pruned)}
    if name == "prune_channel":
        pruned, masks = prune_channels(model, float(ccfg.level))
        return pruned, masks, {"sparsity": weight_sparsity(pruned)}
    layers = svd_layer_selection(model, ccfg.layers)
    return svd_truncate(model, float(ccfg.level), layers), None, {"svd_layers": layers}


def model_bytes(model: nn.Module, ccfg) -> int:
    """Storage estimate for the Conv2d/Linear weights (other parameters counted at 32 bits).

    ptq: bits per weight; pruning: 32-bit values for nonzeros + a 1-bit mask; svd: 32-bit factors.
    """
    other = sum(p.numel() for n, p in model.named_parameters() if not n.endswith("weight")) * 4
    weights = weighted_layers(model)
    if ccfg.name in ("ptq_w", "ptq_w8a8"):
        return other + sum(math.ceil(m.weight.numel() * int(ccfg.level) / 8) for _, m in weights)
    if ccfg.name.startswith("prune"):
        return other + sum(int((m.weight != 0).sum()) * 4 + math.ceil(m.weight.numel() / 8) for _, m in weights)
    if ccfg.name == "svd":
        chosen = set(svd_layer_selection(model, ccfg.layers))
        total = other
        for n, m in weights:
            shape = m.weight.shape
            if n in chosen:
                r = truncated_rank(shape, float(ccfg.level))
                total += r * (shape[0] + math.prod(shape[1:])) * 4
            else:
                total += m.weight.numel() * 4
        return total
    return other + sum(m.weight.numel() * 4 for _, m in weights)


__all__ = ["METHODS", "compress", "compression_tag", "model_bytes", "results_label", "svd_layer_selection"]
