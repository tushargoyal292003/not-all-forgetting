"""From-scratch post-training quantization, simulated in float ("fake quant").

Conventions follow `torch.ao.quantization` so that the tests can check equality against it:

- Weights: per-output-channel symmetric, q ∈ [−2^(b−1), 2^(b−1) − 1], scale = amax / ((qmax − qmin)/2),
  zero point 0 (PerChannelMinMaxObserver with per_channel_symmetric).
- Activations: per-tensor asymmetric, q ∈ [0, 2^b − 1], range forced to include 0
  (MinMaxObserver with per_tensor_affine). Calibrated by min-max or by the p-th percentile.
- Rounding is round-half-to-even on x·(1/scale), exactly as torch's fake-quantize kernels.

BatchNorm is folded into the preceding conv before weight quantization (the project brief). Activations
are quantized at the input of every Conv2d/Linear, which also covers the network input and the
penultimate features feeding the head.
"""

from __future__ import annotations

import copy
from collections.abc import Iterable, Sequence

import numpy as np
import torch
from torch import nn

from ctail.compress.graph import conv_bn_pairs, set_submodule, weighted_layers

_EPS = torch.finfo(torch.float32).eps


def qrange(bits: int, signed: bool) -> tuple[int, int]:
    if not 2 <= bits <= 16:
        raise ValueError(f"bits must be in [2, 16], got {bits}")
    return (-(2 ** (bits - 1)), 2 ** (bits - 1) - 1) if signed else (0, 2 ** bits - 1)


def fake_quantize(x: torch.Tensor, scale: torch.Tensor, zero_point: torch.Tensor, qmin: int, qmax: int) -> torch.Tensor:
    inv = 1.0 / scale
    return (torch.clamp(torch.round(x * inv + zero_point), qmin, qmax) - zero_point) * scale


# ------------------------------------------------------------------ weights

def per_channel_symmetric_qparams(w: torch.Tensor, bits: int) -> tuple[torch.Tensor, torch.Tensor]:
    qmin, qmax = qrange(bits, signed=True)
    flat = w.detach().flatten(1)
    amax = torch.maximum(-flat.min(dim=1).values.clamp(max=0), flat.max(dim=1).values.clamp(min=0))
    scale = torch.clamp(amax / ((qmax - qmin) / 2), min=_EPS)
    return scale, torch.zeros_like(scale, dtype=torch.int64)


def fake_quant_weight(w: torch.Tensor, bits: int) -> torch.Tensor:
    qmin, qmax = qrange(bits, signed=True)
    scale, zp = per_channel_symmetric_qparams(w, bits)
    shape = (-1,) + (1,) * (w.dim() - 1)
    return fake_quantize(w, scale.reshape(shape), zp.reshape(shape).to(w.dtype), qmin, qmax)


@torch.no_grad()
def fold_batchnorm(model: nn.Module) -> nn.Module:
    """Fold every conv → BN pair in place (eval semantics: running statistics). Returns the model."""
    for conv_name, bn_name in conv_bn_pairs(model):
        conv, bn = model.get_submodule(conv_name), model.get_submodule(bn_name)
        std = torch.sqrt(bn.running_var + bn.eps)
        gamma = bn.weight if bn.affine else torch.ones_like(std)
        beta = bn.bias if bn.affine else torch.zeros_like(std)
        factor = gamma / std
        bias = conv.bias if conv.bias is not None else torch.zeros_like(std)
        conv.weight = nn.Parameter(conv.weight * factor.reshape(-1, 1, 1, 1))
        conv.bias = nn.Parameter((bias - bn.running_mean) * factor + beta)
        set_submodule(model, bn_name, nn.Identity())
    return model


@torch.no_grad()
def quantize_weights(model: nn.Module, bits: int, skip: Sequence[str] = (), fold_bn: bool = True) -> nn.Module:
    """Copy of `model` with BN folded and Conv2d/Linear weights fake-quantized per channel."""
    qmodel = copy.deepcopy(model).eval()
    if fold_bn:
        fold_batchnorm(qmodel)
    for name, layer in weighted_layers(qmodel):
        if name not in skip:
            layer.weight.copy_(fake_quant_weight(layer.weight, bits))
    return qmodel


def first_and_last(model: nn.Module) -> tuple[str, str]:
    names = [n for n, _ in weighted_layers(model)]
    return names[0], names[-1]


# ------------------------------------------------------------------ activations

def asymmetric_qparams(xmin: float, xmax: float, bits: int) -> tuple[float, int]:
    qmin, qmax = qrange(bits, signed=False)
    lo = torch.tensor(min(float(xmin), 0.0), dtype=torch.float32)  # float32 like the torch observers
    hi = torch.tensor(max(float(xmax), 0.0), dtype=torch.float32)
    scale = torch.clamp((hi - lo) / float(qmax - qmin), min=_EPS)
    zero_point = torch.clamp(qmin - torch.round(lo / scale).to(torch.int64), qmin, qmax)
    return float(scale), int(zero_point)


class _InputFakeQuant:
    """Forward pre-hook: fake-quantize a layer's input with fixed per-tensor qparams."""

    def __init__(self, scale: float, zero_point: int, bits: int):
        self.scale, self.zero_point, self.bits = scale, zero_point, bits

    def __call__(self, module: nn.Module, args: tuple) -> tuple:
        qmin, qmax = qrange(self.bits, signed=False)
        x = args[0]
        scale = torch.tensor(self.scale, dtype=x.dtype, device=x.device)
        zp = torch.tensor(float(self.zero_point), dtype=x.dtype, device=x.device)
        return (fake_quantize(x, scale, zp, qmin, qmax), *args[1:])


class _Recorder:
    """Calibration pre-hook: running min/max, plus a seeded value sample for percentiles."""

    def __init__(self, sample_per_batch: int, generator: torch.Generator):
        self.min, self.max = float("inf"), float("-inf")
        self.samples: list[torch.Tensor] = []
        self.k, self.gen = sample_per_batch, generator

    def __call__(self, module: nn.Module, args: tuple) -> None:
        x = args[0].detach().float().flatten().cpu()
        self.min, self.max = min(self.min, x.min().item()), max(self.max, x.max().item())
        if self.k:
            idx = torch.randint(0, x.numel(), (min(self.k, x.numel()),), generator=self.gen)
            self.samples.append(x[idx])

    def range(self, method: str, percentile: float) -> tuple[float, float]:
        if method == "minmax":
            return self.min, self.max
        values = torch.cat(self.samples).numpy().astype(np.float64)
        return float(np.percentile(values, 100.0 - percentile)), float(np.percentile(values, percentile))


@torch.no_grad()
def quantize_w8a8(model: nn.Module, calib_batches: Iterable[torch.Tensor], method: str = "minmax",
                  percentile: float = 99.99, w_bits: int = 8, a_bits: int = 8, skip: Sequence[str] = (),
                  seed: int = 0, sample_per_batch: int = 65_536,
                  device: str | torch.device = "cpu") -> tuple[nn.Module, dict[str, tuple[float, int]]]:
    """Weight + activation PTQ. Returns the fake-quantized model and the activation qparams per layer.

    `calib_batches` yields input tensors (e.g. 512 train images chosen by the calibration seed).
    `skip` keeps the named layers in float for both weights and inputs (first/last-layer ablation).
    """
    if method not in ("minmax", "percentile"):
        raise ValueError(f"method must be 'minmax' or 'percentile', got {method!r}")
    qmodel = quantize_weights(model, w_bits, skip=skip).to(device)
    gen = torch.Generator().manual_seed(seed)
    recorders, handles = {}, []
    for name, layer in weighted_layers(qmodel):
        if name in skip:
            continue
        recorders[name] = _Recorder(sample_per_batch if method == "percentile" else 0, gen)
        handles.append(layer.register_forward_pre_hook(recorders[name]))
    for x in calib_batches:  # calibrate with float activations and quantized weights
        qmodel(x.to(device))
    for h in handles:
        h.remove()

    qparams = {}
    for name, layer in weighted_layers(qmodel):
        if name in recorders:
            qparams[name] = asymmetric_qparams(*recorders[name].range(method, percentile), a_bits)
            layer.register_forward_pre_hook(_InputFakeQuant(*qparams[name], a_bits))
    return qmodel, qparams


def calibration_indices(pool_size: int, n: int = 512, seed: int = 0) -> np.ndarray:
    """Seeded calibration subset of the train split (positions into it, not pool indices)."""
    return np.sort(np.random.default_rng([seed, 512_000]).choice(pool_size, size=n, replace=False))


__all__ = [
    "asymmetric_qparams", "calibration_indices", "fake_quant_weight", "fake_quantize", "first_and_last",
    "fold_batchnorm", "per_channel_symmetric_qparams", "qrange", "quantize_w8a8", "quantize_weights",
]
