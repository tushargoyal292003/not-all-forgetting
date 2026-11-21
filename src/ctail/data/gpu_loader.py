"""Device-resident CIFAR batches with seeded on-device augmentation.

A whole split is about 140 MB as uint8, so it lives on the device. Random-crop (zero padding)
and horizontal flip run there too (and, optionally, per-example RandAugment), which keeps the 2–4 CPU workers on Kaggle out of the
critical path. All randomness (shuffle order, crop offsets, flips) comes from one CPU
`torch.Generator`. The batch stream is therefore identical on CUDA, MPS and CPU, and it
resumes exactly from `state_dict()`.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import math

import torch
import torch.nn.functional as F
from torchvision.transforms.v2 import functional as TF

from ctail.data.cifar100 import MEAN, STD

# RandAugment (Cubuk et al. 2020) with torchvision's op set and 31-bin magnitude scale.
RA_OPS = ("identity", "shear_x", "shear_y", "translate_x", "translate_y", "rotate", "brightness", "color",
          "contrast", "sharpness", "posterize", "solarize", "autocontrast", "equalize")
RA_SIGNED = {"shear_x", "shear_y", "translate_x", "translate_y", "rotate", "brightness", "color", "contrast",
             "sharpness"}
RA_BINS = 31


def random_crop_flip(x: torch.Tensor, oy: torch.Tensor, ox: torch.Tensor, flip: torch.Tensor,
                     pad: int) -> torch.Tensor:
    """Per-example crop of a zero-padded batch at offsets (oy, ox) ∈ [0, 2·pad], then flip.

    `oy = ox = pad` with no flip is the identity.
    """
    b, c, h, w = x.shape
    xp = F.pad(x, (pad, pad, pad, pad))
    i = torch.arange(h, device=x.device)
    j = torch.arange(w, device=x.device)
    rows = oy.to(x.device)[:, None] + i                    # (B, H)
    cols = ox.to(x.device)[:, None] + j                    # (B, W)
    bi = torch.arange(b, device=x.device)[:, None, None]
    out = xp.permute(0, 2, 3, 1)[bi, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)
    return torch.where(flip.to(x.device)[:, None, None, None], out.flip(3), out)


def ra_magnitude(op: str, magnitude: int, size: int) -> float:
    """torchvision's RandAugment magnitude for `op` at bin `magnitude` (of 31) on `size`×`size` images."""
    frac = magnitude / (RA_BINS - 1)
    if op in ("shear_x", "shear_y"):
        return 0.3 * frac
    if op in ("translate_x", "translate_y"):
        return 150.0 / 331.0 * size * frac
    if op == "rotate":
        return 30.0 * frac
    if op in ("brightness", "color", "contrast", "sharpness"):
        return 0.9 * frac
    if op == "posterize":
        return float(8 - round(magnitude / ((RA_BINS - 1) / 4)))
    if op == "solarize":
        return 1.0 - frac  # threshold on [0, 1] images (torchvision: 255 → 0)
    return 0.0


def ra_apply(x: torch.Tensor, op: str, mag: float) -> torch.Tensor:
    """One RandAugment op on a float batch in [0, 1], as torchvision's _apply_op (nearest interpolation, fill 0)."""
    near, zero = TF.InterpolationMode.NEAREST, [0.0]
    if op == "shear_x":
        return TF.affine(x, angle=0.0, translate=[0, 0], scale=1.0, shear=[math.degrees(math.atan(mag)), 0.0],
                         interpolation=near, fill=zero, center=[0, 0])
    if op == "shear_y":
        return TF.affine(x, angle=0.0, translate=[0, 0], scale=1.0, shear=[0.0, math.degrees(math.atan(mag))],
                         interpolation=near, fill=zero, center=[0, 0])
    if op == "translate_x":
        return TF.affine(x, angle=0.0, translate=[int(mag), 0], scale=1.0, shear=[0.0, 0.0], interpolation=near,
                         fill=zero)
    if op == "translate_y":
        return TF.affine(x, angle=0.0, translate=[0, int(mag)], scale=1.0, shear=[0.0, 0.0], interpolation=near,
                         fill=zero)
    if op == "rotate":
        return TF.rotate(x, mag, interpolation=near, fill=zero)
    if op == "brightness":
        return TF.adjust_brightness(x, 1.0 + mag)
    if op == "color":
        return TF.adjust_saturation(x, 1.0 + mag)
    if op == "contrast":
        return TF.adjust_contrast(x, 1.0 + mag)
    if op == "sharpness":
        return TF.adjust_sharpness(x, 1.0 + mag)
    if op == "posterize":
        q = TF.posterize(x.mul(255).round_().clamp_(0, 255).to(torch.uint8), int(mag))
        return q.float().div_(255)
    if op == "solarize":
        return TF.solarize(x, mag)
    if op == "autocontrast":
        return TF.autocontrast(x)
    if op == "equalize":
        return TF.equalize(x)
    return x


def rand_augment(x: torch.Tensor, ops: torch.Tensor, negate: torch.Tensor, magnitude: int) -> torch.Tensor:
    """Per-example RandAugment on a float batch in [0, 1]. `ops` (num_ops, B) indexes RA_OPS and `negate`
    (num_ops, B) flips the sign of signed ops, so every image gets its own ops (both CPU tensors).

    Images sharing an op and sign are transformed together. The batch is sorted by (op, sign) on the CPU, so the
    device sees contiguous slices of known size and one index transfer per batch: boolean masks would make every
    group wait for the device (on MPS that was 10x slower than training itself).
    """
    n_ops, b = ops.shape
    signed = torch.tensor([op in RA_SIGNED for op in RA_OPS])
    codes, orders = [], []
    for layer in range(n_ops):
        code = 2 * ops[layer] + (negate[layer] & signed[ops[layer]]).long()
        order = torch.argsort(code, stable=True)
        inverse = torch.empty_like(order)
        inverse[order] = torch.arange(b)
        codes.append(code)
        orders += [order, inverse]
    index = torch.stack(orders).to(x.device)  # the one transfer
    size = x.shape[-1]
    for layer in range(n_ops):
        xs, pieces, start = x[index[2 * layer]], [], 0
        for c, n in enumerate(torch.bincount(codes[layer], minlength=2 * len(RA_OPS)).tolist()):
            if n:
                op = RA_OPS[c // 2]
                mag = ra_magnitude(op, magnitude, size)
                pieces.append(ra_apply(xs[start:start + n], op, -mag if c % 2 else mag))
                start += n
        x = torch.cat(pieces)[index[2 * layer + 1]]
    return x


def augment_kwargs(augment) -> dict:
    """GPUBatches keyword arguments from a train.augment config (crop, flip, optional randaugment)."""
    ra = augment.get("randaugment") if hasattr(augment, "get") else None
    return {"crop_padding": int(augment.crop_padding), "hflip": bool(augment.hflip),
            "randaugment": (int(ra.num_ops), int(ra.magnitude)) if ra else None}


class GPUBatches:
    """Iterate (x, y, i): normalized float images, labels (or None), and positions within the view."""

    def __init__(self, images: np.ndarray, labels: np.ndarray | None, batch_size: int,
                 device: torch.device | str, *, shuffle: bool, augment: bool, crop_padding: int = 4,
                 hflip: bool = True, seed: int = 0, drop_last: bool = False,
                 randaugment: tuple[int, int] | None = None):
        self.device = torch.device(device)
        self.x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(np.asarray(labels, dtype=np.int64)).to(self.device) if labels is not None else None
        self.batch_size, self.shuffle, self.augment = batch_size, shuffle, augment
        self.pad, self.hflip, self.drop_last = crop_padding, hflip, drop_last
        self.randaugment = randaugment  # (num_ops, magnitude), applied after crop and flip; None = off
        self.gen = torch.Generator().manual_seed(seed)
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    def __len__(self) -> int:
        n = len(self.x)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]]:
        n = len(self.x)
        order = torch.randperm(n, generator=self.gen) if self.shuffle else torch.arange(n)
        for start in range(0, n, self.batch_size):
            idx = order[start:start + self.batch_size]
            if self.drop_last and len(idx) < self.batch_size:
                break
            idx_d = idx.to(self.device)
            xb = self.x[idx_d].float().div_(255.0)
            if self.augment:
                b = len(idx)
                oy = torch.randint(0, 2 * self.pad + 1, (b,), generator=self.gen)
                ox = torch.randint(0, 2 * self.pad + 1, (b,), generator=self.gen)
                flip = (torch.rand(b, generator=self.gen) < 0.5) if self.hflip else torch.zeros(b, dtype=torch.bool)
                xb = random_crop_flip(xb, oy, ox, flip, self.pad)
                if self.randaugment:
                    n_ops, magnitude = self.randaugment
                    ops = torch.randint(0, len(RA_OPS), (n_ops, b), generator=self.gen)
                    negate = torch.rand(n_ops, b, generator=self.gen) < 0.5
                    xb = rand_augment(xb, ops, negate, magnitude)
            xb = (xb - self.mean) / self.std
            yield xb, (self.y[idx_d] if self.y is not None else None), idx_d

    def state_dict(self) -> dict:
        return {"gen": self.gen.get_state()}

    def load_state_dict(self, state: dict) -> None:
        self.gen.set_state(state["gen"])
