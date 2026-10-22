"""Device-resident CIFAR batches with seeded on-device augmentation.

A whole split is about 140 MB as uint8, so it lives on the device. Random-crop (zero padding)
and horizontal flip run there too, which keeps the 2–4 CPU workers on Kaggle out of the
critical path. All randomness (shuffle order, crop offsets, flips) comes from one CPU
`torch.Generator`. The batch stream is therefore identical on CUDA, MPS and CPU, and it
resumes exactly from `state_dict()`.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
import torch.nn.functional as F

from ctail.data.cifar100 import MEAN, STD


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


class GPUBatches:
    """Iterate (x, y, i): normalized float images, labels (or None), and positions within the view."""

    def __init__(self, images: np.ndarray, labels: np.ndarray | None, batch_size: int,
                 device: torch.device | str, *, shuffle: bool, augment: bool, crop_padding: int = 4,
                 hflip: bool = True, seed: int = 0, drop_last: bool = False):
        self.device = torch.device(device)
        self.x = torch.from_numpy(np.ascontiguousarray(images)).to(self.device).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(np.asarray(labels, dtype=np.int64)).to(self.device) if labels is not None else None
        self.batch_size, self.shuffle, self.augment = batch_size, shuffle, augment
        self.pad, self.hflip, self.drop_last = crop_padding, hflip, drop_last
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
            xb = (xb - self.mean) / self.std
            yield xb, (self.y[idx_d] if self.y is not None else None), idx_d

    def state_dict(self) -> dict:
        return {"gen": self.gen.get_state()}

    def load_state_dict(self, state: dict) -> None:
        self.gen.set_state(state["gen"])
