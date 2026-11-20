"""Small vision transformer for 32×32 images, trained from scratch: the paper's second architecture.

Shape (defaults): patch 4 (so 8×8 = 64 patch tokens plus a class token), depth 6, width 256, 4 heads, MLP
ratio 2, which is ViT-Lite-6/4 of Hassani et al. (2021), about 3.2M parameters. Pre-norm blocks, learned
positional embedding, GELU, no dropout or stochastic depth (memorization of the noisy labels must happen for
H1 and H5 to be testable), and no BatchNorm anywhere: LayerNorm has no running statistics, so the BatchNorm
re-estimation step of the mechanism controls is a no-op here.

Interface shared with `ResNet18CIFAR`, which the compressors and the dumps rely on:
- every matmul weight is an `nn.Conv2d` (the patch embedding, the "stem") or an `nn.Linear` (attention qkv and
  output projections, the MLP layers, the head), so quantization, global pruning and SVD truncation apply
  unchanged; the positional embedding and the class token are not matmul weights and stay in float;
- `forward_features` returns the penultimate features h(x) (the final LayerNorm of the class token, d = 256)
  and `fc` is the linear head (W, b), so logits = W h + b exactly as SRS assumes;
- each MLP is a module with `fc1`/`fc2` Linear children, which structured pruning uses (hidden units by L1
  norm, in place of conv channels; `ctail.compress.prune.mlp_unit_l1_masks`).

The attention is written without unpacking tensor shapes, so the model also traces with torch.fx.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


class Attention(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        if dim % heads:
            raise ValueError(f"width {dim} is not divisible by {heads} heads")
        self.heads, self.head_dim = heads, dim // heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        qkv = self.qkv(x).unflatten(-1, (3, self.heads, self.head_dim)).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(qkv[0], qkv[1], qkv[2])  # (B, heads, tokens, head_dim)
        return self.proj(out.transpose(1, 2).flatten(2))


class Mlp(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = Mlp(dim, int(dim * mlp_ratio))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class ViTSmall(nn.Module):
    def __init__(self, num_classes: int = 100, image_size: int = 32, patch: int = 4, dim: int = 256,
                 depth: int = 6, heads: int = 4, mlp_ratio: float = 2.0):
        super().__init__()
        if image_size % patch:
            raise ValueError(f"image size {image_size} is not divisible by patch {patch}")
        tokens = (image_size // patch) ** 2
        self.patch_embed = nn.Conv2d(3, dim, patch, patch)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, tokens + 1, dim))
        self.blocks = nn.Sequential(*[Block(dim, heads, mlp_ratio) for _ in range(depth)])
        self.norm = nn.LayerNorm(dim)
        self.fc = nn.Linear(dim, num_classes)
        self._init_weights()

    @torch.no_grad()
    def _init_weights(self) -> None:
        nn.init.trunc_normal_(self.pos_embed, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = self.patch_embed(x).flatten(2).transpose(1, 2)  # (B, tokens, dim)
        x = torch.cat([self.cls_token.expand(x.shape[0], -1, -1), x], dim=1) + self.pos_embed
        return self.norm(self.blocks(x))[:, 0]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.forward_features(x))

    def no_weight_decay(self) -> set[str]:
        """Parameter names AdamW leaves undecayed (besides every 1-D parameter): the embeddings."""
        return {"cls_token", "pos_embed"}


__all__ = ["Attention", "Block", "Mlp", "ViTSmall"]
