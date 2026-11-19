"""CLIP ViT-B/32 (OpenAI weights through open_clip) as a zero-shot classifier, for E5.

The classifier is the usual zero-shot one: h(x) = the L2-normalized image embedding (d = 512), and
the linear head has rows w_c = s · t_c, with t_c the normalized mean of the class's normalized text
embeddings over OpenAI's 80 ImageNet prompt templates and s the learned logit scale (100); the bias
is 0. So logits = h @ Wᵀ exactly as CLIP computes them, and the SRS decomposition applies unchanged
with h as the penultimate features.

E5 compresses the image tower only (weight-only PTQ, from scratch: `quantize_visual`); the head is
computed once from the dense text tower and shared by every compressed model, so prediction changes
come from the image features alone. The model name ends in -quickgelu because the OpenAI weights
were trained with QuickGELU (open_clip warns, and accuracy drops, without it).
"""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch import nn

from ctail.compress.quant import fake_quant_weight

ARCH = "ViT-B-32-quickgelu"
PRETRAINED = "openai"


def load_clip(device: str | torch.device = "cpu", pretrained: str | None = PRETRAINED):
    """(model, preprocess, tokenizer); `pretrained=None` builds random weights (tests, no download)."""
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(ARCH, pretrained=pretrained, device=device)
    return model.eval(), preprocess, open_clip.get_tokenizer(ARCH)


@torch.no_grad()
def zero_shot_head(model, tokenizer, classnames: list[str], templates, device: str | torch.device = "cpu",
                   batch_classes: int = 50) -> tuple[np.ndarray, np.ndarray]:
    """(W, b): W[c] = logit_scale · normalized mean of normalized prompt embeddings; b = 0."""
    rows = []
    for start in range(0, len(classnames), batch_classes):
        names = classnames[start:start + batch_classes]
        texts = [t(name) if callable(t) else t.format(name) for name in names for t in templates]
        emb = model.encode_text(tokenizer(texts).to(device)).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
        emb = emb.reshape(len(names), len(templates), -1).mean(dim=1)
        rows.append(emb / emb.norm(dim=-1, keepdim=True))
    W = torch.cat(rows) * model.logit_scale.exp().float()
    return W.cpu().numpy().astype(np.float64), np.zeros(W.shape[0])


@torch.no_grad()
def image_features(visual: nn.Module, images: torch.Tensor) -> torch.Tensor:
    """L2-normalized image embeddings (float32)."""
    h = visual(images).float()
    return h / h.norm(dim=-1, keepdim=True)


NOT_MATMUL = ("positional_embedding",)  # added to tokens, not multiplied: stays in float


def quantizable_weights(visual: nn.Module) -> list[tuple[str, torch.Tensor, bool]]:
    """(name, weight, transposed) for every matmul weight of the image tower.

    Every parameter with two or more dimensions except the positional embedding: the patch embedding (Conv2d),
    the attention projections (however the installed open_clip implements attention: a bare `in_proj_weight`
    in 3.x, other layouts in 4.x), the MLP layers and the final projection. Weights are (out, in, ...), so the
    first dimension is the output channel, except `proj`, applied as x @ proj, whose output channels are its
    columns (`transposed`). LayerNorms and the class embedding are 1-D and stay in float. Selecting by shape
    instead of module type keeps the result identical across open_clip versions (Nov 18: the module-type
    version missed all 12 attention input projections under open_clip 4.2.1).
    """
    out = []
    for name, w in visual.named_parameters():
        if w.dim() < 2 or name in NOT_MATMUL:
            continue
        out.append((name, w, name == "proj"))
    return out


@torch.no_grad()
def quantize_visual(visual: nn.Module, bits: int) -> nn.Module:
    """Copy of the image tower with every matmul weight fake-quantized per output channel (symmetric)."""
    q = copy.deepcopy(visual).eval()
    for _, w, transposed in quantizable_weights(q):
        w.copy_(fake_quant_weight(w.T, bits).T if transposed else fake_quant_weight(w, bits))
    return q


def weight_bytes(visual: nn.Module, bits: int | None) -> int:
    """Image-tower size if its quantizable weights were stored at `bits` (None = float32) and the rest in float32."""
    quant = {id(w) for _, w, _ in quantizable_weights(visual)}
    total = 0
    for p in visual.parameters():
        total += p.numel() * (bits / 8 if bits and id(p) in quant else 4)
    return int(total)


__all__ = ["ARCH", "PRETRAINED", "image_features", "load_clip", "quantizable_weights", "quantize_visual",
           "weight_bytes", "zero_shot_head"]
