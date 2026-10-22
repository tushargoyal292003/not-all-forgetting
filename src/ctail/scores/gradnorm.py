"""Per-example gradient norms (the baseline from Tran et al., NeurIPS 2022).

`last_layer_grad_norm` is closed-form from saved logits and features, so it fits the
"analyses read logits from disk" rule. `per_example_grad_norm` covers all parameters with
torch.func and needs the model.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
from scipy.special import softmax


def last_layer_grad_norm(logits: np.ndarray, features: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """‖∂CE/∂(W, b)‖ = ‖p − e_y‖·√(‖h‖² + 1) for a linear head z = Wh + b."""
    p = softmax(np.asarray(logits, dtype=np.float64), axis=1)
    p[np.arange(len(p)), labels] -= 1.0
    h2 = np.sum(np.asarray(features, dtype=np.float64) ** 2, axis=1)
    return np.linalg.norm(p, axis=1) * np.sqrt(h2 + 1.0)


def per_example_grad_norm(model: torch.nn.Module, inputs: torch.Tensor, labels: torch.Tensor,
                          batch_size: int = 128, device: str | torch.device = "cpu") -> np.ndarray:
    """Full-parameter ‖∂CE/∂θ‖ per example. The model is put in eval mode (BatchNorm uses running stats)."""
    from torch.func import functional_call, grad, vmap

    model = model.to(device).eval()
    params = {k: v.detach() for k, v in model.named_parameters()}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def loss(p, b, x, y):
        out = functional_call(model, (p, b), (x.unsqueeze(0),))
        return F.cross_entropy(out, y.unsqueeze(0))

    per_example = vmap(grad(loss), in_dims=(None, None, 0, 0))
    norms = []
    for start in range(0, len(inputs), batch_size):
        x = inputs[start : start + batch_size].to(device)
        y = labels[start : start + batch_size].to(device)
        g = per_example(params, buffers, x, y)
        sq = sum(t.flatten(1).pow(2).sum(1) for t in g.values())
        norms.append(sq.sqrt().cpu())
    return torch.cat(norms).double().numpy()


__all__ = ["last_layer_grad_norm", "per_example_grad_norm"]
