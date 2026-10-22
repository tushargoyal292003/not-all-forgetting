"""Feature-subspace interventions at the penultimate layer (E3) and rank-band probes (E5).

The classifier head is linear, so every intervention here runs from saved features:
logits' = W h' + b. Nothing touches the network weights.

- `project_features(..., keep="head")`: pure causal control, removes the P_T component.
- `subspace_noise`: Gaussian noise confined to P_T or P_H at a matched total norm.
- `band_features`: keep only eigen-directions [lo, hi), the rank-band reconstruction used by
  Bouguerra et al. (ICML 2026) to show that quantization damps high-rank components.
"""

from __future__ import annotations

import numpy as np

from ctail.scores.srs import SpectralBasis


def _subspace(basis: SpectralBasis, which: str) -> np.ndarray:
    if which == "head":
        return basis.head
    if which == "tail":
        return basis.tail
    raise ValueError(f"subspace must be 'head' or 'tail', got {which!r}")


def project_features(features: np.ndarray, basis: SpectralBasis, keep: str = "head") -> np.ndarray:
    """h' = μ + P_S (h − μ) for S = head or tail."""
    s = _subspace(basis, keep)
    centered = np.asarray(features, dtype=np.float64) - basis.mean
    return basis.mean + (centered @ s) @ s.T


def band_features(features: np.ndarray, basis: SpectralBasis, lo: int, hi: int) -> np.ndarray:
    """h' = μ + U[:, lo:hi] U[:, lo:hi]ᵀ (h − μ)."""
    u = basis.eigvecs[:, lo:hi]
    centered = np.asarray(features, dtype=np.float64) - basis.mean
    return basis.mean + (centered @ u) @ u.T


def subspace_noise(features: np.ndarray, basis: SpectralBasis, which: str, noise_norm: float | np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Add Gaussian noise confined to one subspace, rescaled to ‖ε‖ = noise_norm per example.

    Matching the norm across "head" and "tail" calls is what makes the E3 comparison fair;
    pass e.g. `0.5 * np.linalg.norm(h - mu, axis=1)` for a relative scale.
    """
    h = np.asarray(features, dtype=np.float64)
    s = _subspace(basis, which)
    eps = rng.standard_normal((len(h), s.shape[1])) @ s.T
    target = np.broadcast_to(np.asarray(noise_norm, dtype=np.float64), (len(h),))
    scale = target / np.maximum(np.linalg.norm(eps, axis=1), 1e-12)
    return h + eps * scale[:, None]


def head_logits(features: np.ndarray, weight: np.ndarray, bias: np.ndarray) -> np.ndarray:
    return np.asarray(features, dtype=np.float64) @ np.asarray(weight, dtype=np.float64).T + np.asarray(bias, dtype=np.float64)


__all__ = ["band_features", "head_logits", "project_features", "subspace_noise"]
