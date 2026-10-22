"""Spectral diagnostics of compression (E5, and Fig. 1/3 support).

Following Bouguerra et al. (ICML 2026), compression is read off the dense model's penultimate
feature basis: per-rank energy, per-rank signal-to-quantization-noise ratio (SQNR), and accuracy
when classifying from one rank band only.
"""

from __future__ import annotations

import numpy as np

from ctail.compress.subspace import band_features, head_logits
from ctail.scores.srs import SpectralBasis


def rank_energy(features: np.ndarray, basis: SpectralBasis) -> np.ndarray:
    """Mean squared projection of (h − μ) on each dense eigenvector (length d)."""
    proj = (np.asarray(features, dtype=np.float64) - basis.mean) @ basis.eigvecs
    return np.mean(proj ** 2, axis=0)


def rank_sqnr(dense_features: np.ndarray, comp_features: np.ndarray, basis: SpectralBasis) -> np.ndarray:
    """SQNR_r = 10·log10(E[(u_rᵀ(h − μ))²] / E[(u_rᵀ(h̃ − h))²]) in dB, per dense eigenvector."""
    signal = rank_energy(dense_features, basis)
    err = (np.asarray(comp_features, dtype=np.float64) - np.asarray(dense_features, dtype=np.float64)) @ basis.eigvecs
    noise = np.mean(err ** 2, axis=0)
    return 10.0 * np.log10(np.maximum(signal, 1e-30) / np.maximum(noise, 1e-30))


def band_accuracy(features: np.ndarray, weight: np.ndarray, bias: np.ndarray, basis: SpectralBasis,
                  labels: np.ndarray, bands: list[tuple[int, int]]) -> dict[str, float]:
    """Top-1 when the features keep only eigen-directions [lo, hi) (plus the mean)."""
    y = np.asarray(labels)
    return {f"band_{lo}_{hi}": float(np.mean(head_logits(band_features(features, basis, lo, hi), weight, bias).argmax(1) == y))
            for lo, hi in bands}


__all__ = ["band_accuracy", "rank_energy", "rank_sqnr"]
