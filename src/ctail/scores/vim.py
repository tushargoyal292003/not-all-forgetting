"""Tail-subspace residual scores: the plain residual norm and ViM (Wang et al., CVPR 2022).

ViM's residual is the closest prior per-sample quantity to SRS's tail term, so E4 compares
against it with the *same* subspace: `tail_residual_norm` uses the SRS basis (centered at μ,
cut at τ), which isolates "signed projection on the margin direction" (SRS) from "unsigned
residual size" (this). `vim_score` follows the paper: offset o = −(Wᵀ)⁺b, uncentered XᵀX,
residual beyond the first D eigenvectors, α = Σ max-logit / Σ residual on train,
score = α‖x^{P⊥}‖ − logsumexp(logits) (Eq. 8; monotone in the ViM probability).
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from ctail.scores.srs import SpectralBasis


def tail_residual_norm(features: np.ndarray, basis: SpectralBasis) -> np.ndarray:
    """‖P_T (h − μ)‖ in the SRS basis."""
    centered = np.asarray(features, dtype=np.float64) - basis.mean
    return np.linalg.norm(centered @ basis.tail, axis=1)


class ViM:
    """Fit on train features/logits, score any split. Higher score = more atypical."""

    def __init__(self, weight: np.ndarray, bias: np.ndarray, dim: int):
        self.W = np.asarray(weight, dtype=np.float64)
        self.b = np.asarray(bias, dtype=np.float64)
        self.dim = int(dim)
        self.origin = -np.linalg.pinv(self.W) @ self.b  # (d,)

    def fit(self, train_features: np.ndarray) -> ViM:
        x = np.asarray(train_features, dtype=np.float64) - self.origin
        eigvals, eigvecs = np.linalg.eigh(x.T @ x)
        order = np.argsort(eigvals)[::-1]
        self.residual_basis = eigvecs[:, order][:, self.dim :]
        logits = np.asarray(train_features, dtype=np.float64) @ self.W.T + self.b
        self.alpha = logits.max(axis=1).sum() / max(self.residual(train_features).sum(), 1e-12)
        return self

    def residual(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float64) - self.origin
        return np.linalg.norm(x @ self.residual_basis, axis=1)

    def score(self, features: np.ndarray) -> np.ndarray:
        logits = np.asarray(features, dtype=np.float64) @ self.W.T + self.b
        return self.alpha * self.residual(features) - logsumexp(logits, axis=1)


__all__ = ["ViM", "tail_residual_norm"]
