"""Spectral Reliance Score (SRS): how much of the dense margin rides on low-variance feature directions.

Definitions follow the project brief ("Definitions"). Train features h have mean μ and covariance
Σ = U Λ Uᵀ, eigenvalues descending. The head subspace is spanned by the first k eigenvectors,
where k is the smallest count reaching cumulative explained variance τ; the tail is the rest.
For the dense prediction ŷ and runner-up c, the margin splits exactly:

    m   = (w_ŷ − w_c)ᵀ h + (b_ŷ − b_c) = m_0 + m_H + m_T
    m_0 = (w_ŷ − w_c)ᵀ μ + (b_ŷ − b_c)
    m_H = (w_ŷ − w_c)ᵀ P_H (h − μ)
    m_T = (w_ŷ − w_c)ᵀ P_T (h − μ)

    SRS = m_T / |m|

Everything is computed once from the dense model, before any compression, in float64.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

_EPS = 1e-12


@dataclass(frozen=True)
class SpectralBasis:
    mean: np.ndarray      # (d,) train-feature mean μ
    eigvecs: np.ndarray   # (d, d) columns sorted by descending eigenvalue
    eigvals: np.ndarray   # (d,) descending, clipped at 0
    k: int                # head dimension

    @property
    def head(self) -> np.ndarray:
        return self.eigvecs[:, : self.k]

    @property
    def tail(self) -> np.ndarray:
        return self.eigvecs[:, self.k :]

    @property
    def explained(self) -> np.ndarray:
        """Cumulative explained-variance ratio after 1..d components."""
        return np.cumsum(self.eigvals) / max(self.eigvals.sum(), _EPS)

    def with_tau(self, tau: float) -> SpectralBasis:
        """Same eigendecomposition, different head/tail cut (for the τ ablation)."""
        return SpectralBasis(self.mean, self.eigvecs, self.eigvals, head_dim(self.eigvals, tau))


def head_dim(eigvals: np.ndarray, tau: float) -> int:
    """Smallest k whose cumulative explained variance reaches τ."""
    if not 0.0 < tau <= 1.0:
        raise ValueError(f"tau must be in (0, 1], got {tau}")
    ratio = np.cumsum(eigvals) / max(float(np.sum(eigvals)), _EPS)
    return int(min(np.searchsorted(ratio, tau - 1e-12) + 1, len(eigvals)))


def fit_basis(train_features: np.ndarray, tau: float = 0.95) -> SpectralBasis:
    """Eigendecompose the train-feature covariance (unbiased, centered)."""
    x = np.asarray(train_features, dtype=np.float64)
    mean = x.mean(axis=0)
    centered = x - mean
    cov = centered.T @ centered / max(len(x) - 1, 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvals = np.clip(eigvals[order], 0.0, None)
    return SpectralBasis(mean, eigvecs[:, order], eigvals, head_dim(eigvals, tau))


@dataclass(frozen=True)
class MarginParts:
    pred: np.ndarray       # ŷ, dense argmax
    runner_up: np.ndarray  # c, dense second-highest class
    m: np.ndarray          # full margin (≥ 0 when ŷ, c are the dense top-2)
    m0: np.ndarray
    mH: np.ndarray
    mT: np.ndarray

    @property
    def srs(self) -> np.ndarray:
        return self.mT / np.maximum(np.abs(self.m), _EPS)

    @property
    def head_share(self) -> np.ndarray:
        return self.mH / np.maximum(np.abs(self.m), _EPS)


def top2_classes(logits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(-np.asarray(logits), axis=1, kind="stable")
    return order[:, 0], order[:, 1]


def margin_decomposition(features: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                         basis: SpectralBasis, pred: np.ndarray | None = None,
                         runner_up: np.ndarray | None = None) -> MarginParts:
    """Split the dense margin into mean, head and tail terms.

    `features` are penultimate features (N, d); `weight` is the head (C, d), `bias` (C,).
    By default ŷ and c are the dense top-2 classes; pass them to decompose another pair
    (e.g. observed label vs. best other class on training data).
    """
    h = np.asarray(features, dtype=np.float64)
    W = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    if pred is None or runner_up is None:
        top1, top2 = top2_classes(h @ W.T + b)
        pred = top1 if pred is None else pred
        runner_up = top2 if runner_up is None else runner_up
    dw = W[pred] - W[runner_up]                      # (N, d)
    db = b[pred] - b[runner_up]
    centered = h - basis.mean
    m_head = np.einsum("nk,nk->n", dw @ basis.head, centered @ basis.head)
    m_tail = np.einsum("nk,nk->n", dw @ basis.tail, centered @ basis.tail)
    m0 = dw @ basis.mean + db
    m = np.einsum("nd,nd->n", dw, h) + db
    return MarginParts(np.asarray(pred), np.asarray(runner_up), m, m0, m_head, m_tail)


def spectral_reliance(features: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                      basis: SpectralBasis) -> np.ndarray:
    """SRS(x) = m_T(x) / |m(x)| for the dense top-2 pair."""
    return margin_decomposition(features, weight, bias, basis).srs


def counterfactual_tail_flip(features: np.ndarray, weight: np.ndarray, bias: np.ndarray,
                             basis: SpectralBasis) -> np.ndarray:
    """SRS variant: does removing the P_T component change the dense argmax?"""
    from ctail.compress.subspace import project_features

    W = np.asarray(weight, dtype=np.float64)
    b = np.asarray(bias, dtype=np.float64)
    h = np.asarray(features, dtype=np.float64)
    full = (h @ W.T + b).argmax(axis=1)
    head_only = (project_features(h, basis, keep="head") @ W.T + b).argmax(axis=1)
    return full != head_only


__all__ = [
    "MarginParts", "SpectralBasis", "counterfactual_tail_flip", "fit_basis", "head_dim",
    "margin_decomposition", "spectral_reliance", "top2_classes",
]
