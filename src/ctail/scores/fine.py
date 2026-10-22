"""FINE alignment score (Kim et al., NeurIPS 2021): a per-sample spectral noisy-label detector.

For each observed class k, Σ_k = Σ_{i: ỹ_i = k} z_i z_iᵀ (uncentered, unnormalized penultimate
features, Algorithm 1). With u_k the principal eigenvector, f_i = ⟨u_{ỹ_i}, z_i⟩². Low
alignment flags a likely mislabeled example, so −f is the baseline for predicting beneficial
flips (un-memorization). FINE's per-class GMM selection step is not needed for ranking.
"""

from __future__ import annotations

import numpy as np


def class_principal_directions(features: np.ndarray, labels: np.ndarray, num_classes: int) -> np.ndarray:
    """(C, d) principal eigenvector of each class's gram matrix (zero rows for empty classes)."""
    z = np.asarray(features, dtype=np.float64)
    dirs = np.zeros((num_classes, z.shape[1]))
    for k in range(num_classes):
        zk = z[labels == k]
        if len(zk) == 0:
            continue
        eigvals, eigvecs = np.linalg.eigh(zk.T @ zk)
        u = eigvecs[:, np.argmax(eigvals)]
        dirs[k] = u if u @ zk.sum(axis=0) >= 0 else -u  # sign is irrelevant to f; fixed for reproducibility
    return dirs


def fine_alignment(features: np.ndarray, labels: np.ndarray, num_classes: int,
                   directions: np.ndarray | None = None) -> np.ndarray:
    """f_i = ⟨u_{ỹ_i}, z_i⟩². Pass `directions` fitted on train to score another split."""
    z = np.asarray(features, dtype=np.float64)
    if directions is None:
        directions = class_principal_directions(z, labels, num_classes)
    return np.einsum("nd,nd->n", z, directions[labels]) ** 2


__all__ = ["class_principal_directions", "fine_alignment"]
