"""
Global covariance-spectrum diagnostics for residual-stream states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CovarianceSpectrum:
    """
    participation_ratio : PR = (sum lambda)^2 / sum(lambda^2). Range: [1, r].
    effective_rank : erank = exp(entropy of normalised eigenvalue spectrum). Range: [1, r].
    d95 : Number of components explaining >= 95% of variance.
    n_components : Total number of eigenvalues (r = rank of projected space).
    eigenvalues : Eigenvalues in descending order.
    """

    participation_ratio: float
    effective_rank: float
    d95: int
    n_components: int
    eigenvalues: np.ndarray


def covariance_spectrum(eigvals: np.ndarray, variance_threshold: float = 0.95) -> CovarianceSpectrum:
    """
    Compute covariance-spectrum diagnostics from eigenvalues.
    """
    eigvals = np.asarray(eigvals, dtype=np.float64)
    if np.any(eigvals <= 0):
        raise ValueError(
            "All eigenvalues must be strictly positive. "
            "Ensure eigvals come from PCA-projected states."
        )

    # Sort descending
    eigvals = np.sort(eigvals)[::-1]
    r = len(eigvals)

    total = eigvals.sum()

    # Participation ratio
    pr = total ** 2 / (eigvals ** 2).sum()

    # Effective rank
    p = eigvals / total

    entropy = -np.sum(p * np.log(np.maximum(p, 1e-300)))
    erank = float(np.exp(entropy))

    # d95
    cumvar = np.cumsum(eigvals) / total
    above = np.searchsorted(cumvar, variance_threshold)
    d95 = int(above) + 1

    return CovarianceSpectrum(
        participation_ratio=float(pr),
        effective_rank=erank,
        d95=d95,
        n_components=r,
        eigenvalues=eigvals,
    )


def whitening_matrix(eigvals: np.ndarray, eigvecs: np.ndarray) -> np.ndarray:
    """
    Compute the whitening matrix W = V @ diag(1/sqrt(lambda)) @ V^T for use in the whitened Euclidean distance metric.
    """
    eigvals = np.asarray(eigvals, dtype=np.float64)
    eigvecs = np.asarray(eigvecs, dtype=np.float64)

    if np.any(eigvals <= 0):
        raise ValueError(
            "All eigenvalues must be strictly positive for whitening. "
        )

    scale = 1.0 / np.sqrt(eigvals)
    W = eigvecs @ np.diag(scale) @ eigvecs.T
    return W


def apply_whitening(X_proj: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Apply whitening transform to projected states.
    """
    return X_proj @ W.T