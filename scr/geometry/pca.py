"""
Compute the PCA projection for residual-stream states.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class PCAProjection:
    """
    Stores the result of a PCA projection fit on a single data matrix.
    """

    mean: np.ndarray
    V: np.ndarray
    S: np.ndarray
    explained_variance: np.ndarray
    explained_variance_ratio: np.ndarray
    n_samples: int
    n_components: int

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Project the data into the PCA space.
        """
        X = np.asarray(X, dtype=np.float64)
        return (X - self.mean) @ self.V

    def d95(self) -> int:
        """
        Number of principal components required to explain >= 95% of variance.
        Corresponds to d_{95,C}(l) in the methodology.
        """
        cumvar = np.cumsum(self.explained_variance_ratio)
        above = np.searchsorted(cumvar, 0.95)
        return int(above) + 1


def fit_pca(X: np.ndarray, sv_threshold: float = 1e-10) -> tuple[PCAProjection, np.ndarray]:
    """
    Fit a lossless PCA projection on X and return the projected coordinates.

    Parameters
    ----------
    X : Raw residual-stream states
    sv_threshold : Singular values below this threshold are treated as zero

    Returns
    -------
    proj : projection object.
    X_proj : Projected coordinates: U @ S.
    """
    X = np.asarray(X, dtype=np.float64)
    N, d = X.shape

    mean = X.mean(axis=0)
    Xc = X - mean

    # Thin 
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    keep = S > sv_threshold
    U = U[:, keep]
    S = S[keep]
    Vt = Vt[keep, :]
    V = Vt.T  # (d, r)

    r = int(keep.sum())

    explained_variance = (S ** 2) / max(N - 1, 1)
    total_variance = explained_variance.sum()
    explained_variance_ratio = (
        explained_variance / total_variance if total_variance > 0 else explained_variance
    )

    proj = PCAProjection(
        mean=mean,
        V=V,
        S=S,
        explained_variance=explained_variance,
        explained_variance_ratio=explained_variance_ratio,
        n_samples=N,
        n_components=r,
    )
    X_proj = U * S

    return proj, X_proj


def compute_projected_covariance(X_proj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute the sample covariance matrix of projected states and its eigendecomposition.

    Returns
    -------
    cov : Sample covariance matrix.
    eigvals : Eigenvalues in ascending order
    """
    N = X_proj.shape[0]
    Xc = X_proj - X_proj.mean(axis=0)
    cov = (Xc.T @ Xc) / max(N - 1, 1)
    eigvals, _ = np.linalg.eigh(cov)

    eigvals = eigvals[::-1]
    return cov, eigvals
