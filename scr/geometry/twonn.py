"""
TwoNN intrinsic dimensionality estimator with Fisher z-transformation confidence intervals.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.neighbors import NearestNeighbors


@dataclass
class TwoNNResult:
    """
    Result of a single TwoNN intrinsic dimensionality estimate.
    """

    id_estimate: float
    ci_lower: float
    ci_upper: float
    n_valid: int
    n_total: int
    frac_valid: float

    def is_reliable(self, min_frac_valid: float = 0.95, min_n_valid: int = 10) -> bool:
        """
        Returns True if the estimate is based on enough valid points.
        """
        return self.frac_valid >= min_frac_valid and self.n_valid >= min_n_valid


def twonn_from_distances(
    r1: np.ndarray,
    r2: np.ndarray,
    eps: float = 1e-12,
    z_alpha: float = 1.96,
) -> TwoNNResult:
    """
    Compute the TwoNN intrinsic dimensionality estimate and 95% CI from
    pre-computed nearest-neighbour distances.

    Parameters
    ----------
    r1 : the distances of the first nearest neighbour for each point.
    r2 : the distances of the second nearest neighbour for each point.
    eps : Floor applied to distances before computing mu to avoid division by zero.
    z_alpha : Z-score for the confidence interval. We now use 1.96, gives 95% CI.

    Returns
    -------
    TwoNNResult
    """
    r1 = np.asarray(r1, dtype=np.float64)
    r2 = np.asarray(r2, dtype=np.float64)

    r1 = np.maximum(r1, eps)
    r2 = np.maximum(r2, eps)

    mu = r2 / r1
    n_total = len(mu)

    valid = np.isfinite(mu) & (mu > 1.0 + 1e-8)
    mu_valid = mu[valid]
    n_valid = int(valid.sum())
    frac_valid = n_valid / n_total if n_total > 0 else 0.0

    if n_valid < 10:
        nan = float("nan")
        return TwoNNResult(
            id_estimate=nan,
            ci_lower=nan,
            ci_upper=nan,
            n_valid=n_valid,
            n_total=n_total,
            frac_valid=frac_valid,
        )

    log_mu = np.log(mu_valid)
    id_hat = n_valid / log_mu.sum()

    # Fisher z CI via delta method on log(ID_hat)
    half_width = z_alpha / np.sqrt(n_valid)
    ci_lower = id_hat * np.exp(-half_width)
    ci_upper = id_hat * np.exp(+half_width)

    return TwoNNResult(
        id_estimate=float(id_hat),
        ci_lower=float(ci_lower),
        ci_upper=float(ci_upper),
        n_valid=n_valid,
        n_total=n_total,
        frac_valid=frac_valid,
    )


def compute_knn_distances(
    X: np.ndarray,
    metric: str = "euclidean",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute first and second nearest-neighbour distances for all points in X.

    Returns
    -------
    r1
    r2
    indices : Indices of the two nearest neighbours for each point.
    """
    nn = NearestNeighbors(n_neighbors=3, metric=metric)
    nn.fit(X)
    distances, indices = nn.kneighbors(X)

    r1 = distances[:, 1]
    r2 = distances[:, 2]
    indices = indices[:, 1:]

    return r1, r2, indices


def twonn_from_points(
    X: np.ndarray,
    metric: str = "euclidean",
    eps: float = 1e-12,
    z_alpha: float = 1.96,
) -> TwoNNResult:
    """
    Compute KNN distances and TwoNN estimate in one call.

    Parameters
    ----------
    X : Projected residual-stream states.
    metric : Distance metric passed to compute_knn_distances.
    eps : Passed to twonn_from_distances.
    z_alpha : Passed to twonn_from_distances.

    Returns
    -------
    TwoNNResult
    """
    r1, r2, _ = compute_knn_distances(X, metric=metric)
    return twonn_from_distances(r1, r2, eps=eps, z_alpha=z_alpha)


def ci_nonoverlapping(result_a: TwoNNResult, result_b: TwoNNResult) -> bool:
    """
    To see if the confidence intervals of two TwoNNResults overlap.
    """
    if any(
        np.isnan(v)
        for v in [result_a.ci_lower, result_a.ci_upper,
                  result_b.ci_lower, result_b.ci_upper]
    ):
        return False
    return result_a.ci_lower > result_b.ci_upper or result_b.ci_lower > result_a.ci_upper