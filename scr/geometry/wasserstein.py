"""
Sliced Wasserstein distance between residual-stream state distributions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SlicedWassersteinResult:
    """
    Result of a sliced Wasserstein distance computation.
    """

    sw2: float
    sw2_squared: float
    n_projections: int


def sliced_wasserstein(
    X: np.ndarray,
    Y: np.ndarray,
    n_projections: int = 500,
    rng: np.random.Generator | None = None,
) -> SlicedWassersteinResult:
    """
    Compute the sliced Wasserstein-2 distance between two point clouds.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    X = np.asarray(X, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)

    N, r = X.shape
    M = Y.shape[0]

    if Y.shape[1] != r:
        raise ValueError(
            f"X and Y must have the same number of features. "
            f"Got X: {X.shape}, Y: {Y.shape}."
        )

    # Draw M random unit vectors on S^{r-1}
    directions = rng.standard_normal((n_projections, r))
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / norms

    # the project both point clouds
    X_proj = directions @ X.T
    Y_proj = directions @ Y.T

    # Sort
    X_sorted = np.sort(X_proj, axis=1)  # (n_projections, N)
    Y_sorted = np.sort(Y_proj, axis=1)  # (n_projections, M)

    # the 1D W2^2 per projection
    if N == M:
        w2_sq_per_proj = np.mean((X_sorted - Y_sorted) ** 2, axis=1)
    else:
        q_x = (np.arange(N) + 0.5) / N
        q_y = (np.arange(M) + 0.5) / M

        if N > M:
            Y_interp = np.array([
                np.interp(q_x, q_y, Y_sorted[k]) for k in range(n_projections)
            ])
            w2_sq_per_proj = np.mean((X_sorted - Y_interp) ** 2, axis=1)
        else:
            X_interp = np.array([
                np.interp(q_y, q_x, X_sorted[k]) for k in range(n_projections)
            ])
            w2_sq_per_proj = np.mean((X_interp - Y_sorted) ** 2, axis=1)

    sw2_sq = float(w2_sq_per_proj.mean())
    sw2 = float(np.sqrt(max(sw2_sq, 0.0)))

    return SlicedWassersteinResult(
        sw2=sw2,
        sw2_squared=sw2_sq,
        n_projections=n_projections,
    )


def sliced_wasserstein_profile(
    store,
    condition_a: str,
    condition_b: str,
    projections_by_layer: dict[int, np.ndarray],
    n_projections: int = 500,
    rng: np.random.Generator | None = None,
) -> dict[int, SlicedWassersteinResult]:
    """
    Compute sliced Wasserstein distance between two conditions across all layers, using pre-computed PCA projections.
    """
    if rng is None:
        rng = np.random.default_rng(0)

    results = {}
    for layer, cond_dict in sorted(projections_by_layer.items()):
        if condition_a not in cond_dict or condition_b not in cond_dict:
            continue
        X = cond_dict[condition_a]
        Y = cond_dict[condition_b]
        results[layer] = sliced_wasserstein(X, Y, n_projections=n_projections, rng=rng)

    return results