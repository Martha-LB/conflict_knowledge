"""
stages/stage3.py

Stage 3: What the relationship between ID and the Final Answer?

Outputs
-------------------------------------
trajectory_coupling.csv
rho_curves.csv : rho_abs, rho_sgn + CIs per layer
dirichlet_energy.csv : normalised Dirichlet energy per condition x layer x k
dirichlet_stability.json
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats
from sklearn.neighbors import NearestNeighbors
import dcor

from geometry.pca import fit_pca


# Main entry point

def run_stage3(store, config: dict, outdir: Path) -> dict:
    """
    Run Stage 3 analysis.

    Parameters
    ----------
    store : ActivationStore
    config : dict
    outdir : Path

    Returns
    -------
    dict
        Summary including rho_abs profile and Dirichlet stability verdict.
    """
    cfg1         = config.get("stage1", {})
    sv_threshold = float(cfg1.get("sv_threshold", 1e-10))
    z_alpha      = float(cfg1.get("z_alpha", 1.96))

    cfg3             = config.get("stage3", {})
    k_values         = cfg3.get("k_dirichlet", [5, 10, 20, 50])
    spearman_thresh  = float(cfg3.get("spearman_stability_threshold", 0.9))

    cond_P     = config["conditions"]["parametric"]
    cond_K     = config["conditions"]["counter"]
    ans_mem    = config["answers"]["memory_answer"]
    ans_ctr    = config["answers"]["counter_answer"]
    conditions = store.conditions

    stage_dir = outdir / "stage3"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # Paired margins: Delta_m_i = m_{P,i} - m_{K,i}
    # m_{C,i} = logit(counter_answer) - logit(memory_answer)
    margins_P, margins_K = store.get_paired_margins(cond_P, cond_K, ans_mem, ans_ctr)
    delta_m = margins_P - margins_K   # shape (N_paired,)
    abs_delta_m = np.abs(delta_m)

    print(f"Paired samples: {len(delta_m)}")
    print(f"Delta_m: mean={delta_m.mean():.3f}  std={delta_m.std():.3f}")

    # 1. Trajectory--preference coupling: D_{P,K} and rho per layer
    print("\n=== Stage 3: Trajectory--preference coupling ===")

    coupling_rows = []
    rho_rows      = []

    for layer in range(store.num_layers):

        # Pooled PCA: project P and K into a shared subspace
        Xa_raw, Xb_raw = store.get_paired_layers(cond_P, cond_K, layer=layer)
        X_pool = np.concatenate([Xa_raw, Xb_raw], axis=0)
        proj_pool, _ = fit_pca(X_pool, sv_threshold=sv_threshold)

        if proj_pool.n_components == 0:
            print(f"  layer {layer:2d}: pooled PCA n_components=0, skipping.")
            continue

        Xa_proj = proj_pool.transform(Xa_raw)
        Xb_proj = proj_pool.transform(Xb_raw)

        D = np.linalg.norm(Xa_proj - Xb_proj, axis=1)

        if layer % 4 == 0:
            for i in range(len(D)):
                coupling_rows.append({
                    "layer":       layer,
                    "example_idx": i,
                    "D_PK":        D[i],
                    "delta_m":     delta_m[i],
                    "abs_delta_m": abs_delta_m[i],
                })

        # Pearson correlations with CI
        rho_abs, ci_abs_lo, ci_abs_hi = _pearson_with_ci(D, abs_delta_m, z_alpha)
        rho_sgn, ci_sgn_lo, ci_sgn_hi = _pearson_with_ci(D, delta_m,     z_alpha)

        # Distance correlation
        dcor_abs = _distance_correlation(D, abs_delta_m)
        dcor_sgn = _distance_correlation(D, delta_m)

        rho_rows.append({
            "layer":       layer,
            "rho_abs":     rho_abs,
            "ci_abs_lo":   ci_abs_lo,
            "ci_abs_hi":   ci_abs_hi,
            "rho_sgn":     rho_sgn,
            "ci_sgn_lo":   ci_sgn_lo,
            "ci_sgn_hi":   ci_sgn_hi,
            "dcor_abs":    dcor_abs,
            "dcor_sgn":    dcor_sgn,
            "n":           len(D),
        })

        print(
            f"  layer {layer:2d}: "
            f"rho_abs={rho_abs:.3f} [{ci_abs_lo:.3f},{ci_abs_hi:.3f}]  "
            f"rho_sgn={rho_sgn:.3f} [{ci_sgn_lo:.3f},{ci_sgn_hi:.3f}]  "
            f"dcor_abs={dcor_abs:.3f}  dcor_sgn={dcor_sgn:.3f}"
        )

    _write_csv(
        stage_dir / "trajectory_coupling.csv",
        coupling_rows,
        ["layer", "example_idx", "D_PK", "delta_m", "abs_delta_m"],
    )
    _write_csv(
    stage_dir / "rho_curves.csv",
    rho_rows,
    ["layer", "rho_abs", "ci_abs_lo", "ci_abs_hi",
     "rho_sgn", "ci_sgn_lo", "ci_sgn_hi",
     "dcor_abs", "dcor_sgn", "n"],
    )

    # The layer that rho_abs first exceeds 0.1
    rho_abs_vals = [r["rho_abs"] for r in rho_rows]
    layers_above = [r["layer"] for r in rho_rows if r["rho_abs"] > 0.1]
    first_layer  = layers_above[0] if layers_above else None
    print(f"\nrho_abs first exceeds 0.1 at layer: {first_layer}")

    # 2. Dirichlet energy per condition x layer x k
    print("\n=== Stage 3: Dirichlet energy ===")

    # Margins per condition
    margins_by_cond = {
        c: store.get_margins(c, ans_mem, ans_ctr) for c in conditions
    }

    dirichlet_rows = []

    for c in conditions:
        m_signal = margins_by_cond[c]

        for layer in range(store.num_layers):
            X_raw = store.get_layer(c, layer=layer)
            proj, X_proj = fit_pca(X_raw, sv_threshold=sv_threshold)

            if proj.n_components == 0:
                continue

            for k in k_values:
                energy = _dirichlet_energy(X_proj, m_signal, k=k)
                dirichlet_rows.append({
                    "condition": c,
                    "layer":     layer,
                    "k":         k,
                    "energy":    energy,
                })

            # Print once per layer (k=10)
            e10 = next(
                (r["energy"] for r in dirichlet_rows
                 if r["condition"] == c and r["layer"] == layer and r["k"] == 10),
                float("nan")
            )
            print(f"  [{c}] layer {layer:2d}: Dirichlet energy (k=10) = {e10:.4f}")

    _write_csv(
        stage_dir / "dirichlet_energy.csv",
        dirichlet_rows,
        ["condition", "layer", "k", "energy"],
    )

    # 3. Dirichlet stability (Spearman correlation across k values)
    stability_results = {}
    for c in conditions:
        k_to_layers = {}
        for k in k_values:
            subset = sorted(
                [r for r in dirichlet_rows if r["condition"] == c and r["k"] == k],
                key=lambda r: r["layer"],
            )
            if subset:
                k_to_layers[k] = [r["energy"] for r in subset]

        min_spearman = 1.0
        pair_results = {}
        k_list = sorted(k_to_layers.keys())
        for i in range(len(k_list)):
            for j in range(i + 1, len(k_list)):
                ka, kb = k_list[i], k_list[j]
                ea, eb = k_to_layers[ka], k_to_layers[kb]
                n = min(len(ea), len(eb))
                if n < 3:
                    continue
                rho, _ = stats.spearmanr(ea[:n], eb[:n])
                pair_results[f"k{ka}_vs_k{kb}"] = float(rho)
                if not np.isnan(rho):
                    min_spearman = min(min_spearman, rho)

        stable = bool(min_spearman >= spearman_thresh)
        stability_results[c] = {
            "min_spearman":     min_spearman,
            "stable":           stable,
            "threshold":        spearman_thresh,
            "pairwise_spearman": pair_results,
            "verdict": (
                "Retain in main analysis" if stable
                else "Report as appendix diagnostic"
            ),
        }
        print(f"\n  [{c}] Dirichlet stability: min_spearman={min_spearman:.3f}  "
              f"stable={stable}")

    with (stage_dir / "dirichlet_stability.json").open("w", encoding="utf-8") as f:
        json.dump(stability_results, f, indent=2)

    print(f"\nStage 3 outputs written to: {stage_dir}")

    return {
        "outdir":             str(stage_dir),
        "first_rho_abs_layer": first_layer,
        "rho_abs_max":        max(rho_abs_vals) if rho_abs_vals else None,
        "dirichlet_stable":   {c: v["stable"] for c, v in stability_results.items()},
    }


# Statistical helpers

def _pearson_with_ci(
    x: np.ndarray,
    y: np.ndarray,
    z_alpha: float = 1.96,
) -> tuple[float, float, float]:
    """
    Returns
    -------
    Pearson correlation and CI.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    # Remove NaNs
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)

    if n < 4:
        nan = float("nan")
        return nan, nan, nan

    r, _ = stats.pearsonr(x, y)

    # Fisher z-transformation
    r_clipped = np.clip(r, -0.9999, 0.9999)
    z    = np.arctanh(r_clipped)
    se   = 1.0 / np.sqrt(n - 3)
    z_lo = z - z_alpha * se
    z_hi = z + z_alpha * se

    return float(r), float(np.tanh(z_lo)), float(np.tanh(z_hi))

def _distance_correlation(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """
    Parameters
    ----------
    x : First variable
    y : Second variable

    Returns
    -------
    distance_correlation
    """

    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]

    if len(x) < 4:
        return float("nan")

    return float(dcor.distance_correlation(x.reshape(-1, 1), y.reshape(-1, 1)))



def _dirichlet_energy(
    X_proj: np.ndarray,
    margin: np.ndarray,
    k: int = 10,
    eps: float = 1e-12,
) -> float:
    """
    Parameters
    ----------
    X_proj : PCA-projected residual states.
    margin : Per-sample logit margin.
    k : Number of nearest neighbours.
    eps : Regularisation to avoid division by zero.

    Returns
    -------
    Normalised Dirichlet energy.
    """
    N = X_proj.shape[0]
    k = min(k, N - 1)

    # Build k-NN graph
    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean")
    nn.fit(X_proj)
    distances, indices = nn.kneighbors(X_proj)

    rows_idx = np.repeat(np.arange(N), k)
    cols_idx = indices[:, 1:].ravel()

    W = np.zeros((N, N), dtype=np.float64)
    W[rows_idx, cols_idx] = 1.0
    W = np.maximum(W, W.T)

    degree = W.sum(axis=1)
    D_mat  = np.diag(degree)
    L      = D_mat - W

    m = np.asarray(margin, dtype=np.float64)
    m_tilde = m - m.mean()

    numerator   = float(m_tilde @ L @ m_tilde)
    denominator = float(m_tilde @ m_tilde) + eps

    return numerator / denominator


def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {path}")