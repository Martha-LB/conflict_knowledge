"""
stages/stage1.py

Stage 1: The ID Signal and Its Stability.

We want:
1. Estimate ID for all conditions x layers.

2. Test H1: ID(P) > ID(K) ≈ ID(Q), with non-overlapping 95% CIs for P vs K.

2. Verify that the P--K ID difference reflects geometric structure:
   - Metric stability: P--K ordering preserved under Euclidean, cosine.
   - Covariance-spectrum controls: PR, erank, d95.
   - Distributional separation: SW2(mu_P, mu_K) tracks the ID difference.

Outputs
-------
All results are written to outdir/stage1/:
  id_curves.csv          : ID estimates and CIs for all conditions x layers x metrics
  covariance_spectrum.csv: PR, erank, d95 for all conditions x layers
  wasserstein.csv        : SW2 between P--K and P--Q and K--Q for all layers
  h1_summary.json        : H1 verdict per layer (CI non-overlapping P vs K)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from geometry.pca import fit_pca, compute_projected_covariance
from geometry.twonn import twonn_from_points, twonn_from_distances, compute_knn_distances, ci_nonoverlapping
from geometry.covariance import covariance_spectrum
from geometry.wasserstein import sliced_wasserstein



def run_stage1(store, config: dict, outdir: Path) -> dict:
    """
    Here to run Stage 1 analysis.

    Parameters
    ----------
    store : Activations Store
        Loaded activation data.
    config : dict
        Here can read from config["stage1"].
    outdir : Path
        Root output directory. Results written to outdir / "stage1/".

    Returns
    -------
    dict
        Summary of Stage 1 results, including H1 verdict per layer.
    """
    cfg = config.get("stage1", {})
    sv_threshold     = float(cfg.get("sv_threshold", 1e-10))
    metrics          = cfg.get("metrics", ["euclidean", "cosine", "whitened"])
    z_alpha          = float(cfg.get("z_alpha", 1.96))
    min_frac_valid   = float(cfg.get("min_frac_valid", 0.95))
    sw_n_projections = int(cfg.get("sw_n_projections", 500))

    cond_P = config["conditions"]["parametric"]
    cond_K = config["conditions"]["counter"]
    cond_Q = config["conditions"]["question"]
    conditions = store.conditions

    stage_dir = outdir / "stage1"
    stage_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(0)

    # Cache PCA projections and covariance info for reuse across metrics
    # pca_cache[condition][layer] = (proj, X_proj, cov, eigvals, eigvecs)
    pca_cache: dict[str, dict[int, tuple]] = {c: {} for c in conditions}

    print("=== PCA projection and covariance ===")
    for c in conditions:
        for layer in range(store.num_layers):
            X_raw = store.get_layer(c, layer=layer)
            proj, X_proj = fit_pca(X_raw, sv_threshold=sv_threshold)
            if proj.n_components == 0:
                print(f"  [{c}] layer {layer:2d}: n_components=0, skipping.")
                continue
            cov, eigvals = compute_projected_covariance(X_proj)
            # eigh returns eigvecs as columns; recompute for whitening
            eigvals_asc, eigvecs = np.linalg.eigh(cov)
            pca_cache[c][layer] = (proj, X_proj, cov, eigvals_asc, eigvecs)

    # 1. ID curves: all conditions x layers x metrics
    print("\n=== ID curves ===")

    id_rows = []
    # id_results[metric][condition][layer] = TwoNNResult
    id_results: dict[str, dict[str, dict[int, object]]] = {
        m: {c: {} for c in conditions} for m in metrics
    }

    for layer in range(store.num_layers):
        for c in conditions:
            if layer not in pca_cache[c]:
                continue

            proj, X_proj, cov, eigvals_asc, eigvecs = pca_cache[c][layer]  # eigvecs unused but kept in cache

            for metric in metrics:
                if metric == "cosine":
                    X_input = X_proj
                    twonn_metric = "cosine"
                else:
                    X_input = X_proj
                    twonn_metric = "euclidean"

                r1, r2, _ = compute_knn_distances(X_input, metric=twonn_metric)
                result = twonn_from_distances(r1, r2, z_alpha=z_alpha)
                id_results[metric][c][layer] = result

                id_rows.append({
                    "condition": c,
                    "layer": layer,
                    "metric": metric,
                    "id_estimate": result.id_estimate,
                    "ci_lower": result.ci_lower,
                    "ci_upper": result.ci_upper,
                    "n_valid": result.n_valid,
                    "n_total": result.n_total,
                    "frac_valid": result.frac_valid,
                    "reliable": result.is_reliable(min_frac_valid=min_frac_valid),
                })

                print(
                    f"  [{c}] layer {layer:2d} [{metric:9s}]: "
                    f"ID={result.id_estimate:.2f}  "
                    f"CI=[{result.ci_lower:.2f}, {result.ci_upper:.2f}]  "
                    f"frac_valid={result.frac_valid:.3f}"
                )

    _write_csv(
        stage_dir / "id_curves.csv",
        id_rows,
        ["condition", "layer", "metric", "id_estimate", "ci_lower", "ci_upper",
         "n_valid", "n_total", "frac_valid", "reliable"],
    )


    # 2. H1 : P vs K per layer x metric
    h1_summary: dict[str, list[int]] = {m: [] for m in metrics}

    for metric in metrics:
        for layer in range(store.num_layers):
            res_p = id_results[metric].get(cond_P, {}).get(layer)
            res_k = id_results[metric].get(cond_K, {}).get(layer)
            if res_p is not None and res_k is not None:
                if ci_nonoverlapping(res_p, res_k):
                    h1_summary[metric].append(layer)

    with (stage_dir / "h1_summary.json").open("w", encoding="utf-8") as f:
        json.dump(
            {
                "description": "Layers where P--K CI is non-overlapping per metric",
                "h1_verdict": h1_summary,
            },
            f, indent=2,
        )

    print(f"\nH1 layers:")
    for metric, layers in h1_summary.items():
        print(f"  [{metric}]: {layers}")


    # 3. Other covariance-spectrum controls (PR, erank, d95)

    print("\n=== Covariance spectrum ===")

    cov_rows = []
    for c in conditions:
        for layer in range(store.num_layers):
            if layer not in pca_cache[c]:
                continue
            _, _, _, eigvals_asc, _ = pca_cache[c][layer]
            spec = covariance_spectrum(eigvals_asc)
            cov_rows.append({
                "condition": c,
                "layer": layer,
                "participation_ratio": spec.participation_ratio,
                "effective_rank": spec.effective_rank,
                "d95": spec.d95,
                "n_components": spec.n_components,
            })
            print(
                f"  [{c}] layer {layer:2d}: "
                f"PR={spec.participation_ratio:.1f}  "
                f"erank={spec.effective_rank:.1f}  "
                f"d95={spec.d95}"
            )

    _write_csv(
        stage_dir / "covariance_spectrum.csv",
        cov_rows,
        ["condition", "layer", "participation_ratio", "effective_rank", "d95", "n_components"],
    )

    # 4. Distributional separation: sliced Wasserstein
    print("\n=== Stage 1: Sliced Wasserstein ===")

    pairs = [
        (cond_P, cond_K, "P_K"),
        (cond_P, cond_Q, "P_Q"),
        (cond_K, cond_Q, "K_Q"),
    ]
    # Filter to pairs where both conditions exist
    pairs = [(a, b, label) for a, b, label in pairs if a in conditions and b in conditions]

    sw_rows = []
    for layer in range(store.num_layers):
        for (ca, cb, label) in pairs:
            if layer not in pca_cache[ca] or layer not in pca_cache[cb]:
                continue
            # Use pooled PCA so both conditions share the same subspace.
            # Each condition's individual PCA may yield different n_components,
            # which would make sliced Wasserstein undefined.
            Xa_raw = store.get_layer(ca, layer=layer)
            Xb_raw = store.get_layer(cb, layer=layer)
            X_pool = np.concatenate([Xa_raw, Xb_raw], axis=0)
            proj_pool, _ = fit_pca(X_pool, sv_threshold=sv_threshold)
            if proj_pool.n_components == 0:
                print(f"  [{label}] layer {layer:2d}: pooled PCA n_components=0, skipping.")
                continue
            X = proj_pool.transform(Xa_raw)
            Y = proj_pool.transform(Xb_raw)
            result = sliced_wasserstein(X, Y, n_projections=sw_n_projections, rng=rng)
            sw_rows.append({
                "pair": label,
                "condition_a": ca,
                "condition_b": cb,
                "layer": layer,
                "sw2": result.sw2,
                "sw2_squared": result.sw2_squared,
                "n_projections": result.n_projections,
            })
            print(f"  [{label}] layer {layer:2d}: SW2={result.sw2:.4f}")

    _write_csv(
        stage_dir / "wasserstein.csv",
        sw_rows,
        ["pair", "condition_a", "condition_b", "layer", "sw2", "sw2_squared", "n_projections"],
    )

    print(f"\nStage 1 outputs written to: {stage_dir}")

    return {
        "outdir": str(stage_dir),
        "h1_verdict": h1_summary,
        "n_layers_computed": store.num_layers,
        "conditions": conditions,
        "metrics": metrics,
    }

def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    """Write rows to a CSV file."""
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {path}")