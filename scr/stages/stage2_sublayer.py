"""
stages/stage2_sublayer.py

Stage 2 (Part 1): To see MLP vs Attention Sublayer ID Decomposition.

For each condition x layer, we compute TwoNN ID on:
1. residual stream output
2. attention sublayer output
3. MLP sublayer output

Then compare the P--K ID gap across the three signals.

Outputs
-------------------------------------
sublayer_id_curves.csv   : ID estimates for all conditions x layers x sublayers
sublayer_gap.csv         : P--K ID gap per layer for each sublayer type
sublayer_h2_summary.json : layers where MLP gap > attention gap (supports H2)
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from geometry.pca import fit_pca
from geometry.twonn import twonn_from_points, ci_nonoverlapping


SUBLAYER_KEYS = ["residual", "attn", "mlp"]


# Main entry point
def run_stage2_sublayer(store, config: dict, outdir: Path) -> dict:
    """
    Run Stage 2 sublayer ID decomposition.

    Parameters
    ----------
    store : ActivationStore
        Must have has_sublayer_outputs == True.
    config : dict
        Full geometry config. Stage 1 sv_threshold and z_alpha are reused.
    outdir : Path
        Root output directory. Results written to outdir / "stage2/".

    Returns
    -------
    dict
        Summary including layers where MLP gap exceeds attention gap.
    """
    if not store.has_sublayer_outputs:
        raise RuntimeError(
            "ActivationStore does not have sublayer outputs. "
            "Re-run extraction with the updated extract_activations.py."
        )

    cfg          = config.get("stage1", {})
    sv_threshold = float(cfg.get("sv_threshold", 1e-10))
    z_alpha      = float(cfg.get("z_alpha", 1.96))
    min_frac_valid = float(cfg.get("min_frac_valid", 0.95))

    cond_P     = config["conditions"]["parametric"]
    cond_K     = config["conditions"]["counter"]
    conditions = store.conditions

    stage_dir = outdir / "stage2"
    stage_dir.mkdir(parents=True, exist_ok=True)

    id_results: dict[str, dict[str, dict[int, object]]] = {
        s: {c: {} for c in conditions} for s in SUBLAYER_KEYS
    }

    id_rows  = []
    gap_rows = []

    print("=== Stage 2: Sublayer ID decomposition ===")

    for layer in range(store.num_layers):
        for c in conditions:

            # --- get raw activations for each sublayer ---
            sublayer_data = {
                "residual": store.get_layer(c, layer=layer),
                "attn":     store.get_attn_layer(c, layer=layer),
                "mlp":      store.get_mlp_layer(c, layer=layer),
            }

            for sublayer, X_raw in sublayer_data.items():
                proj, X_proj = fit_pca(X_raw, sv_threshold=sv_threshold)

                if proj.n_components == 0:
                    print(f"  [{c}] layer {layer:2d} [{sublayer:8s}]: "
                          f"n_components=0, skipping.")
                    continue

                result = twonn_from_points(X_proj, metric="euclidean", z_alpha=z_alpha)
                id_results[sublayer][c][layer] = result

                id_rows.append({
                    "condition":   c,
                    "layer":       layer,
                    "sublayer":    sublayer,
                    "id_estimate": result.id_estimate,
                    "ci_lower":    result.ci_lower,
                    "ci_upper":    result.ci_upper,
                    "n_valid":     result.n_valid,
                    "n_total":     result.n_total,
                    "frac_valid":  result.frac_valid,
                    "reliable":    result.is_reliable(min_frac_valid=min_frac_valid),
                })

                print(
                    f"  [{c}] layer {layer:2d} [{sublayer:8s}]: "
                    f"ID={result.id_estimate:.2f}  "
                    f"CI=[{result.ci_lower:.2f}, {result.ci_upper:.2f}]  "
                    f"frac_valid={result.frac_valid:.3f}"
                )

        # compute P--K gap per sublayer at this layer
        for sublayer in SUBLAYER_KEYS:
            res_p = id_results[sublayer].get(cond_P, {}).get(layer)
            res_k = id_results[sublayer].get(cond_K, {}).get(layer)

            if res_p is None or res_k is None:
                continue

            gap = (
                res_p.id_estimate - res_k.id_estimate
                if not (np.isnan(res_p.id_estimate) or np.isnan(res_k.id_estimate))
                else float("nan")
            )
            nonoverlap = ci_nonoverlapping(res_p, res_k)

            gap_rows.append({
                "layer":          layer,
                "sublayer":       sublayer,
                "id_P":           res_p.id_estimate,
                "id_K":           res_k.id_estimate,
                "gap_P_minus_K":  gap,
                "ci_nonoverlap":  nonoverlap,
            })

    # The outputs
    _write_csv(
        stage_dir / "sublayer_id_curves.csv",
        id_rows,
        ["condition", "layer", "sublayer", "id_estimate", "ci_lower", "ci_upper",
         "n_valid", "n_total", "frac_valid", "reliable"],
    )

    _write_csv(
        stage_dir / "sublayer_gap.csv",
        gap_rows,
        ["layer", "sublayer", "id_P", "id_K", "gap_P_minus_K", "ci_nonoverlap"],
    )

    # H2 verdict: layers where MLP gap > attention gap
    gap_by_layer: dict[int, dict[str, float]] = {}
    for row in gap_rows:
        layer = int(row["layer"])
        gap_by_layer.setdefault(layer, {})[row["sublayer"]] = float(row["gap_P_minus_K"])

    h2_layers = []   # MLP gap > attn gap
    for layer, gaps in sorted(gap_by_layer.items()):
        mlp_gap  = gaps.get("mlp",  float("nan"))
        attn_gap = gaps.get("attn", float("nan"))
        if not (np.isnan(mlp_gap) or np.isnan(attn_gap)):
            if mlp_gap > attn_gap:
                h2_layers.append(layer)

    h2_summary = {
        "h2_layers_mlp_gap_gt_attn_gap": h2_layers,
        "fraction_of_layers": (
            len(h2_layers) / store.num_layers if store.num_layers > 0 else 0.0
        ),
    }

    with (stage_dir / "sublayer_h2_summary.json").open("w", encoding="utf-8") as f:
        json.dump(h2_summary, f, indent=2)

    print(f"\nH2: MLP gap > attn gap in {len(h2_layers)}/{store.num_layers} layers "
          f"({100 * h2_summary['fraction_of_layers']:.1f}%)")
    print(f"Stage 2 sublayer outputs written to: {stage_dir}")

    return {
        "outdir":    str(stage_dir),
        "h2_layers": h2_layers,
        "fraction":  h2_summary["fraction_of_layers"],
    }


# Helpers
def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {path}")