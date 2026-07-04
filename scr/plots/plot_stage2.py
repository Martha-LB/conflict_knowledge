"""
Visualisations for Stage 2 sublayer decomposition results.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import numpy as np


CONDITION_COLORS = {
    "P": "#d62728",
    "K": "#1f77b4",
    "Q": "#2ca02c",
}

SUBLAYER_COLORS = {
    "residual": "#7f7f7f",
    "attn":     "#9467bd",
    "mlp":      "#ff7f0e",
}

SUBLAYER_LABELS = {
    "residual": "Residual Stream",
    "attn":     "Attention Output",
    "mlp":      "MLP Output",
}


def plot_stage2(stage2_dir: str | Path) -> None:
    """
    Generate figures in stage 2.
    """
    stage2_dir = Path(stage2_dir)
    fig_dir = stage2_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_sublayer_id_curves(stage2_dir, fig_dir)
    plot_sublayer_gap(stage2_dir, fig_dir)
    plot_patching(stage2_dir, fig_dir)

    print(f"All Stage 2 figures saved to: {fig_dir}")


# 1. Sublayer ID curves
def plot_sublayer_id_curves(stage2_dir: Path, fig_dir: Path) -> None:
    """
    Three subplots, each showing ID curves for all conditions with 95% CI.
    """
    rows       = _read_csv(stage2_dir / "sublayer_id_curves.csv")
    sublayers  = ["residual", "attn", "mlp"]
    conditions = sorted(set(r["condition"] for r in rows))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)

    for ax, sublayer in zip(axes, sublayers):
        for cond in conditions:
            subset = sorted(
                [r for r in rows
                 if r["sublayer"] == sublayer and r["condition"] == cond],
                key=lambda r: int(r["layer"]),
            )
            if not subset:
                continue

            layers = [int(r["layer"])   for r in subset]
            ids    = [_float(r["id_estimate"]) for r in subset]
            lowers = [_float(r["ci_lower"])    for r in subset]
            uppers = [_float(r["ci_upper"])    for r in subset]

            color = CONDITION_COLORS.get(cond, "gray")
            ax.plot(layers, ids, label=cond, color=color,
                    linewidth=2, marker="o", markersize=3)
            ax.fill_between(layers, lowers, uppers, alpha=0.15, color=color)

        ax.set_title(SUBLAYER_LABELS.get(sublayer, sublayer), fontsize=11)
        ax.set_xlabel("Layer", fontsize=10)
        if ax == axes[0]:
            ax.set_ylabel("Intrinsic Dimensionality (TwoNN)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("ID by Layer, Condition, and Sublayer (Stage 2)", fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir / "sublayer_id_curves.png")


# 2. P--K gap comparison across sublayers
def plot_sublayer_gap(stage2_dir: Path, fig_dir: Path) -> None:
    """
    P--K ID gap by layer for attn and MLP only.
    """
    rows = _read_csv(stage2_dir / "sublayer_gap.csv")

    sublayers = ["attn", "mlp"]
    data = {}
    for sublayer in sublayers:
        subset = sorted(
            [r for r in rows if r["sublayer"] == sublayer],
            key=lambda r: int(r["layer"]),
        )
        if subset:
            data[sublayer] = {
                "layers": [int(r["layer"])            for r in subset],
                "gaps":   [_float(r["gap_P_minus_K"]) for r in subset],
            }

    if not data:
        print("no data we need in sublayer_gap.csv")
        return

    fig, ax = plt.subplots(figsize=(10, 5))

    # Plot attn and mlp gap curves first
    for sublayer in sublayers:
        if sublayer not in data:
            continue
        d     = data[sublayer]
        color = SUBLAYER_COLORS.get(sublayer, "gray")
        label = SUBLAYER_LABELS.get(sublayer, sublayer)
        ax.plot(d["layers"], d["gaps"], label=label, color=color,
                linewidth=2, marker="o", markersize=3)

    # Fill by color between MLP and attn curves where MLP > attn
    if "mlp" in data and "attn" in data:
        layers_arr   = np.array(data["mlp"]["layers"])
        gaps_mlp_arr = np.array(data["mlp"]["gaps"])
        gaps_attn_arr = np.array(data["attn"]["gaps"])
        ax.fill_between(
            layers_arr,
            gaps_attn_arr,
            gaps_mlp_arr,
            where=gaps_mlp_arr > gaps_attn_arr,
            alpha=0.25,
            color="#ff7f0e",
            label="MLP gap > Attn gap",
            zorder=0,
        )

    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Layer", fontsize=10)
    ax.set_ylabel("ID(P) − ID(K)", fontsize=10)
    ax.set_title("P−K ID Gap: Attention vs MLP Output (Stage 2 H2)", fontsize=13)
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.25)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    plt.tight_layout()
    _save(fig, fig_dir / "sublayer_gap.png")


# 3. Activation patching curves
def plot_patching(stage2_dir: Path, fig_dir: Path, stage1_dir: Path | None = None) -> None:
    """
    Two-panel plot showing forward and reverse MLP activation patching results.
    Original P and K ID baselines are read from stage1/id_curves.csv if available.
    """
    patch_rows = _read_csv(stage2_dir / "patching_id_curves.csv")
    if not patch_rows:
        print("  [SKIP] patching_id_curves.csv not found or empty.")
        return

    ids_P_base, ids_K_base, layers_base = [], [], []
    if stage1_dir is None:
        stage1_dir = stage2_dir.parent / "stage1"
    stage1_csv = Path(stage1_dir) / "id_curves.csv"
    if stage1_csv.exists():
        s1_rows = _read_csv(stage1_csv)
        for r in sorted(
            [r for r in s1_rows if r["condition"] == "P" and r["metric"] == "euclidean"],
            key=lambda r: int(r["layer"]),
        ):
            layers_base.append(int(r["layer"]))
            ids_P_base.append(_float(r["id_estimate"]))
        ids_K_base = [
            _float(r["id_estimate"])
            for r in sorted(
                [r for r in s1_rows if r["condition"] == "K" and r["metric"] == "euclidean"],
                key=lambda r: int(r["layer"]),
            )
        ]

    def get_patching(rows, direction):
        subset = sorted(
            [r for r in rows if r["direction"] == direction],
            key=lambda r: int(r["layer"]),
        )
        return (
            [int(r["layer"])           for r in subset],
            [_float(r["id_estimate"]) for r in subset],
            [_float(r["ci_lower"])    for r in subset],
            [_float(r["ci_upper"])    for r in subset],
        )

    layers_fwd, ids_fwd, lo_fwd, hi_fwd = get_patching(patch_rows, "forward")
    layers_rev, ids_rev, lo_rev, hi_rev = get_patching(patch_rows, "reverse")

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)

    panel_data = [
        (axes[0], layers_fwd, ids_fwd, lo_fwd, hi_fwd,
         "#9467bd", r"$P \leftarrow K$ MLP (forward)",
         "Forward Patching: $P \leftarrow K$ MLP"),
        (axes[1], layers_rev, ids_rev, lo_rev, hi_rev,
         "#ff7f0e", r"$K \leftarrow P$ MLP (reverse)",
         "Reverse Patching: $K \leftarrow P$ MLP"),
    ]

    for ax, layers_p, ids_p, lo_p, hi_p, color, label, title in panel_data:
        # Baselines
        if layers_base:
            ax.plot(layers_base, ids_P_base, color=CONDITION_COLORS["P"],
                    linewidth=1.5, linestyle="--", alpha=0.5, label="Original $P$")
            ax.plot(layers_base, ids_K_base, color=CONDITION_COLORS["K"],
                    linewidth=1.5, linestyle="--", alpha=0.5, label="Original $K$")

        # Patched curve with CI
        ax.plot(layers_p, ids_p, color=color, linewidth=2,
                marker="o", markersize=3, label=label)
        ax.fill_between(layers_p, lo_p, hi_p, color=color, alpha=0.15)

        patch_layer = min(layers_p)
        summary_path = stage2_dir / "patching_summary.json"
        if summary_path.exists():
            import json as _json
            with summary_path.open() as f:
                summary = _json.load(f)
            patch_layer = summary.get("patching_layer", patch_layer)
        ax.axvline(patch_layer, color="gray", linewidth=1,
                   linestyle=":", alpha=0.7, label=f"Patch layer ({patch_layer})")

        ax.set_title(title, fontsize=11)
        ax.set_xlabel("Layer", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    axes[0].set_ylabel("Intrinsic Dimensionality (TwoNN)", fontsize=10)
    fig.suptitle("Activation Patching: MLP Output (Stage 2 H2)", fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir / "patching_id_curves.png")


# Helpers
def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _float(val: str) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return float("nan")


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")