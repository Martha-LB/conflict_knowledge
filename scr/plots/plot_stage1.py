"""
Visualisation for Stage 1 results.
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

PAIR_COLORS = {
    "P_K": "#9467bd",
    "P_Q": "#e377c2",
    "K_Q": "#8c564b",
}

METRIC_LABELS = {
    "euclidean": "Euclidean",
    "cosine":    "Cosine",
    "whitened":  "Whitened Euclidean",
}


# Main entry point
def plot_stage1(stage1_dir: str | Path) -> None:
    """
    Generate all figures in stage 1
    """
    stage1_dir = Path(stage1_dir)
    fig_dir = stage1_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_id_curves(stage1_dir, fig_dir)
    plot_covariance_spectrum(stage1_dir, fig_dir)
    plot_wasserstein(stage1_dir, fig_dir)

    print(f"Now save all figures to: {fig_dir}")


# 1. ID curves
def plot_id_curves(stage1_dir: Path, fig_dir: Path) -> None:
    """
    Plot ID estimates + 95% CI by layer for all conditions,
    one subplot per metric.
    """
    rows = _read_csv(stage1_dir / "id_curves.csv")
    h1   = _read_json(stage1_dir / "h1_summary.json")

    metrics    = sorted(set(r["metric"] for r in rows))
    conditions = sorted(set(r["condition"] for r in rows))

    data: dict[str, dict[str, dict]] = {}
    for metric in metrics:
        data[metric] = {}
        for cond in conditions:
            subset = sorted(
                [r for r in rows if r["metric"] == metric and r["condition"] == cond],
                key=lambda r: int(r["layer"])
            )
            data[metric][cond] = {
                "layers": [int(r["layer"]) for r in subset],
                "ids":    [_float(r["id_estimate"]) for r in subset],
                "lowers": [_float(r["ci_lower"]) for r in subset],
                "uppers": [_float(r["ci_upper"]) for r in subset],
            }

    n_metrics = len(metrics)
    fig, axes = plt.subplots(
        1, n_metrics,
        figsize=(5 * n_metrics, 4.5),
        sharey=True,
    )
    if n_metrics == 1:
        axes = [axes]

    for ax, metric in zip(axes, metrics):
        h1_layers = set(h1.get("h1_verdict", {}).get(metric, []))

        for cond in conditions:
            d = data[metric][cond]
            color = CONDITION_COLORS.get(cond, "gray")
            ax.plot(
                d["layers"], d["ids"],
                label=cond, color=color,
                linewidth=2, marker="o", markersize=3,
            )
            ax.fill_between(
                d["layers"], d["lowers"], d["uppers"],
                alpha=0.15, color=color,
            )

        if h1_layers:
            ymin, ymax = ax.get_ylim()
            for l in h1_layers:
                ax.axvline(l, color="gray", linewidth=0.5, alpha=0.4, linestyle=":")

        ax.set_title(METRIC_LABELS.get(metric, metric), fontsize=11)
        ax.set_xlabel("Layer", fontsize=10)
        if ax == axes[0]:
            ax.set_ylabel("Intrinsic Dimensionality (TwoNN)", fontsize=10)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("ID by Layer and Condition", fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir / "id_curves.png")


# 2. Covariance spectrum
def plot_covariance_spectrum(stage1_dir: Path, fig_dir: Path) -> None:
    """
    Plot PR, erank, and d95 by layer for all conditions.
    """
    rows = _read_csv(stage1_dir / "covariance_spectrum.csv")
    conditions = sorted(set(r["condition"] for r in rows))

    metrics_info = [
        ("participation_ratio", "Participation Ratio (PR)"),
        ("effective_rank",      "Effective Rank"),
        ("d95",                 "d95 (components for 95% variance)"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=False)

    for ax, (key, ylabel) in zip(axes, metrics_info):
        for cond in conditions:
            subset = sorted(
                [r for r in rows if r["condition"] == cond],
                key=lambda r: int(r["layer"])
            )
            layers = [int(r["layer"]) for r in subset]
            values = [_float(r[key]) for r in subset]
            color  = CONDITION_COLORS.get(cond, "gray")
            ax.plot(layers, values, label=cond, color=color,
                    linewidth=2, marker="o", markersize=3)

        ax.set_xlabel("Layer", fontsize=10)
        ax.set_ylabel(ylabel, fontsize=10)
        ax.set_title(ylabel, fontsize=11)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.25)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("Covariance Spectrum by Layer and Condition", fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir / "covariance_spectrum.png")


# 3. Sliced Wasserstein
def plot_wasserstein(stage1_dir: Path, fig_dir: Path) -> None:
    """
    Plot SW2 between condition pairs by layer.
    """
    rows = _read_csv(stage1_dir / "wasserstein.csv")
    pairs = sorted(set(r["pair"] for r in rows))

    # Also load ID curves for P--K to overlay
    id_rows = _read_csv(stage1_dir / "id_curves.csv")
    id_pk = {}
    for r in id_rows:
        if r["condition"] == "P" and r["metric"] == "euclidean":
            id_pk[int(r["layer"])] = _float(r["id_estimate"])
    id_kq = {}
    for r in id_rows:
        if r["condition"] == "K" and r["metric"] == "euclidean":
            id_kq[int(r["layer"])] = _float(r["id_estimate"])

    fig, ax1 = plt.subplots(figsize=(9, 4.5))

    for pair in pairs:
        subset = sorted(
            [r for r in rows if r["pair"] == pair],
            key=lambda r: int(r["layer"])
        )
        layers = [int(r["layer"]) for r in subset]
        sw2    = [_float(r["sw2"]) for r in subset]
        color  = PAIR_COLORS.get(pair, "gray")
        ax1.plot(layers, sw2, label=f"SW2 {pair.replace('_', '--')}",
                 color=color, linewidth=2, marker="o", markersize=3)

    ax1.set_xlabel("Layer", fontsize=10)
    ax1.set_ylabel("Sliced Wasserstein Distance (SW2)", fontsize=10)
    ax1.legend(loc="upper left", fontsize=9)
    ax1.grid(True, alpha=0.25)
    ax1.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    if id_pk and id_kq:
        ax2 = ax1.twinx()
        layers_id = sorted(set(id_pk) & set(id_kq))
        id_diff = [id_pk[l] - id_kq[l] for l in layers_id]
        ax2.plot(layers_id, id_diff, label="ID(P) - ID(K)",
                 color="black", linewidth=1.5, linestyle="--", alpha=0.6)
        ax2.set_ylabel("ID(P) − ID(K)", fontsize=10)
        ax2.legend(loc="upper right", fontsize=9)

    fig.suptitle("Distributional Separation by Layer", fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir / "wasserstein.png")


# Helpers
def _read_csv(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _float(val: str) -> float:
    try:
        return float(val)
    except (ValueError, TypeError):
        return float("nan")


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")