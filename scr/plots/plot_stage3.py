"""
Visualisations for Stage 3 results.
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

K_STYLES = {
    5:  "-",
    10: "--",
    20: "-.",
    50: ":",
}


def plot_stage3(stage3_dir: str | Path) -> None:
    """
    Generate all figures in stage 3.

    """
    stage3_dir = Path(stage3_dir)
    fig_dir = stage3_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    plot_rho_curves(stage3_dir, fig_dir)
    plot_dirichlet_energy(stage3_dir, fig_dir)
    plot_mi_vs_pearson(stage3_dir, fig_dir)

    print(f"All Stage 3 figures saved to: {fig_dir}")


# 1. rho_abs and rho_sgn curves
def plot_rho_curves(stage3_dir: Path, fig_dir: Path) -> None:
    """
    Two subplots: rho_abs (left) and rho_sgn (right), both with 95% CI.
    """
    rows = _read_csv(stage3_dir / "rho_curves.csv")
    if not rows:
        print("  [SKIP] rho_curves.csv is empty.")
        return

    layers   = [int(r["layer"])          for r in rows]
    rho_abs  = [_float(r["rho_abs"])     for r in rows]
    ci_abs_lo= [_float(r["ci_abs_lo"])   for r in rows]
    ci_abs_hi= [_float(r["ci_abs_hi"])   for r in rows]
    rho_sgn  = [_float(r["rho_sgn"])     for r in rows]
    ci_sgn_lo= [_float(r["ci_sgn_lo"])   for r in rows]
    ci_sgn_hi= [_float(r["ci_sgn_hi"])   for r in rows]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=False)

    # rho_abs
    ax = axes[0]
    ax.plot(layers, rho_abs, color="#e377c2", linewidth=2,
            marker="o", markersize=3, label=r"$\rho_\mathrm{abs}$")
    ax.fill_between(layers, ci_abs_lo, ci_abs_hi, alpha=0.2, color="#e377c2")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.axhline(0.1, color="gray", linewidth=0.8, linestyle=":", alpha=0.5,
               label="threshold = 0.1")
    ax.set_xlabel("Layer", fontsize=10)
    ax.set_ylabel(r"$\rho_\mathrm{abs}$", fontsize=11)
    ax.set_title(r"Geometric Separation vs Preference Strength ($\rho_\mathrm{abs}$)",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    # rho_sgn
    ax = axes[1]
    ax.plot(layers, rho_sgn, color="#17becf", linewidth=2,
            marker="o", markersize=3, label=r"$\rho_\mathrm{sgn}$")
    ax.fill_between(layers, ci_sgn_lo, ci_sgn_hi, alpha=0.2, color="#17becf")
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--", alpha=0.4)
    ax.set_xlabel("Layer", fontsize=10)
    ax.set_ylabel(r"$\rho_\mathrm{sgn}$", fontsize=11)
    ax.set_title(r"Geometric Separation vs Preference Direction ($\rho_\mathrm{sgn}$)",
                 fontsize=11)
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.25)
    ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("Trajectory--Preference Coupling by Layer (Stage 3)", fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir / "rho_curves.png")


# 2. Dirichlet energy
def plot_dirichlet_energy(stage3_dir: Path, fig_dir: Path) -> None:
    """
    One subplot per condition, each showing Dirichlet energy curves for all k values. Lower energy = smoother preference organisation.
    """
    rows = _read_csv(stage3_dir / "dirichlet_energy.csv")
    if not rows:
        print("  [SKIP] dirichlet_energy.csv is empty.")
        return

    stability = {}
    stability_path = stage3_dir / "dirichlet_stability.json"
    if stability_path.exists():
        stability = _read_json(stability_path)

    conditions = sorted(set(r["condition"] for r in rows))
    k_values   = sorted(set(int(r["k"]) for r in rows))
    n_conds    = len(conditions)

    fig, axes = plt.subplots(1, n_conds, figsize=(6 * n_conds, 4.5), sharey=False)
    if n_conds == 1:
        axes = [axes]

    for ax, cond in zip(axes, conditions):
        color = CONDITION_COLORS.get(cond, "gray")

        for k in k_values:
            subset = sorted(
                [r for r in rows if r["condition"] == cond and int(r["k"]) == k],
                key=lambda r: int(r["layer"]),
            )
            if not subset:
                continue
            layers  = [int(r["layer"])    for r in subset]
            energies= [_float(r["energy"]) for r in subset]
            style   = K_STYLES.get(k, "-")
            ax.plot(layers, energies, linestyle=style, color=color,
                    linewidth=1.8, marker="o", markersize=2,
                    label=f"k={k}")

        # Stability verdict in title
        verdict = ""
        if cond in stability:
            s = stability[cond]
            verdict = f"\nmin Spearman={s['min_spearman']:.2f}  " \
                      f"({'stable' if s['stable'] else 'unstable'})"

        ax.set_title(f"Condition {cond}{verdict}", fontsize=10)
        ax.set_xlabel("Layer", fontsize=10)
        ax.set_ylabel("Normalised Dirichlet Energy", fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.25)
        ax.xaxis.set_major_locator(ticker.MaxNLocator(integer=True))

    fig.suptitle("Preference Smoothness on Residual-State Graph (Stage 3)",
                 fontsize=13, y=1.01)
    plt.tight_layout()
    _save(fig, fig_dir / "dirichlet_energy.png")



def _read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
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