"""
When use
-----
    python run.py --config config/geometry_config.json
    python run.py --config config/geometry_config.json --stages 1 2
    python run.py --config config/geometry_config.json --stages 1 --no-plots
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Geometry analysis pipeline for residual-stream states."
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to geometry_config.json",
    )
    parser.add_argument(
        "--stages",
        type=int,
        nargs="+",
        default=[1, 2, 3],
        choices=[1, 2, 3],
        help="Which stages to run (default: 1 2 3).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip figure generation.",
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)

    # Add project src/ to path so imports work regardless of working directory
    src_dir = Path(__file__).parent / "src"
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir.parent))

    # --- Load data ---
    from data.loader import load_summary, load_metadata
    from data.hidden import ActivationStore

    activations_dir = Path(config["activations_dir"])
    summary  = load_summary(activations_dir / "summary.json")
    metadata = load_metadata(activations_dir / "metadata.jsonl")
    store    = ActivationStore(summary, metadata, activations_dir=activations_dir)

    outdir = Path(config["outdir"])
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"Model      : {summary.get('model_name', 'unknown')}")
    print(f"Conditions : {store.conditions}")
    print(f"Layers     : {store.num_layers}")
    print(f"Samples    : { {c: store.n_samples(c) for c in store.conditions} }")
    print(f"Output dir : {outdir}")
    print(f"Stages     : {args.stages}")
    print()

    # --- Stage 1 ---
    if 1 in args.stages:
        print("=" * 60)
        print("STAGE 1: The ID Signal and Its Stability")
        print("=" * 60)
        from stages.stage1 import run_stage1
        stage1_result = run_stage1(store, config, outdir)

        if not args.no_plots:
            from plots.plot_stage1 import plot_stage1
            plot_stage1(outdir / "stage1")

        print(f"\nStage 1 complete.")
        print(f"H1 verdict (euclidean): "
              f"{stage1_result['h1_verdict'].get('euclidean', [])}")
        print()

    
    # --- Stage 2 ---
    if 2 in args.stages:
        print("=" * 60)
        print("STAGE 2: What Drives the ID Difference?")
        print("=" * 60)
 
        if not store.has_sublayer_outputs:
            print("[SKIP] attn_outputs.npy / mlp_outputs.npy not found.")
            print("       Re-run extraction with the updated extract_activations.py.")
        else:
            from stages.stage2_sublayer import run_stage2_sublayer
            stage2_result = run_stage2_sublayer(store, config, outdir)
 
            if not args.no_plots:
                from plots.plot_stage2 import plot_stage2
                plot_stage2(outdir / "stage2")
 
            print(f"\nStage 2 complete.")
            print(f"H2: MLP gap > attn gap in "
                  f"{100 * stage2_result['fraction']:.1f}% of layers.")
        print()


    # --- Stage 3 ---
    if 3 in args.stages:
        print("=" * 60)
        print("STAGE 3: Does ID Predict the Final Answer?")
        print("=" * 60)
        from stages.stage3 import run_stage3
        stage3_result = run_stage3(store, config, outdir)
 
        if not args.no_plots:
            from plots.plot_stage3 import plot_stage3
            plot_stage3(outdir / "stage3")
 
        print(f"\nStage 3 complete.")
        print(f"rho_abs first exceeds 0.1 at layer: {stage3_result['first_rho_abs_layer']}")
        if stage3_result["rho_abs_max"] is not None:
            print(f"rho_abs max: {stage3_result['rho_abs_max']:.3f}")
        print(f"Dirichlet stable: {stage3_result['dirichlet_stable']}")
        print()
 
    print("Pipeline complete.")


if __name__ == "__main__":
    main()