"""
stages/stage2_patching.py

Stage 2 (Part 2): Activation Patching.

Tests Hypothesis 2 causally by replacing MLP outputs at a target layer l*
during forward passes, and measuring the resulting change in ID across all
layers.

Two directions:
  Forward  (P -> K): P-condition forward pass, MLP output at l* (could be chosen by us) replaced with the corresponding K-condition MLP output.
  Reverse  (K -> P): K-condition forward pass, MLP output at l* replaced with the corresponding P-condition MLP output.

Outputs
-------------------------------------
patching_id_curves.csv   : ID per layer for original and patched conditions
patching_summary.json    : ID change at each layer for both directions
"""

from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from geometry.pca import fit_pca
from geometry.twonn import twonn_from_points


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_stage2_patching(
    store,
    config: dict,
    outdir: Path,
    prompts_path: str | Path,
    model_name: str,
    torch_dtype: torch.dtype = torch.float16,
    device_map: str = "auto",
) -> dict:
    """
    Run activation patching analysis.

    Parameters
    ----------
    store : ActivationStore
        Must have has_sublayer_outputs == True.
    config : dict
        Full geometry config.
    outdir : Path
        Root output directory. Results written to outdir / "stage2/".
    prompts_path : str or Path
        Path to prompts.jsonl used in extraction.
    model_name : str
        HuggingFace model name or local path.
    torch_dtype : torch.dtype
        Model dtype.
    device_map : str
        Device map for model loading.

    Returns
    -------
    dict
        Summary of patching results.
    """
    cfg2           = config.get("stage2", {})
    patching_layer = cfg2.get("patching_layer")
    n_samples      = int(cfg2.get("patching_n_samples", 200))

    cfg1           = config.get("stage1", {})
    sv_threshold   = float(cfg1.get("sv_threshold", 1e-10))
    z_alpha        = float(cfg1.get("z_alpha", 1.96))

    cond_P = config["conditions"]["parametric"]
    cond_K = config["conditions"]["counter"]

    if patching_layer is None:
        raise ValueError(
            "config['stage2']['patching_layer'] must be set. "
            "Choose a layer based on Stage 1 ID curves."
        )

    stage_dir = outdir / "stage2"
    stage_dir.mkdir(parents=True, exist_ok=True)

    # 1. Sample paired examples
    meta_P = store.get_metadata_for_condition(cond_P)
    meta_K = store.get_metadata_for_condition(cond_K)

    id_to_meta_P = {m["example_id"]: m for m in meta_P}
    id_to_meta_K = {m["example_id"]: m for m in meta_K}
    shared_ids   = sorted(set(id_to_meta_P) & set(id_to_meta_K))

    rng = random.Random(42)
    sampled_ids = rng.sample(shared_ids, min(n_samples, len(shared_ids)))
    print(f"Patching: layer={patching_layer}, n_samples={len(sampled_ids)}")

    prompts_by_id_cond: dict = {}
    with Path(prompts_path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            prompts_by_id_cond[(rec["example_id"], rec["condition"])] = rec

    # 2. Load model and tokenizer
    import sys
    from unittest.mock import MagicMock
    sys.modules['transformers_stream_generator'] = MagicMock()
    sys.modules['transformers_stream_generator.main'] = MagicMock()

    print(f"Loading model: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.eval()

    if not hasattr(model.transformer, "get_head_mask"):
        import types
        def _get_head_mask(self, head_mask, num_hidden_layers, is_attention_chunked=False):
            return [None] * num_hidden_layers
        model.transformer.get_head_mask = types.MethodType(
            _get_head_mask, model.transformer
        )
        print("Patched get_head_mask for Qwen compatibility.")

    # 3. Register hooks for patching and collection
    layers      = _get_transformer_layers(model)
    target_layer_module = layers[patching_layer]
    mlp_module  = _get_mlp_module(target_layer_module)

    num_transformer_layers = len(layers)
    num_layers_total       = num_transformer_layers + 1  # +1 for embedding

    # 4. Now run patching for both directions
    results = {}

    for direction in ["forward", "reverse"]:
        # forward: P forward pass, patch MLP with K's output
        # reverse: K forward pass, patch MLP with P's output
        if direction == "forward":
            cond_run   = cond_P  # here is the condition whose forward pass we run
            cond_patch = cond_K  # here is the condition whose MLP output we inject
        else:
            cond_run   = cond_K
            cond_patch = cond_P

        print(f"\n=== Patching direction: {direction} ({cond_run} <- {cond_patch} MLP) ===")

        # Collect patched hidden states: (n_samples, num_layers_total, H)
        hidden_size    = store.hidden_size
        patched_hidden = np.zeros(
            (len(sampled_ids), num_layers_total, hidden_size), dtype=np.float32
        )

        for sample_idx, eid in enumerate(sampled_ids):
            # Get the MLP output to inject (from cond_patch, pre-computed)
            meta_patch  = (id_to_meta_P if cond_patch == cond_P else id_to_meta_K)[eid]
            row_patch   = meta_patch["row_index"]
            mlp_to_inject = torch.tensor(
                store._mlp[row_patch, patching_layer, :],
                dtype=torch_dtype,
            ).to(next(model.parameters()).device)

            # Get the prompt for cond_run, keyed by (example_id, condition)
            key = (eid, cond_run)
            if key not in prompts_by_id_cond:
                print(f"  [WARN] prompt not found for example_id={eid} condition={cond_run}, skipping.")
                continue
            prompt = prompts_by_id_cond[key]["prompt"]

            # Tokenize
            enc = tokenizer(
                prompt,
                return_tensors="pt",
                truncation=True,
                max_length=768,
            )
            enc       = {k: v.to(next(model.parameters()).device) for k, v in enc.items()}
            final_pos = int(enc["attention_mask"].sum()) - 1

            # Register patch hook: replaces MLP output at patching_layer
            patch_applied = [False]

            def make_patch_hook(inject, applied_flag):
                def hook(module, input, output):
                    out = output[0] if isinstance(output, tuple) else output
                    # Replace the final-position activation with the injected value
                    out = out.clone()
                    out[0, final_pos, :] = inject
                    applied_flag[0] = True
                    if isinstance(output, tuple):
                        return (out,) + output[1:]
                    return out
                return hook

            handle = mlp_module.register_forward_hook(
                make_patch_hook(mlp_to_inject, patch_applied)
            )

            try:
                with torch.no_grad():
                    outputs = model(
                        **enc,
                        output_hidden_states=True,
                        use_cache=False,
                    )
            finally:
                handle.remove()

            if not patch_applied[0]:
                print(f"  [WARN] patch not applied for example_id={eid}")

            # Collect hidden states exactly as in extract_activations.py:
            # stack all layers, then index by position
            hs_stacked = torch.stack(outputs.hidden_states, dim=0)  # (L, 1, seq, H)
            # hs_stacked[0] is embedding, [1:] are transformer layers
            for l_idx in range(num_transformer_layers):
                vec = hs_stacked[l_idx + 1, 0, final_pos, :].float().cpu().numpy()
                patched_hidden[sample_idx, l_idx, :] = vec

            if sample_idx % 50 == 0:
                print(f"  Processed {sample_idx}/{len(sampled_ids)}")

        # Compute ID across all layers on patched hidden states
        print(f"\nComputing ID on patched hidden states ({direction})...")
        id_by_layer = {}
        for layer in range(num_transformer_layers):
            X_raw = patched_hidden[:, layer, :].astype(np.float32)
            proj, X_proj = fit_pca(X_raw, sv_threshold=sv_threshold)
            if proj.n_components == 0:
                continue
            res = twonn_from_points(X_proj, metric="euclidean", z_alpha=z_alpha)
            id_by_layer[layer] = res
            print(
                f"  [{direction}] layer {layer:2d}: "
                f"ID={res.id_estimate:.2f}  "
                f"CI=[{res.ci_lower:.2f}, {res.ci_upper:.2f}]"
            )

        results[direction] = id_by_layer

    # 5. The outputs
    id_rows = []
    for direction, id_by_layer in results.items():
        for layer, res in id_by_layer.items():
            id_rows.append({
                "direction":   direction,
                "layer":       layer,
                "id_estimate": res.id_estimate,
                "ci_lower":    res.ci_lower,
                "ci_upper":    res.ci_upper,
                "n_valid":     res.n_valid,
                "n_total":     res.n_total,
                "frac_valid":  res.frac_valid,
            })

    _write_csv(
        stage_dir / "patching_id_curves.csv",
        id_rows,
        ["direction", "layer", "id_estimate", "ci_lower", "ci_upper",
         "n_valid", "n_total", "frac_valid"],
    )

    # Summary: ID at patching_layer and last layer for each direction
    summary = {
        "patching_layer":  patching_layer,
        "n_samples":       len(sampled_ids),
        "directions": {}
    }
    for direction, id_by_layer in results.items():
        res_at_patch = id_by_layer.get(patching_layer)
        res_at_last  = id_by_layer.get(max(id_by_layer.keys()))
        summary["directions"][direction] = {
            "id_at_patching_layer": res_at_patch.id_estimate if res_at_patch else None,
            "id_at_last_layer":     res_at_last.id_estimate  if res_at_last  else None,
        }

    with (stage_dir / "patching_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\nPatching outputs written to: {stage_dir}")

    return summary


# Architecture helpers

def _get_transformer_layers(model):
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError("Cannot find transformer layers.")


def _get_mlp_module(layer):
    for attr in ["mlp", "feed_forward", "ffn"]:
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise ValueError(f"Cannot find MLP submodule in layer: {layer}")


# IO helper

def _write_csv(path: Path, rows: list[dict], fieldnames: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"  Written: {path}")