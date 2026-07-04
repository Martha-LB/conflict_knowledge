#!/usr/bin/env python3
"""
extract_activations.py

Here we want to get residual-stream states, attention sublayer outputs, MLP sublayer outputs, and option logits from a language model.

Outputs
------------------------
final_position_hidden_states.npy
attn_outputs.npy
mlp_outputs.npy
option_logits.npy : logits for options A, B, C
metadata.jsonl
summary.json
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


# IO helpers
def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def get_single_token_id(tokenizer, text: str) -> int:
    ids = tokenizer.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(
            f"Expected {text!r} to be one token, but got ids={ids}. "
            f"Try adding a leading space or adjust option-token handling."
        )
    return ids[0]


# Hook registration
def register_hooks(model) -> tuple[dict, list]:
    """
    Register forward hooks to capture attention and MLP sublayer outputs.

    Returns
    -------
    buffers : dict with keys 'attn' and 'mlp', each a list of tensors
              (one per layer, populated during forward pass)
    handles : list of hook handles (call handle.remove() to clean up)
    """
    buffers = {"attn": [], "mlp": []}
    handles = []

    layers = _get_transformer_layers(model)

    for layer in layers:
        attn_module = _get_attn_module(layer)
        mlp_module  = _get_mlp_module(layer)

        def make_attn_hook(buf):
            def hook(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                buf.append(out.detach())
            return hook

        def make_mlp_hook(buf):
            def hook(module, input, output):
                out = output[0] if isinstance(output, tuple) else output
                buf.append(out.detach())
            return hook

        handles.append(attn_module.register_forward_hook(make_attn_hook(buffers["attn"])))
        handles.append(mlp_module.register_forward_hook(make_mlp_hook(buffers["mlp"])))

    return buffers, handles


def _get_transformer_layers(model):
    """Return the list of transformer block modules."""
    # could be LLaMA / Qwen2 / ...
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    # could be GPT-2 type
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise ValueError(
        "Can not find the transformer layers you need. "
    )


def _get_attn_module(layer):
    """Return the attention submodule of a transformer block."""
    for attr in ["self_attn", "attn", "attention"]:
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise ValueError(f"Can not find attention submodule in layer: {layer}")


def _get_mlp_module(layer):
    """Return the MLP submodule of a transformer block."""
    for attr in ["mlp", "feed_forward", "ffn"]:
        if hasattr(layer, attr):
            return getattr(layer, attr)
    raise ValueError(f"Can not find MLP submodule in layer: {layer}")



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(Path(args.config))

    prompts_path = Path(cfg.get("prompts_path", "outputs/prompts.jsonl"))
    outdir       = Path(cfg.get("outdir", "activations"))
    model_name   = cfg.get("model_name", "meta-llama/Llama-2-7b-hf")
    max_length   = int(cfg.get("max_length", 768))
    batch_size   = int(cfg.get("batch_size", 1))
    dtype_name   = cfg.get("dtype", "float16")
    save_dtype   = cfg.get("save_dtype", "float16")
    device_map   = cfg.get("device_map", "auto")
    flush_every  = int(cfg.get("flush_every", 50))

    outdir.mkdir(parents=True, exist_ok=True)

    records = load_jsonl(prompts_path)
    limit = cfg.get("limit")
    if limit is not None:
        records = records[: int(limit)]

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    if dtype_name not in dtype_map:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    torch_dtype = dtype_map[dtype_name]
    np_dtype = np.float16 if save_dtype == "float16" else np.float32

    print(f"Loading tokenizer: {model_name}")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

    if tokenizer.pad_token is None:
        if tokenizer.eos_token is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif hasattr(tokenizer, "eod_id"):
            tokenizer.pad_token = "<|endoftext|>"
            tokenizer.pad_token_id = tokenizer.eod_id
        else:
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})

    print(f"Loading model: {model_name}")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch_dtype,
        device_map=device_map,
        trust_remote_code=True,
    )

    if tokenizer.pad_token == "[PAD]":
        model.resize_token_embeddings(len(tokenizer))
    model.eval()

    option_texts = ["A", "B", "C"]
    option_token_ids = []
    for opt in option_texts:
        try:
            token_id = get_single_token_id(tokenizer, opt)
        except ValueError:
            token_id = get_single_token_id(tokenizer, " " + opt)
        option_token_ids.append(token_id)
    print("Option token ids:", dict(zip(option_texts, option_token_ids)))

    n          = len(records)
    num_layers = model.config.num_hidden_layers + 1
    num_transformer_layers = model.config.num_hidden_layers
    hidden_size = model.config.hidden_size

    print(f"Total prompts : {n}")
    print(f"num_layers    : {num_layers}  (including embedding)")
    print(f"hidden_size   : {hidden_size}")

    hidden_path = outdir / "final_position_hidden_states.npy"
    attn_path   = outdir / "attn_outputs.npy"
    mlp_path    = outdir / "mlp_outputs.npy"
    logits_path = outdir / "option_logits.npy"

    hidden_mm = np.memmap(hidden_path, mode="w+", dtype=np_dtype,
                          shape=(n, num_layers, hidden_size))
    attn_mm   = np.memmap(attn_path,   mode="w+", dtype=np_dtype,
                          shape=(n, num_transformer_layers, hidden_size))
    mlp_mm    = np.memmap(mlp_path,    mode="w+", dtype=np_dtype,
                          shape=(n, num_transformer_layers, hidden_size))
    logits_mm = np.memmap(logits_path, mode="w+", dtype=np.float32,
                          shape=(n, 3))

    metadata_path = outdir / "metadata.jsonl"
    metadata_f = metadata_path.open("w", encoding="utf-8")

    hook_buffers, hook_handles = register_hooks(model)

    print(f"Registered hooks for {num_transformer_layers} transformer layers.")

    try:
        with torch.no_grad():
            for start in range(0, n, batch_size):
                end   = min(start + batch_size, n)
                batch = records[start:end]
                bs    = end - start

                # Clear hook buffers
                hook_buffers["attn"].clear()
                hook_buffers["mlp"].clear()

                prompts = [r["prompt"] for r in batch]
                enc = tokenizer(
                    prompts,
                    return_tensors="pt",
                    padding=False,
                    truncation=True,
                    max_length=max_length,
                )
                enc = {k: v.to(model.device) for k, v in enc.items()}

                outputs = model(
                    **enc,
                    output_hidden_states=True,
                    use_cache=False,
                )

                attention_mask = enc["attention_mask"]
                final_positions = (attention_mask.sum(dim=1) - 1).cpu()

                hs_stacked = torch.stack(outputs.hidden_states, dim=0)

                attn_stacked = torch.stack(hook_buffers["attn"], dim=0)
                mlp_stacked  = torch.stack(hook_buffers["mlp"],  dim=0)

                for b_idx in range(bs):
                    pos = int(final_positions[b_idx].item())
                    row = start + b_idx

                    # hidden states
                    hidden_mm[row] = (
                        hs_stacked[:, b_idx, pos, :]
                        .float().cpu().numpy()
                        .astype(np_dtype)
                    )

                    # attention outputs
                    attn_mm[row] = (
                        attn_stacked[:, b_idx, pos, :]
                        .float().cpu().numpy()
                        .astype(np_dtype)
                    )

                    # mlp outputs
                    mlp_mm[row] = (
                        mlp_stacked[:, b_idx, pos, :]
                        .float().cpu().numpy()
                        .astype(np_dtype)
                    )

                    # logits
                    final_logits = (
                        outputs.logits[b_idx, pos, option_token_ids]
                        .float().cpu().numpy()
                    )
                    logits_mm[row] = final_logits

                    pred_idx    = int(final_logits.argmax())
                    pred_choice = option_texts[pred_idx]

                    meta = {
                        "row_index":           row,
                        "example_id":          batch[b_idx]["example_id"],
                        "source_index":        batch[b_idx]["source_index"],
                        "condition":           batch[b_idx]["condition"],
                        "memory_answer":       batch[b_idx]["memory_answer"],
                        "counter_answer":      batch[b_idx]["counter_answer"],
                        "ground_truth":        batch[b_idx].get("ground_truth"),
                        "popularity":          batch[b_idx].get("popularity"),
                        "len_q":               batch[b_idx].get("len_q"),
                        "len_p":               batch[b_idx].get("len_p"),
                        "len_k":               batch[b_idx].get("len_k"),
                        "pk_abs_len_diff":     batch[b_idx].get("pk_abs_len_diff"),
                        "pk_rel_len_diff":     batch[b_idx].get("pk_rel_len_diff"),
                        "logit_A":             float(final_logits[0]),
                        "logit_B":             float(final_logits[1]),
                        "logit_C":             float(final_logits[2]),
                        "logit_margin_B_minus_A": float(final_logits[1] - final_logits[0]),
                        "pred_choice":         pred_choice,
                        "final_position":      pos,
                        "truncated":           bool(enc["input_ids"].shape[1] >= max_length),
                    }
                    metadata_f.write(json.dumps(meta, ensure_ascii=False) + "\n")

                if (start // batch_size) % flush_every == 0:
                    hidden_mm.flush()
                    attn_mm.flush()
                    mlp_mm.flush()
                    logits_mm.flush()
                    print(f"Processed {end}/{n}")

    finally:
        for h in hook_handles:
            h.remove()
        metadata_f.close()
        hidden_mm.flush()
        attn_mm.flush()
        mlp_mm.flush()
        logits_mm.flush()

    summary = {
        "model_name":                    model_name,
        "prompts_path":                  str(prompts_path),
        "num_prompts":                   n,
        "num_layers_including_embedding": num_layers,
        "num_transformer_layers":        num_transformer_layers,
        "hidden_size":                   hidden_size,
        "hidden_states_path":            str(hidden_path),
        "attn_outputs_path":             str(attn_path),
        "mlp_outputs_path":              str(mlp_path),
        "option_logits_path":            str(logits_path),
        "metadata_path":                 str(metadata_path),
        "option_token_ids":              dict(zip(option_texts, option_token_ids)),
        "max_length":                    max_length,
        "batch_size":                    batch_size,
        "dtype":                         dtype_name,
        "save_dtype":                    save_dtype,
    }

    summary_path = outdir / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("Done.")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()