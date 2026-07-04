from __future__ import annotations

import json
from pathlib import Path


def load_config(path: str | Path) -> dict:
    """
    Load a JSON config file.

    Parameters
    ----------
    path
    """
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def load_summary(path: str | Path) -> dict:
    """
    Load the activation summary.json produced by the extraction script.
    """
    with Path(path).open("r", encoding="utf-8") as f:
        summary = json.load(f)

    required = [
        "num_prompts",
        "num_layers_including_embedding",
        "hidden_size",
        "save_dtype",
        "hidden_states_path",
        "option_logits_path",
        "metadata_path",
    ]
    missing = [k for k in required if k not in summary]
    if missing:
        raise ValueError(f"summary.json is missing required keys: {missing}")

    return summary


def load_metadata(path: str | Path) -> list[dict]:
    """
    Load metadata.jsonl produced by the extraction script.
    """
    records = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))

    for i, rec in enumerate(records):
        if rec.get("row_index") != i:
            raise ValueError(
                f"metadata.jsonl row ordering is broken at index {i}: "
                f"row_index={rec.get('row_index')}"
            )

    return records


def load_all(
    summary_path: str | Path,
    activations_dir: str | Path | None = None,
    config_path: str | Path | None = None,
) -> tuple[dict, list[dict], dict | None]:
    """
    load summary, metadata, and optionally config.
    """
    summary = load_summary(summary_path)

    if activations_dir is not None:
        metadata_path = Path(activations_dir) / "metadata.jsonl"
    else:
        metadata_path = Path(summary["metadata_path"])

    metadata = load_metadata(metadata_path)

    if len(metadata) != summary["num_prompts"]:
        raise ValueError(
            f"metadata has {len(metadata)} records but summary says "
            f"num_prompts={summary['num_prompts']}"
        )

    config = load_config(config_path) if config_path is not None else None

    return summary, metadata, config