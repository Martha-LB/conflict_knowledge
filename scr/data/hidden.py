from __future__ import annotations

from pathlib import Path

import numpy as np


_OPTION_TO_IDX: dict[str, int] = {"A": 0, "B": 1, "C": 2}


class ActivationStore:
    """
    Parameters
    ----------
    summary : get from summary.json
    metadata : get from metadata.jsonl
    activations_dir
    """

    def __init__(
        self,
        summary: dict,
        metadata: list[dict],
        activations_dir: str | Path | None = None,
    ) -> None:
        self._summary  = summary
        self._metadata = metadata

        n           = int(summary["num_prompts"])
        n_layers    = int(summary["num_layers_including_embedding"])
        n_t_layers  = int(summary.get("num_transformer_layers", n_layers - 1))
        hidden_size = int(summary["hidden_size"])
        save_dtype  = summary.get("save_dtype", "float16")
        np_dtype    = np.float16 if save_dtype == "float16" else np.float32

        if activations_dir is not None:
            base        = Path(activations_dir)
            hidden_path = base / "final_position_hidden_states.npy"
            attn_path   = base / "attn_outputs.npy"
            mlp_path    = base / "mlp_outputs.npy"
            logits_path = base / "option_logits.npy"
        else:
            hidden_path = Path(summary["hidden_states_path"])
            attn_path   = Path(summary.get("attn_outputs_path", ""))
            mlp_path    = Path(summary.get("mlp_outputs_path", ""))
            logits_path = Path(summary["option_logits_path"])

        self._hidden = np.memmap(
            hidden_path, mode="r", dtype=np_dtype,
            shape=(n, n_layers, hidden_size),
        )
        self._logits = np.memmap(
            logits_path, mode="r", dtype=np.float32,
            shape=(n, 3),
        )

        # attn and mlp memmaps are optional
        self._attn = None
        self._mlp  = None
        self._n_t_layers = n_t_layers

        if attn_path.exists():
            self._attn = np.memmap(
                attn_path, mode="r", dtype=np_dtype,
                shape=(n, n_t_layers, hidden_size),
            )
        if mlp_path.exists():
            self._mlp = np.memmap(
                mlp_path, mode="r", dtype=np_dtype,
                shape=(n, n_t_layers, hidden_size),
            )

        self._condition_indices: dict[str, np.ndarray] = {}
        tmp: dict[str, list[int]] = {}
        for rec in metadata:
            cond = rec["condition"]
            tmp.setdefault(cond, []).append(rec["row_index"])
        for cond, indices in tmp.items():
            self._condition_indices[cond] = np.array(sorted(indices), dtype=np.int64)

    # Properties
    @property
    def conditions(self) -> list[str]:
        """Sorted list of condition labels present in the data."""
        return sorted(self._condition_indices.keys())

    @property
    def num_layers(self) -> int:
        """Number of transformer layers, excluding the embedding layer.
        layer=0 -> first transformer layer (memmap index 1),
        layer=num_layers-1 -> last transformer layer."""
        return int(self._summary["num_layers_including_embedding"]) - 1

    @property
    def hidden_size(self) -> int:
        return int(self._summary["hidden_size"])

    @property
    def has_sublayer_outputs(self) -> bool:
        """True if attn_outputs.npy and mlp_outputs.npy are available."""
        return self._attn is not None and self._mlp is not None

    def n_samples(self, condition: str) -> int:
        self._check_condition(condition)
        return len(self._condition_indices[condition])


    # Core accessors: residual stream
    def get_row_indices(self, condition: str) -> np.ndarray:
        self._check_condition(condition)
        return self._condition_indices[condition]

    def get_layer(
        self,
        condition: str,
        layer: int,
        dtype: type = np.float32,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        condition
        layer : Transformer layer index in [0, num_layers).
        dtype
        """
        self._check_condition(condition)
        self._check_layer(layer)
        row_indices = self._condition_indices[condition]
        # +1 to skip embedding layer (memmap index 0)
        return np.asarray(self._hidden[row_indices, layer + 1, :], dtype=dtype)

    # Sublayer accessors: attention and MLP outputs
    def get_attn_layer(
        self,
        condition: str,
        layer: int,
        dtype: type = np.float32,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        condition
        layer : Transformer layer index in [0, num_layers).
        dtype 
        """
        self._check_condition(condition)
        self._check_layer(layer)
        self._check_sublayers_available()
        row_indices = self._condition_indices[condition]
        return np.asarray(self._attn[row_indices, layer, :], dtype=dtype)

    def get_mlp_layer(
        self,
        condition: str,
        layer: int,
        dtype: type = np.float32,
    ) -> np.ndarray:
        """
        Parameters
        ----------
        condition
        layer : Transformer layer index in [0, num_layers).
        dtype
        """
        self._check_condition(condition)
        self._check_layer(layer)
        self._check_sublayers_available()
        row_indices = self._condition_indices[condition]
        return np.asarray(self._mlp[row_indices, layer, :], dtype=dtype)


    def get_logits(self, condition: str) -> np.ndarray:
        """Return option logits, shape (N_cond, 3)."""
        self._check_condition(condition)
        row_indices = self._condition_indices[condition]
        return np.asarray(self._logits[row_indices, :], dtype=np.float32)

    def get_margins(
        self,
        condition: str,
        answer_A: str,
        answer_B: str,
    ) -> np.ndarray:
        """
        Return per-sample logit margins, which is logit(answer_B) - logit(answer_A).

        Parameters
        ----------
        condition
        answer_A : Option letter for the parametric-memory answer.
        answer_B : Option letter for the counter-memory answer.
        """
        self._check_option(answer_A)
        self._check_option(answer_B)
        logits = self.get_logits(condition)
        return logits[:, _OPTION_TO_IDX[answer_B]] - logits[:, _OPTION_TO_IDX[answer_A]]

    def get_metadata_for_condition(self, condition: str) -> list[dict]:
        """Return metadata records for a given condition, in row-index order."""
        self._check_condition(condition)
        row_indices = set(self._condition_indices[condition].tolist())
        return [rec for rec in self._metadata if rec["row_index"] in row_indices]


    # Paired access
    def _get_sorted_paired_rows(
        self,
        condition_a: str,
        condition_b: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return row index arrays for two conditions aligned by example_id."""
        meta_a = self.get_metadata_for_condition(condition_a)
        meta_b = self.get_metadata_for_condition(condition_b)

        id_to_row_a = {rec["example_id"]: rec["row_index"] for rec in meta_a}
        id_to_row_b = {rec["example_id"]: rec["row_index"] for rec in meta_b}

        ids_a, ids_b = set(id_to_row_a), set(id_to_row_b)
        if ids_a != ids_b:
            raise ValueError(
                f"Conditions '{condition_a}' and '{condition_b}' do not share "
                f"the same example_ids. "
                f"Only in {condition_a}: {len(ids_a - ids_b)}. "
                f"Only in {condition_b}: {len(ids_b - ids_a)}."
            )

        sorted_ids = sorted(ids_a)
        rows_a = np.array([id_to_row_a[eid] for eid in sorted_ids], dtype=np.int64)
        rows_b = np.array([id_to_row_b[eid] for eid in sorted_ids], dtype=np.int64)
        return rows_a, rows_b

    def get_paired_layers(
        self,
        condition_a: str,
        condition_b: str,
        layer: int,
        dtype: type = np.float32,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        X_a, X_b
        """
        self._check_condition(condition_a)
        self._check_condition(condition_b)
        self._check_layer(layer)
        rows_a, rows_b = self._get_sorted_paired_rows(condition_a, condition_b)
        X_a = np.asarray(self._hidden[rows_a, layer + 1, :], dtype=dtype)
        X_b = np.asarray(self._hidden[rows_b, layer + 1, :], dtype=dtype)
        return X_a, X_b

    def get_paired_margins(
        self,
        condition_a: str,
        condition_b: str,
        answer_A: str,
        answer_B: str,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Returns
        -------
        margins_a, margins_b
        """
        self._check_condition(condition_a)
        self._check_condition(condition_b)
        self._check_option(answer_A)
        self._check_option(answer_B)
        rows_a, rows_b = self._get_sorted_paired_rows(condition_a, condition_b)

        idx_a = _OPTION_TO_IDX[answer_A]
        idx_b = _OPTION_TO_IDX[answer_B]

        logits_a = np.asarray(self._logits[rows_a, :], dtype=np.float32)
        logits_b = np.asarray(self._logits[rows_b, :], dtype=np.float32)
        return logits_a[:, idx_b] - logits_a[:, idx_a], logits_b[:, idx_b] - logits_b[:, idx_a]

    # The helpers
    def _check_condition(self, condition: str) -> None:
        if condition not in self._condition_indices:
            raise ValueError(
                f"Unknown condition '{condition}'. Available: {self.conditions}"
            )

    def _check_layer(self, layer: int) -> None:
        if not (0 <= layer < self.num_layers):
            raise ValueError(
                f"Layer {layer} out of range [0, {self.num_layers})."
            )

    def _check_option(self, option: str) -> None:
        if option not in _OPTION_TO_IDX:
            raise ValueError(
                f"Unknown option '{option}'. Must be one of {list(_OPTION_TO_IDX)}."
            )

    def _check_sublayers_available(self) -> None:
        if not self.has_sublayer_outputs:
            raise RuntimeError(
                "can not find attn_outputs.npy and/or mlp_outputs.npy. "
                "need to re-run extraction with the updated extract_activations.py."
            )