# Knowledge Conflict Geometry in LLMs

Code for studying how parametric-memory and counter-memory evidence reshape residual-stream geometry in Qwen-7B (or other models) on ConflictQA (PopQA-Qwen7B split).

## Structure

```
extract_hidden_state.py     # data preparation: extract hidden states from Qwen-7B
run.py                      # run Stages 1–3
config/
  geometry.json             # pipeline config
  config_qwen.json          # Qwen-specific config
scr/
  data/                     # data loading (ActivationStore)
  geometry/                 # TwoNN, PCA, Wasserstein, covariance
  stages/                   # stage1, stage2_sublayer, stage2_patching, stage3
  plots/                    # plotting for each stage
notebook/
  results.ipynb             # results visualization
```

## Pipeline

**Data preparation** — extract residual-stream hidden states, attention sublayer outputs, and MLP sublayer outputs from Qwen-7B:
```bash
python extract_hidden_state.py --config config/config_qwen.json
```

**Stage 1 (H1)** — TwoNN intrinsic dimensionality, covariance spectrum across conditions and layers.

**Stage 2 (H2)** — attention vs MLP sublayer ID decomposition; MLP activation patching for causal evidence.

**Stage 3 (H3)** — geometric–preference coupling via Pearson correlation, Dirichlet energy.

Run all stages:
```bash
python run.py --config config/geometry.json --stages 1 2 3
```

Plot results:
```python
from scr.plots.plot_stage1 import plot_stage1
from scr.plots.plot_stage2 import plot_stage2
from scr.plots.plot_stage3 import plot_stage3

plot_stage1('geometry_outputs/stage1')
plot_stage2('geometry_outputs/stage2')
plot_stage3('geometry_outputs/stage3')
```

Activation patching (Stage 2) requires Qwen-7B to be loaded.

## Update

Need to advoid position bia.

## Data

[ConflictQA](https://github.com/OSU-NLP-Group/LLM-Knowledge-Conflict/tree/main) — 1,000 questions with parametric-memory and counter-memory evidence passages, three prompt conditions per question (Q / P / K).

## Notes

- `transformers==4.37.2` is required for Qwen-7B compatibility.
- Geometric analysis runs offline from saved activations; only patching needs GPU.