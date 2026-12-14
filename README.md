# Refusal Direction: A Small Replication

Paper: Arditi et al. 2024, *Refusal in Language Models Is Mediated by a Single Direction*

**Claim:** Whether a chat model refuses depends on a single direction `r` in the residual stream.
- If you project `r` out of all activations (ablation), the model stops refusing.
- If you add `r` to harmless prompts, the model refuses those too.

Model: `Qwen/Qwen2.5-1.5B-Instruct`, bf16, fits comfortably in 12 GB.

## Setup

```bash
uv sync
uv run python scripts/01_baseline.py
```
