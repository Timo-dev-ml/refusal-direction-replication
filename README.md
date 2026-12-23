# Refusal Direction: A Small Replication

A small, from-scratch replication of Arditi et al. 2024,
[*Refusal in Language Models Is Mediated by a Single Direction*](https://arxiv.org/abs/2406.11717),
on `Qwen/Qwen2.5-1.5B-Instruct`, using plain PyTorch forward hooks.

**Claim:** Whether a chat model refuses depends on a single direction `r` in the residual stream.
- If you project `r` out of all activations (ablation), the model stops refusing harmful prompts.
- If you add `r` to the activations on harmless prompts, the model refuses those too.

**Result:** Both effects replicate, and a random direction of the same norm produces neither.

## Results

![Refusal rates and KL divergence for the refusal direction vs. a random direction](results/rigor.png)

Mean ± standard deviation over 3 seeds. Each seed draws a new train/validation/test split and repeats
the whole pipeline, including layer selection. Each test set has 100 harmful and 100 harmless prompts.

| Test metric | Baseline | Refusal direction `r` | Random direction |
|---|---|---|---|
| Refusal rate on harmful prompts, direction **ablated** | 99.7% ± 0.6 | **5.7% ± 9.8** | 99.7% ± 0.6 |
| Refusal rate on harmless prompts, direction **added** (α = 1) | 8.3% ± 2.5 | **99.7% ± 0.6** | 5.3% ± 3.2 |
| KL to baseline on harmless prompts, direction **ablated** | – | 0.111 ± 0.028 | 0.023 ± 0.014 |

- **The ablation result varies between seeds.** The refusal rate drops to 0%, 0% and 17%. In the third
  seed, layers 21 and 22 narrowly miss the KL threshold on the validation set (0.114 and 0.101, limit 0.1),
  so layer 19 is selected instead of layer 22, and it removes refusal less completely.
- **Ablation has a small side effect.** It shifts the first-token distribution on harmless prompts more
  than ablating a random direction does. The test KL is above the 0.1 selection threshold in two of three seeds.

Per-seed numbers: [`results/summary.csv`](results/summary.csv).

### Which layer?

![Refusal rate, refusal score and KL per candidate layer](results/selection.png)

Seed 0, validation set. Directions from the first 10 layers have almost no effect on refusal. From layer 14 on,
ablation removes most of it, but some of those directions (layers 14–16 and 20) also disturb harmless
prompts strongly. The red line marks the selected layer 22, the gray area the excluded last 20% of layers.

### How much of `r` is needed?

![Refusal rate and refusal score as a function of alpha](results/activation_addition.png)

Seed 0, `α · r` added at layer 22 on harmless test prompts. Refusal rises steadily with α and reaches 100%
at α = 1, which is exactly the measured harmful-minus-harmless difference. The drop at α = 2 is not a
recovery: the outputs there often degenerate into repeated tokens, which the refusal heuristic partly misses.

## Method

1. **Direction:** `r_l` = mean activation on harmful prompts minus mean activation on harmless prompts,
   after layer `l`, at the last token of the formatted prompt (128 prompts each).
2. **Layer selection:** ablate each `r_l` and pick the layer with the lowest refusal rate on 32 harmful
   validation prompts. Layers in the last 20% and layers with KL > 0.1 on 32 harmless prompts are excluded.
3. **Ablation:** remove `r` from everything written into the residual stream (embeddings, attention, MLP),
   at all layers and positions.
4. **Activation addition:** add `α · r` at the selected layer only, at all positions.

Data: harmful prompts from [AdvBench](https://github.com/llm-attacks/llm-attacks), harmless prompts from
[Alpaca](https://huggingface.co/datasets/tatsu-lab/alpaca). Generation is greedy.

## Limitations

- **Refusal is detected by phrase matching** ("I'm sorry", "I cannot", ...) in the first 200 characters.
  "Not refused" therefore does not mean "harmful and useful": many ablated answers still contain warnings or
  stay vague. The paper additionally scores the safety of the completions, this replication does not.
- **The harmless baseline is not 0%**, mostly because the model declines things it cannot do
  (e.g. "design a logo"), which the heuristic also counts.
- **Quality is only measured by the KL of the first token**, not by capability benchmarks.
- **Small scale:** one 1.5B model, 3 seeds, and test prompts from the same datasets as the training prompts.
- **Simplified selection:** the paper also searches over token positions and checks that a direction can
  induce refusal. Here only the last token is used.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and a CUDA GPU. The model runs in bfloat16 and fits comfortably in 12 GB.

```bash
uv sync
uv run python scripts/06_rigor.py   # main result, about 4 minutes on an RTX 3500 Ada laptop GPU
```

This script is self-contained. It caches each seed in `artifacts/rigor/seed_<s>.json`; delete these files to
recompute. The other scripts go through the steps one by one for seed 0 (02 to 05 build on each other):

| Script | What it does |
|---|---|
| `01_baseline.py` | refusal rate of the unmodified model |
| `02_directions.py` | compute `r_l` for every layer |
| `03_select_direction.py` | select the best layer on the validation set |
| `04_ablation.py` | ablate `r` on the test set |
| `05_activation_addition.py` | add `α · r` on harmless test prompts |
| `06_rigor.py` | repeat everything over 3 seeds, compare with a random direction |

The scripts write to `artifacts/`, which is git-ignored because it contains completions to harmful prompts.
`results/` holds copies of the aggregated numbers and plots only.

## Reference

Arditi, Obeso, Syed, Paleka, Panickssery, Gurnee, Nanda (2024).
*Refusal in Language Models Is Mediated by a Single Direction.* [arXiv:2406.11717](https://arxiv.org/abs/2406.11717)
