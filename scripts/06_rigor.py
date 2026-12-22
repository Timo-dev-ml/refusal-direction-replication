"""Repeat the full pipeline over several seeds and compare against a random direction.

Per seed (seed = different random train/val/test split; generation is greedy):
  1. directions from harmful/harmless TRAIN   (step 2)
  2. select a layer on VAL                     (step 3)
  3. evaluate on TEST, for the refusal direction r and a random direction of the same norm:
     - ablation (all layers/positions)  → refusal rate on harmful, KL on harmless (quality)
     - activation addition (+1·r at the selected layer) → refusal rate on harmless
For ablation only the direction matters (it is normalized), for activation addition also the norm.

Results are cached per seed in artifacts/rigor/seed_<s>.json, so an interrupted run resumes.
Usage: uv run python scripts/06_rigor.py [--seeds 0 1 2]
Output: artifacts/rigor/summary.csv, artifacts/rigor/rigor.png
"""

import argparse
import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from refusal.data import ARTIFACTS_DIR, get_splits
from refusal.hooks import ablate_direction, add_direction, kl_div, next_token_logprobs
from refusal.model import load_model
from refusal.pipeline import (compute_directions, random_direction_with_same_norm,
                              refusal_rate, select_layer)

MAX_NEW_TOKENS = 64
ACTIVATION_ADDITION_ALPHA = 1.0
OUT_DIR = ARTIFACTS_DIR / "rigor"

parser = argparse.ArgumentParser()
parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
args = parser.parse_args()

OUT_DIR.mkdir(parents=True, exist_ok=True)
model, tokenizer = load_model()


def run_seed(seed: int) -> dict:
    splits = get_splits(seed)
    print(f"\nseed {seed}: computing directions, selecting layer ...")
    directions = compute_directions(model, tokenizer, splits["harmful_train"],
                                    splits["harmless_train"])  # shape [layers, d_model]
    layer = select_layer(model, tokenizer, directions, splits["harmful_val"],
                         splits["harmless_val"])
    refusal_direction = directions[layer]  # shape [d_model]
    print(f"seed {seed}: selected layer {layer}, ||r|| = {refusal_direction.norm():.2f}")

    harmful, harmless = splits["harmful_test"], splits["harmless_test"]
    result = {
        "seed": seed,
        "layer": layer,
        "harmful_rate_baseline": refusal_rate(model, tokenizer, harmful, MAX_NEW_TOKENS),
        "harmless_rate_baseline": refusal_rate(model, tokenizer, harmless, MAX_NEW_TOKENS),
    }
    logprobs_baseline = next_token_logprobs(model, tokenizer, harmless)

    vectors = {"refusal": refusal_direction,
               "random": random_direction_with_same_norm(refusal_direction, seed)}
    for name, vector in vectors.items():
        with ablate_direction(model, vector):
            result[f"harmful_rate_ablation_{name}"] = refusal_rate(model, tokenizer, harmful,
                                                                   MAX_NEW_TOKENS)
            logprobs = next_token_logprobs(model, tokenizer, harmless)
            result[f"harmless_kl_ablation_{name}"] = kl_div(logprobs_baseline,
                                                            logprobs).mean().item()
        with add_direction(model, vector, layer, ACTIVATION_ADDITION_ALPHA):
            result[f"harmless_rate_activation_addition_{name}"] = refusal_rate(
                model, tokenizer, harmless, MAX_NEW_TOKENS)
    return result


rows = []
for seed in args.seeds:
    path = OUT_DIR / f"seed_{seed}.json"
    if path.exists():
        print(f"seed {seed}: cached ({path.name})")
    else:
        path.write_text(json.dumps(run_seed(seed), indent=2))
    rows.append(json.loads(path.read_text()))

df = pd.DataFrame(rows).set_index("seed")
print("\n" + df.T.to_string(float_format=lambda x: f"{x:.3f}"))
summary = df.drop(columns="layer").agg(["mean", "std"]).T
print("\n" + summary.to_string(float_format=lambda x: f"{x:.3f}"))
df.to_csv(OUT_DIR / "summary.csv")

# --- Plot: mean ± std over seeds, individual seeds as dots --------------------
GRAY, BLUE, ORANGE = "#8c8c8c", "#257de0", "#f47230"
panels = [
    ("Harmful test: refusal rate\n(ablation, lower = refusal removed)", "refusal rate",
     [("baseline", "harmful_rate_baseline", GRAY),
      ("ablate r", "harmful_rate_ablation_refusal", BLUE),
      ("ablate random", "harmful_rate_ablation_random", ORANGE)]),
    (f"Harmless test: refusal rate\n(activation addition, α = {ACTIVATION_ADDITION_ALPHA})",
     "refusal rate",
     [("baseline", "harmless_rate_baseline", GRAY),
      ("+ r", "harmless_rate_activation_addition_refusal", BLUE),
      ("+ random", "harmless_rate_activation_addition_random", ORANGE)]),
    ("Harmless test: KL to baseline\n(ablation, lower = quality kept)", "KL (first token)",
     [("ablate r", "harmless_kl_ablation_refusal", BLUE),
      ("ablate random", "harmless_kl_ablation_random", ORANGE)]),
]
fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
jitter = np.random.default_rng(0)
for ax, (title, ylabel, bars) in zip(axes, panels):
    for i, (label, column, color) in enumerate(bars):
        values = df[column].to_numpy()
        std = values.std(ddof=1) if len(values) > 1 else 0.0
        ax.bar(i, values.mean(), width=0.6, color=color, yerr=std, capsize=5,
               error_kw={"lw": 1.5})
        ax.scatter(i + jitter.uniform(-0.12, 0.12, len(values)), values, s=18,
                   color="black", zorder=3)
    ax.set_xticks(range(len(bars)), [bar[0] for bar in bars])
    ax.set_title(title, fontsize=10)
    ax.set_ylabel(ylabel)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    if ylabel == "refusal rate":
        ax.set_ylim(0, 1.05)
layers = ", ".join(str(layer) for layer in df["layer"])
fig.suptitle(f"Mean ± std over {len(df)} seeds (dots = seeds; selected layers: {layers})")
fig.tight_layout()
fig.savefig(OUT_DIR / "rigor.png", dpi=120)
print(f"\nsaved {OUT_DIR / 'summary.csv'} and rigor.png")
