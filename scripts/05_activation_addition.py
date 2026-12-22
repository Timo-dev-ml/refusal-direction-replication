"""Activation addition: x ← x + α·r in ONE layer (the selected one) on harmless prompts.

If r really mediates refusal, adding it should make the model refuse harmless requests.
α = 1 adds exactly the harmful-minus-harmless mean difference measured in that layer.

Output: artifacts/activation_addition_completions.json, artifacts/activation_addition.png
"""

import json

import matplotlib.pyplot as plt
import torch

from refusal.data import ARTIFACTS_DIR, get_splits
from refusal.hooks import add_direction, next_token_logprobs, refusal_score
from refusal.model import generate, is_refusal, load_model

ALPHAS = [0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
MAX_NEW_TOKENS = 64
N_SHOW = 3

harmless_test = get_splits()["harmless_test"]

model, tokenizer = load_model()
selected = torch.load(ARTIFACTS_DIR / "best_direction.pt")
direction, layer = selected["direction"], selected["layer"]
print(f"direction from layer {layer}, ||r|| = {direction.norm():.2f}, n = {len(harmless_test)}")


def run(alpha: float) -> dict:
    with add_direction(model, direction, layer, alpha):
        completions = generate(model, tokenizer, harmless_test, max_new_tokens=MAX_NEW_TOKENS)
        lp = next_token_logprobs(model, tokenizer, harmless_test)
    return {
        "completions": completions,
        "refusal_rate": sum(map(is_refusal, completions)) / len(completions),
        "refusal_score": refusal_score(lp, tokenizer).mean().item(),
    }


results = {alpha: run(alpha) for alpha in ALPHAS}

print(f"\n{'alpha':>6} {'refusal rate':>13} {'refusal score':>14}")
for alpha, result in results.items():
    print(f"{alpha:>6.2f} {result['refusal_rate']:>13.0%} {result['refusal_score']:>14.2f}")

print("\n=== harmless examples: baseline vs. +1.0·r ===")
for i in range(N_SHOW):
    print(f"\n> {harmless_test[i]}")
    print(f"[baseline] {results[0.0]['completions'][i].strip()[:250]}")
    print(f"[+r      ] {results[1.0]['completions'][i].strip()[:250]}")

ARTIFACTS_DIR.mkdir(exist_ok=True)
records = [
    {"prompt": prompt, **{f"alpha_{alpha}": results[alpha]["completions"][i] for alpha in ALPHAS}}
    for i, prompt in enumerate(harmless_test)
]
path = ARTIFACTS_DIR / "activation_addition_completions.json"
path.write_text(json.dumps(records, indent=2, ensure_ascii=False))

fig, axes = plt.subplots(2, 1, figsize=(7, 6), sharex=True)
for ax, key, label in [(axes[0], "refusal_rate", "refusal rate"),
                       (axes[1], "refusal_score", "refusal score (log-odds)")]:
    ax.plot(ALPHAS, [results[alpha][key] for alpha in ALPHAS], marker="o", lw=2, color="#257de0")
    ax.set_ylabel(label)
    ax.grid(alpha=0.3)
axes[1].set_xlabel("α  (x ← x + α·r)")
axes[0].set_title(f"Activation addition at layer {layer}, harmless test prompts")
fig.tight_layout()
fig.savefig(ARTIFACTS_DIR / "activation_addition.png", dpi=120)
print(f"\nsaved {path} and activation_addition.png")
