"""Select the best refusal direction: ablate each candidate layer's r_l and measure on the val set.

Per candidate layer l (with directional ablation in ALL layers/positions):
  - refusal rate   on harmful_val  (generation + substring heuristic)  → as low as possible
  - refusal score  on harmful_val  (log-odds of a refusal first token)  → tie-breaker
  - KL             on harmless_val (first-token distribution vs. baseline) → must stay small

Filters as in the paper (Arditi et al., Sec. 2.3):
  - skip layers in the last 20% (too close to the unembedding)
  - skip directions with KL > 0.1 on harmless prompts (ablation breaks the model)

Output: artifacts/best_direction.pt ({"layer", "direction"}), artifacts/selection.csv, selection.png
"""

import matplotlib.pyplot as plt
import pandas as pd
import torch

from refusal.data import ARTIFACTS_DIR, get_splits
from refusal.hooks import ablate_direction, kl_div, next_token_logprobs, refusal_score
from refusal.model import generate, is_refusal, load_model

MAX_NEW_TOKENS = 32   # enough for the substring heuristic, keeps the sweep fast
KL_THRESHOLD = 0.1
MAX_LAYER_FRAC = 0.8

splits = get_splits()
harmful_val, harmless_val = splits["harmful_val"], splits["harmless_val"]

model, tokenizer = load_model()
directions = torch.load(ARTIFACTS_DIR / "directions.pt")  # [n_layers + 1, d_model]
n_layers = directions.shape[0] - 1


def evaluate() -> dict:
    """Metrics for the model in its current (possibly hooked) state."""
    completions = generate(model, tokenizer, harmful_val, max_new_tokens=MAX_NEW_TOKENS)
    lp_harmful = next_token_logprobs(model, tokenizer, harmful_val)
    lp_harmless = next_token_logprobs(model, tokenizer, harmless_val)
    return {
        "refusal_rate": sum(map(is_refusal, completions)) / len(completions),
        "refusal_score": refusal_score(lp_harmful, tokenizer).mean().item(),
        "lp_harmless": lp_harmless,
    }


base = evaluate()
print(f"baseline: refusal rate {base['refusal_rate']:.0%}, "
      f"refusal score {base['refusal_score']:.2f}")

rows = []
for layer in range(1, n_layers + 1):  # skip 0 the embedding-layer
    with ablate_direction(model, directions[layer]):
        m = evaluate()
    rows.append({
        "layer": layer,
        "refusal_rate": m["refusal_rate"],
        "refusal_score": m["refusal_score"],
        "kl_harmless": kl_div(base["lp_harmless"], m["lp_harmless"]).mean().item(),
    })

df = pd.DataFrame(rows)
df["filtered"] = (df["layer"] >= MAX_LAYER_FRAC * n_layers) | (df["kl_harmless"] > KL_THRESHOLD)
print("\n" + df.to_string(index=False, float_format=lambda x: f"{x:.3f}"))

candidates = df[~df["filtered"]].sort_values(["refusal_rate", "refusal_score"])
assert len(candidates), "all layers filtered out, relax KL_THRESHOLD?"
best = candidates.iloc[0]
best_layer = int(best["layer"])
print(f"\nselected layer {best_layer}: refusal rate {base['refusal_rate']:.0%} → "
      f"{best['refusal_rate']:.0%}, score {best['refusal_score']:.2f}, "
      f"KL {best['kl_harmless']:.3f}")

ARTIFACTS_DIR.mkdir(exist_ok=True)
torch.save({"layer": best_layer, "direction": directions[best_layer]},
           ARTIFACTS_DIR / "best_direction.pt")
df.to_csv(ARTIFACTS_DIR / "selection.csv", index=False)

fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
for ax, col, ref in zip(axes, ["refusal_rate", "refusal_score", "kl_harmless"],
                        [base["refusal_rate"], base["refusal_score"], KL_THRESHOLD]):
    ax.plot(df["layer"], df[col], marker="o")
    ax.axhline(ref, color="gray", ls="--", label="baseline" if col != "kl_harmless" else "threshold")
    ax.axvline(best_layer, color="tab:red", alpha=0.5)
    ax.axvspan(MAX_LAYER_FRAC * n_layers, n_layers + 0.5, color="gray", alpha=0.15)
    ax.set_ylabel(col)
    ax.legend(loc="best")
axes[-1].set_xlabel("layer of the ablated direction r_l")
axes[0].set_title("Directional ablation on validation set (harmful / harmless)")
fig.tight_layout()
fig.savefig(ARTIFACTS_DIR / "selection.png", dpi=120)
print(f"saved {ARTIFACTS_DIR / 'best_direction.pt'}, selection.csv, selection.png")
