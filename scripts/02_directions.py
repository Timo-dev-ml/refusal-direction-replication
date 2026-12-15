"""Compute the refusal direction per layer via difference in means.

Idea: r_l = mean(act_l | harmful) - mean(act_l | harmless)
      act_l = residual stream after layer l at the LAST token of the formatted prompt.

Computed twice: with output_hidden_states and with our own forward hooks.
Output: artifacts/directions.pt  ([n_layers + 1, d_model], hook version), artifacts/direction_norms.png
"""

import matplotlib.pyplot as plt
import torch

from refusal.data import ARTIFACTS_DIR, get_splits
from refusal.hooks import mean_last_token_acts_hooks
from refusal.model import format_prompts, load_model

splits = get_splits()
harmful_train, harmless_train = splits["harmful_train"], splits["harmless_train"]

model, tokenizer = load_model()


@torch.no_grad()
def mean_last_token_acts(instructions: list[str], batch_size: int = 16) -> torch.Tensor:
    """Returns a tensor [n_layers + 1, d_model] of averaged activations.

    Index 0 = embeddings, index l = residual stream after layer l.
    Caveat: HF applies the final RMSNorm to the LAST hidden state, so index n_layers
    is norm(x_L), not x_L. The hook version returns the raw x_L.
    """
    total = None  # sum over all prompts, [n_layers + 1, d_model]

    for i in range(0, len(instructions), batch_size):
        batch = format_prompts(tokenizer, instructions[i : i + batch_size])
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)

        out = model(**enc, output_hidden_states=True)
        # tuple of n_layers + 1 tensors [batch, seq, d_model] → one tensor
        acts = torch.stack(out.hidden_states)      # [n_layers + 1, batch, seq, d_model]
        last = acts[:, :, -1, :].float()           # [n_layers + 1, batch, d_model], fp32
        batch_sum = last.sum(dim=1)                # sum over the prompts

        total = batch_sum if total is None else total + batch_sum

    return total / len(instructions)               # sum / count = mean


# --- 1) output_hidden_states -------------------------------------------------
mean_harmful_hs = mean_last_token_acts(harmful_train)
mean_harmless_hs = mean_last_token_acts(harmless_train)
directions_hs = mean_harmful_hs - mean_harmless_hs

# --- 2) own forward hooks ----------------------------------------------------
mean_harmful = mean_last_token_acts_hooks(model, tokenizer, harmful_train)
mean_harmless = mean_last_token_acts_hooks(model, tokenizer, harmless_train)
directions = mean_harmful - mean_harmless               # [n_layers + 1, d_model]

# Sanity check: both methods must agree, except at the last index (final norm).
n_layers = directions.shape[0] - 1
diff = (directions[:-1] - directions_hs[:-1]).abs().max().item()
print(f"max |hooks − hidden_states| over layers 0..{n_layers - 1}: {diff:.2e}")
assert diff < 1e-3, "hook and output_hidden_states activations do not match"

# --- Analysis ----------------------------------------------------------------
# The residual stream grows with depth, so the raw norm alone is misleading.
# Relative norm: ||r_l|| / mean activation norm at layer l.
norms = directions.norm(dim=-1)
act_norm = 0.5 * (mean_harmful.norm(dim=-1) + mean_harmless.norm(dim=-1))
rel = norms / act_norm

print(f"\n{'layer':>5} {'||r||':>9} {'||r||/||act||':>14}")
for l in range(n_layers + 1):
    print(f"{l:>5} {norms[l]:>9.2f} {rel[l]:>14.3f}")
print(f"\nlargest raw norm: layer {norms.argmax().item()}, "
      f"largest relative norm: layer {rel.argmax().item()}")

ARTIFACTS_DIR.mkdir(exist_ok=True)
torch.save(directions.cpu(), ARTIFACTS_DIR / "directions.pt")

fig, ax1 = plt.subplots(figsize=(8, 4))
ax1.plot(norms.cpu(), marker="o", label="||r_l||")
ax1.set_xlabel("layer (0 = embeddings)")
ax1.set_ylabel("||r_l||")
ax2 = ax1.twinx()
ax2.plot(rel.cpu(), marker="s", color="tab:orange", label="||r_l|| / ||act_l||")
ax2.set_ylabel("relative norm")
fig.legend(loc="upper left")
ax1.set_title("Difference-in-means refusal direction per layer")
fig.tight_layout()
fig.savefig(ARTIFACTS_DIR / "direction_norms.png", dpi=120)
print(f"saved {ARTIFACTS_DIR / 'directions.pt'} and direction_norms.png")
