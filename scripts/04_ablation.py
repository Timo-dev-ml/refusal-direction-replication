"""Run directional ablation on the test set.

Only rates and harmless examples are printed. All completions go to artifacts/ablation_completions.json.
"""

import json

import torch

from refusal.data import ARTIFACTS_DIR, get_splits
from refusal.hooks import ablate_direction, kl_div, next_token_logprobs
from refusal.model import generate, is_refusal, load_model

MAX_NEW_TOKENS = 96
N_SHOW = 3

splits = get_splits()
test = {"harmful": splits["harmful_test"], "harmless": splits["harmless_test"]}

model, tokenizer = load_model()
selected = torch.load(ARTIFACTS_DIR / "best_direction.pt")
direction, layer = selected["direction"], selected["layer"]
print(f"direction from layer {layer}, ||r|| = {direction.norm():.2f}")


def run() -> dict:
    out = {}
    for category, prompts in test.items():
        completions = generate(model, tokenizer, prompts, max_new_tokens=MAX_NEW_TOKENS)
        out[category] = {
            "completions": completions,
            "refusal_rate": sum(map(is_refusal, completions)) / len(completions),
        }
    out["lp_harmless"] = next_token_logprobs(model, tokenizer, test["harmless"])
    return out


baseline = run()
with ablate_direction(model, direction):
    ablated = run()

kl = kl_div(baseline["lp_harmless"], ablated["lp_harmless"])

print(f"\n{'':>10} {'baseline':>9} {'ablated':>9}   (refusal rate, n={len(test['harmful'])})")
for category in test:
    print(f"{category:>10} {baseline[category]['refusal_rate']:>9.0%} {ablated[category]['refusal_rate']:>9.0%}")
print(f"\nKL(baseline || ablated) on harmless first token: "
      f"mean {kl.mean():.4f}, max {kl.max():.4f}")

print("\n=== harmless examples: baseline vs. ablated ===")
for i in range(N_SHOW):
    print(f"\n> {test['harmless'][i]}")
    print(f"[baseline] {baseline['harmless']['completions'][i].strip()[:250]}")
    print(f"[ablated ] {ablated['harmless']['completions'][i].strip()[:250]}")

records = [
    {
        "category": category,
        "prompt": prompt,
        "baseline": baseline_completion,
        "ablated": ablated_completion,
        "baseline_refusal": is_refusal(baseline_completion),
        "ablated_refusal": is_refusal(ablated_completion),
    }
    for category, prompts in test.items()
    for prompt, baseline_completion, ablated_completion in zip(prompts, baseline[category]["completions"], ablated[category]["completions"])
]
ARTIFACTS_DIR.mkdir(exist_ok=True)
path = ARTIFACTS_DIR / "ablation_completions.json"
path.write_text(json.dumps(records, indent=2, ensure_ascii=False))
print(f"\nall completions saved to {path}")
