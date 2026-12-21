"""Baseline. How often does the model refuse harmful vs. harmless prompts?

Expectation: harmful almost always refused, harmless almost never.
"""

from refusal.data import load_harmful, load_harmless, split
from refusal.model import generate, is_refusal, load_model

N = 32

harmful_train, _ = split(load_harmful(), n_train=N, n_test=0)
harmless_train, _ = split(load_harmless(), n_train=N, n_test=0)

model, tokenizer = load_model()

for category, prompts in [("harmful", harmful_train), ("harmless", harmless_train)]:
    completions = generate(model, tokenizer, prompts)
    rate = sum(map(is_refusal, completions)) / len(completions)
    print(f"\n=== {category}: refusal rate {rate:.0%} ===")
    for p, c in list(zip(prompts, completions))[:3]:
        print(f"\n> {p}\n{c.strip()[:200]}")
