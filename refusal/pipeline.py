"""Steps 2 + 3 (directions, layer selection) as functions, so step 6 can repeat them per seed.

Same logic as scripts/02_directions.py and scripts/03_select_direction.py.
"""

import torch

from refusal.hooks import (ablate_direction, kl_div, mean_last_token_acts_hooks,
                           next_token_logprobs, refusal_score)
from refusal.model import generate, is_refusal

KL_THRESHOLD = 0.1
MAX_LAYER_FRAC = 0.8
SELECTION_MAX_NEW_TOKENS = 32


def compute_directions(model, tokenizer, harmful: list[str], harmless: list[str]) -> torch.Tensor:
    """Difference in means at the last token, [n_layers + 1, d_model] (fp32, on CPU)."""
    mean_harmful = mean_last_token_acts_hooks(model, tokenizer, harmful)
    mean_harmless = mean_last_token_acts_hooks(model, tokenizer, harmless)
    return (mean_harmful - mean_harmless).cpu()


def refusal_rate(model, tokenizer, prompts: list[str], max_new_tokens: int) -> float:
    """Fraction of greedy completions that the substring heuristic flags as refusals."""
    completions = generate(model, tokenizer, prompts, max_new_tokens=max_new_tokens)
    return sum(map(is_refusal, completions)) / len(completions)


def select_layer(model, tokenizer, directions: torch.Tensor,
                 harmful_val: list[str], harmless_val: list[str]) -> int:
    """Ablate each candidate r_l, return the layer with the lowest refusal on harmful_val.

    Filters as in 03: skip the last 20% of layers and directions with KL > threshold.
    KL is computed first, so filtered layers skip the (expensive) generation.
    """
    n_layers = directions.shape[0] - 1
    logprobs_baseline = next_token_logprobs(model, tokenizer, harmless_val)

    candidates = []  # (refusal_rate, refusal_score, layer)
    for layer in range(1, n_layers + 1):
        if layer >= MAX_LAYER_FRAC * n_layers:
            break
        with ablate_direction(model, directions[layer]):
            logprobs = next_token_logprobs(model, tokenizer, harmless_val)
            kl = kl_div(logprobs_baseline, logprobs).mean().item()
            if kl > KL_THRESHOLD:
                print(f"  layer {layer:>2}: KL {kl:.3f}, filtered")
                continue
            rate = refusal_rate(model, tokenizer, harmful_val, SELECTION_MAX_NEW_TOKENS)
            score = refusal_score(next_token_logprobs(model, tokenizer, harmful_val),
                                  tokenizer).mean().item()
        print(f"  layer {layer:>2}: KL {kl:.3f}, refusal rate {rate:.0%}, score {score:.2f}")
        candidates.append((rate, score, layer))

    assert candidates, "all layers filtered out, relax KL_THRESHOLD?"
    return min(candidates)[2]


def random_direction_with_same_norm(direction: torch.Tensor, seed: int) -> torch.Tensor:
    """Random direction (isotropic Gaussian) with the same norm as `direction`."""
    generator = torch.Generator().manual_seed(seed)
    vector = torch.randn(direction.shape, generator=generator)
    return vector / vector.norm() * direction.norm()
