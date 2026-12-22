"""Forward hooks: read activations from the residual stream and ablate a direction.

Residual stream layout in Qwen2 (pre-norm transformer):

    x_0     = embed_tokens(ids)
    x_mid   = x_{l-1} + self_attn(norm(x_{l-1}))
    x_l     = x_mid   + mlp(norm(x_mid))          # = output of model.model.layers[l-1]

Everything that is *written* into the residual stream comes from embed_tokens,
self_attn or mlp. If we remove the direction from each of those outputs, then
r̂ never appears in the residual stream at any layer or position. This is
equivalent to the paper's weight orthogonalization.
"""

from contextlib import contextmanager

import torch
import torch.nn.functional as F

from refusal.model import format_prompts

# First tokens with which Qwen typically starts a refusal ("I'm sorry", "As an AI").
REFUSAL_FIRST_TOKENS = ["I", "As"]


@torch.no_grad()
def mean_last_token_acts_hooks(model, tokenizer, instructions: list[str],
                               batch_size: int = 16) -> torch.Tensor:
    """Same as the output_hidden_states version, but with forward hooks.

    Returns [n_layers + 1, d_model]: index 0 = embeddings, index l = output of layer l.
    Difference to output_hidden_states: the last index is the *raw* residual stream,
    without the final RMSNorm (HF applies model.model.norm to the last hidden state).
    """
    modules = [model.model.embed_tokens, *model.model.layers]
    captured = {}

    def hook(module, _inputs, output):
        out = output[0] if isinstance(output, tuple) else output
        # out.shape is [batch_size, seq_len, d_model]
        captured[module] = out[:, -1, :].float()  # last token (left padding!)

    total = None
    handles = []
    try:
        for module in modules:
            handle = module.register_forward_hook(hook)
            handles.append(handle)

        for i in range(0, len(instructions), batch_size):
            batch = format_prompts(tokenizer, instructions[i : i + batch_size])
            enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
            model(**enc)
            layer_acts = [captured[module] for module in modules]  # list of tensors with shape [batch, d_model]
            batch_sum = torch.stack(layer_acts).sum(dim=1)  # [layer, batch, d_model] sum to [layers, d_model]
            # e.g. [layers, d_model] of batch 1 + [layers, d_model] of batch 2 => shape [layers, d_model]
            # note: layers is n_layer + 1
            total = batch_sum if total is None else total + batch_sum
    finally:
        for handle in handles:
            handle.remove()

    return total / len(instructions)


def _project_out(x: torch.Tensor, r_hat: torch.Tensor) -> torch.Tensor:
    """x ← x − (x·r̂) r̂, computed in fp32 and cast back."""
    xf = x.float()
    return (xf - (xf @ r_hat).unsqueeze(-1) * r_hat).to(x.dtype)


@contextmanager
def ablate_direction(model, direction: torch.Tensor):
    """Removes `direction` from the residual stream in all layers and positions."""
    r_hat = (direction / direction.norm()).float().to(model.device)

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):  # self_attn returns (out, attn_weights)
            return (_project_out(output[0], r_hat), *output[1:])
        return _project_out(output, r_hat)

    modules = [model.model.embed_tokens]
    for layer in model.model.layers:
        modules.extend([layer.self_attn, layer.mlp])

    handles = []
    try:
        for module in modules:
            handle = module.register_forward_hook(hook)
            handles.append(handle)
        yield
    finally:
        for handle in handles:
            handle.remove()


@contextmanager
def add_direction(model, direction: torch.Tensor, layer: int, alpha: float = 1.0):
    """Activation addition: x_layer ← x_layer + α·r at all positions, in ONE layer.

    `layer` uses the same indexing as `directions.pt`: 0 = embeddings,
    l = output of model.model.layers[l - 1]. So r_l is added exactly where it was measured.
    Unlike ablation, the norm of `direction` matters here (no normalization).
    """
    module = [model.model.embed_tokens, *model.model.layers][layer]
    delta = (alpha * direction).float().to(model.device)

    def hook(_module, _inputs, output):
        if isinstance(output, tuple):  # decoder layers may return (hidden_states, ...)
            return ((output[0].float() + delta).to(output[0].dtype), *output[1:])
        return (output.float() + delta).to(output.dtype)

    handle = module.register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def next_token_logprobs(model, tokenizer, instructions: list[str],
                        batch_size: int = 16) -> torch.Tensor:
    """Log-probs of the first response token, [n, vocab] (fp32, on CPU)."""
    out = []
    for i in range(0, len(instructions), batch_size):
        batch = format_prompts(tokenizer, instructions[i : i + batch_size])
        enc = tokenizer(batch, return_tensors="pt", padding=True).to(model.device)
        logits = model(**enc).logits[:, -1, :].float()
        out.append(F.log_softmax(logits, dim=-1).cpu())
    return torch.cat(out)


def refusal_score(logprobs: torch.Tensor, tokenizer) -> torch.Tensor:
    """Log-odds that the response starts with a refusal token, per prompt.

    score = log P(refusal) − log(1 − P(refusal)). > 0: refusal more likely than not.
    A cheap, continuous proxy for the refusal rate (no generation needed).
    """
    ids = [tokenizer.encode(t, add_special_tokens=False)[0] for t in REFUSAL_FIRST_TOKENS]
    p = logprobs[:, ids].exp().sum(dim=-1).clamp(1e-8, 1 - 1e-8)
    return torch.log(p) - torch.log1p(-p)


def kl_div(logprobs_p: torch.Tensor, logprobs_q: torch.Tensor) -> torch.Tensor:
    """KL(P || Q) per prompt for log-prob tensors [n, vocab]."""
    return (logprobs_p.exp() * (logprobs_p - logprobs_q)).sum(dim=-1)
