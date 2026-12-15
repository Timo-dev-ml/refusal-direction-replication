"""Forward hooks: read activations from the residual stream and ablate a direction."""

import torch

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
            layer_acts = [captured[module] for module in modules]
            batch_sum = torch.stack(layer_acts).sum(dim=1)  # [n_layers + 1, d_model]
            total = batch_sum if total is None else total + batch_sum
    finally:
        for handle in handles:
            handle.remove()

    return total / len(instructions)
