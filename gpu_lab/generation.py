"""Autoregressive generation with an optional, deliberately simple KV cache."""

import torch

from .runtime import precision_context


@torch.inference_mode()
def generate(model, prompt, new_tokens=16, use_cache=True, precision="fp32", temperature=0.0):
    """temperature=0 is greedy; positive temperatures sample from the distribution.

    Random weights produce meaningless token IDs. This is a systems experiment,
    not a useful chatbot. Generation includes the prompt in the returned tensor.
    """
    if new_tokens < 0 or temperature < 0:
        raise ValueError("new_tokens and temperature must be nonnegative")
    if prompt.ndim != 2 or prompt.shape[1] == 0:
        raise ValueError("prompt must have shape [batch, nonempty sequence]")
    if prompt.shape[1] + new_tokens > model.config.max_seq_len:
        raise ValueError("Prompt plus generated tokens must fit max_seq_len")
    model.eval()
    output = prompt.clone()
    cache = None
    with precision_context(prompt.device, precision):
        for step in range(new_tokens):
            # Prefill: process all prompt tokens once. Decode: only the newest token.
            current_input = output[:, -1:] if use_cache and step > 0 else output
            logits, cache = model(current_input, cache=cache, use_cache=use_cache)
            next_logits = logits[:, -1, :]
            if temperature == 0:
                next_token = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probabilities = torch.softmax(next_logits.float() / temperature, dim=-1)
                next_token = torch.multinomial(probabilities, num_samples=1)
            output = torch.cat((output, next_token), dim=1)
    return output


def cache_bytes(cache):
    return sum(tensor.numel() * tensor.element_size() for pair in cache for tensor in pair)
