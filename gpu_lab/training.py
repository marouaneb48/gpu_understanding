"""An explicit training step: clear gradients -> forward -> backward -> update."""

import torch
from torch.nn import functional as F

from .runtime import precision_context


def make_batch(batch_size, seq_len, vocab_size, device, pattern=False, seed=123):
    """Return inputs and next-token targets, with no external data dependencies.

    Random tokens are useful for timing, but have no learnable next-token rule.
    pattern=True generates counting sequences, e.g. 5,6,7,8,... modulo vocabulary.
    """
    if min(batch_size, seq_len, vocab_size) < 1:
        raise ValueError("batch size, sequence length, and vocabulary must be positive")
    generator = torch.Generator().manual_seed(seed)
    if pattern:
        starts = torch.randint(vocab_size, (batch_size, 1), generator=generator)
        tokens = (starts + torch.arange(seq_len + 1)) % vocab_size
    else:
        tokens = torch.randint(vocab_size, (batch_size, seq_len + 1), generator=generator)
    tokens = tokens.to(device)
    return tokens[:, :-1].contiguous(), tokens[:, 1:].contiguous()


def next_token_loss(logits, targets):
    # Cross entropy expects [number of predictions, vocabulary] and [targets].
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))


def make_scaler(device, precision):
    # FP16 has a narrow exponent range. Scaling helps small gradients survive.
    # BF16 usually does not need gradient scaling; FP32 does not need it either.
    return torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")


def train_step(model, optimizer, inputs, targets, precision="fp32", accumulation_steps=1,
               scaler=None, max_grad_norm=1.0):
    """One optimizer update, optionally split into equal microbatches.

    inputs contains the FULL effective batch; splitting it demonstrates activation
    savings. For real datasets, transfer each microbatch separately to also save
    input memory. The scaler must persist across updates when using FP16.
    """
    device = inputs.device
    if accumulation_steps < 1 or inputs.shape[0] % accumulation_steps:
        raise ValueError("Batch size must be divisible by positive accumulation_steps")
    if precision == "fp16" and scaler is None:
        raise ValueError("Create a persistent scaler with make_scaler for FP16 training")
    if scaler is None:
        scaler = make_scaler(device, precision)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = torch.zeros((), device=device)

    micro_inputs = inputs.chunk(accumulation_steps)
    micro_targets = targets.chunk(accumulation_steps)
    for x, y in zip(micro_inputs, micro_targets):
        with precision_context(device, precision):
            logits, _ = model(x)
            loss = next_token_loss(logits, y) / accumulation_steps
        scaler.scale(loss).backward()
        total_loss += loss.detach()   # Never retain the autograd graph for logging.

    scaler.unscale_(optimizer)
    if max_grad_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    scaler.step(optimizer)
    scaler.update()
    return total_loss  # The caller decides when a CPU synchronization is acceptable.
