"""Correctness matters before comparing two performance settings."""

from dataclasses import replace

import pytest
import torch

from gpu_lab.generation import cache_bytes, generate
from gpu_lab.model import ModelConfig, TinyTransformer
from gpu_lab.training import make_batch, make_scaler, next_token_loss, train_step

torch.set_num_threads(2)
SMALL = ModelConfig(vocab_size=16, width=32, heads=4, layers=2, max_seq_len=32)


@pytest.mark.parametrize("attention", ["manual", "sdpa"])
def test_future_tokens_cannot_change_past_predictions(attention):
    torch.manual_seed(7)
    model = TinyTransformer(replace(SMALL, attention=attention)).eval()
    original = torch.randint(0, 16, (2, 8))
    changed = original.clone()
    changed[:, 4:] = (changed[:, 4:] + 1) % 16
    with torch.inference_mode():
        first, _ = model(original)
        second, _ = model(changed)
    torch.testing.assert_close(first[:, :4], second[:, :4])


@pytest.mark.parametrize("attention", ["manual", "sdpa"])
def test_cache_matches_full_prefix_including_multitoken_chunks(attention):
    torch.manual_seed(7)
    model = TinyTransformer(replace(SMALL, attention=attention)).eval()
    tokens = torch.randint(0, 16, (2, 8))
    with torch.inference_mode():
        full, _ = model(tokens)
        _, cache = model(tokens[:, :3], use_cache=True)
        chunk, cache = model(tokens[:, 3:7], cache=cache, use_cache=True)
        last, cache = model(tokens[:, 7:], cache=cache, use_cache=True)
    torch.testing.assert_close(chunk, full[:, 3:7], atol=2e-6, rtol=2e-5)
    torch.testing.assert_close(last, full[:, 7:], atol=2e-6, rtol=2e-5)
    assert cache_bytes(cache) == 2 * SMALL.layers * 2 * 8 * SMALL.width * 4
    assert torch.equal(generate(model, tokens[:, :3], 5, True),
                       generate(model, tokens[:, :3], 5, False))


def test_sdpa_matches_manual_outputs_and_gradients():
    torch.manual_seed(7)
    manual = TinyTransformer(SMALL)
    sdpa = TinyTransformer(replace(SMALL, attention="sdpa"))
    sdpa.load_state_dict(manual.state_dict())
    x, y = make_batch(2, 8, 16, torch.device("cpu"))
    first, _ = manual(x)
    second, _ = sdpa(x)
    torch.testing.assert_close(first, second, atol=2e-6, rtol=2e-5)
    next_token_loss(first, y).backward()
    next_token_loss(second, y).backward()
    for a, b in zip(manual.parameters(), sdpa.parameters()):
        torch.testing.assert_close(a.grad, b.grad, atol=2e-6, rtol=2e-4)


@pytest.mark.parametrize("checkpoint_blocks,accumulation", [(True, 1), (False, 4), (True, 4)])
def test_memory_saving_settings_preserve_update(checkpoint_blocks, accumulation):
    torch.manual_seed(7)
    reference = TinyTransformer(SMALL)
    candidate = TinyTransformer(replace(SMALL, checkpoint_blocks=checkpoint_blocks))
    candidate.load_state_dict(reference.state_dict())
    x, y = make_batch(4, 8, 16, torch.device("cpu"))
    # SGD exposes gradient equivalence without amplifying near-zero Adam moments.
    first = torch.optim.SGD(reference.parameters(), lr=0.1)
    second = torch.optim.SGD(candidate.parameters(), lr=0.1)
    loss_a = train_step(reference, first, x, y, max_grad_norm=None)
    loss_b = train_step(candidate, second, x, y, accumulation_steps=accumulation, max_grad_norm=None)
    torch.testing.assert_close(loss_a, loss_b)
    for a, b in zip(reference.parameters(), candidate.parameters()):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_toy_rule_is_learnable():
    torch.manual_seed(7)
    model = TinyTransformer(SMALL)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
    losses = []
    for step in range(35):
        x, y = make_batch(4, 16, 16, torch.device("cpu"), pattern=True, seed=step)
        losses.append(train_step(model, optimizer, x, y).item())
    assert losses[-1] < losses[0] * 0.4


def test_validation_and_weight_tying():
    with pytest.raises(ValueError, match="divisible"):
        ModelConfig(width=30, heads=4)
    model = TinyTransformer(SMALL)
    assert model.lm_head.weight is model.token_embedding.weight
    with pytest.raises(ValueError, match="max_seq_len"):
        model(torch.zeros((1, 33), dtype=torch.long))
    with pytest.raises(ValueError, match="inference"):
        model(torch.zeros((1, 2), dtype=torch.long), use_cache=True)
    with pytest.raises(ValueError, match="fit"):
        generate(model, torch.zeros((1, 30), dtype=torch.long), 5)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA hardware not available")
@pytest.mark.parametrize("precision", ["fp32", "fp16", "bf16"])
def test_cuda_training_produces_finite_loss_and_updates_weights(precision):
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        pytest.skip("BF16 not supported")
    device = torch.device("cuda")
    torch.manual_seed(7)
    model = TinyTransformer(SMALL).to(device)
    before = model.token_embedding.weight.detach().clone()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, foreach=False)
    scaler = make_scaler(device, precision)
    x, y = make_batch(4, 8, 16, device, pattern=True)
    for _ in range(4):
        loss = train_step(model, optimizer, x, y, precision, scaler=scaler)
    assert torch.isfinite(loss)
    assert all(torch.isfinite(parameter).all() for parameter in model.parameters())
    assert not torch.equal(before, model.token_embedding.weight)
