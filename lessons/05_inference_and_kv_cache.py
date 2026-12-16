# %% [markdown]
# # 5. Inference: prefill, decoding, and the KV cache
#
# **Goal:** understand why training throughput is not generation throughput.
# Training processes many known tokens in parallel. Autoregressive generation
# predicts one token, appends it, then predicts the next. **Prefill** reads the
# prompt; **decode** advances one token at a time. A KV cache keeps each layer's
# previous keys and values, avoiding repeated projections and hidden-state
# computation for the prefix. Each new query still attends over the past.
#
# ```text
# No cache: [a b c] -> d; [a b c d] -> e; [a b c d e] -> f
# Cache:    [a b c] -> d;       [d] -> e;         [e] -> f
#           store K,V       append K,V        append K,V
# ```
#
# This implementation concatenates tensors when growing the cache. That makes
# the logic readable but introduces copies; production servers often preallocate
# or page the cache. A tiny model may not benefit from caching at short contexts.

# %%
from pathlib import Path
import os
import sys

ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents) if (path / "gpu_lab").is_dir())
sys.path.insert(0, str(ROOT))
import gpu_lab  # Apply the documented Windows/Conda setup before numerical imports.
import torch
import matplotlib.pyplot as plt
from gpu_lab.model import ModelConfig, TinyTransformer
from gpu_lab.runtime import choose_device, measure
from gpu_lab.generation import generate, cache_bytes

torch.set_num_threads(4)
torch.manual_seed(42)
device = choose_device(os.environ.get("GPU_LAB_DEVICE", "auto"))
model = TinyTransformer(ModelConfig(attention="sdpa")).to(device).eval()
prompt = torch.randint(model.config.vocab_size, (1, 64), device=device)

# %% [markdown]
# ## Verify numerical equivalence before timing
#
# The cached path must use correct positional offsets and a correctly aligned
# causal mask. A single query after a cached prefix may attend to the entire
# prefix. A naive triangular mask of shape `[1, prefix_length]` would be wrong.
# Floating point rounding can differ across shapes/kernels, so compare logits
# with a tolerance. Near-tied logits can even change a greedy token choice.

# %%
with torch.inference_mode():
    full_logits, _ = model(prompt)
    _, cache = model(prompt[:, :-1], use_cache=True)
    last_logits, cache = model(prompt[:, -1:], cache=cache, use_cache=True)
torch.testing.assert_close(last_logits[:, -1], full_logits[:, -1], atol=2e-5, rtol=2e-4)
print("Cached and full-prefix logits agree.")
actual_bytes = cache_bytes(cache)
expected_bytes = 2 * model.config.layers * prompt.shape[0] * prompt.shape[1] * model.config.width * 4
print("Actual cache bytes:", actual_bytes, "formula:", expected_bytes)
del full_logits, last_logits, cache

# %% [markdown]
# ## Cache memory grows with context and concurrent sequences
#
# For this ordinary multi-head attention model:
# `KV bytes = 2 × layers × batch × cached_tokens × width × bytes_per_value`.
# The 2 is for keys **and** values. This formula counts cache tensors only, not
# model weights, activations, temporary copies, or allocator overhead. Models
# with grouped-query/multi-query attention use fewer KV heads and a different
# width term. Here inference remains FP32 unless AMP is explicitly requested.

# %%
lengths = [16, 32, 64, 128, 256]
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
for batch in [1, 4, 16]:
    mib = [2 * model.config.layers * batch * length * model.config.width * 4 / 1024**2
           for length in lengths]
    ax.plot(lengths, mib, marker="o", label=f"batch {batch}")
ax.set(xlabel="Cached tokens", ylabel="KV tensors (MiB)", title="Analytical FP32 cache storage")
ax.legend(); plt.show()

# %% [markdown]
# ## End-to-end generation comparison
#
# Both runs include prefill, 24 generated tokens, sampling by argmax, and cache
# management where applicable. Tokens/second counts **new** tokens only, not
# prompt tokens. This is different from training throughput. Random weights
# usually repeat unhelpful token IDs; speed does not imply useful language.

# %%
new_tokens = 24
generation_rows = []
for use_cache in [False, True]:
    result = measure(lambda: generate(model, prompt, new_tokens, use_cache=use_cache), device,
                     warmup=2, repeats=5)
    generation_rows.append(result)
    print(f"cache={use_cache}: {result['wall_ms']:.2f} ms, "
          f"{new_tokens * 1000 / result['wall_ms']:.1f} new tokens/s")
fig, ax = plt.subplots(figsize=(6, 3), layout="constrained")
ax.bar(["Recompute prefix", "KV cache"], [row["wall_ms"] for row in generation_rows],
       color=["#2864a6", "#168477"])
ax.set(ylabel="Median wall time (ms)", title="Generate 24 tokens after a 64-token prompt")
plt.show()
print("Example output IDs:", generate(model, prompt[:, :8], 8)[0].tolist())

# %% [markdown]
# ## Separate prefill from a single decode step
#
# The next experiment reuses a fixed cache without mutating it between trials.
# It measures one-token decoding at one context length, not an entire request.
# The returned enlarged cache is discarded each time. Real decode cost changes
# as the context grows. Compare prompt lengths 16, 64, and 128 as an exercise.

# %%
with torch.inference_mode():
    prefill = measure(lambda: model(prompt, use_cache=True), device)
    _, cache = model(prompt, use_cache=True)
    next_input = torch.ones((1, 1), dtype=torch.long, device=device)
    decode = measure(lambda: model(next_input, cache=cache, use_cache=True), device)
print(f"Prefill ({prompt.shape[1]} tokens): {prefill['wall_ms']:.3f} ms")
print(f"Decode (1 token, {prompt.shape[1]} cached): {decode['wall_ms']:.3f} ms")
del cache

# %% [markdown]
# ## Experiments for inference intuition
#
# 1. Increase batch size and compare per-request latency with total new tokens/s.
# 2. Try `precision="fp16"` or `"bf16"` on CUDA, with correctness checks.
# 3. Use positive `temperature` in `generate` to sample rather than use argmax.
#    Temperature changes the token distribution; it does not train the model.
# 4. Explain why longer contexts increase cache memory even with optimized
#    attention. SDPA avoids some intermediates, not the need to retain past KV.
