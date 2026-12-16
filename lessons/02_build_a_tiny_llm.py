# %% [markdown]
# # 2. Build and inspect a tiny language model
#
# **Goal:** connect Transformer math, tensor shapes, and memory allocations.
# Our randomly initialized decoder has the same basic computation pattern as a
# large language model, but far fewer parameters. It is not pretrained and does
# not understand language. Integer IDs stand in for tokenizer output, so nothing
# needs downloading. We use learned positions, ordinary multi-head attention,
# LayerNorm, and GELU; real LLMs may use other variants.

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
from gpu_lab.runtime import choose_device
from gpu_lab.training import make_batch, next_token_loss
from gpu_lab.plots import model_diagram, memory_diagram

torch.set_num_threads(4)
torch.manual_seed(42)
device = choose_device(os.environ.get("GPU_LAB_DEVICE", "auto"))
config = ModelConfig()  # Edit width, layers, heads, or vocabulary here.
model = TinyTransformer(config).to(device)
print(config)
print(f"Parameters: {model.parameter_count:,}")
print(f"FP32 parameter storage: {model.parameter_count * 4 / 1024**2:.2f} MiB")
model_diagram(); plt.show()

# %% [markdown]
# ## Follow the shapes
#
# | Symbol | Meaning | Default in this cell |
# |---|---|---|
# | B | sequences processed together | 4 |
# | T | tokens per sequence | 64 |
# | C | hidden width | 128 |
# | H | independent attention heads | 4 |
# | V | vocabulary size | 128 |
#
# Inputs `[B,T]` become hidden states `[B,T,C]`. A linear projection creates Q,
# K, V; each is reshaped to `[B,H,T,C/H]`. Attention computes
# `softmax(Q @ K.transpose(-2,-1) / sqrt(C/H) + causal_mask) @ V`.
# The output head produces logits `[B,T,V]`, not probabilities. Cross entropy
# combines log-softmax and the target lookup.
#
# **Read now:** `gpu_lab/model.py`, especially `CausalSelfAttention.forward`.
# The explicit implementation materializes `[B,H,T,T]` attention scores.

# %%
inputs, targets = make_batch(4, 64, config.vocab_size, device)
logits, _ = model(inputs)
loss = next_token_loss(logits, targets)
print("Input shape:", tuple(inputs.shape), "target shape:", tuple(targets.shape))
print("Logit shape:", tuple(logits.shape), "loss:", loss.item())
print("Input IDs: ", inputs[0, :8].tolist())
print("Target IDs:", targets[0, :8].tolist())
print("Notice: each target is the NEXT token in the original sequence.")
del logits, loss  # Release the graph before the next experiment.

# %% [markdown]
# ## Causal masking prevents cheating
#
# A prediction at position 3 may read positions 0 through 3, but never position
# 4. During training, all positions are computed in parallel; the mask prevents
# future-token leakage. During generation, tokens are produced sequentially.
# The True/False convention below means **True = allowed**.

# %%
allowed = torch.ones(8, 8, dtype=torch.bool).tril()
fig, ax = plt.subplots(figsize=(5, 4), layout="constrained")
ax.imshow(allowed, cmap="Blues", vmin=0, vmax=1)
ax.set(xlabel="Key position (read from)", ylabel="Query position (predict at)",
       title="Causal mask: blue = permitted attention")
plt.show()

model.eval()
changed = inputs.clone()
changed[:, 32:] = (changed[:, 32:] + 1) % config.vocab_size
with torch.inference_mode():
    original_logits, _ = model(inputs)
    changed_logits, _ = model(changed)
torch.testing.assert_close(original_logits[:, :32], changed_logits[:, :32])
print("Passed: changing future tokens did not change earlier predictions.")
del original_logits, changed_logits

# %% [markdown]
# ## Parameters are only one part of training memory
#
# In this implementation, FP32 parameters need 4 bytes each. Gradients add 4;
# Adam's two FP32 moment buffers add 8. This gives a **16P-byte persistent-state
# estimate**, excluding activations, temporary buffers, allocator slack, and the
# CUDA context. Optimizer state is created at the first update, not construction.
# AMP leaves these FP32 parameters in place; it does not halve every component.
# Tied embedding/output weights count once. Other optimizers and explicit model
# casting have different budgets.

# %%
memory_diagram(model.parameter_count); plt.show()
for name, parameter in list(model.named_parameters())[:8]:
    print(f"{name:35} {str(tuple(parameter.shape)):18} {parameter.numel():8,}")
print("Tied weights:", model.lm_head.weight is model.token_embedding.weight)

# %% [markdown]
# ## Predict before you change a setting
#
# - Double C: the main projection/MLP weights grow roughly fourfold (C²).
# - Double layers: block parameters and computation grow roughly linearly.
# - Double T: the explicit attention score matrix grows fourfold (T²).
# - Double H while holding C fixed: each head shrinks; projection weights remain
#   the same size, but explicit score storage grows with H.
#
# **Exercise:** instantiate width 64, 128, and 256 models on CPU; print parameter
# counts. Then use lesson 4 to measure actual peaks. A parameter estimate alone
# cannot tell you whether a training job fits.
