# %% [markdown]
# # 3. Train, accumulate gradients, and save your work
#
# **Goal:** understand one optimizer update and where memory is retained.
# Random independent token sequences have no next-token rule to learn. For an
# informative loss curve, we start from random weights and train on a tiny
# counting rule: `5,6,7,8,...` modulo 32. This teaches the training mechanics;
# learning this rule is not learning natural language.
#
# ```text
# zero_grad -> forward -> loss -> backward -> clip gradients -> optimizer.step
#                 |                 ^
#                 +--- saved activations ---+
# ```
#
# `model.train()` controls training-dependent layers. `model.eval()` controls
# evaluation behavior. Neither disables gradient tracking; `no_grad()` or
# `inference_mode()` does that separately. This model has no dropout, making
# numerical comparisons easier.

# %%
from pathlib import Path
from dataclasses import asdict
import os
import sys

ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents) if (path / "gpu_lab").is_dir())
sys.path.insert(0, str(ROOT))
import gpu_lab  # Apply the documented Windows/Conda setup before numerical imports.
import torch
import matplotlib.pyplot as plt
from gpu_lab.model import ModelConfig, TinyTransformer
from gpu_lab.runtime import choose_device, memory_snapshot
from gpu_lab.training import make_batch, next_token_loss, train_step

torch.set_num_threads(4)
torch.manual_seed(42)
device = choose_device(os.environ.get("GPU_LAB_DEVICE", "auto"))
config = ModelConfig(vocab_size=32, width=64, heads=4, attention="sdpa")
model = TinyTransformer(config).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3, foreach=False)
print("Before first update:", memory_snapshot(device))

# %% [markdown]
# ## First, write the update explicitly
#
# `backward()` adds to `.grad`; it does not update weights. `optimizer.step()`
# uses gradients to update weights. `zero_grad(set_to_none=True)` discards old
# gradient tensors. Saving an attached loss tensor in a list can retain its
# autograd graph; save a detached value instead. `.item()` copies a scalar to
# Python and synchronizes CUDA, so avoid it inside performance measurements.

# %%
x, y = make_batch(8, 32, config.vocab_size, device, pattern=True)
model.train()
optimizer.zero_grad(set_to_none=True)
logits, _ = model(x)
loss = next_token_loss(logits, y)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
optimizer.step()
print("First loss:", loss.item())
print("After Adam has allocated its state:", memory_snapshot(device))
del logits, loss

# %% [markdown]
# ## Make the loss curve meaningful
#
# Each update uses new starting tokens, with the same counting rule. The
# convenience function below performs the same FP32 update as the explicit cell.
# Logging every step is fine for this short teaching run, but not a speed test.

# %%
losses = []
for step in range(80):
    x, y = make_batch(8, 32, config.vocab_size, device, pattern=True, seed=step)
    loss = train_step(model, optimizer, x, y)
    losses.append(loss.item())
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
ax.plot(range(1, len(losses) + 1), losses)
ax.set(xlabel="Optimizer update", ylabel="Cross entropy (nats / token)",
       title="Random weights learn a deliberately simple counting rule")
plt.show()
print(f"Training loss: {losses[0]:.3f} -> {losses[-1]:.3f}")
model.eval()
with torch.inference_mode():
    x, y = make_batch(16, 32, config.vocab_size, device, pattern=True, seed=999)
    predictions, _ = model(x)
    print("Accuracy on fresh counting sequences:", (predictions.argmax(-1) == y).float().mean().item())
del predictions, loss

# %% [markdown]
# ## Gradient accumulation and activation checkpointing
#
# Effective batch = microbatch size × accumulation steps (on one GPU).
# Instead of processing 8 examples together, process 4 groups of 2. Divide each
# mean loss by 4, call backward each time, and update the optimizer only once.
# This lowers activation memory but launches more work sequentially. The weight
# and optimizer memory does not shrink. Our helper splits an already resident
# batch; a real input pipeline can transfer each microbatch separately.
#
# Equal-size groups with equal sequence lengths make division by 4 correct.
# With variable lengths or padding, weight losses by the number of valid tokens.
# Accumulation can also differ from a full batch with batch-dependent layers.
# **Checkpointing** is different: discard some activations and recompute them
# during backward. It trades extra compute for lower activation memory. Lesson 4
# measures both techniques. A checkpoint *file* below is another, unrelated use
# of the word.

# %%
x, y = make_batch(8, 32, config.vocab_size, device, pattern=True, seed=1000)
loss = train_step(model, optimizer, x, y, accumulation_steps=4)
print("One update from four microbatches:", loss.item())

# %% [markdown]
# ## Save and reload a checkpoint you created
#
# Saving only weights supports inference. Resuming training also needs optimizer
# state; exact reproducibility can require random-generator, scaler, and data
# loader states. This small example saves weights/config and checks a round trip.
# `map_location` lets you load the same checkpoint on CPU or CUDA.

# %%
output = Path(os.environ.get("GPU_LAB_RESULTS", ROOT / "results"))
output.mkdir(parents=True, exist_ok=True)
checkpoint_path = output / "lesson3_weights.pt"
torch.save({"config": asdict(config), "model": model.state_dict()}, checkpoint_path)
saved = torch.load(checkpoint_path, map_location=device, weights_only=True)
restored = TinyTransformer(ModelConfig(**saved["config"])).to(device)
restored.load_state_dict(saved["model"])
model.eval(); restored.eval()
with torch.inference_mode():
    expected, _ = model(x)
    actual, _ = restored(x)
torch.testing.assert_close(actual, expected)
print("Checkpoint round trip passed:", checkpoint_path)

# %% [markdown]
# ## Diagnose an out-of-memory error without deliberately crashing
#
# 1. Record batch, sequence length, dtype, and peak allocated/reserved memory.
# 2. Lower the microbatch size; use accumulation if effective batch matters.
# 3. Lower sequence length; attention can have quadratic storage costs.
# 4. Try AMP, SDPA, or block checkpointing and measure the tradeoff.
# 5. Remove unused models/outputs/graphs. Restart a notebook kernel if hidden
#    references are confusing. `empty_cache()` cannot free a live model.
#
# Exercise: explain which steps affect persistent state versus activations.
# Source: [PyTorch activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html).
