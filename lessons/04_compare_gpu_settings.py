# %% [markdown]
# # 4. Compare GPU settings with controlled experiments
#
# **Goal:** explain a speed/memory tradeoff using measurements, not assumptions.
# Every row changes **one setting** from the baseline: batch 4, context 64,
# width 128, two layers, manual attention, FP32, one optimizer update per batch.
# Each trial starts from the same random seed. Input generation and transfers
# are excluded. Three warmups initialize kernels and Adam state; seven repeated
# updates give median time and median absolute deviation (MAD, not a confidence
# interval). Repeated updates use one fixed random batch for a systems benchmark;
# they are not a model-quality comparison.
#
# **Predict:** which setting saves memory? Which increases tokens/second? Which
# might be slower because this model is too small to keep a GPU busy?

# %%
from pathlib import Path
import os
import sys

ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents) if (path / "gpu_lab").is_dir())
sys.path.insert(0, str(ROOT))
import gpu_lab  # Apply the documented Windows/Conda setup before numerical imports.
import torch
import matplotlib.pyplot as plt
from gpu_lab.runtime import choose_device
from gpu_lab.experiments import Trial, run_sweep, save_results
from gpu_lab.plots import plot_sweep

torch.set_num_threads(4)
device = choose_device(os.environ.get("GPU_LAB_DEVICE", "auto"))
print("Benchmark device:", device)
rows = run_sweep(device)
for row in rows:
    if row["status"] == "ok":
        peak = row["peak_allocated_mib"]
        peak_text = f"{peak:.1f} MiB" if peak is not None else "not measured on CPU"
        print(f"{row['label']:18}: {row['wall_ms']:7.2f} ms, "
              f"{row['tokens_per_second']:9.0f} tokens/s, peak {peak_text}")
    else:
        print(row["label"], row["status"])

# %% [markdown]
# ## Compare latency, throughput, and memory separately
#
# A larger batch can increase milliseconds per update **and** tokens/second.
# Lower latency and higher throughput answer different questions. Peak memory is
# the total live PyTorch allocation in this process after resetting the peak
# counter; it excludes CUDA context and other applications. Restart this kernel
# before benchmark runs if you have created extra models in it.
#
# The memory guard is a rough planning heuristic, capped at 2 GiB and 60% of free
# VRAM. It is not a fit guarantee. CUDA out-of-memory trials are reported and
# skipped. Defaults are intentionally modest for the 6 GB RTX A1000.

# %%
fig = plot_sweep(rows)
plt.show()
output = Path(os.environ.get("GPU_LAB_RESULTS", ROOT / "results"))
output.mkdir(parents=True, exist_ok=True)
fig.savefig(output / "notebook_sweep.png", dpi=140)
save_results(rows, output / "notebook_sweep.json", device)
print("Saved raw samples, settings, hardware metadata, and the figure.")

# %% [markdown]
# ## What each setting actually changes
#
# | Setting | Mechanism | Cost / limitation |
# |---|---|---|
# | Larger batch | More parallel work; more activations | Can raise latency/VRAM |
# | Longer sequence | More tokens and attention pairs | Explicit attention is O(T²) storage |
# | FP16 AMP | Some operations use 16-bit values | Narrow exponent range; use GradScaler |
# | BF16 AMP | 16-bit values with wider exponent range | Less fraction precision; hardware dependent |
# | SDPA | PyTorch selects attention kernels | Fused kernels are not guaranteed |
# | Checkpointing | Recompute intermediate states | Extra work during backward |
# | Accumulation | Smaller sequential microbatches | More launches; same effective batch |
#
# AMP is **not** `model.half()`: weights and Adam moments remain FP32 here.
# `torch.autocast` selects operation dtypes; FP16 training also uses a persistent
# `torch.amp.GradScaler`. Scaling helps prevent gradient underflow; it cannot fix
# every numerical problem. SDPA may select math, memory-efficient, or Flash
# kernels depending on dtype, shapes, build, and GPU. Check the profiler; never
# label a result “FlashAttention” just because you called SDPA.
#
# Sources: [AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html),
# [SDPA API](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

# %% [markdown]
# ## Your experiment: hold useful work constant
#
# This pair keeps the effective batch at 8, comparing microbatch 8 with microbatch
# 2 accumulated four times. Compare both time and memory. Modify only one field
# at a time. The tests verify equivalence of accumulated updates without dropout.

# %%
custom = [Trial("batch 8, one pass", batch_size=8),
          Trial("batch 8, four parts", batch_size=8, accumulation_steps=4)]
custom_rows = run_sweep(device, custom)
plot_sweep(custom_rows); plt.show()

# %% [markdown]
# ## Interpret before optimizing
#
# Write three sentences: **hypothesis**, **observed result**, **explanation**.
# If AMP is slower, possible causes include casting/launch overhead and too
# little matrix work. If checkpointing saves little, persistent state may
# dominate. Both are legitimate results. Repeat a promising comparison in
# reverse order and with more samples; laptops change clock speed with heat and
# power. Tiny-model results do not directly predict large-model throughput.
#
# Optional: `Trial("larger SDPA", batch_size=16, seq_len=128, attention="sdpa")`
# is a useful combined setting after studying individual effects. Keep the
# result separate from the one-variable-at-a-time plot.
