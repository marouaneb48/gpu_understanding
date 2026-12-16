# %% [markdown]
# # 1. Meet your GPU: devices, memory, and time
#
# **Goal:** explain where a tensor lives and measure work that really finished.
# You know Python; no CUDA knowledge is assumed. Run cells from top to bottom.
# All lessons work on CPU; CUDA-only experiments clearly skip when unavailable.
#
# A CPU runs your Python program and launches GPU **kernels** (small parallel
# programs). NVIDIA groups execution resources into **streaming multiprocessors
# (SMs)**. Kernels launch thread blocks; threads execute in groups called **warps**
# (32 threads). PyTorch chooses kernels for you. VRAM is device memory, separate
# from ordinary CPU RAM. Moving data between them costs time.
#
# ```text
# Python on CPU -> launch queue / CUDA stream -> GPU kernels on SMs
# CPU RAM       -------- host-to-device -------> GPU VRAM
# CPU RAM       <------- device-to-host -------- GPU VRAM
# ```
#
# CUDA launches are usually asynchronous: Python may continue before the GPU
# finishes. `nvidia-smi` is a useful coarse monitor, not a timer for tiny kernels.
# Its utilization percentage is not a direct measure of maximum useful FLOPS.

# %%
from pathlib import Path
import os
import sys

ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents) if (path / "gpu_lab").is_dir())
sys.path.insert(0, str(ROOT))
import gpu_lab  # Apply the documented Windows/Conda setup before numerical imports.
import torch
import matplotlib.pyplot as plt
from gpu_lab.runtime import choose_device, hardware_info, measure, memory_snapshot

torch.set_num_threads(4)
torch.manual_seed(42)
device = choose_device(os.environ.get("GPU_LAB_DEVICE", "auto"))
hardware_info()

# %% [markdown]
# ## Device and dtype are independent choices
#
# `device` answers *where?* `dtype` answers *how are values represented?*
# FP32 uses 4 bytes/value; FP16 and BF16 use 2. Token IDs use integers (usually
# int64, 8 bytes). Lower precision trades numerical properties for smaller data
# and potentially faster math. BF16 has fewer fraction bits than FP16 but a much
# wider exponent range. Mixed precision will be introduced in lesson 4.
#
# **Predict:** how many bytes will a 1024 × 1024 FP32 tensor occupy?

# %%
cpu_tensor = torch.ones(1024, 1024, dtype=torch.float32)
device_tensor = cpu_tensor.to(device)
print("Device:", device_tensor.device, "dtype:", device_tensor.dtype)
print("Tensor storage:", device_tensor.numel() * device_tensor.element_size() / 1024**2, "MiB")
print("CUDA counters:", memory_snapshot(device))
del device_tensor, cpu_tensor

# %% [markdown]
# ## Allocated, reserved, and total memory are different
#
# **Allocated:** live tensor memory tracked by PyTorch. **Reserved:** memory held
# by its allocator, including reusable blocks. `nvidia-smi` also reflects driver
# context and other allocations. Deleting the last reference can reduce allocated
# memory while reserved memory stays high. `empty_cache()` releases unused
# allocator blocks; it cannot free tensors you still reference. Do not put it
# inside a training loop. Notebook output history can keep tensors alive too.
#
# Source: [PyTorch CUDA memory management](https://docs.pytorch.org/docs/stable/notes/cuda.html#memory-management).

# %%
if device.type == "cuda":
    before = memory_snapshot(device)
    temporary = torch.empty(2048, 2048, device=device)  # 16 MiB in FP32.
    during = memory_snapshot(device)
    del temporary
    after_delete = memory_snapshot(device)
    torch.cuda.empty_cache()
    after_release = memory_snapshot(device)
    stages = [before, during, after_delete, after_release]
    fig, ax = plt.subplots(figsize=(8, 3), layout="constrained")
    for key in ("allocated_mib", "reserved_mib"):
        ax.plot([row[key] for row in stages], marker="o", label=key)
    ax.set_xticks(range(4), ["before", "allocate", "delete", "release unused"])
    ax.set_ylabel("MiB"); ax.set_title("Live tensors versus allocator storage"); ax.legend()
    plt.show()
else:
    print("CUDA memory experiment skipped: using CPU.")

# %% [markdown]
# ## Timing: warm up, synchronize, repeat
#
# First use includes setup and library initialization. We exclude warmup, repeat
# each measurement, and report a median. CUDA events measure a stream interval;
# synchronized wall time includes Python dispatch and waiting. Neither is simply
# the sum of all GPU kernel durations. Inspect `gpu_lab/runtime.py:measure`.
#
# **Predict:** will the GPU beat the CPU for every matrix size? These are FP32
# matrices already on their device. Transfers are excluded. Your CPU uses four
# threads here; changing that changes the comparison. A laptop's power mode,
# temperature, and other running applications also affect results.

# %%
sizes = [128, 512, 1024]
timings = {"cpu": []}
if device.type == "cuda":
    timings["cuda"] = []
for name in timings:
    target = torch.device(name)
    for size in sizes:
        left = torch.randn(size, size, device=target)
        right = torch.randn(size, size, device=target)
        result = measure(lambda: left @ right, target)
        timings[name].append(result["wall_ms"])
    del left, right
fig, ax = plt.subplots(figsize=(7, 3), layout="constrained")
for name, values in timings.items():
    ax.plot(sizes, values, marker="o", label=name)
ax.set(xlabel="Square matrix dimension", ylabel="Median wall time (ms)",
       title="A GPU needs enough parallel work to repay launch overhead")
ax.legend(); plt.show()

# %% [markdown]
# ## Optional CUDA comparison: transfers and pinned memory
#
# Pinned memory is CPU RAM that can support asynchronous DMA transfers.
# `non_blocking=True` requests asynchronous behavior where supported; it does not
# automatically overlap copies with computation. Do not mutate a pinned source
# until its asynchronous copy has finished. Our timing helper waits after every
# trial. This isolated copy experiment does **not** demonstrate overlap.

# %%
if device.type == "cuda":
    pageable = torch.randn(2048, 1024)
    pinned = pageable.pin_memory()
    for name, source in [("pageable", pageable), ("pinned", pinned)]:
        result = measure(lambda: source.to(device, non_blocking=True), device)
        print(f"{name:8}: {result['wall_ms']:.3f} ms for an 8 MiB host-to-device copy")
    del source, pageable, pinned

# %% [markdown]
# ## Check your understanding
#
# 1. Why can a plain Python timer around `a @ b` underestimate CUDA runtime?
# 2. Why can `nvidia-smi` show used memory after `del tensor`?
# 3. Change the CPU thread count to 1, rerun timing, then restore it to 4.
# 4. Which costs did this matrix benchmark omit from a real application?
#
# **Answers:** asynchronous launches; cached blocks/context/remaining references;
# CPU parallelism is a benchmark setting; transfers, data preparation, and model
# logic. A speed claim must always state the measured scope.
