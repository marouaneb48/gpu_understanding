# %% [markdown]
# # 6. Profile, diagnose, and design your next experiment
#
# **Goal:** decide what to optimize from evidence. A GPU can be limited by
# matrix compute, memory bandwidth, CPU launch overhead, or input preparation.
# **Arithmetic intensity** is FLOPs per byte moved. Large matrix multiplications
# reuse data and may become compute-limited. Small-batch decode repeatedly reads
# weights for few tokens and often has low reuse. Our tiny model may instead be
# dominated by launches. Profiling determines which explanation fits.
#
# Rough matrix multiplication arithmetic: `[M,K] @ [K,N]` costs ~`2*M*K*N`
# FLOPs. A simplified minimum traffic estimate is `(M*K + K*N + M*N) * bytes`.
# Real traffic depends on cache/reuse and the kernel. This is a reasoning tool,
# not a hardware-performance prediction.

# %%
from pathlib import Path
import os
import sys

ROOT = next(path for path in (Path.cwd(), *Path.cwd().parents) if (path / "gpu_lab").is_dir())
sys.path.insert(0, str(ROOT))
import gpu_lab  # Apply the documented Windows/Conda setup before numerical imports.
import torch
import matplotlib.pyplot as plt
from gpu_lab.runtime import choose_device, measure
from gpu_lab.profiling import profile_training

torch.set_num_threads(4)
device = choose_device(os.environ.get("GPU_LAB_DEVICE", "auto"))
trace_path = Path(os.environ.get("GPU_LAB_RESULTS", ROOT / "results")) / "training_trace.json"
table, has_device_timings = profile_training(device, trace_path)
print(table)
print("Device event timings available:", has_device_timings)
print("Trace:", trace_path)

# %% [markdown]
# ## Read the profiler without fooling yourself
#
# Open the JSON trace in a compatible trace viewer such as Chrome's tracing
# interface. The operator table is also useful on its own. Look for matrix
# operations (`mm`, `addmm`, `bmm`), attention kernels, copies, and time gaps.
# **Self time** excludes child operations; total time includes children and may
# double-count nested work if summed. CPU launch time is not GPU execution time.
#
# Some Windows/PyTorch builds cannot provide CUDA profiler events. In that case
# the table is explicitly CPU-only; CUDA event timings in earlier lessons still
# work. Detailed GPU traces may require a compatible build or a Linux/WSL setup.
# Recording shapes/memory adds overhead, so profile to locate costs and benchmark
# separately to quantify improvements.
# Source: [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html).

# %% [markdown]
# ## Tensor layout: shape is not the whole story
#
# A transpose can be a cheap **view** with changed strides. `.contiguous()` may
# allocate and copy. Different kernels accept different layouts. Attention uses
# these operations to split/join heads. Avoid making a copy unless the next
# operation needs it; measure before assuming it is the bottleneck.

# %%
matrix = torch.arange(24, device=device).reshape(4, 6)
transposed = matrix.T
packed = transposed.contiguous()
for name, tensor in [("original", matrix), ("transpose view", transposed), ("packed copy", packed)]:
    print(name, "shape", tuple(tensor.shape), "strides", tensor.stride(),
          "contiguous?", tensor.is_contiguous())
print("Original and transpose share storage:",
      matrix.untyped_storage().data_ptr() == transposed.untyped_storage().data_ptr())

# %% [markdown]
# ## TF32 is a separate FP32-matmul setting
#
# On suitable NVIDIA hardware, `set_float32_matmul_precision("high")` allows
# faster internal math for FP32 matrix multiplication. Output tensors remain
# FP32; numerical results may change. It is distinct from FP16/BF16 autocast.
# Compare both time and relative error, and restore the old setting afterward.
# Small workloads may not improve. This setting alone does not control every
# convolution or other library operation.
# Source: [FP32 matmul precision](https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html).

# %%
if device.type == "cuda":
    left = torch.randn(1024, 1024, device=device)
    right = torch.randn(1024, 1024, device=device)
    previous_precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        reference = left @ right
        for setting in ["highest", "high"]:
            torch.set_float32_matmul_precision(setting)
            timing = measure(lambda: left @ right, device)
            candidate = left @ right
            relative_error = ((candidate - reference).norm() / reference.norm()).item()
            print(setting, f"{timing['wall_ms']:.3f} ms", "relative L2 error", relative_error)
    finally:
        torch.set_float32_matmul_precision(previous_precision)
    del left, right, reference, candidate
else:
    print("TF32 comparison skipped on CPU.")

# %% [markdown]
# ## Streams: order and lifetimes before overlap
#
# Operations on one CUDA stream execute in order. Separate streams can overlap
# eligible work only when dependencies and hardware resources allow it. This
# small example teaches a correct handoff, **not** a speedup. The compute stream
# waits for the copy, the default stream waits for the result, and `record_stream`
# tells the allocator that a tensor is used on another stream. The pinned CPU
# source stays alive and unchanged until synchronization finishes.

# %%
if device.type == "cuda":
    host = torch.arange(1024, dtype=torch.float32).pin_memory()
    copy_stream = torch.cuda.Stream()
    compute_stream = torch.cuda.Stream()
    with torch.cuda.stream(copy_stream):
        on_gpu = host.to(device, non_blocking=True)
    compute_stream.wait_stream(copy_stream)
    with torch.cuda.stream(compute_stream):
        on_gpu.record_stream(compute_stream)
        result = on_gpu.square()
    torch.cuda.current_stream().wait_stream(compute_stream)
    result.record_stream(torch.cuda.current_stream())
    torch.cuda.synchronize()
    torch.testing.assert_close(result.cpu(), host.square())
    print("Correct cross-stream copy/compute handoff.")
    del host, on_gpu, result

# %% [markdown]
# ## Optional advanced experiment: compilation
#
# `torch.compile` can reduce Python overhead and fuse operations. First execution
# pays a compilation cost; new shapes can recompile. Backend/compiler support
# depends on OS and installation. This extension is opt-in because it may need
# additional compiler tooling, especially on native Windows. Default lessons do
# not depend on it. If unsupported, leave it off and continue the capstone.
# Separate **compile + first call** from warmed steady-state timings, and verify
# output equivalence. Successful compilation does not guarantee a speedup.

# %%
RUN_COMPILE = False  # Opt in only after the six core lessons run successfully.
if RUN_COMPILE:
    import time
    from gpu_lab.model import ModelConfig, TinyTransformer
    from gpu_lab.runtime import synchronize
    eager = TinyTransformer(ModelConfig(attention="sdpa")).to(device).eval()
    tokens = torch.randint(128, (4, 64), device=device)
    with torch.inference_mode():
        expected, _ = eager(tokens)
        synchronize(device)
        start = time.perf_counter()
        compiled = torch.compile(eager)
        actual, _ = compiled(tokens)
        synchronize(device)
        print("Compile + first call (seconds):", time.perf_counter() - start)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=2e-3)
        print("Eager:", measure(lambda: eager(tokens), device)["wall_ms"], "ms")
        print("Compiled:", measure(lambda: compiled(tokens), device)["wall_ms"], "ms")

# %% [markdown]
# ## Capstone: make and defend a GPU configuration
#
# Choose **training throughput** or **interactive generation latency** as your
# objective. Set a VRAM budget (for example 1 GiB of PyTorch allocations). Record
# a baseline, change one setting, check correctness, measure at least 20 repeats,
# and record latency, throughput, peak memory, and variability. Repeat in reverse
# order. Explain the mechanism behind the result and where your measurement
# begins/ends. A valid conclusion can be “this optimization is slower here.”
#
# | Observation | Next experiment |
# |---|---|
# | Many short kernels and gaps | Larger batch; optional compilation |
# | Large attention intermediates | SDPA; shorter context |
# | Activation memory dominates | Smaller microbatches; checkpointing |
# | Copy time dominates end-to-end run | Pinned batches; input pipeline profiling |
# | Decode reads lots of weights per token | Batch requests; investigate weight quantization |
#
# Completing these experiments builds a strong single-GPU foundation. Expertise
# comes from applying the measurement loop to larger models and real workloads.
# Next: Nsight Systems timelines, Nsight Compute memory/compute metrics, CUDA or
# Triton kernels (coalescing, shared memory, registers, occupancy), quantization
# accuracy, and multi-GPU communication. Higher occupancy or utilization alone
# is not the objective: useful throughput and latency under your constraints are.
