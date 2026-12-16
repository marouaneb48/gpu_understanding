"""Device selection, precision, memory accounting, and honest timing."""

from contextlib import nullcontext
import os
import platform
import statistics
import time

import torch

MIB = 1024**2


def choose_device(name="auto"):
    if name not in ("auto", "cpu", "cuda"):
        raise ValueError("device must be auto, cpu, or cuda")
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Run python -m gpu_lab info and check the README.")
    return torch.device(name)


def hardware_info():
    info = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "pytorch": str(torch.__version__),
        "pytorch_cuda_runtime": torch.version.cuda,
        "cuda_available": torch.cuda.is_available(),
        "cpu_threads": torch.get_num_threads(),
        "mkl_threading_layer": os.environ.get("MKL_THREADING_LAYER", "default"),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
    }
    if torch.cuda.is_available():
        properties = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        info.update(gpu=properties.name, compute_capability=f"{properties.major}.{properties.minor}",
                    vram_mib=total_bytes / MIB, free_vram_mib=free_bytes / MIB,
                    multiprocessors=properties.multi_processor_count,
                    bf16_supported=torch.cuda.is_bf16_supported())
    return info


def precision_context(device, precision="fp32"):
    """AMP leaves parameters in FP32 and chooses lower precision for selected ops."""
    if precision == "fp32":
        return nullcontext()
    if precision not in ("fp16", "bf16"):
        raise ValueError("precision must be fp32, fp16, or bf16")
    if device.type != "cuda":
        raise ValueError("This lab's fp16/bf16 experiments require CUDA; use fp32 on CPU")
    if precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("This GPU/PyTorch combination does not support BF16")
    dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    return torch.autocast(device_type="cuda", dtype=dtype)


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def memory_snapshot(device):
    """CPU returns None, not zero: these counters describe CUDA allocations only."""
    if device.type != "cuda":
        return {key: None for key in ("allocated_mib", "reserved_mib", "peak_allocated_mib")}
    return {
        "allocated_mib": torch.cuda.memory_allocated(device) / MIB,
        "reserved_mib": torch.cuda.memory_reserved(device) / MIB,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / MIB,
    }


def measure(operation, device, warmup=3, repeats=7):
    """Report repeated, synchronized wall latency and CUDA stream elapsed time.

    operation must not print, call .item(), or copy to CPU inside the measured region.
    CUDA events measure a stream interval (including possible launch gaps), not
    the sum of kernel durations. Wall time also includes host dispatch overhead.
    """
    if warmup < 0 or repeats < 1:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    for _ in range(warmup):
        operation()
    synchronize(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        start_event = torch.cuda.Event(enable_timing=True)
        end_event = torch.cuda.Event(enable_timing=True)
        # Initialize event resources outside the recorded samples.
        start_event.record()
        end_event.record()
        end_event.synchronize()

    wall_samples, device_samples = [], []
    for _ in range(repeats):
        synchronize(device)
        start = time.perf_counter()
        if device.type == "cuda":
            start_event.record()
        operation()
        if device.type == "cuda":
            end_event.record()
        synchronize(device)
        wall_samples.append((time.perf_counter() - start) * 1000)
        if device.type == "cuda":
            device_samples.append(start_event.elapsed_time(end_event))

    median = statistics.median(wall_samples)
    return {
        "wall_ms": median,
        "wall_mad_ms": statistics.median(abs(sample - median) for sample in wall_samples),
        "cuda_ms": statistics.median(device_samples) if device_samples else None,
        "wall_samples_ms": wall_samples,
        **memory_snapshot(device),
    }
