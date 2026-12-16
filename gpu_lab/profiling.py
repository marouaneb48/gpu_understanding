"""Export a short operator trace. Profiling changes runtime: time separately."""

from pathlib import Path

import torch

from .model import ModelConfig, TinyTransformer
from .runtime import synchronize
from .training import make_batch, make_scaler, train_step


def profile_training(device, path="results/training_trace.json"):
    model = TinyTransformer(ModelConfig(attention="sdpa")).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), foreach=False)
    inputs, targets = make_batch(4, 64, model.config.vocab_size, device)
    scaler = make_scaler(device, "fp32")
    for _ in range(3):
        train_step(model, optimizer, inputs, targets, scaler=scaler)
    synchronize(device)

    activities = [torch.profiler.ProfilerActivity.CPU]
    cuda_activity = torch.profiler.ProfilerActivity.CUDA
    if device.type == "cuda" and cuda_activity in torch.profiler.supported_activities():
        activities.append(cuda_activity)
    with torch.profiler.profile(activities=activities, record_shapes=True,
                                profile_memory=True) as profiler:
        for _ in range(3):
            with torch.profiler.record_function("one_training_update"):
                train_step(model, optimizer, inputs, targets, scaler=scaler)
        synchronize(device)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    profiler.export_chrome_trace(str(path))
    has_device_events = any(event.device_time_total > 0 for event in profiler.key_averages())
    sort_key = "self_cuda_time_total" if has_device_events else "self_cpu_time_total"
    return profiler.key_averages().table(sort_by=sort_key, row_limit=12), has_device_events
