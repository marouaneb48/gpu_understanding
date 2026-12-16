"""One-variable-at-a-time training experiments, with results you can compare."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import json
from pathlib import Path

import torch

from .model import ModelConfig, TinyTransformer
from .runtime import MIB, hardware_info, measure, precision_context
from .training import make_batch, make_scaler, train_step


@dataclass(frozen=True)
class Trial:
    label: str = "baseline"
    batch_size: int = 4           # Effective batch: examples per optimizer update.
    seq_len: int = 64
    precision: str = "fp32"
    attention: str = "manual"
    accumulation_steps: int = 1
    checkpoint_blocks: bool = False


def default_trials(device):
    trials = [
        Trial(),
        Trial("batch=1", batch_size=1),
        Trial("batch=16", batch_size=16),
        Trial("context=32", seq_len=32),
        Trial("context=128", seq_len=128),
        Trial("context=256", seq_len=256),
        Trial("SDPA", attention="sdpa"),
        Trial("checkpointing", checkpoint_blocks=True),
        Trial("4 microbatches", accumulation_steps=4),
    ]
    if device.type == "cuda":
        trials.append(Trial("FP16 AMP", precision="fp16"))
        if torch.cuda.is_bf16_supported():
            trials.append(Trial("BF16 AMP", precision="bf16"))
    return trials


def rough_training_bytes(config, parameter_count, trial):
    """A planning heuristic, NOT a peak-memory prediction or a fit guarantee.

    16P covers FP32 weights, gradients, and two Adam moments. Extra terms allow
    for activations, attention, and logits. Backend workspaces/allocator overhead
    vary; actual peaks must be measured after optimizer initialization.
    """
    batch = trial.batch_size // trial.accumulation_steps
    length = trial.seq_len
    state = 16 * parameter_count
    activations = 12 * config.layers * batch * length * config.width * 4
    attention = 2 * config.layers * batch * config.heads * length**2 * 4
    logits = batch * length * config.vocab_size * 4
    return state + activations + attention + logits


def run_trial(trial, device, warmup=3, repeats=7):
    if warmup < 1:
        raise ValueError("Training trials need at least one warmup to initialize optimizer state")
    if min(trial.batch_size, trial.seq_len, trial.accumulation_steps) < 1:
        raise ValueError("Batch size, sequence length, and accumulation must be positive")
    if trial.batch_size % trial.accumulation_steps:
        raise ValueError("Batch size must be divisible by accumulation_steps")
    with precision_context(device, trial.precision):
        pass  # Validate the requested precision before allocating a model.
    torch.manual_seed(42)
    config = ModelConfig(attention=trial.attention, checkpoint_blocks=trial.checkpoint_blocks)
    if trial.seq_len > config.max_seq_len:
        raise ValueError(f"This sweep supports sequence lengths up to {config.max_seq_len}")
    model = TinyTransformer(config)
    estimate = rough_training_bytes(config, model.parameter_count, trial)
    if device.type == "cuda":
        free_bytes, _ = torch.cuda.mem_get_info(device)
        # Leave headroom for the desktop and unmodeled backend allocations.
        if estimate > min(0.6 * free_bytes, 2 * 1024**3):
            return {**asdict(trial), "status": "skipped: estimated memory exceeds lab budget"}
    model = model.to(device)
    inputs, targets = make_batch(trial.batch_size, trial.seq_len, config.vocab_size, device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False)
    scaler = make_scaler(device, trial.precision)

    def update():
        return train_step(model, optimizer, inputs, targets, trial.precision,
                          trial.accumulation_steps, scaler)

    # Warmup includes Adam's first state allocation. Training data is already on
    # the device: this experiment excludes data generation, transfer, and logging.
    timing = measure(update, device, warmup=warmup, repeats=repeats)
    return {
        **asdict(trial), "status": "ok", "parameters": model.parameter_count,
        "model_config": asdict(config), "estimated_mib": estimate / MIB,
        **timing,
        "tokens_per_second": trial.batch_size * trial.seq_len / (timing["wall_ms"] / 1000),
    }


def run_sweep(device, trials=None, warmup=3, repeats=7):
    results = []
    for trial in default_trials(device) if trials is None else trials:
        # Independent trials release previous allocations; never do this inside
        # the timed training loop. It is not a remedy for live tensors using VRAM.
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        try:
            result = run_trial(trial, device, warmup, repeats)
        except torch.OutOfMemoryError:
            result = {**asdict(trial), "status": "out of memory: reduce batch or sequence length"}
        results.append(result)
    return results


def save_results(rows, path, device, warmup=3, repeats=7):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device), "hardware": hardware_info(),
        "method": {"seed": 42, "warmup": warmup, "repeats": repeats,
                   "optimizer": "AdamW(lr=0.001, foreach=False)",
                   "scope": "one training update; data already on device; no logging",
                   "throughput_basis": "median synchronized wall time",
                   "peak_scope": "total live PyTorch allocations in this process"},
        "results": rows,
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path
