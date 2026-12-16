import json

import pytest
import torch

from gpu_lab.experiments import Trial, run_sweep, save_results
from gpu_lab.runtime import choose_device, measure, precision_context


def test_cpu_measurements_are_labeled_and_serializable(tmp_path):
    device = choose_device("cpu")
    rows = run_sweep(device, [Trial(batch_size=1, seq_len=8)], warmup=1, repeats=2)
    assert rows[0]["wall_ms"] > 0
    assert rows[0]["tokens_per_second"] > 0
    assert rows[0]["cuda_ms"] is None
    assert rows[0]["peak_allocated_mib"] is None
    path = save_results(rows, tmp_path / "results.json", device, warmup=1, repeats=2)
    report = json.loads(path.read_text())
    assert report["method"]["repeats"] == 2
    assert len(report["results"][0]["wall_samples_ms"]) == 2


def test_invalid_precision_and_repeats_are_not_silently_ignored():
    with pytest.raises(ValueError, match="CUDA"):
        precision_context(torch.device("cpu"), "fp16")
    with pytest.raises(ValueError, match="positive"):
        measure(lambda: None, torch.device("cpu"), repeats=0)
    with pytest.raises(ValueError, match="divisible"):
        run_sweep(torch.device("cpu"), [Trial(batch_size=3, accumulation_steps=2)])
