# Understand your GPU by running a tiny language model

A hands-on lab for someone comfortable with Python and new to GPU programming.
Build intuition by predicting what a setting will change, measuring it, and
explaining the result. The model starts with **random weights**. No pretrained
model, dataset, tokenizer, account, or network connection is needed to run it.

This lab was built for the **NVIDIA RTX A1000 Laptop GPU with 6 GB VRAM** detected
on this machine. Defaults use a deliberately tiny decoder Transformer: two
layers, width 128, four attention heads, vocabulary 128, and a 256-token context
limit. The default model has **445,952 unique parameters**, or **1.70 MiB**
of FP32 parameter storage. Training uses more memory than
weights alone; the notebooks measure that difference. These are LLM building
blocks at a teaching scale, not a useful pretrained chatbot.

## Start here

From a PowerShell terminal in this folder:

```powershell
python -m gpu_lab info
python scripts/start_lab.py
```

Open **01_meet_your_gpu.ipynb**, then follow the numbered notebooks. Select the
Python environment that prints `cuda_available: true`. Each notebook is
independent; use **Restart Kernel and Run All** for a clean run. Shut down kernels
you are no longer using, especially before comparing memory measurements.
Executed outputs let you read the lessons without running them immediately.

The existing environment was detected as Python 3.11.5 and PyTorch 2.5.1+cu121,
with CUDA, FP16, and BF16 available. It already has the notebook dependencies.
No global packages were changed to create this lab.

Use the launcher above in the existing Anaconda environment: it sets
`MKL_THREADING_LAYER=SEQUENTIAL` for this Jupyter process to avoid a reproduced
NumPy/PyTorch duplicate-OpenMP crash when plotting. The package does the same
before numerical imports for command-line runs on Windows/Conda. This supported
[MKL threading choice](https://www.intel.com/content/www/us/en/docs/onemkl/developer-guide-windows/2026-0/dynamic-select-the-interface-and-threading-layer.html)
can affect CPU BLAS performance; it is recorded in benchmark metadata. It does
not change CUDA kernels or global environment settings. Restart kernels after
switching launch environments; setting this after NumPy loads can be too late.

Prefer ordinary Python files? The same lessons are readable in `lessons/`, with
`# %%` cells and Markdown comments supported by editors such as VS Code:

```powershell
python lessons/01_meet_your_gpu.py
python -m gpu_lab train
python -m gpu_lab sweep
python -m gpu_lab profile
```

Running a lesson as a plain script may open matplotlib windows; close each
window to continue. Notebook figures display inline. Commands save generated
outputs to `results/`. `sweep.json` contains raw timing samples, settings, and
hardware metadata; `sweep.png` is the comparison figure. `train` saves a small
checkpoint trained on a counting rule. `profile` exports an operator trace.

## The learning path

| Lesson | What you will be able to do | Main experiment |
|---|---|---|
| [1. Meet your GPU](notebooks/01_meet_your_gpu.ipynb) | Move tensors, read VRAM counters, time asynchronous work | CPU/GPU matmul; pinned transfers |
| [2. Build a tiny LLM](notebooks/02_build_a_tiny_llm.ipynb) | Trace attention shapes and budget model state | Causal mask; parameter/memory diagrams |
| [3. Train and manage memory](notebooks/03_train_and_manage_memory.ipynb) | Understand backward, accumulation, and checkpoints | Learn a counting rule; save/reload weights |
| [4. Compare GPU settings](notebooks/04_compare_gpu_settings.ipynb) | Compare latency, throughput, and memory fairly | Batch, context, AMP, SDPA, checkpointing |
| [5. Inference and KV cache](notebooks/05_inference_and_kv_cache.ipynb) | Separate prefill from decoding; budget KV memory | Cached versus uncached generation |
| [6. Profile and reason](notebooks/06_profile_and_reason.ipynb) | Identify bottlenecks and defend an optimization | Operator trace, strides, TF32, stream handoff |

Each lesson includes predictions, explanations, runnable cells, figures, and
exercises. The last lesson gives a capstone and a path toward kernel-level and
multi-GPU work. Expect to revisit the experiments; expert judgment comes from
diagnosing different workloads, not memorizing a “fastest” setting.

## Change one knob at a time

The code intentionally uses a few small modules instead of a training framework:

| File | Read it to understand |
|---|---|
| [model.py](gpu_lab/model.py) | Q/K/V projections, causal attention, residuals, MLPs, positions, cache |
| [training.py](gpu_lab/training.py) | Synthetic inputs, next-token loss, accumulation, AMP scaling |
| [runtime.py](gpu_lab/runtime.py) | Device choice, dtype contexts, synchronized timing, memory counters |
| [experiments.py](gpu_lab/experiments.py) | Controlled comparisons, memory guard, saved measurements |
| [generation.py](gpu_lab/generation.py) | Prefill, token-by-token decoding, sampling, cache storage |
| [profiling.py](gpu_lab/profiling.py) | Profiler collection and trace export |

For example, run this from a notebook cell or a Python file in the repo:

```python
from gpu_lab.experiments import Trial, run_sweep
from gpu_lab.runtime import choose_device

device = choose_device()
trials = [
    Trial("baseline"),
    Trial("longer context", seq_len=128),
    Trial("smaller microbatches", accumulation_steps=4),
]
rows = run_sweep(device, trials, warmup=3, repeats=20)
```

The full effective batch is 4 by default. `accumulation_steps=4` splits that into
four microbatches of 1 while preserving examples per optimizer update. Change
model shape with `ModelConfig(width=64, layers=2, heads=4)` when constructing a
`TinyTransformer`; keep width divisible by heads. The standard sweep holds model
shape fixed so its comparisons stay interpretable.

The sweep starts each trial with the same random seed. It measures **training
updates with data already on the device**, including forward, backward, clipping,
and AdamW. It excludes data preparation, transfers, and logging. Times are medians
after warmup; MAD summarizes variation. Throughput uses synchronized wall time.
CUDA-event time is saved separately. Peak VRAM is live PyTorch allocation in the
process, not total memory shown by `nvidia-smi`. A CPU run reports CUDA metrics
as unavailable rather than pretending they are zero.

FP16/BF16 use autocast; the model's parameters and Adam buffers remain FP32.
SDPA lets PyTorch select an attention implementation; it does not guarantee
FlashAttention. Checkpointing recomputes activations. None of these settings is
guaranteed to make a tiny model faster. Correctness tests compare the relevant
implementations before performance comparisons.

## Set up another environment

You can keep using the working environment above. For an isolated installation,
create a virtual environment and use its Python explicitly (no PowerShell
activation-policy change required):

```powershell
python -m venv .venv
# Install a CUDA-enabled PyTorch wheel using the official selector below.
# Replace the selector's `pip` command with `.venv\Scripts\python.exe -m pip`.
.venv\Scripts\python.exe -m pip install -e ".[notebooks,test]"
.venv\Scripts\python.exe -m ipykernel install --prefix .venv --name gpu-lab --display-name "GPU lab"
.venv\Scripts\python.exe -m gpu_lab info
.venv\Scripts\python.exe -m jupyterlab notebooks
```

Install CUDA-enabled PyTorch **before** the editable package so a default CPU
wheel does not accidentally become your GPU setup. Choose an appropriate Windows
CUDA wheel using the [official PyTorch installation selector](https://pytorch.org/get-started/locally/).
Then select the “GPU lab” kernel. The project requires Python 3.10+ and PyTorch
2.4+; this lab was actually exercised on the versions recorded above.

`nvidia-smi`'s “CUDA Version” describes the driver's CUDA compatibility, while
`torch.version.cuda` reports the runtime used to build PyTorch. They need not be
identical. Normal prebuilt-wheel use does not require compiling CUDA code; custom
kernels and compiler experiments can need additional tooling.

## Troubleshooting and deliberate limits

| Symptom | Action |
|---|---|
| `cuda_available` is false | Check `nvidia-smi`, selected Python/kernel, and whether PyTorch is a CUDA build |
| GPU run unexpectedly uses CPU | Use `--device cuda` to require CUDA, or inspect the notebook's `device` |
| Notebook cannot import `gpu_lab` | Launch Jupyter from this repo, or install the package in the kernel environment |
| Out of memory | Reduce microbatch/context; close unused kernels; release models/graphs; inspect peaks |
| Reserved memory stays high after deletion | Allocator caching is normal; `empty_cache()` only releases unused blocks |
| AMP is slower | Tiny workloads can be dominated by casts and launches; compare larger safe batches |
| Profiler table has no CUDA events | Read it as CPU-only; CUDA event benchmarks still work; profiling support varies by build |
| `torch.compile` fails | Leave `RUN_COMPILE=False`; optional compilation may require a compatible compiler/backend setup |

To explicitly run on CPU:

```powershell
python -m gpu_lab sweep --device cpu
# For notebooks launched from this shell:
$env:GPU_LAB_DEVICE = "cpu"
python scripts/start_lab.py
# Later, restore automatic selection in this shell:
Remove-Item Env:GPU_LAB_DEVICE
```

This lab does not alter GPU clocks, drivers, power limits, or system settings.
Its conservative sweep guard is a heuristic, not a proof that a configuration
will fit. Defaults do not intentionally trigger out-of-memory errors.
Random-weight generation has no linguistic value. Toy-rule training is only a
demonstration. There is no padding/masking dataset pipeline, quantization engine,
multi-GPU trainer, or production serving system hidden behind the examples.

## Verify or regenerate the teaching materials

```powershell
python -m pytest -q
python scripts/build_notebooks.py
python scripts/execute_notebooks.py
# Optional: verify CPU fallback without overwriting the GPU notebooks.
python scripts/execute_notebooks.py --device cpu --output-dir results/cpu_notebooks
```

`lessons/*.py` are the editable notebook sources. Rebuilding replaces notebook
cells and clears old outputs. Execution uses a fresh kernel per notebook and
saves real outputs/figures. Optional compilation remains off. Test coverage
includes causal masking, cache offsets and multi-token chunks, attention output
and gradient equivalence, accumulation/checkpoint updates, toy learning, CPU
result reporting, and finite CUDA updates in supported precisions.

## References for deeper study

- [PyTorch CUDA semantics](https://docs.pytorch.org/docs/stable/notes/cuda.html): asynchronous execution, streams, and allocator behavior.
- [Automatic mixed precision examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html): autocast, gradient scaling, and accumulation.
- [Scaled dot-product attention](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html): masks and kernel dispatch.
- [Activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html): recomputation and memory tradeoffs.
- [PyTorch profiler](https://docs.pytorch.org/docs/stable/profiler.html): operator and device timing.
- [FP32 matrix precision](https://docs.pytorch.org/docs/stable/generated/torch.set_float32_matmul_precision.html): internal precision controls.
- [torch.compiler](https://docs.pytorch.org/docs/stable/torch.compiler.html): optional compilation.

The installed PyTorch version's documentation is the best reference for exact
API availability; the stable documentation can describe newer releases.

## Verified on this machine

All six notebooks completed on the RTX A1000 and again with CPU execution
selected; all 15 automated tests passed. The delivered notebooks contain the
GPU run's outputs and ten embedded figures. All eleven default sweep trials
completed; the largest peak was approximately 54 MiB of PyTorch allocations
(driver/context memory is additional). The toy counting model reached 100%
accuracy on the demonstrated fresh counting sequences.

The installed Windows profiler exposed CPU events only. The lessons label this
explicitly; CUDA-event and synchronized-wall timings were verified separately.
The optional `torch.compile` exercise remains disabled and was not validated.
See [the measured comparison](results/notebook_sweep.png) and
[its raw results](results/notebook_sweep.json) for the actual run.
