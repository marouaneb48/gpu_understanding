"""Small, readable building blocks for the notebooks. No model downloads."""

import os
from pathlib import Path
import sys

# This Windows/Conda environment contains two Intel OpenMP runtimes (NumPy and
# PyTorch). Select MKL's supported sequential backend BEFORE numerical imports.
# This affects this process only, not GPU kernels or the machine's configuration.
# It can affect CPU BLAS timing, so hardware_info records it with each benchmark.
if os.name == "nt" and (Path(sys.prefix) / "conda-meta").is_dir():
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

from .model import ModelConfig, TinyTransformer

__all__ = ["ModelConfig", "TinyTransformer"]
