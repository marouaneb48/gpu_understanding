"""Execute each lesson in its own kernel and save outputs for immediate reading.

Run: python scripts/execute_notebooks.py
CPU fallback check in PowerShell: $env:GPU_LAB_DEVICE='cpu'
"""

from pathlib import Path
import argparse
import asyncio
import os
import sys

# Apply before starting kernels; do not allow duplicate OpenMP runtimes.
if os.name == "nt" and (Path(sys.prefix) / "conda-meta").is_dir():
    os.environ.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")

import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", type=Path)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, help="Save executed copies here instead of overwriting")
    args = parser.parse_args()
    if args.device != "auto":
        os.environ["GPU_LAB_DEVICE"] = args.device
    if args.output_dir is not None:
        os.environ["GPU_LAB_RESULTS"] = str(args.output_dir.resolve() / "artifacts")
    if os.name == "nt":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    notebooks = args.notebooks or sorted((ROOT / "notebooks").glob("*.ipynb"))
    for path in notebooks:
        print(f"Executing {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        client = NotebookClient(
            notebook, timeout=300, startup_timeout=60, kernel_name="python3",
            resources={"metadata": {"path": str(ROOT)}},
            on_cell_start=lambda cell, cell_index: print(f"  cell {cell_index + 1}", flush=True)
            if cell.cell_type == "code" else None,
        )
        client.execute()
        target = path if args.output_dir is None else args.output_dir / path.name
        target.parent.mkdir(parents=True, exist_ok=True)
        nbformat.write(notebook, target)
        print(f"Passed {path.name}", flush=True)
