"""Launch Jupyter in this environment without changing global configuration."""

import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    environment = os.environ.copy()
    if os.name == "nt" and (Path(sys.prefix) / "conda-meta").is_dir():
        environment.setdefault("MKL_THREADING_LAYER", "SEQUENTIAL")
    raise SystemExit(subprocess.call(
        [sys.executable, "-m", "jupyterlab", "notebooks", *sys.argv[1:]],
        cwd=ROOT, env=environment,
    ))
