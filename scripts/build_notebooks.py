"""Convert readable # %% lesson scripts to notebooks; no Jupytext dependency.

Run from the repository root: python scripts/build_notebooks.py
Existing notebook outputs are cleared when rebuilding; execute them afterward.
"""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


def build(source):
    cells = []
    kind, lines = "code", []

    def append_cell():
        text = "\n".join(lines).strip()
        if text:
            constructor = nbformat.v4.new_markdown_cell if kind == "markdown" else nbformat.v4.new_code_cell
            cells.append(constructor(text))

    for line in source.read_text(encoding="utf-8").splitlines():
        if line.startswith("# %%"):
            append_cell()
            kind = "markdown" if "[markdown]" in line else "code"
            lines = []
        elif kind == "markdown":
            lines.append(line[2:] if line.startswith("# ") else "" if line == "#" else line)
        else:
            lines.append(line)
    append_cell()
    notebook = nbformat.v4.new_notebook(cells=cells)
    notebook.metadata.kernelspec = {"name": "python3", "display_name": "Python 3", "language": "python"}
    notebook.metadata.language_info = {"name": "python", "file_extension": ".py"}
    target = ROOT / "notebooks" / (source.stem + ".ipynb")
    target.parent.mkdir(exist_ok=True)
    nbformat.validate(notebook)
    nbformat.write(notebook, target)
    print(target.name)


if __name__ == "__main__":
    for source in sorted((ROOT / "lessons").glob("*.py")):
        build(source)
