"""Run tutorial notebooks from top to bottom and save their outputs in place.

Cells tagged ``skip-execution`` (the same tag nbmake honours, used for Colab-only cells such as mounting Google Drive)
are left unrun. Each notebook runs in its own folder, so relative paths to data files work.

Usage:
    python tools/execute_notebooks.py tutorials/a-feed-forward/rumelhart_network.ipynb [...]
"""

import sys
from pathlib import Path

import nbformat
from nbclient import NotebookClient

SKIP = "skip-execution"


def execute(path: Path, timeout: int = 1200) -> None:
    nb = nbformat.read(path, as_version=4)
    skipped = {}
    for i, cell in enumerate(nb.cells):
        if cell.cell_type == "code" and SKIP in cell.metadata.get("tags", []):
            skipped[i] = cell.source
            cell.source = ""  # run as an empty cell, then restore the source below
    NotebookClient(nb, timeout=timeout, kernel_name="python3", resources={"metadata": {"path": str(path.parent)}}).execute()
    for i, source in skipped.items():
        nb.cells[i].source = source
        nb.cells[i].outputs = []
        nb.cells[i].execution_count = None
    nbformat.write(nb, path)


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        execute(Path(arg))
        print("executed", arg)
