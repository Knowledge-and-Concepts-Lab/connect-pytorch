"""Make "try it yourself" notebooks from the complete tutorial notebooks.

A code cell tagged ``exercise`` in a complete notebook is replaced in the exercise version by the comment lines stored
in its ``exercise_hint`` metadata. Every other cell is copied unchanged, and all outputs are cleared.

Usage:
    python tools/make_exercises.py tutorials/a-feed-forward/rumelhart_network.ipynb [...]

Each ``<name>.ipynb`` produces ``<name>_exercise.ipynb`` beside it.
"""

import copy
import sys
from pathlib import Path

import nbformat


def make_exercise(path: Path) -> Path:
    nb = nbformat.read(path, as_version=4)
    out = copy.deepcopy(nb)
    for cell in out.cells:
        if cell.cell_type != "code":
            continue
        cell.outputs = []
        cell.execution_count = None
        if "exercise" in cell.metadata.get("tags", []):
            hint = cell.metadata.get("exercise_hint", "Your code here")
            # hint lines become comments; lines already written as comments are kept as they are
            cell.source = "\n".join(line if line.startswith("#") else (f"# {line}" if line else "#")
                                    for line in hint.splitlines())
    target = path.with_name(path.stem + "_exercise.ipynb")
    nbformat.write(out, target)
    return target


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(make_exercise(Path(arg)))
