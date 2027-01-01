"""Shared deterministic notebook-builder utilities for Parts I-IV (Chapters 01-20).

Provides Google-Colab-compatible bootstrap headers, Markdown/code cell constructors
that enforce zero prose exclamation marks and zero trailing whitespace, and an
in-process notebook executor that populates ``execution_count``, ``stream`` outputs,
inline ``image/png`` displays, and high-DPI ``docs/images/`` exports.
"""

from __future__ import annotations

import base64
import contextlib
import io
import json
import os
from pathlib import Path
import re
import warnings

os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore", message=".*FigureCanvasAgg is non-interactive.*")

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
SOLUTIONS_DIR = REPO_ROOT / "solutions"
IMAGES_DIR = REPO_ROOT / "docs" / "images"

BOOTSTRAP_HEADER = """import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path("..").resolve()
if (ROOT / "src" / "engrheoconcrete").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engrheoconcrete") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engrheoconcrete.git"]
    )

import engrheoconcrete as erc
erc.set_plot_style()"""

SOL_BOOTSTRAP_HEADER = """import importlib.util
import subprocess
import sys
from pathlib import Path
import numpy as np

ROOT = Path("..").resolve()
if (ROOT / "src" / "engrheoconcrete").exists() and str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
elif importlib.util.find_spec("engrheoconcrete") is None:
    subprocess.check_call(
        [sys.executable, "-m", "pip", "install", "-q", "git+https://github.com/ktwyw/engrheoconcrete.git"]
    )

import engrheoconcrete as erc"""


def md_cell(text: str) -> dict:
    lines = [ln.rstrip() for ln in text.strip().splitlines()]
    clean = "\n".join(lines) + "\n"
    if re.findall(r"(?<!\\)!(?!=)", clean):
        raise ValueError(f"Exclamation mark detected in markdown cell:\n{clean[:200]}")
    return {"cell_type": "markdown", "metadata": {}, "source": clean.splitlines(keepends=True)}


COLAB_BASE = "https://colab.research.google.com/github/ktwyw/engrheoconcrete/blob/main"


def decorate_chapter_and_solution(
    stem: str,
    sol_slug: str,
    ch_cells: list[dict],
    sol_cells: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Attach one-click Google Colab launch links and explicit MyST solution URL slugs."""
    ch_colab = f"{COLAB_BASE}/notebooks/{stem}.ipynb"
    sol_colab = f"{COLAB_BASE}/solutions/{stem}_solutions.ipynb"

    ch0 = "".join(ch_cells[0]["source"])
    launch_line = (
        f"**Interactive Launch:** [Open Notebook in Google Colab]({ch_colab}) "
        f"· [Worked Solutions in Colab]({sol_colab})"
    )
    if "Interactive Launch:" not in ch0:
        ch0_updated, n_rep = re.subn(
            r"(\*\*Estimated Study Time:\*\*[^\n]*)",
            rf"\1<br>\n{launch_line}",
            ch0,
            count=1,
        )
        if n_rep != 1:
            raise ValueError(f"Could not locate Estimated Study Time header in {stem}")
        ch_cells[0] = md_cell(ch0_updated)

    sol0 = "".join(sol_cells[0]["source"]).strip()
    if not sol0.startswith("---\n"):
        sol_launch = (
            f"**Interactive Launch:** [Open Worked Solutions in Google Colab]({sol_colab}) "
            f"· [Companion Chapter in Colab]({ch_colab})"
        )
        sol0_updated = f"---\nslug: {sol_slug}\n---\n\n{sol0}\n\n{sol_launch}"
        sol_cells[0] = md_cell(sol0_updated)

    return ch_cells, sol_cells


def code_cell(code: str) -> dict:
    lines = [ln.rstrip() for ln in code.strip().splitlines()]
    clean = "\n".join(lines) + "\n"
    if re.findall(r"(?<!\\)!(?!=)", clean):
        raise ValueError(f"Exclamation mark detected in code cell:\n{clean[:200]}")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": clean.splitlines(keepends=True),
    }


def execute_and_write_notebook(
    cells: list[dict],
    out_path: Path,
    fig_export_name: str | None = None,
) -> None:
    """Execute all code cells in ``out_path.parent``, capture stdout & PNG outputs, and save .ipynb."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    ns: dict[str, object] = {"__name__": "__main__", "__file__": str(out_path)}
    exec_idx = 0
    prev_cwd = Path.cwd()
    exported_first_fig = False

    try:
        os.chdir(out_path.parent)
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            exec_idx += 1
            src = "".join(cell["source"])
            buf = io.StringIO()
            plt.close("all")
            with contextlib.redirect_stdout(buf):
                exec(compile(src, f"{out_path.name}#cell-{exec_idx}", "exec"), ns)

            outputs: list[dict] = []
            stdout_txt = buf.getvalue()
            if stdout_txt:
                outputs.append(
                    {
                        "name": "stdout",
                        "output_type": "stream",
                        "text": stdout_txt.splitlines(keepends=True),
                    }
                )

            for fnum in plt.get_fignums():
                fig = plt.figure(fnum)
                png_buf = io.BytesIO()
                fig.savefig(png_buf, format="png", dpi=180, bbox_inches="tight")
                png_bytes = png_buf.getvalue()
                if fig_export_name is not None and not exported_first_fig:
                    (IMAGES_DIR / fig_export_name).write_bytes(png_bytes)
                    exported_first_fig = True
                b64_str = base64.b64encode(png_bytes).decode("ascii")
                outputs.append(
                    {
                        "data": {
                            "image/png": b64_str,
                            "text/plain": ["<Figure>"],
                        },
                        "metadata": {},
                        "output_type": "display_data",
                    }
                )
            plt.close("all")
            cell["execution_count"] = exec_idx
            cell["outputs"] = outputs
    finally:
        os.chdir(prev_cwd)

    nb_doc = {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": "3.12"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }
    out_path.write_text(json.dumps(nb_doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Built & verified {out_path.relative_to(REPO_ROOT)} ({exec_idx} code cells)")
