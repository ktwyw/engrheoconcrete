"""Shared deterministic notebook-builder utilities for Parts I-V (Chapters 00-23).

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

SOL_STEM_MAP: dict[str, str] = {
    "ch00_foundations_primer": "ch00_foundations_solutions",
    "ch01_suspensions_and_unified_viscoplasticity": "ch01_suspensions_solutions",
    "ch02_thixotropy_and_evp_kinetics": "ch02_thixotropy_evp_solutions",
    "ch03_couette_inverse_and_asymptotics": "ch03_couette_inverse_solutions",
    "ch04_partial_plug_tikhonov_and_uncertainty": "ch04_tikhonov_plug_solutions",
    "ch05_vanes_ribs_and_twofluid_tribometry": "ch05_ribbed_tribometry_solutions",
    "ch06_tall_cone_slump_mechanics": "ch06_tall_cone_slump_solutions",
    "ch07_slump_flow_spreading_and_t500": "ch07_slump_flow_t500_solutions",
    "ch08_lcpc_channel_and_formwork_pressure": "ch08_lcpc_formwork_solutions",
    "ch09_vfunnel_marsh_cone_and_lbox": "ch09_vfunnel_lbox_solutions",
    "ch10_squeeze_plastometry_and_btrheom": "ch10_squeeze_btrheom_solutions",
    "ch11_single_fluid_pipe_and_tozzi_hartt": "ch11_single_fluid_pipe_solutions",
    "ch12_twofluid_pumping_unification_and_field": "ch12_twofluid_pumping_solutions",
    "ch13_particle_migration_and_ll_formation": "ch13_particle_migration_solutions",
    "ch14_ll_identifiability_and_error_propagation": "ch14_ll_identifiability_solutions",
    "ch15_nozzles_rectangular_dies_and_annular_mixers": "ch15_nozzles_dies_annular_solutions",
    "ch16_viscoelastic_extrudate_swell": "ch16_extrudate_swell_solutions",
    "ch17_multilayer_evp_and_coreshell_printability": "ch17_multilayer_evp_3dcp_solutions",
    "ch18_curing_offearth_3dp_and_wall_buckling": "ch18_offearth_buckling_solutions",
    "ch19_reinforced_3dcp_beams_and_interlayers": "ch19_reinforced_beams_solutions",
    "ch20_minimass_graphic_statics_and_convex_fela": "ch20_minimass_fela_solutions",
    "ch21_aggregate_jamming_and_rebar_dem": "ch21_aggregate_dem_solutions",
    "ch22_pipeline_networks_and_transients": "ch22_pipeline_network_solutions",
    "ch23_upper_bound_fela_and_duality": "ch23_upper_bound_fela_solutions",
}


def solution_path_for_stem(stem: str) -> Path:
    """Return the concise (<=35-char stem) solution notebook path for ``stem``."""
    return SOLUTIONS_DIR / f"{SOL_STEM_MAP[stem]}.ipynb"


def decorate_chapter_and_solution(
    stem: str,
    _sol_slug: str,
    ch_cells: list[dict],
    sol_cells: list[dict],
) -> tuple[list[dict], list[dict]]:
    """Attach one-click Google Colab launch links using untruncated solution filenames."""
    sol_stem = SOL_STEM_MAP[stem]
    ch_colab = f"{COLAB_BASE}/notebooks/{stem}.ipynb"
    sol_colab = f"{COLAB_BASE}/solutions/{sol_stem}.ipynb"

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
    if "Interactive Launch:" not in sol0:
        sol_launch = (
            f"**Interactive Launch:** [Open Worked Solutions in Google Colab]({sol_colab}) "
            f"· [Companion Chapter in Colab]({ch_colab})"
        )
        sol_cells[0] = md_cell(f"{sol0}\n\n{sol_launch}")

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
