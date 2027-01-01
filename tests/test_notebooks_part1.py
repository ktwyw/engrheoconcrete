"""Automated structural, academic-tone, and stored-output audit across all 40 textbook notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
SOLUTIONS_DIR = REPO_ROOT / "solutions"

REQUIRED_SECTIONS = ("Learning Objectives", "Physical Principles", "Inside the Algorithm", "Exercises")
PROMO_WORDS = (r"\bastonishing\b", r"\bNobel-caliber\b", r"\bmiracles?\b", r"\bdead on\b", r"\bfamous\b")


def test_all_40_notebooks_structure_tone_and_stored_outputs() -> None:
    ch_files = sorted(NOTEBOOKS_DIR.glob("ch[0-2][0-9]_*.ipynb"))
    sol_files = sorted(SOLUTIONS_DIR.glob("ch[0-2][0-9]_*_solutions.ipynb"))
    assert len(ch_files) == 20, f"Expected 20 chapter notebooks, found {len(ch_files)}"
    assert len(sol_files) == 20, f"Expected 20 solution notebooks, found {len(sol_files)}"

    for nb_path in [*ch_files, *sol_files]:
        is_sol = "solutions" in nb_path.parts
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        code_cells = [c for c in cells if c["cell_type"] == "code"]
        md_text = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown")
        full_text = "\n".join("".join(c["source"]) for c in cells)

        assert len(code_cells) >= 2, nb_path.name
        assert "assert " in full_text, nb_path.name
        assert "assert True" not in full_text, nb_path.name
        assert len(re.findall(r"(?<!\\)!(?!=)", full_text)) == 0, f"Exclamation mark in {nb_path.name}"
        for pat in PROMO_WORDS:
            assert re.search(pat, md_text, flags=re.IGNORECASE) is None, f"Promotional word {pat} in {nb_path.name}"

        has_png = False
        for c in code_cells:
            assert c.get("execution_count") is not None, f"Unexecuted cell in {nb_path.name}"
            for out in c.get("outputs", []):
                assert out.get("output_type") != "error", f"Saved error in {nb_path.name}"
                if "image/png" in out.get("data", {}):
                    has_png = True

        if not is_sol:
            for req in REQUIRED_SECTIONS:
                assert req.lower() in md_text.lower(), f"Missing {req} in {nb_path.name}"
            assert has_png, f"Missing inline PNG in {nb_path.name}"


def test_stored_notebooks_match_generator_cell_sources() -> None:
    """Ensure all 40 committed .ipynb files match scripts/build_part1..4_notebooks.py verbatim."""
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    import build_part1_notebooks as b1
    import build_part2_notebooks as b2
    import build_part3_notebooks as b3
    import build_part4_notebooks as b4

    all_specs = [
        *[(s, fn) for s, fn, _fig in b1.CHAPTER_SPECS],
        *[(s, fn) for s, fn, _fig in b2.PART2_SPECS],
        *[(s, fn) for s, _fig, fn in b3.CHAPTER_SPECS],
        *[(s, fn) for s, _fig, fn in b4.CHAPTER_SPECS],
    ]
    assert len(all_specs) == 20

    for stem, builder in all_specs:
        ch_cells, sol_cells = builder()
        for expected_cells, nb_path in (
            (ch_cells, NOTEBOOKS_DIR / f"{stem}.ipynb"),
            (sol_cells, SOLUTIONS_DIR / f"{stem}_solutions.ipynb"),
        ):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            assert len(nb["cells"]) == len(expected_cells), f"Cell count drift in {nb_path.name}"
            for idx, (c_disk, c_gen) in enumerate(zip(nb["cells"], expected_cells)):
                assert "".join(c_disk["source"]) == "".join(c_gen["source"]), (
                    f"Cell {idx} source drift between generator and {nb_path.name}"
                )

