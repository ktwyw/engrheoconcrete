"""Automated structural, academic-tone, bibliography, and stored-output audit across all 48 notebooks."""

from __future__ import annotations

import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS_DIR = REPO_ROOT / "notebooks"
SOLUTIONS_DIR = REPO_ROOT / "solutions"

REQUIRED_SECTIONS = (
    "Learning Objectives",
    "Physical Principles",
    "Inside the Algorithm",
    "How to Read Figure",
    "Self-Check",
    "Exercises",
)
PROMO_WORDS = (
    r"\bastonishing\b",
    r"\bNobel-caliber\b",
    r"\bmiracles?\b",
    r"\bdead on\b",
    r"\bfamous\b",
)


def _read_pyproject_version(pyproject_path: Path) -> str:
    """Parse project.version across Python 3.10-3.13 without external dependencies."""
    txt = pyproject_path.read_text(encoding="utf-8")
    try:
        import tomllib

        return str(tomllib.loads(txt)["project"]["version"])
    except ModuleNotFoundError:
        m = re.search(r'(?m)^version\s*=\s*"([^"]+)"\s*$', txt)
        assert m is not None, "Missing project.version in pyproject.toml"
        return m.group(1)


def test_version_and_metadata_sync() -> None:
    """Ensure pyproject.toml, CITATION.cff, and engrheoconcrete.__version__ match."""
    import engrheoconcrete as erc

    ver = _read_pyproject_version(REPO_ROOT / "pyproject.toml")
    assert erc.__version__ == ver
    cff = (REPO_ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert "cff-version: 1.2.0" in cff
    assert f"\nversion: {ver}\n" in cff
    assert "School of Engineering, Nazarbayev University, Astana, Kazakhstan" in cff
    assert "Digital Sciences" not in cff
    assert "0000-0002-8488-9833" in cff


def test_all_48_notebooks_structure_tone_and_stored_outputs() -> None:
    ch_files = sorted(NOTEBOOKS_DIR.glob("ch[0-2][0-9]_*.ipynb"))
    sol_files = sorted(SOLUTIONS_DIR.glob("ch[0-2][0-9]_*_solutions.ipynb"))
    assert len(ch_files) == 24, f"Expected 24 chapter notebooks, found {len(ch_files)}"
    assert len(sol_files) == 24, f"Expected 24 solution notebooks, found {len(sol_files)}"

    for nb_path in [*ch_files, *sol_files]:
        is_sol = "solutions" in nb_path.parts
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        cells = nb["cells"]
        code_cells = [c for c in cells if c["cell_type"] == "code"]
        md_cells = [c for c in cells if c["cell_type"] == "markdown"]
        md_text = "\n".join("".join(c["source"]) for c in md_cells)
        full_text = "\n".join("".join(c["source"]) for c in cells)

        assert len(code_cells) >= 2, nb_path.name
        assert "assert " in full_text, nb_path.name
        assert "assert True" not in full_text, nb_path.name
        assert "importlib.util.find_spec" in full_text, f"Missing Colab bootstrap in {nb_path.name}"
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
                assert req.lower() in md_text.lower(), f"Missing {req!r} in {nb_path.name}"
            assert has_png, f"Missing inline PNG in {nb_path.name}"
        else:
            # Every solution notebook must include strategy notes for Exercises 1, 2, and 3
            assert len(md_cells) >= 4, f"Expected per-exercise strategy markdown cells in {nb_path.name}"
            for ex_num in (1, 2, 3):
                assert f"exercise {ex_num}" in md_text.lower(), (
                    f"Missing Exercise {ex_num} strategy heading in {nb_path.name}"
                )


def test_stored_notebooks_match_generator_cell_sources() -> None:
    """Ensure all 48 committed .ipynb files match scripts/build_part1..5_notebooks.py verbatim."""
    import sys

    scripts_dir = str(REPO_ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from _nb_common import solution_path_for_stem
    import build_part1_notebooks as b1
    import build_part2_notebooks as b2
    import build_part3_notebooks as b3
    import build_part4_notebooks as b4
    import build_part5_notebooks as b5

    all_specs = [
        *[(s, fn) for s, fn, _fig in b1.CHAPTER_SPECS],
        *[(s, fn) for s, fn, _fig in b2.PART2_SPECS],
        *[(s, fn) for s, _fig, fn in b3.CHAPTER_SPECS],
        *[(s, fn) for s, _fig, fn in b4.CHAPTER_SPECS],
        *[(s, fn) for s, _fig, fn in b5.CHAPTER_SPECS],
    ]
    assert len(all_specs) == 24

    for stem, builder in all_specs:
        ch_cells, sol_cells = builder()
        for expected_cells, nb_path in (
            (ch_cells, NOTEBOOKS_DIR / f"{stem}.ipynb"),
            (sol_cells, solution_path_for_stem(stem)),
        ):
            nb = json.loads(nb_path.read_text(encoding="utf-8"))
            assert len(nb["cells"]) == len(expected_cells), f"Cell count drift in {nb_path.name}"
            for idx, (c_disk, c_gen) in enumerate(zip(nb["cells"], expected_cells)):
                assert "".join(c_disk["source"]) == "".join(c_gen["source"]), (
                    f"Cell {idx} source drift between generator and {nb_path.name}"
                )


def test_all_notebook_and_module_citations_exist_in_references() -> None:
    """Verify every (Author, Year) citation in notebooks and solver docstrings appears in docs/references.md."""
    refs_lines = (REPO_ROOT / "docs" / "references.md").read_text(encoding="utf-8").splitlines()
    # Normalize diacritics and hyphens for matching
    norm_table = str.maketrans({"ø": "o", "Ø": "O", "é": "e", "ü": "u", "Š": "S", "Ó": "O", "–": "-"})
    refs_norm = [ln.translate(norm_table) for ln in refs_lines]

    pat = re.compile(
        r"\b([A-Z][A-Za-z\u00C0-\u017F]+)(?:\s+(?:et\s+al\.|&\s+[A-Z][A-Za-z\u00C0-\u017F]+))?,\s*(18\d\d|19\d\d|20\d\d)\b"
    )
    ignore = {
        "Chapter", "Part", "Table", "Figure", "Section", "Beam", "Test", "Mix", "Case",
        "Layer", "Mode", "Tier", "Eurocode", "ACI", "ASTM", "EN", "ISO", "RILEM", "NIST",
        "Release", "Copyright", "Delhi", "Manchester", "Vienna", "Seefeld",
    }
    sources = [
        *sorted(NOTEBOOKS_DIR.glob("ch*.ipynb")),
        *sorted(SOLUTIONS_DIR.glob("ch*.ipynb")),
        *sorted((REPO_ROOT / "src" / "engrheoconcrete").glob("*.py")),
    ]
    missing: set[tuple[str, str, str]] = set()
    for src in sources:
        txt = src.read_text(encoding="utf-8").translate(norm_table)
        for m in pat.finditer(txt):
            surname, yr = m.group(1), m.group(2)
            if surname in ignore:
                continue
            if not any((surname in ln and f"({yr}" in ln) for ln in refs_norm):
                missing.add((src.name, surname, yr))
    assert not missing, f"Citations missing from docs/references.md: {sorted(missing)}"
