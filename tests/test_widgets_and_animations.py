"""Automated integrity and cross-language physics parity checks for docs/widgets/*.html and hero GIFs."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess

import numpy as np
import pytest

import engrheoconcrete as erc

REPO_ROOT = Path(__file__).resolve().parents[1]
WIDGETS_DIR = REPO_ROOT / "docs" / "widgets"
IMAGES_DIR = REPO_ROOT / "docs" / "images"

EXPECTED_WIDGETS = (
    "couette_plug_explorer.html",
    "slump_flow_t500_explorer.html",
    "twofluid_pumping_explorer.html",
    "wall_buckling_explorer.html",
    "rebar_and_fela_explorer.html",
)


def test_hero_gifs_exist_and_are_animated() -> None:
    from PIL import Image

    for gif_name in ("slump_and_pumping.gif", "printing_and_buckling.gif"):
        gif_path = IMAGES_DIR / gif_name
        assert gif_path.exists(), f"Missing hero animation {gif_path}"
        assert gif_path.stat().st_size > 50_000
        with Image.open(gif_path) as im:
            assert getattr(im, "is_animated", False), f"{gif_name} is not animated"
            assert im.n_frames >= 20


def test_interactive_widget_html_self_contained_and_valid() -> None:
    for fname in EXPECTED_WIDGETS:
        fpath = WIDGETS_DIR / fname
        assert fpath.exists(), f"Missing interactive widget {fpath}"
        html = fpath.read_text(encoding="utf-8")
        assert "<!DOCTYPE html>" in html
        assert "<canvas " in html and "<script>" in html
        # Must remain 100% zero-server & offline-capable (no external CDN scripts/stylesheets)
        assert "https://" not in html and "http://" not in html, f"External URL found in {fname}"


@pytest.mark.skipif(shutil.which("node") is None, reason="Node.js runtime not installed")
def test_js_widget_physics_engines_match_python_solvers() -> None:
    """Execute the JavaScript physics kernels in Node.js and verify parity against engrheoconcrete."""

    def extract_script(fname: str) -> str:
        html = (WIDGETS_DIR / fname).read_text(encoding="utf-8")
        m = re.search(r"<script>(.*)</script>", html, flags=re.S)
        assert m is not None
        # Strip outer IIFE wrapper and DOM wiring from `function setupCanvas` onward so pure physics functions run headlessly
        body = m.group(1).strip()
        body = re.sub(r"^\(\(\)\s*=>\s*\{", "", body)
        cut = body.index("function setupCanvas")
        return body[:cut]

    js_harness = f"""
    const out = {{}};
    {{
      {extract_script("couette_plug_explorer.html")}
      out.couette_rps_partial = couetteSpeedRps(95.0, 28.0, 1.25, GEOMS.visco5, 1.40);
      out.couette_rps_full = couetteSpeedRps(95.0, 28.0, 1.25, GEOMS.visco5, 4.50);
      out.heirman_t = heirmanTorque(95.0, 28.0, 1.25, GEOMS.visco5, 0.80);
    }}
    {{
      {extract_script("slump_flow_t500_explorer.html")}
      out.slump_r_inf = rousselArrestRadius(38.0, 2350.0);
      const sim = simulateLubricationPDE(38.0, 24.0, 2350.0);
      out.slump_pde_d_final_mm = sim.dHist[sim.dHist.length - 1];
      out.slump_t500 = sim.t500;
    }}
    {{
      {extract_script("twofluid_pumping_explorer.html")}
      out.pump_q2f_case1 = qTwoFluid(240.0, 36.0, 15.0, 2.2, 0.0625, 0.0022, 18000.0);
      out.pump_q2f_case2 = qTwoFluid(55.0, 28.0, 15.0, 2.0, 0.0625, 0.0025, 18000.0);
      out.pump_qkap = qKaplan(55.0, 28.0, 15.0, 2.0, 0.0625, 0.0025, 18000.0);
    }}
    {{
      {extract_script("wall_buckling_explorer.html")}
      const sEarth = solveSuikerStability(0.045, 80e3, 60.0, 1800.0, 1.5, 9.81);
      const sMoon = solveSuikerStability(0.045, 80e3, 60.0, 1800.0, 1.5, 1.62);
      out.suiker_earth_hb = sEarth.hBuckle;
      out.suiker_earth_hp = sEarth.hPlastic;
      out.suiker_moon_hb = sMoon.hBuckle;
    }}
    {{
      {extract_script("rebar_and_fela_explorer.html")}
      const gr = fullerThompsonGrading(0.004, 0.016, 0.34, 6, 0.5);
      const blk = roussel2009Blocking(gr, 0.036, 0.025, 4);
      out.rebar_p_block = blk.pBlock;
      out.rebar_p_all = blk.pAllGaps;
      out.fela_cedge_horiz = directionalEdgeSlipRatio(0.0, 1.0, 0.35);
      out.fela_cedge_oblique = directionalEdgeSlipRatio(0.25, 0.9682458365518543, 0.35);
    }}
    console.log(JSON.stringify(out));
    """

    proc = subprocess.run(
        ["node", "-e", js_harness],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    js = json.loads(proc.stdout.strip())

    # 1. Part I Couette parity
    geom_v5 = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    fl_hb = erc.UnifiedYieldStressFluid.herschel_bulkley(95.0, 28.0, 1.25)
    assert np.isclose(js["couette_rps_partial"], erc.couette_speed_rps(fl_hb, geom_v5, 1.40), rtol=1e-6)
    assert np.isclose(js["couette_rps_full"], erc.couette_speed_rps(fl_hb, geom_v5, 4.50), rtol=1e-6)
    assert np.isclose(js["heirman_t"], float(erc.couette_torque_heirman_approx(95.0, 28.0, 1.25, geom_v5, 0.80)), rtol=1e-12)

    # 2. Part II Slump-flow parity
    vol_abrams = erc.SlumpConeGeometry.abrams_cone().volume_m3
    r_inf_py = erc.roussel_coussot_arrest_radius(38.0, vol_abrams, 2350.0)
    assert np.isclose(js["slump_r_inf"], r_inf_py, rtol=1e-12)
    assert abs(js["slump_pde_d_final_mm"] - 2000.0 * r_inf_py) / (2000.0 * r_inf_py) < 0.045
    assert 0.5 < js["slump_t500"] < 8.0

    # 3. Part III Two-fluid pumping parity
    cfg1 = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(240.0, 36.0),
        erc.UnifiedYieldStressFluid.bingham(15.0, 2.2),
        0.0625,
        0.0022,
    )
    cfg2 = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(55.0, 28.0),
        erc.UnifiedYieldStressFluid.bingham(15.0, 2.0),
        0.0625,
        0.0025,
    )
    assert np.isclose(js["pump_q2f_case1"], erc.two_fluid_flow_rate(cfg1, 18000.0), rtol=1e-12)
    assert np.isclose(js["pump_q2f_case2"], erc.two_fluid_flow_rate(cfg2, 18000.0), rtol=1e-12)
    assert np.isclose(js["pump_qkap"], erc.kaplan_approx_flow_rate(cfg2, 18000.0), rtol=1e-12)

    # 4. Part IV Suiker C^1 Hermite wall buckling & plastic collapse parity
    py_earth = erc.solve_suiker_wall_stability(0.045, 2150.0, 80e3, 1800.0, 0.0025, 60.0, 1.5, g_m_s2=9.81, n_elem=16)
    py_moon = erc.solve_suiker_wall_stability(0.045, 2150.0, 80e3, 1800.0, 0.0025, 60.0, 1.5, g_m_s2=1.62, n_elem=16)
    assert np.isclose(js["suiker_earth_hb"], float(py_earth["h_buckling_m"]), rtol=2e-3)
    assert np.isclose(js["suiker_earth_hp"], float(py_earth["h_plastic_m"]), rtol=1e-12)
    assert np.isclose(js["suiker_moon_hb"], float(py_moon["h_buckling_m"]), rtol=2e-3)

    # 5. Part V Roussel (2009) rebar blocking & directional slip cohesion parity
    py_gr = erc.fuller_thompson_grading(0.004, 0.016, 0.34, n_classes=6, exponent=0.5)
    py_blk = erc.roussel_2009_blocking_probability(py_gr, clear_gap_m=0.036, poured_volume_m3=0.025, n_gaps=4)
    assert np.isclose(js["rebar_p_block"], float(py_blk["p_block"]), rtol=1e-12)
    assert np.isclose(js["rebar_p_all"], float(py_blk["p_all_gaps_blocked"]), rtol=1e-12)
    assert np.isclose(js["fela_cedge_horiz"], erc.directional_edge_slip_cohesion_ratio(0.0, 1.0, 0.35), rtol=1e-14)
    assert np.isclose(
        js["fela_cedge_oblique"],
        erc.directional_edge_slip_cohesion_ratio(0.25, 0.9682458365518543, 0.35),
        rtol=1e-14,
    )
