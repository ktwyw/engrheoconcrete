"""Comprehensive atomic physical-admissibility, invariance, and Tier 1-3 checks for Part IV (Ch 16-20)."""

from __future__ import annotations

from functools import lru_cache
import time
import numpy as np
import pytest

import engrheoconcrete as erc


@lru_cache(maxsize=None)
def _cached_ve_swell(wi: float, alpha: float, custom_grid: bool) -> erc.PlanarSwellResult:
    grid = erc.build_swell_grid(nx_die=12, nx_ext=20, ny=8) if custom_grid else None
    return erc.solve_viscoelastic_swell(wi=wi, alpha=alpha, grid=grid)


@lru_cache(maxsize=None)
def _cached_beam_solve(code: str, strategy: str) -> erc.BeamFEMResult:
    return erc.solve_beam_fem(code, strategy=strategy)


# ============================================================================
# Chapter 16: Viscoelastic & Pseudoplastic Extrudate Swell (swell.py)
# ============================================================================


def test_ch16_roussel_extrusion_regime_classification() -> None:
    stiff = erc.roussel_3dcp_extrusion_regime(tau_0_pa=800.0, rho_kg_m3=2150.0, layer_h_m=0.015)
    trans = erc.roussel_3dcp_extrusion_regime(tau_0_pa=250.0, rho_kg_m3=2150.0, layer_h_m=0.015)
    free = erc.roussel_3dcp_extrusion_regime(tau_0_pa=45.0, rho_kg_m3=2350.0, layer_h_m=0.015)
    assert "infinite-brick" in str(stiff["regime"])
    assert "transition" in str(trans["regime"])
    assert "free-flow" in str(free["regime"])


def test_ch16_giesekus_shear_signed_parity_spd_and_unclipped_high_rate() -> None:
    lg = np.array([-3.5, 0.0, 3.5])
    eta, psi1, cxx, cyy, cxy = erc.giesekus_shear_functions(lg, alpha=0.25)
    assert np.isclose(eta[0], eta[2], rtol=1e-14) and np.isclose(eta[1], 1.0, rtol=1e-14)
    assert np.isclose(psi1[0], psi1[2], rtol=1e-14) and np.isclose(psi1[1], 8.0 / 9.0, rtol=1e-14)
    assert np.isclose(cxx[0], cxx[2], rtol=1e-14) and np.isclose(cyy[0], cyy[2], rtol=1e-14)
    assert np.isclose(cxy[0], -cxy[2], rtol=1e-14) and cxy[1] == 0.0
    assert np.all(cxx * cyy - cxy**2 > 0.0)

    # Verify high dimensionless rates > 80 are NOT artificially clipped
    _, _, cxx_hi, _, _ = erc.giesekus_shear_functions(np.array([80.0, 400.0]), alpha=0.2)
    assert cxx_hi[1] > 2.0 * cxx_hi[0]


def test_ch16_giesekus_planar_extensional_parity_and_asymptotic_plateau() -> None:
    eta_e = erc.giesekus_planar_extensional_viscosity(np.array([-0.3, 0.0, 0.3]), alpha=0.2)
    assert np.isclose(eta_e[0], eta_e[2], rtol=1e-14) and np.isclose(eta_e[1], 1.0, rtol=1e-12)

    beta = 1.0 / 9.0
    alp = 0.2
    plat_num = float(erc.giesekus_planar_extensional_viscosity(np.array([800.0]), alpha=alp, beta=beta)[0])
    plat_exact = beta + (1.0 - beta) / (2.0 * alp)
    assert np.isclose(plat_num, plat_exact, rtol=2e-3)


def test_ch16_carreau_swell_comminal_table3_and_mass_conservation() -> None:
    grid_sw = erc.build_swell_grid(nx_die=12, nx_ext=20, ny=8)
    assert isinstance(grid_sw, erc.StructuredQ2Q1Grid)
    srs = []
    for n_idx in (1.0, 0.7, 0.4, 0.2):
        res = erc.solve_carreau_swell(n_idx, grid=grid_sw)
        assert abs(res.mass_flux_out - 1.0) < 0.015
        ref_ccu = erc.COMMINAL_2018_TABLE3_CARREAU[n_idx][0]
        assert abs(res.swell_ratio - ref_ccu) < 0.025
        srs.append(res.swell_ratio)
    assert srs[0] > srs[1] > srs[2] > srs[3]


@pytest.mark.parametrize("custom_grid", [False, True])
def test_ch16_oldroyd_b_all_wi_flux_spd_monotonic_and_comminal_table4(custom_grid: bool) -> None:
    wis = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    results = [_cached_ve_swell(w, 0.0, custom_grid) for w in wis]
    for w, r in zip(wis, results):
        assert abs(r.mass_flux_out - 1.0) < 0.015
        assert r.min_det_conformation > 0.0
        ref_ccu, ref_of = erc.COMMINAL_2018_TABLE4_OLDROYDB[w]
        ref_mid = 0.5 * (ref_ccu + ref_of)
        assert abs(r.swell_ratio - ref_mid) / ref_mid < 0.035

    # Strict monotonic increase across the elastic regime Wi in {0.5, 1.0, 1.5, 2.0, 2.5}
    srs_elastic = [r.swell_ratio for r in results[1:]]
    assert all(b > a for a, b in zip(srs_elastic[:-1], srs_elastic[1:]))


@pytest.mark.parametrize("custom_grid", [False, True])
def test_ch16_giesekus_all_wi_flux_spd_monotonic_and_comminal_table5(custom_grid: bool) -> None:
    wis = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
    results = [_cached_ve_swell(w, 0.2, custom_grid) for w in wis]
    for w, r in zip(wis, results):
        assert abs(r.mass_flux_out - 1.0) < 0.015
        assert r.min_det_conformation > 0.0
        if w in erc.COMMINAL_2018_TABLE5_GIESEKUS[0.2]:
            ref_ccu, ref_of = erc.COMMINAL_2018_TABLE5_GIESEKUS[0.2][w]
            ref_mid = 0.5 * (ref_ccu + ref_of)
            assert abs(r.swell_ratio - ref_mid) / ref_mid < 0.025

    # Shear-thinning Giesekus dips below Newtonian at Wi in [0.5, 1.0] then increases monotonically across Wi >= 1.0
    assert results[2].swell_ratio < results[0].swell_ratio
    srs_post_min = [r.swell_ratio for r in results[2:]]
    assert all(b > a for a, b in zip(srs_post_min[:-1], srs_post_min[1:]))


def test_ch16_viscoelastic_zero_wi_continuous_newtonian_limit() -> None:
    grid_sw = erc.build_swell_grid(nx_die=12, nx_ext=20, ny=8)
    r0 = erc.solve_viscoelastic_swell(wi=0.0, alpha=0.0, grid=grid_sw)
    r_eps = erc.solve_viscoelastic_swell(wi=1.0e-3, alpha=0.0, grid=grid_sw)
    assert abs(r_eps.swell_ratio - r0.swell_ratio) < 2.0e-3
    assert abs(r_eps.mass_flux_out - 1.0) < 0.015


def test_ch16_tanner_planar_swell_and_fully_developed_inlet() -> None:
    s0 = float(erc.tanner_planar_swell(0.0, s0=0.19))
    s2 = float(erc.tanner_planar_swell(2.0, s0=0.19))
    assert np.isclose(s0, 1.19, rtol=1e-14)
    assert s2 > s0

    y_nodes = np.linspace(0.0, 1.0, 17)
    u_in, gd_in = erc.solve_fully_developed_inlet(y_nodes, lambda gd: np.ones_like(gd, dtype=float))
    # Normalized planar Poiseuille u(y) = 1.5 * (1 - y^2) has unit half-channel flux int_0^1 u dy = 1
    assert np.allclose(u_in, 1.5 * (1.0 - y_nodes**2), rtol=2e-3, atol=2e-3)
    assert np.isclose(float(gd_in[0]), 0.0, atol=1e-12)


# ============================================================================
# Chapter 17: Multi-Layer EVP Deposition & Core-Shell Memory (evp_deposition.py)
# ============================================================================


def test_ch17_filament_speed_ratio_regimes() -> None:
    r_low = erc.filament_speed_ratio_diagnostics(0.010, 0.030, 0.025, 0.0125)
    r_nom = erc.filament_speed_ratio_diagnostics(0.030, 0.030, 0.025, 0.0125)
    r_hi = erc.filament_speed_ratio_diagnostics(0.060, 0.030, 0.025, 0.0125)
    assert "tearing" in str(r_low["regime"])
    assert str(r_nom["regime"]) == "continuous stable bead"
    assert "over-extrusion" in str(r_hi["regime"])


def test_ch17_coreshell_pumping_memory_and_healing_erasure() -> None:
    cs_slow = erc.coreshell_pumping_memory_yield_stress(1200.0, 350.0, 12.0, 20.0, 2.0, 0.015, 0.001, 5e-6, 5.0, 0.0)
    cs_fast = erc.coreshell_pumping_memory_yield_stress(1200.0, 350.0, 12.0, 20.0, 2.0, 0.015, 0.001, 1.5e-4, 5.0, 0.0)
    assert float(cs_slow["tau_composite_pa"]) > float(cs_fast["tau_composite_pa"])

    t_heal = (1200.0 - 350.0) / 5.0 + 2.0
    h_slow = erc.coreshell_pumping_memory_yield_stress(1200.0, 350.0, 12.0, 20.0, 2.0, 0.015, 0.001, 5e-6, 5.0, t_heal)
    h_fast = erc.coreshell_pumping_memory_yield_stress(1200.0, 350.0, 12.0, 20.0, 2.0, 0.015, 0.001, 1.5e-4, 5.0, t_heal)
    assert np.isclose(float(h_slow["tau_composite_pa"]), float(h_fast["tau_composite_pa"]), rtol=1e-14)
    assert len(erc.SYNTHETIC_CORESHELL_MORTARS) >= 4
    assert len(erc.HAGHIGHAT_2027_PRINTABLE_PASTES) >= 6


def test_ch17_multilayer_evp_progressive_widening_and_depth_yield_attenuation() -> None:
    snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, nx_l=14, nz_l=4, n_weld=10)
    assert len(snaps) == 3 and isinstance(snaps[0], erc.LayerDepositionSnapshot)
    assert snaps[2].layer_widths_mm[0] > snaps[0].layer_widths_mm[0]

    s3 = snaps[2]
    yf1 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 1]))
    yf2 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 2]))
    yf3 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 3]))
    assert yf1 < 0.10 and yf2 > 0.25 and yf3 > 0.50


def test_ch17_multilayer_evp_physical_reaction_nozzle_load_decomposition() -> None:
    snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, nx_l=14, nz_l=4, n_weld=10)
    for sn in snaps:
        assert sn.nozzle_total_load_pa > 630.0
        assert sn.nozzle_extra_zz_pa == sn.nozzle_ezz_pa
        # Reaction-derived nozzle load and element Cauchy (-sigma_zz = p - s_zz) agree within discretization tolerance
        elem_sum = sn.nozzle_pressure_pa + sn.nozzle_extra_zz_pa
        assert abs(sn.nozzle_total_load_pa - elem_sum) / sn.nozzle_total_load_pa < 0.08


def test_ch17_multilayer_evp_cross_section_area_conservation() -> None:
    prm = erc.MortarEVPParams()
    snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, params=prm, nx_l=16, nz_l=5, n_weld=12)
    for k, sn in enumerate(snaps, start=1):
        poly = sn.outer_contour_mm * 1e-3
        area_poly = 0.5 * abs(float(np.sum(poly[:-1, 0] * poly[1:, 1] - poly[1:, 0] * poly[:-1, 1])))
        area_exact = k * prm.strand_area_m2
        assert abs(area_poly - area_exact) / area_exact < 0.02


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch17_multilayer_evp_stress_scale_invariance(scale: float) -> None:
    p_base = erc.MortarEVPParams()
    p_scaled = erc.MortarEVPParams(
        rho=p_base.rho * scale,
        tau_0=p_base.tau_0 * scale,
        mu_p=p_base.mu_p * scale,
        shear_modulus_g=p_base.shear_modulus_g * scale,
        bulk_modulus_k=p_base.bulk_modulus_k * scale,
    )
    s_base = erc.simulate_multilayer_3dcp(n_layers_max=2, params=p_base, nx_l=12, nz_l=4, n_weld=9)
    s_scaled = erc.simulate_multilayer_3dcp(n_layers_max=2, params=p_scaled, nx_l=12, nz_l=4, n_weld=9)
    assert np.allclose(s_base[-1].layer_widths_mm, s_scaled[-1].layer_widths_mm, rtol=1e-8)
    assert np.isclose(s_scaled[-1].nozzle_total_load_pa / scale, s_base[-1].nozzle_total_load_pa, rtol=1e-8)


# ============================================================================
# Chapter 18: Curing Kinetics, Off-Earth Printing & Wall Buckling (curing_buckling.py)
# ============================================================================


def test_ch18_hermite_greenhill_fourth_order_convergence() -> None:
    assert np.isclose(erc.GREENHILL_SELF_WEIGHT_FACTOR, 7.837347439, rtol=1e-7)
    assert {"Moon", "Mars", "Earth"}.issubset(dict(erc.CELESTIAL_BODIES).keys())
    e_mod, w_wall, rho, g_val = 2.5e5, 0.040, 2150.0, 9.81
    h_exact = erc.greenhill_uniform_wall_critical_height(e_mod, w_wall, rho, g_val)
    errs = []
    for n_el in (3, 6, 12):
        st = erc.solve_suiker_wall_stability(w_wall, rho, e_mod, tau0_pa=5e4, e_rate_pa_s=0.0, g_m_s2=g_val, n_elem=n_el)
        assert st["governing_mode"] == "elastic_buckling"
        errs.append(abs(float(st["h_buckling_m"]) - h_exact) / h_exact)
    order_obs = float(np.log2(errs[0] / errs[1]))
    assert order_obs > 3.8
    assert errs[2] < 1.0e-6


def test_ch18_suiker_curing_hardening_and_mode_transition() -> None:
    e_mod, w_wall, rho, g_val = 2.5e5, 0.040, 2150.0, 9.81
    h_gr = erc.greenhill_uniform_wall_critical_height(e_mod, w_wall, rho, g_val)
    st_curing = erc.solve_suiker_wall_stability(
        w_wall, rho, e_mod, tau0_pa=5e4, e_rate_pa_s=800.0, vertical_build_rate_m_s=0.002, g_m_s2=g_val, n_elem=24
    )
    assert float(st_curing["h_buckling_m"]) > h_gr

    st_plast = erc.solve_suiker_wall_stability(w_wall, rho, e_mod, tau0_pa=600.0, e_rate_pa_s=0.0, g_m_s2=g_val, n_elem=20)
    assert st_plast["governing_mode"] == "plastic_collapse"


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch18_suiker_wall_stability_stress_scale_invariance(scale: float) -> None:
    st_b = erc.solve_suiker_wall_stability(0.040, 2150.0, 2.5e5, 2.0e3, 0.002, e_rate_pa_s=600.0, a_thix_pa_s=3.0)
    st_s = erc.solve_suiker_wall_stability(
        0.040, 2150.0 * scale, 2.5e5 * scale, 2.0e3 * scale, 0.002, e_rate_pa_s=600.0 * scale, a_thix_pa_s=3.0 * scale
    )
    assert np.isclose(float(st_b["h_buckling_m"]), float(st_s["h_buckling_m"]), rtol=1e-9)
    assert np.isclose(float(st_b["h_plastic_m"]), float(st_s["h_plastic_m"]), rtol=1e-12)


def test_ch18_regolith_planetary_gravity_monotonicity_and_layer1_gravity() -> None:
    case4 = erc.JSC1A_CASES[3]
    r_moon = erc.simulate_regolith_printing(case4, nozzle_d_mm=15.0, layer_h_mm=7.5, n_layers=3, gravity=1.62, nx_l=12, nz_l=4, n_weld=9)
    assert isinstance(r_moon, erc.RegolithPrintResult)
    r_earth = erc.simulate_regolith_printing(case4, nozzle_d_mm=15.0, layer_h_mm=7.5, n_layers=3, gravity=9.81, nx_l=12, nz_l=4, n_weld=9)
    assert r_earth.deformation_db_pct[-1] > r_moon.deformation_db_pct[-1]
    # Gravity active on Layer 1 as well: Layer 1 bottom width on Earth exceeds Layer 1 bottom width on Moon
    assert r_earth.bottom_widths_mm[0] > r_moon.bottom_widths_mm[0]


def test_ch18_regolith_bbar_incompressibility_and_lms1_table4_benchmark() -> None:
    lms = erc.simulate_regolith_printing(
        erc.LMS1_GEOPOLYMER,
        nozzle_d_mm=4.75,
        layer_h_mm=4.5,
        n_layers=3,
        print_speed_mm_s=3.33,
        extrude_speed_mm_s=5.15,
        gravity=9.81,
        nx_l=12,
        nz_l=4,
        n_weld=9,
    )
    ref3 = erc.MOLLAH_2026_TABLE4_LMS1[3]
    assert abs(lms.areas_mm2[-1] - ref3["exp_area"]) / ref3["exp_area"] < 0.08
    assert abs(lms.heights_mm[-1] - ref3["exp_h"]) / ref3["exp_h"] < 0.08


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch18_regolith_printing_stress_scale_invariance(scale: float) -> None:
    c4 = erc.JSC1A_CASES[3]
    c4_s = erc.RegolithMixture("Case4-Scaled", c4.regolith_wt_pct, c4.rho * scale, c4.tau_0 * scale, c4.eta_p * scale)
    r_b = erc.simulate_regolith_printing(
        c4, nozzle_d_mm=15.0, layer_h_mm=7.5, n_layers=2, gravity=3.71, curing_alpha_pa_s=1.2, nx_l=10, nz_l=4, n_weld=7
    )
    r_s = erc.simulate_regolith_printing(
        c4_s, nozzle_d_mm=15.0, layer_h_mm=7.5, n_layers=2, gravity=3.71, curing_alpha_pa_s=1.2 * scale, nx_l=10, nz_l=4, n_weld=7
    )
    assert np.allclose(r_b.bottom_widths_mm, r_s.bottom_widths_mm, rtol=2e-5)
    assert np.allclose(r_b.heights_mm, r_s.heights_mm, rtol=2e-5)


# ============================================================================
# Chapter 19: Hardened Reinforced 3DCP Beams (reinforced_beams.py)
# ============================================================================


@pytest.mark.parametrize("deg", [37.0, -37.0, 45.0, 73.0, 90.0])
def test_ch19_rankine_hill_so2_rotation_invariance(deg: float) -> None:
    s_mat = np.array([[1.85, 0.72], [0.72, -0.60]], dtype=float)
    val_ref = float(
        erc.rankine_hill_equivalent_tensile_stress(
            s_mat[0, 0], s_mat[1, 1], s_mat[0, 1], f_t1=2.45, f_t2=1.25, alpha_shear=0.35, layer_angle_rad=0.0
        )
    )
    th = np.deg2rad(deg)
    r_mat = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    s_rot = r_mat @ s_mat @ r_mat.T
    val_rot = float(
        erc.rankine_hill_equivalent_tensile_stress(
            s_rot[0, 0], s_rot[1, 1], s_rot[0, 1], f_t1=2.45, f_t2=1.25, alpha_shear=0.35, layer_angle_rad=th
        )
    )
    assert np.isclose(val_rot, val_ref, rtol=1e-14, atol=1e-14)


def test_ch19_rankine_hill_unilateral_compression_closure_and_axis_swap() -> None:
    assert erc.rankine_hill_equivalent_tensile_stress(-12.0, -8.0, 0.0) == 0.0
    v_rot = erc.rankine_hill_equivalent_tensile_stress(1.4, 0.9, 0.5, f_t1=2.45, f_t2=1.25, alpha_shear=0.4, layer_angle_rad=0.5 * np.pi)
    v_swp = (2.45 / 1.25) * erc.rankine_hill_equivalent_tensile_stress(
        1.4, 0.9, 0.5, f_t1=1.25, f_t2=2.45, alpha_shear=0.4, layer_angle_rad=0.0
    )
    assert np.isclose(v_rot, v_swp, rtol=1e-14)


def test_ch19_beam_c1_notched_unreinforced_ifm_vs_cm_and_experiment() -> None:
    assert isinstance(erc.BEAM_CONFIGS["C1"], erc.BeamConfigSpec)
    assert erc.RebarParams().e_mpa > 0.0
    res_cm = _cached_beam_solve("C1", "CM-2D")
    res_ifm = _cached_beam_solve("C1", "IFM-2D")
    exp_p = erc.BEAM_CONFIGS["C1"].exp_peak_kn
    assert res_ifm.peak_load_kn <= res_cm.peak_load_kn
    assert 38.0 < res_ifm.peak_load_kn < 54.0
    assert abs(res_cm.peak_load_kn - exp_p) / exp_p < 0.18
    assert abs(res_ifm.peak_load_kn - exp_p) / exp_p < 0.18


def test_ch19_beam_c2_and_c3_reinforced_capacity_and_rebar_yielding() -> None:
    for code in ("C2", "C3"):
        res_cm = _cached_beam_solve(code, "CM-2D")
        res_ifm = _cached_beam_solve(code, "IFM-2D")
        exp_p = erc.BEAM_CONFIGS[code].exp_peak_kn
        assert res_cm.rebar_yielded is True
        assert res_ifm.rebar_yielded is True
        assert abs(res_cm.peak_load_kn - exp_p) / exp_p < 0.18
        assert abs(res_ifm.peak_load_kn - exp_p) / exp_p < 0.18


def test_ch19_beam_c3_cold_joint_interlayer_degradation() -> None:
    res_good = _cached_beam_solve("C3", "IFM-2D")
    weak_ifm = erc.InterfaceIFM2DParams(f_tj=0.45, c_c=0.95, tan_phi=0.35, g_fj_i=0.02, g_fc_ii=0.08)
    res_cold = erc.solve_beam_fem("C3", strategy="IFM-2D", ifm_params=weak_ifm)
    assert res_cold.peak_load_kn < 0.985 * res_good.peak_load_kn


def test_ch19_beam_fem_stress_scale_invariance() -> None:
    scale = 1.0e-3
    cm0 = erc.ContinuumCM2DParams()
    cm_s = erc.ContinuumCM2DParams(
        e_mpa=cm0.e_mpa * scale,
        nu=cm0.nu,
        t_eff_mm=cm0.t_eff_mm,
        f_tx=cm0.f_tx * scale,
        f_ty=cm0.f_ty * scale,
        f_cx=cm0.f_cx * scale,
        f_cy=cm0.f_cy * scale,
        alpha=cm0.alpha,
        gamma=cm0.gamma,
        g_fx=cm0.g_fx * scale,
        g_fy=cm0.g_fy * scale,
        g_fcx=cm0.g_fcx * scale,
        g_fcy=cm0.g_fcy * scale,
    )
    r_base = _cached_beam_solve("C1", "CM-2D")
    r_scaled = erc.solve_beam_fem("C1", strategy="CM-2D", cm_params=cm_s)
    assert np.isclose(r_scaled.peak_load_kn / scale, r_base.peak_load_kn, rtol=1e-8)


# ============================================================================
# Chapter 20: CFT Form-Finding, Minimass Trusses & Lower-Bound FELA (truss_fela.py)
# ============================================================================


def test_ch20_cft_graphic_statics_nodal_equilibrium_and_closure() -> None:
    x_u = np.array([1.1, 2.3, 3.6, 4.9])
    f_u = np.array([18.0, 32.0, 26.0, 14.0])
    cft = erc.solve_cft_graphic_statics(span=6.0, x_loads=x_u, loads=f_u, target_depth=0.80)
    assert isinstance(cft, erc.CFTFormForceResult)
    assert cft.closure_error < 1e-13
    for i in range(len(x_u)):
        phi_i = 0.5 * (cft.cable_angles[i] + cft.cable_angles[i + 1])
        c_w = cft.web_compressions[i]
        fx_res = (cft.top_compressions[i + 1] - cft.top_compressions[i]) - c_w * np.sin(phi_i)
        fy_res = c_w * np.cos(phi_i) - f_u[i]
        assert abs(fx_res) < 1e-12 and abs(fy_res) < 1e-12


def test_ch20_minimass_strand_area_and_short_span_end_block_clamping() -> None:
    b1, b2, b3 = erc.MINIMASS_BEAMS
    assert b1.strand_area_mm2 == 140.0
    a1 = erc.analyze_minimass_beam(b1)
    assert isinstance(a1, erc.MinimassAnalysisResult)
    a2 = erc.analyze_minimass_beam(b2)
    a3 = erc.analyze_minimass_beam(b3)
    assert a1.pred_failure_el300_kn < a1.spec.exp_max_load_kn < a1.pred_failure_e0_kn + 5.0
    assert a3.spec.paper_pred_web_kn < a3.pred_failure_el300_kn
    assert a1.stiffness_kn_per_mm < a2.stiffness_kn_per_mm < a3.stiffness_kn_per_mm

    # Custom strand_area_mm2 scales tendon_capacity_kn linearly
    b1_280 = erc.MinimassBeamSpec(**{**b1.__dict__, "strand_area_mm2": 280.0})
    a1_280 = erc.analyze_minimass_beam(b1_280)
    assert np.isclose(a1_280.tendon_capacity_kn, 2.0 * a1.tendon_capacity_kn, rtol=1e-14)

    # Short span (0.8 m < 2 * 500 mm) clamps end_block_mm < 0.25 * L so stiffness stays positive
    b_short = erc.MinimassBeamSpec(**{**b1.__dict__, "span_m": 0.80, "load_half_spacing_m": 0.15})
    a_short = erc.analyze_minimass_beam(b_short)
    assert a_short.stiffness_kn_per_mm > 0.0

    f_cm, e_cm = erc.concrete_properties_from_cube(46.7)
    assert np.isclose(f_cm, 0.80 * 46.7, rtol=1e-15) and e_cm > 30_000.0
    with pytest.raises(ValueError):
        erc.concrete_properties_from_cube(0.0)
    c_dem, defl, cap_e0 = erc.compute_stepped_chord_capacity_curve(b1, np.array([0.0, 30.0, 60.0]), e_in_mm=0.0)
    assert c_dem[0] == 0.0 and defl[2] > defl[1] > 0.0 and cap_e0[0] >= cap_e0[2] > 0.0


def test_ch20_fela_lower_bound_prandtl_bracket_and_mesh_monotonicity() -> None:
    lb_coarse = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=3, nx_free=4, ny=4)
    lb_fine = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=5, nx_free=7, ny=7)
    assert 4.85 < float(lb_coarse["nc_lower_bound"]) < float(lb_fine["nc_lower_bound"])
    assert 4.98 < float(lb_fine["nc_lower_bound"]) <= erc.PRANDTL_EXACT_NC + 1e-9


def test_ch20_fela_weak_interlayer_shear_reduction() -> None:
    lb_iso = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=5, nx_free=7, ny=7)
    lb_weak = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=0.15, nx_punch=5, nx_free=7, ny=7)
    assert 3.95 < float(lb_weak["nc_lower_bound"]) < 0.90 * float(lb_iso["nc_lower_bound"])


@pytest.mark.parametrize("cu", [1.0, 1.0e3, 1.0e6, 1.0e7])
def test_ch20_fela_cohesion_scale_invariance_and_non_stalling_speed(cu: float) -> None:
    r_ref = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=0.60, nx_punch=3, nx_free=4, ny=4)
    t0 = time.perf_counter()
    r_cu = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=cu, interlayer_shear_ratio=0.60, nx_punch=3, nx_free=4, ny=4)
    elapsed = time.perf_counter() - t0

    assert elapsed < 2.50
    assert float(r_cu["nc_lower_bound"]) <= erc.PRANDTL_EXACT_NC
    assert abs(float(r_cu["nc_lower_bound"]) - float(r_ref["nc_lower_bound"])) < 1.0e-14
    assert np.isclose(float(r_cu["q_collapse_pa"]), cu * float(r_ref["nc_lower_bound"]), rtol=1e-14)
    assert np.allclose(np.asarray(r_cu["tau_xy_corner_pa"]), cu * np.asarray(r_ref["tau_xy_corner_pa"]), rtol=1e-13, atol=1e-14 * cu)
