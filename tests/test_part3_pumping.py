"""Comprehensive atomic physical-admissibility, scale-invariance, and Tier 1-3 checks for Part III (Ch 11-15)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid

import engrheoconcrete as erc


# ============================================================================
# Chapter 11: Single-Fluid Viscoplastic Pipe Flow (pipe_single.py)
# ============================================================================


def test_ch11_modified_pressure_gradient_burj_khalifa() -> None:
    bk = erc.BURJ_KHALIFA_VERTICAL_TEST
    l_tot = bk["l_horiz_m"] + bk["h_vert_m"]
    g_mod = erc.modified_pressure_gradient(
        p_in_pa=bk["p_total_pa"],
        p_out_pa=0.0,
        length_m=l_tot,
        delta_elevation_m=bk["h_vert_m"],
        rho_kg_m3=bk["rho_kg_m3"],
    )
    assert np.isclose(g_mod * l_tot, bk["p_net_pa"], rtol=5e-3)


def test_ch11_modified_pressure_gradient_invalid_inputs() -> None:
    with pytest.raises(ValueError):
        erc.modified_pressure_gradient(1.0e5, 0.0, length_m=0.0)
    with pytest.raises(ValueError):
        erc.modified_pressure_gradient(1.0e5, 0.0, length_m=10.0, rho_kg_m3=-1.0)


@pytest.mark.parametrize(
    "fluid",
    [
        erc.UnifiedYieldStressFluid.newtonian(28.0),
        erc.UnifiedYieldStressFluid.bingham(180.0, 32.0),
        erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 42.0, 0.74),
        erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 18.0, 1.36),
        erc.UnifiedYieldStressFluid.modified_bingham(110.0, 28.0, 0.55),
        erc.UnifiedYieldStressFluid.modified_bingham(110.0, 35.0, -0.18),
        erc.UnifiedYieldStressFluid.casson(95.0, 18.0),
    ],
)
def test_ch11_tozzi_hartt_closed_form_equivalence(fluid: erc.UnifiedYieldStressFluid) -> None:
    r_pipe = 0.0625
    g_val = 22_000.0
    q_cf = erc.q_hp_single_fluid(fluid, r_pipe, g_val)
    q_th = erc.q_hp_tozzi_hartt(fluid, r_pipe, g_val)
    assert q_cf > 0.0
    assert np.isclose(q_cf, q_th, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch11_single_fluid_stress_scale_invariance(scale: float) -> None:
    r_pipe = 0.0625
    g_base = 22_000.0
    fl_base = erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 42.0, 0.80)
    fl_scaled = erc.UnifiedYieldStressFluid.herschel_bulkley(90.0 * scale, 42.0 * scale, 0.80)

    q_base = erc.q_hp_single_fluid(fl_base, r_pipe, g_base)
    q_scaled = erc.q_hp_single_fluid(fl_scaled, r_pipe, g_base * scale)
    assert np.isclose(q_base, q_scaled, rtol=1e-12)

    g_inv_base = erc.solve_single_fluid_pressure_gradient(fl_base, r_pipe, q_base)
    g_inv_scaled = erc.solve_single_fluid_pressure_gradient(fl_scaled, r_pipe, q_base)
    assert np.isclose(g_inv_base, g_base, rtol=1e-11)
    assert np.isclose(g_inv_scaled / scale, g_inv_base, rtol=1e-11)


def test_ch11_single_fluid_radial_profile_zero_and_negative_gradient_keys() -> None:
    fl = erc.UnifiedYieldStressFluid.bingham(120.0, 25.0)
    r_pipe = 0.0625
    for g_nonpos in (0.0, -500.0):
        prof = erc.single_fluid_radial_profile(fl, r_pipe, g_nonpos, n_pts=40)
        assert prof["q_m3_s"] == 0.0
        assert prof["u_plug_m_s"] == 0.0
        assert prof["r_plug_m"] == r_pipe
        assert np.all(np.asarray(prof["uz_m_s"]) == 0.0)


def test_ch11_single_fluid_radial_profile_quadrature_flux_consistency() -> None:
    fl_hb = erc.UnifiedYieldStressFluid.herschel_bulkley(60.0, 24.0, 1.25)
    r_pipe, g_val = 0.0625, 22_000.0
    prof = erc.single_fluid_radial_profile(fl_hb, r_pipe, g_val, n_pts=400)
    r_arr = np.asarray(prof["r_m"], dtype=float)
    u_arr = np.asarray(prof["uz_m_s"], dtype=float)
    q_trap = float(2.0 * np.pi * trapezoid(u_arr * r_arr, r_arr))
    assert np.isclose(q_trap, float(prof["q_m3_s"]), rtol=2e-4)


def test_ch11_weissenberg_rabinowitsch_recovery_and_duplicate_g_guard() -> None:
    fl_hb = erc.UnifiedYieldStressFluid.herschel_bulkley(60.0, 24.0, 1.25)
    r_pipe = 0.0625
    g_grid = np.geomspace(5_000.0, 45_000.0, 18)
    q_grid = np.array([erc.q_hp_single_fluid(fl_hb, r_pipe, float(gv)) for gv in g_grid])
    wr = erc.weissenberg_rabinowitsch_wall_shear_rate(g_grid, q_grid, r_pipe)
    gd_exact = np.asarray(fl_hb.shear_rate(wr["tau_w_pa"]), dtype=float)
    assert np.allclose(wr["gdot_true_s"][3:-3], gd_exact[3:-3], rtol=4e-3)

    g_dup = g_grid.copy()
    g_dup[5] = g_dup[4]
    with pytest.raises(ValueError):
        erc.weissenberg_rabinowitsch_wall_shear_rate(g_dup, q_grid, r_pipe)


# ============================================================================
# Chapter 12: Two-Fluid Concrete Pumping (pipe_twofluid.py)
# ============================================================================


def test_ch12_twofluid_kwon_eq9_algebraic_unification() -> None:
    r_pipe, ell = 0.0625, 0.0020
    bulk_b = erc.UnifiedYieldStressFluid.bingham(240.0, 38.0)
    ll_b = erc.UnifiedYieldStressFluid.bingham(22.0, 2.2)
    cfg = erc.TwoFluidPipeConfig(bulk_b, ll_b, r_pipe, ell)
    for gv in (4_000.0, 7_500.0, 15_000.0, 32_000.0):
        q_zw = erc.two_fluid_flow_rate(cfg, gv)
        q_kw = erc.kwon_2013_bingham_flow_rate(240.0, 38.0, 22.0, 2.2, r_pipe, ell, gv)
        assert np.isclose(q_zw, q_kw, rtol=1e-13, atol=1e-15)


def test_ch12_twofluid_khatib_khayat_eq29_case2_unification() -> None:
    r_pipe, ell = 0.0625, 0.0020
    bulk_scc = erc.UnifiedYieldStressFluid.bingham(55.0, 30.0)
    ll_b = erc.UnifiedYieldStressFluid.bingham(22.0, 2.2)
    cfg_scc = erc.TwoFluidPipeConfig(bulk_scc, ll_b, r_pipe, ell)
    for gv in (12_000.0, 25_000.0):
        assert (2.0 * bulk_scc.tau_0 / gv) < (r_pipe - ell)
        q_zw = erc.two_fluid_flow_rate(cfg_scc, gv)
        q_kk = erc.khatib_khayat_2021_eq29_flow_rate(55.0, 30.0, 22.0, 2.2, r_pipe, ell, gv)
        assert np.isclose(q_zw, q_kk, rtol=1e-12)


def test_ch12_kaplan_tangent_convexity_bound_and_second_order_case1() -> None:
    r_pipe = 0.0625
    bulk_b = erc.UnifiedYieldStressFluid.bingham(240.0, 38.0)
    bulk_scc = erc.UnifiedYieldStressFluid.bingham(55.0, 30.0)
    ll_b = erc.UnifiedYieldStressFluid.bingham(22.0, 2.2)
    cfg_scc = erc.TwoFluidPipeConfig(bulk_scc, ll_b, r_pipe, 0.0020)
    assert erc.kaplan_approx_flow_rate(cfg_scc, 20_000.0) > erc.two_fluid_flow_rate(cfg_scc, 20_000.0)

    abs_diffs_case1 = []
    for ell_test in (4.0e-3, 2.0e-3, 1.0e-3):
        c_t = erc.TwoFluidPipeConfig(bulk_b, ll_b, r_pipe, ell_test)
        abs_diffs_case1.append(erc.kaplan_approx_flow_rate(c_t, 6_000.0) - erc.two_fluid_flow_rate(c_t, 6_000.0))
    assert abs_diffs_case1[1] < 0.27 * abs_diffs_case1[0]
    assert abs_diffs_case1[2] < 0.27 * abs_diffs_case1[1]


def test_ch12_kaplan_2005_piecewise_linear_and_field_tables() -> None:
    r_pipe, ell = 0.0625, 0.0020
    tau_0_bulk, mu_p_bulk = 60.0, 28.0
    tau_0i, eta_int = 15.0, 2.0 / ell  # 1000 Pa*s/m
    assert erc.kaplan_2005_piecewise_linear_pressure_gradient(tau_0_bulk, mu_p_bulk, tau_0i, eta_int, r_pipe, 0.0) == 0.0

    # Branch 1 (pure plug slip, low Q) vs Branch 2 (sheared bulk core, higher Q)
    g_low = erc.kaplan_2005_piecewise_linear_pressure_gradient(tau_0_bulk, mu_p_bulk, tau_0i, eta_int, r_pipe, 1.5e-4)
    g_hi = erc.kaplan_2005_piecewise_linear_pressure_gradient(tau_0_bulk, mu_p_bulk, tau_0i, eta_int, r_pipe, 0.015)
    assert 0.0 < g_low < g_hi
    for scale in (1e-6, 1e6):
        g_sc = erc.kaplan_2005_piecewise_linear_pressure_gradient(
            tau_0_bulk * scale, mu_p_bulk * scale, tau_0i * scale, eta_int * scale, r_pipe, 0.015
        )
        assert np.isclose(g_sc / scale, g_hi, rtol=1e-13)

    with pytest.raises(ValueError):
        erc.kaplan_2005_piecewise_linear_pressure_gradient(tau_0_bulk, 0.0, tau_0i, eta_int, r_pipe, 0.01)
    with pytest.raises(ValueError):
        erc.kaplan_2005_piecewise_linear_pressure_gradient(tau_0_bulk, mu_p_bulk, tau_0i, eta_int, -r_pipe, 0.01)

    # Verify Kwon et al. (2013) 23 full-scale field pumping tests and Zhaidarbek & Wang (2023) Table 1
    assert len(erc.KWON_2013_FIELD_TESTS) == 23
    rel_errs = []
    for row in erc.KWON_2013_FIELD_TESTS:
        # Columns: (label, L_m, tau_p0i, mu_pi, tau_s0i, mu_si, tau_p0a, mu_pa, G_kPa_m, Q_meas, Q_c1, Q_c4)
        cfg_f = erc.TwoFluidPipeConfig(
            erc.UnifiedYieldStressFluid.bingham(float(row[6]), float(row[7])),
            erc.UnifiedYieldStressFluid.bingham(float(row[4]), float(row[5])),
            pipe_radius_m=0.0625,
            ll_thickness_m=0.0020,
        )
        g_f = float(row[8]) * 1000.0
        q_pred_m3_h = erc.two_fluid_flow_rate(cfg_f, g_f) * 3600.0
        rel_errs.append(abs(q_pred_m3_h - float(row[9])) / float(row[9]))
    assert float(np.mean(rel_errs)) < 0.08
    assert len(erc.ZHAIDARBEK_2023_TABLE1) >= 2


def test_ch12_burj_khalifa_vertical_pipeline_benchmark() -> None:
    bk = erc.BURJ_KHALIFA_VERTICAL_TEST
    cfg_bk = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(bk["tau_p0_pa"], bk["mu_p_pa_s"]),
        erc.UnifiedYieldStressFluid.bingham(bk["tau_s0_pa"], bk["mu_s_pa_s"]),
        bk["pipe_radius_m"],
        bk["ll_thickness_m"],
    )
    g_bk = bk["p_net_pa"] / (bk["l_horiz_m"] + bk["h_vert_m"])
    q_bk_m3_h = erc.two_fluid_flow_rate(cfg_bk, g_bk) * 3600.0
    assert abs(q_bk_m3_h - bk["q_paper_m3_h"]) / bk["q_paper_m3_h"] < 0.02


def test_ch12_twofluid_zero_ll_thickness_reduces_to_single_fluid() -> None:
    r_pipe = 0.0625
    bulk = erc.UnifiedYieldStressFluid.bingham(220.0, 34.0)
    ll = erc.UnifiedYieldStressFluid.bingham(15.0, 2.0)
    cfg_zero = erc.TwoFluidPipeConfig(bulk, ll, r_pipe, ll_thickness_m=0.0)

    q_target = 0.010
    g_2f = erc.solve_pressure_gradient_for_flow_rate(cfg_zero, q_target)
    g_1f = erc.solve_single_fluid_pressure_gradient(bulk, r_pipe, q_target)
    assert np.isclose(g_2f, g_1f, rtol=1e-11)

    prof = erc.compute_twofluid_radial_profiles(cfg_zero, g_2f)
    assert isinstance(prof, erc.PumpingRadialProfile)
    assert np.all(prof.r_norm <= 1.0)
    assert prof.r_plug_m <= r_pipe
    assert np.isclose(prof.flow_rate_m3_s, q_target, rtol=1e-11)


def test_ch12_twofluid_partial_ll_plug_and_no_flow_regimes() -> None:
    r_pipe, ell = 0.0625, 0.0040
    bulk = erc.UnifiedYieldStressFluid.bingham(300.0, 35.0)
    ll = erc.UnifiedYieldStressFluid.bingham(30.0, 2.5)
    cfg = erc.TwoFluidPipeConfig(bulk, ll, r_pipe, ell)

    # Sub-yield wall shear stress tau_w < 30 Pa => G < 2 * 30 / 0.0625 = 960 Pa/m
    prof_stop = erc.compute_twofluid_radial_profiles(cfg, grad_p_pa_m=900.0)
    assert prof_stop.regime == "no_flow"
    assert prof_stop.flow_rate_m3_s == 0.0
    assert prof_stop.r_plug_m == r_pipe

    # Partial LL plug: R - ell = 0.0585 < r_y,LL = 2 * 30 / G < R = 0.0625 => G in (960.0, 1025.6)
    prof_part = erc.compute_twofluid_radial_profiles(cfg, grad_p_pa_m=990.0)
    assert prof_part.flow_rate_m3_s > 0.0
    assert prof_part.regime == "Case I (plug core + partial LL plug)"
    assert prof_part.r_plug_m == r_pipe


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch12_twofluid_stress_scale_invariance(scale: float) -> None:
    r_pipe, ell = 0.0625, 0.0020
    cfg_base = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(180.0, 32.0),
        erc.UnifiedYieldStressFluid.bingham(18.0, 2.2),
        r_pipe,
        ell,
    )
    cfg_scaled = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(180.0 * scale, 32.0 * scale),
        erc.UnifiedYieldStressFluid.bingham(18.0 * scale, 2.2 * scale),
        r_pipe,
        ell,
    )
    q_target = 0.015
    g_base = erc.solve_pressure_gradient_for_flow_rate(cfg_base, q_target)
    g_scaled = erc.solve_pressure_gradient_for_flow_rate(cfg_scaled, q_target)
    assert np.isclose(g_scaled / scale, g_base, rtol=1e-11)

    p_base = erc.compute_twofluid_radial_profiles(cfg_base, g_base)
    p_scaled = erc.compute_twofluid_radial_profiles(cfg_scaled, g_scaled)
    assert np.allclose(p_base.uz_m_s, p_scaled.uz_m_s, rtol=1e-11)


# ============================================================================
# Chapter 13: Shear-Induced Particle Migration (sipm.py)
# ============================================================================


def test_ch13_phillips_sipm_bvp_mass_conservation_and_monotonicity() -> None:
    bvp = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=80)
    assert float(bvp["phi_bar_rel_error"]) < 1e-11
    assert float(bvp["phi_wall"]) < 0.42 < float(bvp["phi_center"]) < 0.64
    assert np.all(np.diff(np.asarray(bvp["phi"])) < 0.0)


def test_ch13_phillips_sipm_transient_pde_converges_to_steady_bvp() -> None:
    bvp = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=80)
    pde = erc.simulate_phillips_sipm_transient_pde(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=80, strain_end=260.0)
    assert float(pde["phi_bar_rel_error"]) < 1e-12
    rel_l2 = float(np.linalg.norm(np.asarray(pde["phi"]) - np.asarray(bvp["phi"])) / np.linalg.norm(np.asarray(bvp["phi"])))
    assert rel_l2 < 1.5e-2


def test_ch13_phillips_sipm_input_validation_bvp_and_transient() -> None:
    # phi_max = 1.0 is admissible under 0 < phi_bar < phi_max <= 1
    bvp_1 = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.40, phi_max=1.0, nr=24)
    pde_1 = erc.simulate_phillips_sipm_transient_pde(phi_bar=0.40, phi_max=1.0, nr=24, strain_end=10.0, n_steps=15)
    assert float(bvp_1["phi_bar_rel_error"]) < 1e-10
    assert float(pde_1["phi_bar_rel_error"]) < 1e-11

    bad_kwargs_list = [
        {"phi_bar": 0.0, "phi_max": 0.64},
        {"phi_bar": 0.65, "phi_max": 0.64},
        {"phi_bar": 0.40, "phi_max": 1.05},
        {"k_c": 0.0, "k_eta": 0.62},
        {"k_c": 0.62, "k_eta": 0.50},
        {"a_over_r": 0.0},
    ]
    for kw in bad_kwargs_list:
        with pytest.raises(ValueError):
            erc.solve_phillips_sipm_steady_bvp(**kw)
        with pytest.raises(ValueError):
            erc.simulate_phillips_sipm_transient_pde(**kw)


def test_ch13_stratified_sipm_effective_ll_enhancement() -> None:
    bvp = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=80)
    strat = erc.stratified_sipm_flow_and_effective_ll(
        np.asarray(bvp["phi"]),
        np.asarray(bvp["r_edges_m"]),
        tau0_mortar_pa=18.0,
        mu_mortar_pa_s=1.8,
        grad_p_pa_m=18_000.0,
    )
    assert float(strat["q_sipm_m3_s"]) > 1.25 * float(strat["q_homogeneous_m3_s"])
    assert 0.5 < float(strat["ell_eff_mm"]) < 15.0


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch13_stratified_sipm_stress_scale_invariance(scale: float) -> None:
    bvp = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=64)
    st_base = erc.stratified_sipm_flow_and_effective_ll(
        np.asarray(bvp["phi"]), np.asarray(bvp["r_edges_m"]), 18.0, 1.8, 18_000.0
    )
    st_scaled = erc.stratified_sipm_flow_and_effective_ll(
        np.asarray(bvp["phi"]), np.asarray(bvp["r_edges_m"]), 18.0 * scale, 1.8 * scale, 18_000.0 * scale
    )
    assert np.isclose(float(st_base["q_sipm_m3_s"]), float(st_scaled["q_sipm_m3_s"]), rtol=1e-12)
    assert np.isclose(float(st_base["ell_eff_m"]), float(st_scaled["ell_eff_m"]), rtol=1e-10)


# ============================================================================
# Chapter 14: Inverse LL Identifiability & Error Propagation (ll_identifiability.py)
# ============================================================================


def test_ch14_thin_layer_slip_conductance_scaling() -> None:
    c1 = erc.thin_layer_slip_conductance(ell_m=2.0e-3, k_ll=2.5, n_ll=1.0)
    c2 = erc.thin_layer_slip_conductance(ell_m=4.0e-3, k_ll=5.0, n_ll=1.0)
    assert np.isclose(c1, c2, rtol=1e-15)
    with pytest.raises(ValueError):
        erc.thin_layer_slip_conductance(-1e-3, 2.5)


def test_ch14_fisher_1pipe_unidentifiable_vs_2pipe_identifiable_rel_se() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(280.0, 36.0)
    tau0_true, mu_true, ell_true = 16.0, 2.4, 1.8e-3
    r_single = [0.0625] * 6
    g_single = [10_000.0, 16_000.0, 22_000.0, 28_000.0, 34_000.0, 40_000.0]
    r_dual = [0.016, 0.016, 0.016, 0.0625, 0.0625, 0.0625]
    g_dual = [25_000.0, 45_000.0, 65_000.0, 14_000.0, 24_000.0, 34_000.0]

    fim_1 = erc.pumping_ll_fisher_information(bulk, tau0_true, mu_true, ell_true, r_single, g_single)
    fim_2 = erc.pumping_ll_fisher_information(bulk, tau0_true, mu_true, ell_true, r_dual, g_dual)

    assert float(fim_2["condition_number"]) < 0.02 * float(fim_1["condition_number"])
    se_1 = np.asarray(fim_1["rel_std_errors"], dtype=float)
    se_2 = np.asarray(fim_2["rel_std_errors"], dtype=float)
    # 1-pipe circuit has collinear (mu_LL, ell) => huge SE >> 1000%; 2-pipe resolves ell to ~5-15%
    assert se_1[2] > 10.0
    assert 0.03 < se_2[2] < 0.20
    assert se_1[2] > 100.0 * se_2[2]
    assert se_1[1] > 100.0 * se_2[1]

    # Explicit scalar sigma_q_m3_s mode
    fim_abs = erc.pumping_ll_fisher_information(
        bulk, tau0_true, mu_true, ell_true, r_dual, g_dual, sigma_q_m3_s=2.0e-4
    )
    assert np.all(np.isfinite(np.asarray(fim_abs["rel_std_errors"])))


def test_ch14_fisher_zero_tau0_ll_unbiased_and_finite() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(240.0, 32.0)
    r_dual = [0.016, 0.016, 0.016, 0.0625, 0.0625, 0.0625]
    g_dual = [25_000.0, 45_000.0, 65_000.0, 14_000.0, 24_000.0, 34_000.0]
    fim_zero = erc.pumping_ll_fisher_information(bulk, 0.0, 2.4, 1.8e-3, r_dual, g_dual)
    se_zero = np.asarray(fim_zero["rel_std_errors"], dtype=float)
    assert np.all(np.isfinite(se_zero))
    assert np.all(se_zero > 0.0)


def test_ch14_multi_pipe_inversion_recovery_and_rel_aliases() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(280.0, 36.0)
    tau0_true, mu_true, ell_true = 16.0, 2.4, 1.8e-3
    ll_true = erc.UnifiedYieldStressFluid.bingham(tau0_true, mu_true)
    r_dual = [0.016, 0.016, 0.016, 0.0625, 0.0625, 0.0625]
    g_dual = [25_000.0, 45_000.0, 65_000.0, 14_000.0, 24_000.0, 34_000.0]
    q_dual = [erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(bulk, ll_true, r, ell_true), g) for r, g in zip(r_dual, g_dual)]

    # Custom bounds that exclude the default heuristic x0 to verify x0 clipping inside bounds
    est = erc.estimate_lubrication_layer_multi_pipe(
        bulk,
        r_dual,
        g_dual,
        q_dual,
        bounds_tau0_k_ell=((12.0, 1.5, 1.2e-3), (25.0, 4.0, 2.5e-3)),
    )
    assert np.isclose(est["tau_0_ll_pa"], tau0_true, rtol=1e-3)
    assert np.isclose(est["k_ll"], mu_true, rtol=1e-3)
    assert np.isclose(est["ell_m"], ell_true, rtol=1e-3)
    assert "rmse_rel" in est and "rss_rel" in est
    assert est["rmse_rel"] < 1e-6


def test_ch14_profile_likelihood_1pipe_flat_vs_2pipe_curved() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(280.0, 36.0)
    ll_true = erc.UnifiedYieldStressFluid.bingham(16.0, 2.4)
    ell_true = 1.8e-3
    r_1 = [0.0625] * 6
    g_1 = [12_000.0, 18_000.0, 24_000.0, 30_000.0, 36_000.0, 42_000.0]
    r_2 = [0.016] * 3 + [0.0625] * 3
    g_2 = [25_000.0, 45_000.0, 65_000.0, 14_000.0, 24_000.0, 34_000.0]

    q_1 = [erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(bulk, ll_true, r, ell_true), g) for r, g in zip(r_1, g_1)]
    q_2 = [erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(bulk, ll_true, r, ell_true), g) for r, g in zip(r_2, g_2)]
    ells = np.array([1.0e-3, 1.8e-3, 2.8e-3])

    p1 = erc.profile_likelihood_ell_grid(bulk, r_1, g_1, q_1, ells)
    p2 = erc.profile_likelihood_ell_grid(bulk, r_2, g_2, q_2, ells)
    assert "rss_rel" in p2 and "rmse_rel" in p2
    assert float(np.ptp(p2["rss_rel"])) > 100.0 * max(float(np.ptp(p1["rss_rel"])), 1e-16)


def test_ch14_rheology_covariance_propagation_matches_monte_carlo() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(280.0, 36.0)
    ll_true = erc.UnifiedYieldStressFluid.bingham(16.0, 2.4)
    ell_true = 1.8e-3
    cfg_nom = erc.TwoFluidPipeConfig(bulk, ll_true, 0.0625, ell_true)
    cov4 = np.diag([12.0**2, 2.0**2, 1.2**2, 0.12**2])
    prop = erc.propagate_rheology_covariance_to_pumping(cfg_nom, target_q_m3_s=0.012, cov_4x4=cov4)

    rng = np.random.default_rng(202601)
    draws = rng.multivariate_normal([280.0, 36.0, 16.0, 2.4], cov4, size=600)
    g_mc = [
        erc.solve_pressure_gradient_for_flow_rate(
            erc.TwoFluidPipeConfig(
                erc.UnifiedYieldStressFluid.bingham(max(d[0], 1.0), max(d[1], 0.5)),
                erc.UnifiedYieldStressFluid.bingham(max(d[2], 0.1), max(d[3], 0.2)),
                0.0625,
                ell_true,
            ),
            0.012,
        )
        for d in draws
    ]
    assert np.isclose(float(prop["std_g_pa_m"]), float(np.std(g_mc, ddof=1)), rtol=0.06)


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch14_identifiability_and_propagation_stress_scale_invariance(scale: float) -> None:
    bulk_b = erc.UnifiedYieldStressFluid.bingham(280.0, 36.0)
    bulk_s = erc.UnifiedYieldStressFluid.bingham(280.0 * scale, 36.0 * scale)
    t0, mu, ell = 16.0, 2.4, 1.8e-3
    r_dual = [0.016, 0.016, 0.016, 0.0625, 0.0625, 0.0625]
    g_base = [25_000.0, 45_000.0, 65_000.0, 14_000.0, 24_000.0, 34_000.0]
    g_scaled = [gv * scale for gv in g_base]

    fim_b = erc.pumping_ll_fisher_information(bulk_b, t0, mu, ell, r_dual, g_base)
    fim_s = erc.pumping_ll_fisher_information(bulk_s, t0 * scale, mu * scale, ell, r_dual, g_scaled)
    assert np.allclose(fim_b["rel_std_errors"], fim_s["rel_std_errors"], rtol=1e-7)

    ll_b = erc.UnifiedYieldStressFluid.bingham(t0, mu)
    q_dual = [erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(bulk_b, ll_b, r, ell), g) for r, g in zip(r_dual, g_base)]
    est_b = erc.estimate_lubrication_layer_multi_pipe(bulk_b, r_dual, g_base, q_dual)
    est_s = erc.estimate_lubrication_layer_multi_pipe(bulk_s, r_dual, g_scaled, q_dual)
    assert np.isclose(est_b["ell_m"], est_s["ell_m"], rtol=1e-6)
    assert np.isclose(est_b["k_ll"], est_s["k_ll"] / scale, rtol=1e-6)

    cfg_b = erc.TwoFluidPipeConfig(bulk_b, ll_b, 0.0625, ell)
    cfg_s = erc.TwoFluidPipeConfig(bulk_s, erc.UnifiedYieldStressFluid.bingham(t0 * scale, mu * scale), 0.0625, ell)
    cov_b = np.diag([12.0**2, 2.0**2, 1.2**2, 0.12**2])
    cov_s = cov_b * (scale**2)
    pr_b = erc.propagate_rheology_covariance_to_pumping(cfg_b, 0.012, cov_b)
    pr_s = erc.propagate_rheology_covariance_to_pumping(cfg_s, 0.012, cov_s)
    assert np.isclose(float(pr_s["std_g_pa_m"]) / scale, float(pr_b["std_g_pa_m"]), rtol=1e-7)


# ============================================================================
# Chapter 15: Converging Nozzles, Non-Circular Dies & Helical Printheads (nozzles_dies.py)
# ============================================================================


def test_ch15_conical_nozzle_shear_and_cogswell_basterfield_extensional_drop() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(400.0, 22.0)
    ll = erc.UnifiedYieldStressFluid.bingham(25.0, 2.5)
    d_sh = erc.nozzle_extrusion_pressure_drop(bulk, ll, 0.025, 0.012, 0.120, 5.0e-5, include_extensional_loss=False)
    d_ex = erc.nozzle_extrusion_pressure_drop(bulk, ll, 0.025, 0.012, 0.120, 5.0e-5, include_extensional_loss=True)
    assert d_sh["p_extensional_pa"] == 0.0
    assert d_ex["p_extensional_pa"] > 0.0
    assert np.isclose(d_ex["p_total_pa"], d_sh["p_shear_pa"] + d_ex["p_extensional_pa"], rtol=1e-14)
    assert "Liu et al." not in (erc.nozzle_extrusion_pressure_drop.__doc__ or "")


def test_ch15_rectangular_die_newtonian_second_order_grid_convergence() -> None:
    mu = 25.0
    w_die, h_die, g_die = 0.060, 0.040, 18_000.0
    q_ex = erc.rectangular_duct_newtonian_exact_q(mu, w_die, h_die, g_die)
    fl_n = erc.UnifiedYieldStressFluid.newtonian(mu)
    errs = []
    for nh in (8, 16, 32):
        res = erc.solve_2d_rectangular_die_viscoplastic(fl_n, w_die, h_die, g_die, nx_half=nh, ny_half=nh, tol=1e-11)
        errs.append(abs(float(res["q_m3_s"]) - q_ex) / q_ex)
    order_obs = float(np.log2(errs[0] / errs[1]))
    assert order_obs > 1.85
    assert errs[2] < 0.28 * errs[1]


def test_ch15_helical_annular_newtonian_axial_and_exact_couette_torque() -> None:
    mu = 25.0
    r_in, r_out, g_ann, omega = 0.015, 0.030, 12_000.0, 20.0
    fl_n = erc.UnifiedYieldStressFluid.newtonian(mu)
    q_ann_ex = erc.concentric_annulus_newtonian_exact_q(mu, r_in, r_out, g_ann)
    torque_ex = 4.0 * np.pi * mu * abs(omega) * (r_in**2) * (r_out**2) / (r_out**2 - r_in**2)

    ann = erc.solve_helical_annular_printhead(fl_n, r_in, r_out, g_ann, omega_inner_rad_s=omega, nr=160)
    assert np.isclose(float(ann["q_axial_m3_s"]), q_ann_ex, rtol=1.5e-3)
    assert np.isclose(float(ann["torque_per_m_n"]), torque_ex, rtol=1e-12)


def test_ch15_helical_annular_signed_shaft_parity_and_zero_limit() -> None:
    fl_hb = erc.UnifiedYieldStressFluid.herschel_bulkley(180.0, 22.0, 0.85)
    r_in, r_out, g_ann = 0.015, 0.030, 28_000.0

    r_neg = erc.solve_helical_annular_printhead(fl_hb, r_in, r_out, g_ann, omega_inner_rad_s=-25.0, nr=80)
    r_zer = erc.solve_helical_annular_printhead(fl_hb, r_in, r_out, 0.0, omega_inner_rad_s=0.0, nr=80)
    r_pos = erc.solve_helical_annular_printhead(fl_hb, r_in, r_out, g_ann, omega_inner_rad_s=25.0, nr=80)

    assert np.allclose(r_neg["uz_m_s"], r_pos["uz_m_s"], rtol=1e-12)
    assert np.allclose(r_neg["utheta_m_s"], -np.asarray(r_pos["utheta_m_s"]), rtol=1e-12)
    assert np.isclose(float(r_neg["q_axial_m3_s"]), float(r_pos["q_axial_m3_s"]), rtol=1e-12)
    assert np.isclose(float(r_neg["torque_per_m_n"]), float(r_pos["torque_per_m_n"]), rtol=1e-12)

    assert float(r_zer["q_axial_m3_s"]) == 0.0
    assert float(r_zer["torque_per_m_n"]) == 0.0
    assert np.all(np.isfinite(np.asarray(r_zer["uz_m_s"])))


def test_ch15_helical_annular_rotational_yield_unblocking() -> None:
    r_in, r_out = 0.015, 0.030
    fl_paste = erc.UnifiedYieldStressFluid.bingham(450.0, 20.0)
    g_sub = 30_000.0
    static_shaft = erc.solve_helical_annular_printhead(fl_paste, r_in, r_out, g_sub, omega_inner_rad_s=0.0, nr=100, m_reg=500.0)
    rot_shaft = erc.solve_helical_annular_printhead(fl_paste, r_in, r_out, g_sub, omega_inner_rad_s=30.0, nr=100, m_reg=500.0)
    assert float(rot_shaft["q_axial_m3_s"]) > 25.0 * max(float(static_shaft["q_axial_m3_s"]), 1e-12)


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch15_nozzles_and_dies_stress_scale_invariance(scale: float) -> None:
    b_base = erc.UnifiedYieldStressFluid.bingham(320.0, 24.0)
    l_base = erc.UnifiedYieldStressFluid.bingham(20.0, 2.2)
    b_scl = erc.UnifiedYieldStressFluid.bingham(320.0 * scale, 24.0 * scale)
    l_scl = erc.UnifiedYieldStressFluid.bingham(20.0 * scale, 2.2 * scale)

    noz_b = erc.nozzle_extrusion_pressure_drop(b_base, l_base, 0.025, 0.012, 0.10, 4e-5, include_extensional_loss=True)
    noz_s = erc.nozzle_extrusion_pressure_drop(b_scl, l_scl, 0.025, 0.012, 0.10, 4e-5, include_extensional_loss=True)
    assert np.isclose(noz_s["p_total_pa"] / scale, noz_b["p_total_pa"], rtol=1e-9)

    die_b = erc.solve_2d_rectangular_die_viscoplastic(b_base, 0.040, 0.025, 85_000.0, nx_half=12, ny_half=10)
    die_s = erc.solve_2d_rectangular_die_viscoplastic(b_scl, 0.040, 0.025, 85_000.0 * scale, nx_half=12, ny_half=10)
    assert np.isclose(float(die_b["q_m3_s"]), float(die_s["q_m3_s"]), rtol=1e-9)

    ann_b = erc.solve_helical_annular_printhead(b_base, 0.012, 0.025, 50_000.0, omega_inner_rad_s=20.0, nr=60)
    ann_s = erc.solve_helical_annular_printhead(b_scl, 0.012, 0.025, 50_000.0 * scale, omega_inner_rad_s=20.0, nr=60)
    assert np.isclose(float(ann_b["q_axial_m3_s"]), float(ann_s["q_axial_m3_s"]), rtol=1e-10)
    assert np.isclose(float(ann_s["torque_per_m_n"]) / scale, float(ann_b["torque_per_m_n"]), rtol=1e-10)
