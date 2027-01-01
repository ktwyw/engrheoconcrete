"""Atomic physical-admissibility, parity, scale-invariance, and Tier 1-3 checks for Part I (Ch 01-05)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

import engrheoconcrete as erc


# ============================================================================
# Chapter 01: Multiscale Packing & Unified 4-Parameter Constitutive Law
# ============================================================================


def test_minimal_import_does_not_eagerly_load_matplotlib() -> None:
    code = (
        "import sys, engrheoconcrete as erc; "
        "assert 'matplotlib' not in sys.modules; "
        "fl = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, 0.3); "
        "assert abs(fl.shear_stress(2.0) - 161.2) < 1e-12"
    )
    src_dir = Path(__file__).resolve().parents[1] / "src"
    res = subprocess.run(
        [sys.executable, "-c", code],
        cwd=src_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_ch01_krieger_dougherty_and_chateau_ovarlez_bounds() -> None:
    assert np.isclose(float(erc.krieger_dougherty_viscosity(1.2, 0.0, phi_max=0.65)), 1.2, rtol=1e-15)
    assert np.isclose(float(erc.chateau_ovarlez_yield_stress(15.0, 0.0, phi_max=0.65)), 15.0, rtol=1e-15)

    phis = np.array([0.0, 0.20, 0.40, 0.55])
    etas = np.asarray(erc.krieger_dougherty_viscosity(1.0, phis, phi_max=0.65), dtype=float)
    taus = np.asarray(erc.chateau_ovarlez_yield_stress(10.0, phis, phi_max=0.65), dtype=float)
    assert np.all(np.diff(etas) > 0.0)
    assert np.all(np.diff(taus) > 0.0)

    with pytest.raises(ValueError):
        erc.krieger_dougherty_viscosity(1.0, 0.65, phi_max=0.65)
    with pytest.raises(ValueError):
        erc.chateau_ovarlez_yield_stress(10.0, -0.05, phi_max=0.65)


def test_ch01_constitutive_admissibility_rejects_nonincreasing_parametrizations() -> None:
    # Negative k_cons with mu_p == 0 or n_idx < 1 or n_idx == 1 & mu_p + k_cons <= 0 is non-increasing near 0+
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid(tau_0=50.0, mu_p=0.0, k_cons=-2.0, n_idx=1.5)
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid(tau_0=50.0, mu_p=10.0, k_cons=-0.5, n_idx=0.8)
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid(tau_0=50.0, mu_p=5.0, k_cons=-5.0, n_idx=1.0)
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid.herschel_bulkley(50.0, -1.0, 1.2)
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid.newtonian(-0.1)
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid.casson(20.0, -0.5)
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid.casson(-20.0, 0.5)


def test_ch01_monotonicity_ceiling_and_shear_rate_guard() -> None:
    fl_pos = erc.UnifiedYieldStressFluid.herschel_bulkley(40.0, 12.0, 1.3)
    assert fl_pos.monotonicity_ceiling_gdot == float("inf")

    fl_lin_pos = erc.UnifiedYieldStressFluid(tau_0=40.0, mu_p=10.0, k_cons=-4.0, n_idx=1.0)
    assert fl_lin_pos.monotonicity_ceiling_gdot == float("inf")
    assert np.isclose(float(fl_lin_pos.shear_rate(70.0)), 5.0, rtol=1e-14)

    # Shear-thinning Modified Bingham (n = 2, c < 0) and general n = 1.6 with K < 0
    for fl in (
        erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, -0.5),
        erc.UnifiedYieldStressFluid(tau_0=80.0, mu_p=24.0, k_cons=-1.5, n_idx=1.6),
    ):
        g_ceil = fl.monotonicity_ceiling_gdot
        expected = (fl.mu_p / (-fl.n_idx * fl.k_cons)) ** (1.0 / (fl.n_idx - 1.0))
        assert np.isclose(g_ceil, expected, rtol=1e-14)
        tau_ceil = float(fl.shear_stress(g_ceil))
        assert np.isclose(float(fl.shear_rate(0.85 * tau_ceil)), float(fl.shear_rate(0.85 * tau_ceil)), rtol=1e-14)
        g_mid = 0.6 * g_ceil
        assert np.isclose(float(fl.shear_rate(float(fl.shear_stress(g_mid)))), g_mid, rtol=1e-12)
        with pytest.raises(ValueError):
            fl.shear_rate(1.01 * tau_ceil)
        with pytest.raises(ValueError):
            fl.shear_rate(-1.01 * tau_ceil)


def test_ch01_signed_parity_and_zero_limit_across_submodels() -> None:
    models = [
        erc.UnifiedYieldStressFluid(tau_0=85.0, mu_p=18.0, k_cons=4.5, n_idx=1.35),
        erc.UnifiedYieldStressFluid.casson(36.0, 4.0),
        erc.UnifiedYieldStressFluid.modified_bingham(70.0, 20.0, -0.25),
    ]
    for fl in models:
        assert fl.shear_stress(0.0) == 0.0
        assert fl.shear_rate(0.0) == 0.0
        assert fl.shear_rate(0.5 * fl.tau_0) == 0.0
        assert fl.shear_rate(-0.5 * fl.tau_0) == 0.0

        tp = float(fl.shear_stress(2.0))
        tm = float(fl.shear_stress(-2.0))
        assert np.isclose(tm, -tp, rtol=1e-14)
        assert np.isclose(float(fl.shear_rate(tp)), 2.0, rtol=1e-12)
        assert np.isclose(float(fl.shear_rate(tm)), -2.0, rtol=1e-12)


def test_ch01_papanastasiou_c_infinity_smoothness_across_small_rates() -> None:
    fl = erc.UnifiedYieldStressFluid.bingham(100.0, 25.0)
    m_reg = 100.0
    assert np.isclose(float(fl.apparent_viscosity_papanastasiou(0.0, m_reg=m_reg)), 10025.0, rtol=1e-15)
    assert np.isclose(
        float(fl.apparent_viscosity_papanastasiou(-2.0, m_reg=m_reg)),
        float(fl.apparent_viscosity_papanastasiou(2.0, m_reg=m_reg)),
        rtol=1e-15,
    )
    assert np.isclose(
        float(fl.shear_stress_papanastasiou(-2.0, m_reg=m_reg)),
        -float(fl.shear_stress_papanastasiou(2.0, m_reg=m_reg)),
        rtol=1e-15,
    )

    # Probe across x = m_reg * gdot = 1e-5 (gdot = 1e-7) to confirm smooth C^inf derivative without Taylor switch kink
    h = 1e-9
    g0 = 1e-7
    eta_m = float(fl.apparent_viscosity_papanastasiou(g0 - h, m_reg=m_reg))
    eta_0 = float(fl.apparent_viscosity_papanastasiou(g0, m_reg=m_reg))
    eta_p = float(fl.apparent_viscosity_papanastasiou(g0 + h, m_reg=m_reg))
    deta_num = (eta_p - eta_m) / (2.0 * h)
    # Exact derivative of tau_0 * (1 - exp(-m*g))/g at small x = m*g is tau_0 * m^2 * (-1/2 + x/3 - x^2/8)
    x0 = m_reg * g0
    deta_exact = fl.tau_0 * (m_reg**2) * (-0.5 + x0 / 3.0 - (x0**2) / 8.0)
    assert np.isclose(eta_0, m_reg * fl.tau_0 * (-np.expm1(-x0) / x0) + fl.mu_p, rtol=1e-15)
    assert np.isclose(deta_num, deta_exact, rtol=1e-5)


def test_ch01_constitutive_unit_scale_invariance() -> None:
    for scale in (1e-16, 1e-6, 1e6):
        fl_pa = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, 0.4)
        fl_sc = erc.UnifiedYieldStressFluid.modified_bingham(100.0 * scale, 30.0 * scale, 0.4 * scale)
        assert fl_sc.model_tag == "mod_bingham"
        tau_pa = float(fl_pa.shear_stress(3.5))
        tau_sc = float(fl_sc.shear_stress(3.5))
        assert np.isclose(tau_sc / scale, tau_pa, rtol=1e-14)
        assert np.isclose(float(fl_sc.shear_rate(tau_sc)), 3.5, rtol=1e-13)


def test_ch01_discriminant_a_and_positive_stress_derivative() -> None:
    fl_mb = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, 0.5)
    assert np.isclose(fl_mb.discriminant_a, 30.0**2 - 4.0 * 0.5 * 100.0, rtol=1e-15)
    fl_hb = erc.UnifiedYieldStressFluid.herschel_bulkley(50.0, 12.0, 1.4)
    assert np.isnan(fl_hb.discriminant_a)

    g0, dg = 2.5, 1e-7
    df_exact = float(fl_hb.shear_stress_derivative_pos(g0))
    df_fd = (float(fl_hb.shear_stress(g0 + dg)) - float(fl_hb.shear_stress(g0 - dg))) / (2.0 * dg)
    assert np.isclose(df_exact, df_fd, rtol=1e-8)


# ============================================================================
# Chapter 02: Thixotropy, Hysteresis & Perzyna EVP
# ============================================================================


def test_ch02_thixotropy_rk4_fourth_order_convergence() -> None:
    params = erc.RousselThixotropyParams(
        tau_0_dyn=25.0,
        a_thix_pa_s=0.75,
        alpha_break=0.08,
        mu_p=6.0,
        lambda_0=2.4,
    )
    gdot_c = 8.0
    t_end = 15.0
    errors = []
    for n_steps in (20, 40, 80):
        t_grid = np.linspace(0.0, t_end, n_steps + 1)
        sim = erc.simulate_roussel_thixotropy(params, t_grid, lambda _t: gdot_c)
        lam_ex = np.asarray(params.exact_constant_rate_lambda(gdot_c, t_grid), dtype=float)
        errors.append(float(np.max(np.abs(sim["lambda"] - lam_ex))))

    assert np.log2(errors[0] / errors[1]) > 3.9
    assert np.log2(errors[1] / errors[2]) > 3.95


def test_ch02_thixotropy_signed_parity_and_unit_scale_invariance() -> None:
    p_pa = erc.RousselThixotropyParams(30.0, 0.6, 0.05, 8.0, lambda_0=1.5)
    t_grid = np.linspace(0.0, 6.0, 61)
    sim_pos = erc.simulate_roussel_thixotropy(p_pa, t_grid, lambda _t: 4.0)
    sim_neg = erc.simulate_roussel_thixotropy(p_pa, t_grid, lambda _t: -4.0)
    sim_zero = erc.simulate_roussel_thixotropy(p_pa, t_grid, lambda _t: 0.0)

    assert np.allclose(sim_neg["lambda"], sim_pos["lambda"], rtol=1e-14)
    assert np.allclose(sim_neg["tau_pa"], -sim_pos["tau_pa"], rtol=1e-14)
    assert np.all(sim_zero["tau_pa"] == 0.0)

    scale = 1e-6
    p_mpa = erc.RousselThixotropyParams(30.0 * scale, 0.6 * scale, 0.05, 8.0 * scale, lambda_0=1.5)
    sim_mpa = erc.simulate_roussel_thixotropy(p_mpa, t_grid, lambda _t: 4.0)
    assert np.allclose(sim_mpa["lambda"], sim_pos["lambda"], rtol=1e-14)
    assert np.allclose(sim_mpa["tau_pa"] / scale, sim_pos["tau_pa"], rtol=1e-14)


def test_ch02_common_abscissa_hysteresis_area_and_duplicate_endpoints() -> None:
    g_base = np.linspace(1.0, 5.0, 41)
    tau_up = 2.0 * (g_base**2) + 10.0
    tau_dn = 1.0 * (g_base**2) + 10.0
    # Exact integral of g^2 from 1 to 5 is (125 - 1)/3 = 124/3
    area_clean = erc.common_abscissa_hysteresis_area(g_base, tau_up, g_base[::-1], tau_dn[::-1], n_eval=800)
    assert np.isclose(area_clean, 124.0 / 3.0, rtol=1e-4)

    # Duplicate endpoint abscissae (constant-rate holds at g_min and g_max) must not crash CubicSpline
    g_up_dup = np.concatenate([[1.0, 1.0], g_base, [5.0, 5.0]])
    t_up_dup = np.concatenate([[tau_up[0], tau_up[0]], tau_up, [tau_up[-1], tau_up[-1]]])
    g_dn_dup = np.concatenate([[5.0, 5.0], g_base[::-1], [1.0, 1.0]])
    t_dn_dup = np.concatenate([[tau_dn[-1], tau_dn[-1]], tau_dn[::-1], [tau_dn[0], tau_dn[0]]])
    area_dup = erc.common_abscissa_hysteresis_area(g_up_dup, t_up_dup, g_dn_dup, t_dn_dup, n_eval=800)
    assert np.isclose(area_dup, 124.0 / 3.0, rtol=1e-4)

    with pytest.raises(ValueError):
        erc.common_abscissa_hysteresis_area(np.array([1.0, 2.0]), np.array([5.0, 6.0]), np.array([3.0, 4.0]), np.array([7.0, 8.0]))


def test_ch02_stepped_vs_ramp_protocol_and_unbounded_hydration_inf() -> None:
    params = erc.RousselThixotropyParams(25.0, 0.75, 0.08, 6.0, lambda_0=2.0, k_hyd_1_s=0.0)
    comp = erc.simulate_stepped_vs_ramp_protocol(params, np.linspace(1.0, 20.0, 8), step_hold_s=45.0, pre_shear_s=45.0)
    assert float(comp["loop_area_pa_s"]) > 0.0  # type: ignore[arg-type]
    rel_ss = np.linalg.norm(comp["step_tau_measured_pa"] - comp["true_steady_tau_pa"]) / np.linalg.norm(  # type: ignore[operator]
        comp["true_steady_tau_pa"]  # type: ignore[arg-type]
    )
    assert float(rel_ss) < 2e-2

    # Hydration exceeding breakdown at low shear rate has no finite steady state -> np.inf
    p_hyd = erc.RousselThixotropyParams(25.0, 0.75, 0.05, 6.0, lambda_0=1.0, k_hyd_1_s=0.15)
    comp_hyd = erc.simulate_stepped_vs_ramp_protocol(p_hyd, np.array([1.0, 2.0, 5.0]), step_hold_s=5.0, pre_shear_s=5.0)
    ss_hyd = np.asarray(comp_hyd["true_steady_tau_pa"], dtype=float)
    # Levels sorted descending: [5.0, 2.0, 1.0]; at 5.0, alpha*g = 0.25 > 0.15 (finite); at 2.0 & 1.0, <= 0.15 (inf)
    assert np.isfinite(ss_hyd[0])
    assert np.isinf(ss_hyd[1]) and np.isinf(ss_hyd[2])


def test_ch02_perzyna_evp_step_response_parity_and_scale_invariance() -> None:
    tau_0, mu_p, g_mod = 120.0, 15.0, 2400.0
    t_grid = np.linspace(0.0, 0.25, 101)
    tau_pos = erc.perzyna_evp_step_response(tau_0, mu_p, g_mod, 2.0, t_grid)
    tau_neg = erc.perzyna_evp_step_response(tau_0, mu_p, g_mod, -2.0, t_grid)
    tau_zero = erc.perzyna_evp_step_response(tau_0, mu_p, g_mod, 0.0, t_grid)

    assert np.all(tau_zero == 0.0)
    assert np.allclose(tau_neg, -tau_pos, rtol=1e-15)
    t_yield = tau_0 / (g_mod * 2.0)  # 0.025 s
    pre_mask = t_grid <= t_yield
    assert np.allclose(tau_pos[pre_mask], g_mod * 2.0 * t_grid[pre_mask], rtol=1e-14)
    assert np.isclose(tau_pos[-1], tau_0 + mu_p * 2.0, rtol=1e-8)

    scale = 1e-6
    tau_mpa = erc.perzyna_evp_step_response(tau_0 * scale, mu_p * scale, g_mod * scale, 2.0, t_grid)
    assert np.allclose(tau_mpa / scale, tau_pos, rtol=1e-14)


def test_ch02_thixotropy_balanced_decay_linear_growth_and_validation() -> None:
    # When alpha_break * |gdot| == k_hyd_1_s, net decay vanishes and lambda grows linearly at floc_rate_1_s
    p_bal = erc.RousselThixotropyParams(20.0, 0.50, 0.04, 5.0, lambda_0=1.2, k_hyd_1_s=0.10)
    t_arr = np.linspace(0.0, 10.0, 51)
    lam_ex = np.asarray(p_bal.exact_constant_rate_lambda(2.5, t_arr), dtype=float)
    assert np.allclose(lam_ex, 1.2 + (0.50 / 20.0) * t_arr, rtol=1e-14)

    with pytest.raises(ValueError):
        erc.RousselThixotropyParams(0.0, 0.5, 0.04, 5.0)
    with pytest.raises(ValueError):
        erc.perzyna_evp_step_response(50.0, 0.0, 1000.0, 1.0, t_arr)


# ============================================================================
# Chapter 03: Forward & Inverse Coaxial-Cylinder Couette Mechanics
# ============================================================================


def test_ch03_reiner_riwlin_casson_and_critical_plug_speed() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    fl_b = erc.UnifiedYieldStressFluid.bingham(90.0, 28.0)
    fl_c = erc.UnifiedYieldStressFluid.casson(64.0, 9.0)

    # Critical plug speed marks transition between partial plug and full-gap shear
    n_plug_b = erc.critical_plug_speed_rps(fl_b, geom)
    t_crit_b = 2.0 * np.pi * geom.h_eff_m * (geom.r_outer_m**2) * fl_b.tau_0
    assert np.isclose(erc.couette_torque_for_speed(fl_b, geom, n_plug_b), t_crit_b, rtol=1e-12)

    for t_nm in (-3.2, -1.1, 0.0, 1.1, 3.2):
        assert np.isclose(
            erc.couette_speed_reiner_riwlin(90.0, 28.0, geom, t_nm, allow_plug=True),
            erc.couette_speed_rps(fl_b, geom, t_nm, allow_plug=True),
            rtol=1e-13,
            atol=1e-15,
        )
        assert np.isclose(
            erc.couette_speed_casson(64.0, 9.0, geom, t_nm, allow_plug=True),
            erc.couette_speed_rps(fl_c, geom, t_nm, allow_plug=True),
            rtol=1e-12,
            atol=1e-15,
        )

    with pytest.raises(ValueError):
        erc.couette_speed_reiner_riwlin(90.0, 28.0, geom, 0.8 * t_crit_b, allow_plug=False)
    with pytest.raises(ValueError):
        erc.couette_speed_casson(64.0, 9.0, geom, 0.8 * 2.0 * np.pi * geom.h_eff_m * (geom.r_outer_m**2) * 64.0, allow_plug=False)


def test_ch03_robertson_stiff_and_parabolic_closed_forms() -> None:
    geom = erc.CouetteGeometry.icar_vane()
    # At n = 1, Robertson-Stiff tau = A * (gdot + C) reduces identically to Bingham(tau_0 = A*C, mu_p = A)
    a_rs, c_rs = 25.0, 3.2
    for t_nm in (-2.5, 0.0, 1.2, 4.0):
        n_rs = erc.couette_speed_robertson_stiff(a_rs, c_rs, 1.0, geom, t_nm, allow_plug=True)
        n_rr = erc.couette_speed_reiner_riwlin(a_rs * c_rs, a_rs, geom, t_nm, allow_plug=True)
        assert np.isclose(n_rs, n_rr, rtol=1e-13, atol=1e-15)

    # At c_p = 0, Parabolic gdot = a_p + b_p * tau reduces identically to Bingham(tau_0 = -a_p/b_p, mu_p = 1/b_p)
    tau_0, mu_p = 75.0, 20.0
    a_p, b_p = -tau_0 / mu_p, 1.0 / mu_p
    for t_nm in (-3.0, 0.0, 1.0, 3.0):
        n_par = erc.couette_speed_parabolic(a_p, b_p, 0.0, geom, t_nm, allow_plug=True)
        n_rr = erc.couette_speed_reiner_riwlin(tau_0, mu_p, geom, t_nm, allow_plug=True)
        assert np.isclose(n_par, n_rr, rtol=1e-13, atol=1e-15)

    # Scale invariance of Parabolic model under tau -> S * tau (a_p -> a_p, b_p -> b_p/S, c_p -> c_p/S^2, T -> S*T)
    c_p = 2e-4
    scale = 1e6
    n_pa = erc.couette_speed_parabolic(a_p, b_p, c_p, geom, 2.8)
    n_sc = erc.couette_speed_parabolic(a_p, b_p / scale, c_p / (scale**2), geom, 2.8 * scale)
    assert np.isclose(n_sc, n_pa, rtol=1e-13)


def test_ch03_modified_bingham_all_discriminant_branches() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    for tau0, mu_p, c_q in (
        (100.0, 30.0, 0.30),   # A > 0
        (100.0, 20.0, 1.00),   # A = 0
        (100.0, 30.0, 4.00),   # A < 0
        (100.0, 30.0, -0.25),  # A > 0, shear-thinning
    ):
        fl = erc.UnifiedYieldStressFluid.modified_bingham(tau0, mu_p, c_q)
        for t_nm in (-3.40, 0.0, 1.25, 5.20):
            n_q = erc.couette_speed_rps(fl, geom, t_nm, allow_plug=True)
            n_c = erc.couette_speed_modified_bingham_closed_form(tau0, mu_p, c_q, geom, t_nm, allow_plug=True)
            assert np.isclose(n_q, n_c, rtol=1e-13, atol=1e-15)


def test_ch03_fractional_n_gt_1_partial_plug_quadrature_machine_accuracy() -> None:
    geom = erc.CouetteGeometry.icar_vane()
    # Partial-plug torque: tau_2 < tau_0 < tau_1 with fractional n > 1 (n = 1.37 and n = 1.73)
    for n_idx in (0.55, 1.37, 1.73):
        fl = erc.UnifiedYieldStressFluid.herschel_bulkley(95.0, 22.0, n_idx)
        t_in = 2.0 * np.pi * geom.h_eff_m * (geom.r_inner_m**2) * fl.tau_0
        t_out = 2.0 * np.pi * geom.h_eff_m * (geom.r_outer_m**2) * fl.tau_0
        t_partial = 0.5 * (t_in + t_out)
        n_solver = erc.couette_speed_rps(fl, geom, t_partial, allow_plug=True)

        # Independent closed-form partial-plug radial integral int_{R_1}^{R_p} (1/r) * ((tau(r) - tau_0)/K)^(1/n) dr
        r_p = np.sqrt(t_partial / (2.0 * np.pi * geom.h_eff_m * fl.tau_0))
        x_gl, w_gl = np.polynomial.legendre.leggauss(256)
        u_gl = 0.5 * (x_gl + 1.0)
        wu_gl = 0.5 * w_gl
        # Power map s = R_p - (R_p - R_1) * u^4 near r = R_p to eliminate (R_p - r)^(1/n) singularity
        dr_tot = r_p - geom.r_inner_m
        r_nodes = r_p - dr_tot * (u_gl**4)
        jac_r = dr_tot * 4.0 * (u_gl**3)
        tau_r = t_partial / (2.0 * np.pi * geom.h_eff_m * (r_nodes**2))
        gd_r = np.power(np.maximum(tau_r - fl.tau_0, 0.0) / fl.k_cons, 1.0 / n_idx)
        n_ref = float(np.sum(wu_gl * (gd_r / r_nodes) * jac_r)) / (2.0 * np.pi)
        assert np.isclose(n_solver, n_ref, rtol=1e-14)


def test_ch03_couette_torque_for_speed_ceiling_safety_and_scale_invariance() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    fl_thin = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, -0.45)
    area_in = 2.0 * np.pi * geom.h_eff_m * (geom.r_inner_m**2)
    t_max = area_in * float(fl_thin.shear_stress(fl_thin.monotonicity_ceiling_gdot))
    n_max = erc.couette_speed_rps(fl_thin, geom, t_max, allow_plug=True)

    # Speeds up to 0.98 * n_max must converge cleanly without bracket overshoot
    for frac in (-0.98, -0.35, 0.0, 0.35, 0.98):
        n_req = frac * n_max
        t_sol = erc.couette_torque_for_speed(fl_thin, geom, n_req)
        assert np.isclose(erc.couette_speed_rps(fl_thin, geom, t_sol), n_req, rtol=1e-12, atol=1e-15)

    with pytest.raises(ValueError):
        erc.couette_torque_for_speed(fl_thin, geom, 1.05 * n_max)

    for scale in (1e-6, 1e6):
        fl_sc = erc.UnifiedYieldStressFluid.modified_bingham(100.0 * scale, 30.0 * scale, -0.45 * scale)
        t_pa = erc.couette_torque_for_speed(fl_thin, geom, 0.7 * n_max)
        t_sc = erc.couette_torque_for_speed(fl_sc, geom, 0.7 * n_max)
        assert np.isclose(t_sc / scale, t_pa, rtol=1e-13)


def test_ch03_heirman_approx_and_high_speed_intercept_g_inf() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    t_pos = float(erc.couette_torque_heirman_approx(80.0, 25.0, 1.35, geom, 2.0))
    t_neg = float(erc.couette_torque_heirman_approx(80.0, 25.0, 1.35, geom, -2.0))
    assert np.isclose(t_neg, -t_pos, rtol=1e-15)

    for n_val in (0.55, 1.0, 1.65):
        fl_as = erc.UnifiedYieldStressFluid.herschel_bulkley(80.0, 25.0, n_val)
        n_hi = 60.0
        t_hi = erc.couette_torque_for_speed(fl_as, geom, n_hi)
        h_part = float(erc.couette_torque_heirman_approx(0.0, 25.0, n_val, geom, n_hi))
        g_inf = erc.couette_high_speed_intercept_g_inf(80.0, n_val, geom)
        assert np.isclose(t_hi - h_part, g_inf, rtol=2e-3)


def test_ch03_couette_geometry_presets_and_validation() -> None:
    for g_preset in (
        erc.CouetteGeometry.contec_visco5(effective_height_factor=1.08),
        erc.CouetteGeometry.icar_vane(),
        erc.CouetteGeometry.fann35_r1b1(),
        erc.CouetteGeometry.anton_paar_cc27(),
    ):
        assert 0.0 < g_preset.kappa < 1.0
        assert g_preset.gap_m > 0.0
        assert g_preset.h_eff_m > 0.0

    with pytest.raises(ValueError):
        erc.CouetteGeometry(0.15, 0.10, 0.12)
    with pytest.raises(ValueError):
        erc.CouetteGeometry(0.10, 0.15, 0.0)


def test_ch03_couette_angular_velocity_single_subyield_and_plug_guard() -> None:
    fl = erc.UnifiedYieldStressFluid.bingham(100.0, 20.0)
    assert erc.couette_angular_velocity_single(fl, 0.10, 0.14, 0.12, 0.0) == 0.0
    assert erc.couette_angular_velocity_single(fl, 0.10, 0.14, 0.12, 0.20) == 0.0
    with pytest.raises(ValueError):
        erc.couette_angular_velocity_single(fl, 0.10, 0.14, 0.12, 1.00, allow_plug=False)


# ============================================================================
# Chapter 04: Partial-Plug Viscometry, Tikhonov Inversion & Uncertainty
# ============================================================================


def test_ch04_convert_heirman_2009_with_ci_and_full_table3() -> None:
    # Heirman et al. (2009) Tattersall Mk-II / ConTec-like geometry: R1 = 0.085 m, R2 = 0.145 m, h = 0.212 m?
    # Verify exact algebraic round-trip between couette_torque_heirman_approx and convert_heirman_2009_with_ci
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    t0_true, k_true, n_true = 120.0, 38.0, 1.34
    g_hb = float(erc.couette_torque_heirman_approx(t0_true, 0.0, n_true, geom, 0.0))
    h_hb = float(erc.couette_torque_heirman_approx(0.0, k_true, n_true, geom, 1.0))
    conv = erc.convert_heirman_2009_with_ci(geom, g_hb, h_hb, n_true, delta_g=0.08, delta_h=0.22, delta_j=0.03)
    assert np.isclose(conv["tau_0_pa"], t0_true, rtol=1e-13)
    assert np.isclose(conv["k_pa_sn"], k_true, rtol=1e-13)
    assert np.isclose(conv["n_idx"], n_true, rtol=1e-15)
    assert conv["ci95_tau_0_pa"] > 0.0 and conv["ci95_k_pa_sn"] > 0.0 and conv["ci95_n_idx"] == 0.03

    assert len(erc.HEIRMAN_2009_SCC_TABLE3) == 31
    # Verify Table 3 (G_HB, H_HB, J) -> (tau_0, K, n) conversion up to 2-decimal-place G_HB table rounding
    factor_g = (1.0 / geom.r_inner_m**2 - 1.0 / geom.r_outer_m**2) / (
        4.0 * np.pi * geom.h_eff_m * np.log(geom.r_outer_m / geom.r_inner_m)
    )
    for row in erc.HEIRMAN_2009_SCC_TABLE3:
        assert abs(row[4] * factor_g - row[10]) <= 0.006 * factor_g + 0.5
        assert row[6] == row[12]


def test_ch04_fit_couette_parametric_exact_skadsem_and_scale_invariance() -> None:
    geom_fann = erc.CouetteGeometry.fann35_r1b1()
    for name, tol_t0 in (("WBM", 0.06), ("Spacer", 0.12), ("CementSlurry", 0.15)):
        entry = erc.SKADSEM_2019_FANN35_TABLE1[name]
        rps = np.asarray(entry["rpm"], dtype=float) / 60.0
        torques = 0.5107 * np.asarray(entry["dial_deg"], dtype=float) * (
            2.0 * np.pi * geom_fann.h_eff_m * geom_fann.r_inner_m**2
        )
        fit = erc.fit_couette_parametric_exact(geom_fann, rps, torques, model="hb")
        fl_fit: erc.UnifiedYieldStressFluid = fit["fluid"]  # type: ignore[assignment]
        t0_ref, k_ref, n_ref = entry["paper_hb"]  # type: ignore[misc]
        assert abs(fl_fit.tau_0 - t0_ref) < tol_t0
        assert abs(fl_fit.k_cons - k_ref) < 0.06
        assert abs(fl_fit.n_idx - n_ref) < 0.03

    # 10^{+/-6} unit-scale invariance across all 3 parametric models
    geom_c = erc.CouetteGeometry.contec_visco5()
    n_obs = np.linspace(0.08, 0.90, 9)
    for model_name, fl_gen in (
        ("bingham", erc.UnifiedYieldStressFluid.bingham(85.0, 32.0)),
        ("hb", erc.UnifiedYieldStressFluid.herschel_bulkley(65.0, 22.0, 1.28)),
        ("mod_bingham", erc.UnifiedYieldStressFluid.modified_bingham(70.0, 24.0, 0.85)),
    ):
        t_pa = np.array([erc.couette_torque_for_speed(fl_gen, geom_c, float(nv)) for nv in n_obs])
        fit_pa = erc.fit_couette_parametric_exact(geom_c, n_obs, t_pa, model=model_name)
        fl_1: erc.UnifiedYieldStressFluid = fit_pa["fluid"]  # type: ignore[assignment]
        for scale in (1e-6, 1e6):
            fit_sc = erc.fit_couette_parametric_exact(geom_c, n_obs, t_pa * scale, model=model_name)
            fl_s: erc.UnifiedYieldStressFluid = fit_sc["fluid"]  # type: ignore[assignment]
            assert np.isclose(fl_s.tau_0 / scale, fl_1.tau_0, rtol=1e-7)
            assert np.isclose(fl_s.mu_p / scale, fl_1.mu_p, rtol=1e-7, atol=1e-12)
            assert np.isclose(fl_s.k_cons / scale, fl_1.k_cons, rtol=1e-7, atol=1e-12)
            assert np.isclose(fl_s.n_idx, fl_1.n_idx, rtol=1e-7)


def test_ch04_fit_heirman_decoupled_hb_and_scale_invariance() -> None:
    geom = erc.CouetteGeometry.contec_visco5()
    n_obs = np.linspace(0.15, 1.10, 10)
    t_obs = np.asarray(erc.couette_torque_heirman_approx(90.0, 26.0, 1.32, geom, n_obs), dtype=float)

    fit_pa = erc.fit_heirman_decoupled_hb(geom, n_obs, t_obs)
    fl_pa: erc.UnifiedYieldStressFluid = fit_pa["fluid"]  # type: ignore[assignment]
    assert np.isclose(fl_pa.tau_0, 90.0, rtol=1e-8)
    assert np.isclose(fl_pa.k_cons, 26.0, rtol=1e-8)
    assert np.isclose(fl_pa.n_idx, 1.32, rtol=1e-8)

    for scale in (1e-6, 1e6):
        fit_sc = erc.fit_heirman_decoupled_hb(geom, n_obs, t_obs * scale)
        fl_sc: erc.UnifiedYieldStressFluid = fit_sc["fluid"]  # type: ignore[assignment]
        assert np.isclose(fl_sc.tau_0 / scale, fl_pa.tau_0, rtol=1e-8)
        assert np.isclose(fl_sc.k_cons / scale, fl_pa.k_cons, rtol=1e-8)
        assert np.isclose(fl_sc.n_idx, fl_pa.n_idx, rtol=1e-8)


def test_ch04_fit_parabolic_plug_pruned_and_scale_invariance() -> None:
    geom = erc.CouetteGeometry.icar_vane()
    # Generate exact parabolic Couette points including 2 partial-plug low-torque points
    a_true, b_true, c_true = -3.0, 0.04, 1.5e-4
    disc = b_true**2 - 4.0 * a_true * c_true
    tau0_true = (-2.0 * a_true) / (b_true + np.sqrt(disc))
    t_crit = 2.0 * np.pi * geom.h_eff_m * (geom.r_outer_m**2) * tau0_true
    t_obs = np.array([0.55 * t_crit, 0.80 * t_crit, 1.15 * t_crit, 1.50 * t_crit, 1.90 * t_crit, 2.40 * t_crit])
    n_obs = np.array([erc.couette_speed_parabolic(a_true, b_true, c_true, geom, float(tv)) for tv in t_obs])

    fit_pruned = erc.fit_parabolic_plug_pruned(geom, n_obs, t_obs, prune_plug=True)
    assert int(fit_pruned["n_points_removed"]) == 2
    assert np.isclose(float(fit_pruned["tau_0_parabolic_pa"]), tau0_true, rtol=1e-10)

    for scale in (1e-6, 1e6):
        fit_sc = erc.fit_parabolic_plug_pruned(geom, n_obs, t_obs * scale, prune_plug=True)
        assert int(fit_sc["n_points_removed"]) == 2
        assert np.isclose(float(fit_sc["tau_0_parabolic_pa"]) / scale, tau0_true, rtol=1e-10)


def test_ch04_skadsem_bob_wall_shear_rates_identities() -> None:
    geom = erc.CouetteGeometry.fann35_r1b1()
    res_newt = erc.skadsem_bob_wall_shear_rates(erc.UnifiedYieldStressFluid.newtonian(1.5), geom, 100.0)
    assert np.isclose(float(res_newt["gdot_exact_hb_1_s"]), float(res_newt["gdot_newtonian_1_s"]), rtol=1e-11)

    res_pl = erc.skadsem_bob_wall_shear_rates(erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 1.2, 0.65), geom, np.array([60.0, 300.0]))
    assert np.allclose(res_pl["gdot_exact_hb_1_s"], res_pl["gdot_power_law_1_s"], rtol=1e-11)

    # Yield stress localizes shear near inner bob, elevating bob shear rate above power-law approximation
    res_hb = erc.skadsem_bob_wall_shear_rates(erc.UnifiedYieldStressFluid.herschel_bulkley(5.0, 0.8, 0.60), geom, 30.0)
    assert float(res_hb["gdot_exact_hb_1_s"]) > float(res_hb["gdot_power_law_1_s"])


def test_ch04_tikhonov_nonparametric_monotonicity_validation_and_scale_invariance() -> None:
    geom_c = erc.CouetteGeometry.contec_visco5()
    fl_true = erc.UnifiedYieldStressFluid.herschel_bulkley(55.0, 18.0, 1.30)
    n_data = np.linspace(0.12, 0.85, 14)
    t_data = np.array([erc.couette_torque_for_speed(fl_true, geom_c, float(nv)) for nv in n_data])

    tik = erc.tikhonov_couette_nonparametric(geom_c, n_data, t_data, reg_lambda=2e-3, n_tau_nodes=65)
    tau_eval = np.asarray(tik["tau_pa"], dtype=float)
    gd_rec = np.asarray(tik["gdot_1_s"], dtype=float)
    assert np.all(gd_rec >= 0.0)
    assert np.all(np.diff(gd_rec) >= -1e-15)

    interior = (tau_eval >= 1.25 * tau_eval[0]) & (tau_eval <= 0.85 * tau_eval[-1])
    gd_true = np.asarray(fl_true.shear_rate(tau_eval[interior]), dtype=float)
    assert float(np.linalg.norm(gd_rec[interior] - gd_true) / np.linalg.norm(gd_true)) < 0.04

    # Monotonicity holds strictly even under oscillatory noisy speed observations
    rng = np.random.default_rng(42)
    n_noisy = np.maximum(n_data * (1.0 + 0.05 * rng.standard_normal(len(n_data))), 0.01)
    tik_noisy = erc.tikhonov_couette_nonparametric(geom_c, n_noisy, t_data, reg_lambda=5e-3, n_tau_nodes=65)
    assert np.all(np.diff(np.asarray(tik_noisy["gdot_1_s"], dtype=float)) >= -1e-15)

    # 10^{+/-6} unit-scale invariance
    tik_mpa = erc.tikhonov_couette_nonparametric(geom_c, n_data, t_data * 1e-6, reg_lambda=2e-3, n_tau_nodes=65)
    assert np.allclose(np.asarray(tik_mpa["tau_pa"], dtype=float) / 1e-6, tau_eval, rtol=1e-12)
    assert np.allclose(np.asarray(tik_mpa["gdot_1_s"], dtype=float), gd_rec, rtol=1e-12)

    with pytest.raises(ValueError):
        erc.tikhonov_couette_nonparametric(geom_c, n_data, -t_data)
    with pytest.raises(ValueError):
        erc.tikhonov_couette_nonparametric(geom_c, -n_data, t_data)


# ============================================================================
# Chapter 05: Vanes, Anti-Slip Ribs & Two-Fluid Couette Tribometry
# ============================================================================


def test_ch05_twofluid_couette_superposition_parity_ceiling_and_scale_invariance() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    r1, r2 = geom.r_inner_m, geom.r_outer_m
    bulk = erc.UnifiedYieldStressFluid.modified_bingham(115.0, 35.0, -0.40)
    ll = erc.UnifiedYieldStressFluid.herschel_bulkley(16.0, 3.0, 1.10)
    cfg = erc.TwoFluidCouetteConfig(bulk=bulk, ll=ll, geom=geom, ll_thickness_m=0.002)

    t_val = 2.8
    om_2f = 2.0 * np.pi * erc.two_fluid_couette_speed_rps(cfg, t_val)
    om_super = (
        erc.couette_angular_velocity_single(ll, r1, r2, geom.h_eff_m, t_val)
        - erc.couette_angular_velocity_single(ll, cfg.r_interface_m, r2, geom.h_eff_m, t_val)
        + erc.couette_angular_velocity_single(bulk, cfg.r_interface_m, r2, geom.h_eff_m, t_val)
    )
    assert np.isclose(om_2f, om_super, rtol=1e-13)

    # Signed parity and monotonicity-ceiling safety
    t_ceil_bulk = 2.0 * np.pi * geom.h_eff_m * (cfg.r_interface_m**2) * float(
        bulk.shear_stress(bulk.monotonicity_ceiling_gdot)
    )
    n_max = erc.two_fluid_couette_speed_rps(cfg, t_ceil_bulk)
    t_pos = erc.two_fluid_couette_torque_for_speed(cfg, 0.75 * n_max)
    t_neg = erc.two_fluid_couette_torque_for_speed(cfg, -0.75 * n_max)
    assert erc.two_fluid_couette_torque_for_speed(cfg, 0.0) == 0.0
    assert np.isclose(t_neg, -t_pos, rtol=1e-13)
    with pytest.raises(ValueError):
        erc.two_fluid_couette_torque_for_speed(cfg, 1.05 * n_max)

    # 10^{+/-6} unit-scale invariance
    scale = 1e-6
    cfg_sc = erc.TwoFluidCouetteConfig(
        bulk=erc.UnifiedYieldStressFluid.modified_bingham(115.0 * scale, 35.0 * scale, -0.40 * scale),
        ll=erc.UnifiedYieldStressFluid.herschel_bulkley(16.0 * scale, 3.0 * scale, 1.10),
        geom=geom,
        ll_thickness_m=0.002,
    )
    assert np.isclose(erc.two_fluid_couette_torque_for_speed(cfg_sc, 0.75 * n_max) / scale, t_pos, rtol=1e-12)


def test_ch05_estimate_twofluid_couette_ll_and_scale_invariance() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    bulk = erc.UnifiedYieldStressFluid.herschel_bulkley(110.0, 32.0, 1.15)
    ll_true = erc.UnifiedYieldStressFluid.herschel_bulkley(18.0, 3.2, 1.08)
    cfg = erc.TwoFluidCouetteConfig(bulk=bulk, ll=ll_true, geom=geom, ll_thickness_m=0.002)

    n_obs = np.linspace(0.10, 0.90, 9)
    t_obs = np.array([erc.two_fluid_couette_torque_for_speed(cfg, float(nv)) for nv in n_obs])

    est_pa = erc.estimate_twofluid_couette_ll(bulk, geom, 0.002, n_obs, t_obs, n_ll_fixed=1.08)
    ll_pa: erc.UnifiedYieldStressFluid = est_pa["ll_fluid"]  # type: ignore[assignment]
    assert np.isclose(ll_pa.tau_0, 18.0, rtol=1e-5)
    assert np.isclose(ll_pa.k_cons, 3.2, rtol=1e-5)

    for scale in (1e-6, 1e6):
        bulk_sc = erc.UnifiedYieldStressFluid.herschel_bulkley(110.0 * scale, 32.0 * scale, 1.15)
        est_sc = erc.estimate_twofluid_couette_ll(bulk_sc, geom, 0.002, n_obs, t_obs * scale, n_ll_fixed=1.08)
        ll_sc: erc.UnifiedYieldStressFluid = est_sc["ll_fluid"]  # type: ignore[assignment]
        assert np.isclose(ll_sc.tau_0 / scale, ll_pa.tau_0, rtol=1e-7)
        assert np.isclose(ll_sc.k_cons / scale, ll_pa.k_cons, rtol=1e-7)


def test_ch05_2d_polar_ribbed_couette_grid_convergence() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    fl_newt = erc.UnifiedYieldStressFluid.newtonian(65.0)
    speed_rps = 0.45
    omega_out = 2.0 * np.pi * speed_rps
    r1, r2 = geom.r_inner_m, geom.r_outer_m
    t_exact = 4.0 * np.pi * geom.h_eff_m * 65.0 * omega_out / (1.0 / r1**2 - 1.0 / r2**2)

    errs_w = []
    errs_t = []
    for nr in (17, 33, 65):
        sol = erc.solve_2d_polar_ribbed_couette(geom, fl_newt, speed_rps=speed_rps, rib_height_m=0.0, nr=nr, ntheta=16)
        assert bool(sol["converged"])
        assert not np.any(np.asarray(sol["is_rib"], dtype=bool))
        r_g = np.asarray(sol["r_m"], dtype=float)
        w_1d_ex = omega_out * (1.0 / r1**2 - 1.0 / r_g**2) / (1.0 / r1**2 - 1.0 / r2**2)
        w_mid = np.asarray(sol["omega_rad_s"], dtype=float)[:, 0]
        errs_w.append(float(np.linalg.norm(w_mid - w_1d_ex) / np.linalg.norm(w_1d_ex)))
        errs_t.append(abs(float(sol["torque_nm"]) - t_exact) / t_exact)

    assert np.log2(errs_w[0] / errs_w[1]) > 1.9
    assert np.log2(errs_w[1] / errs_w[2]) > 1.95
    assert np.log2(errs_t[0] / errs_t[1]) > 1.85
    assert errs_t[2] < 1.5e-3


def test_ch05_2d_polar_ribbed_couette_zero_arc_mask_parity_and_wang_table() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    fl_b = erc.UnifiedYieldStressFluid.bingham(80.0, 45.0)

    # Zero rib_arc_fraction with positive rib_height_m must produce all-False is_rib (no stray 1-node ray)
    sol_zero_arc = erc.solve_2d_polar_ribbed_couette(
        geom, fl_b, speed_rps=0.45, rib_height_m=0.010, rib_arc_fraction=0.0, nr=21, ntheta=16
    )
    assert not np.any(np.asarray(sol_zero_arc["is_rib"], dtype=bool))
    assert bool(sol_zero_arc["converged"])

    # Ribbed sector: solid interior nodes have zero gdot, rib tip localizes shear, and signed parity holds
    sol_pos = erc.solve_2d_polar_ribbed_couette(
        geom, fl_b, speed_rps=0.45, n_ribs_inner=10, rib_height_m=0.012, rib_arc_fraction=0.25, nr=33, ntheta=24
    )
    sol_neg = erc.solve_2d_polar_ribbed_couette(
        geom, fl_b, speed_rps=-0.45, n_ribs_inner=10, rib_height_m=0.012, rib_arc_fraction=0.25, nr=33, ntheta=24
    )
    assert bool(sol_pos["converged"]) and bool(sol_neg["converged"])
    assert np.isclose(float(sol_neg["torque_nm"]), -float(sol_pos["torque_nm"]), rtol=1e-12)

    is_rib = np.asarray(sol_pos["is_rib"], dtype=bool)
    gd_2d = np.asarray(sol_pos["gdot_1_s"], dtype=float)
    # Strictly interior solid rib node at (i=1, j=ntheta//2) must be flagged as rib and have zero shear rate
    assert bool(is_rib[1, 12])
    assert gd_2d[1, 12] == 0.0
    r_rib = np.asarray(sol_pos["r_m"], dtype=float)
    tip_idx = int(np.argmin(np.abs(r_rib - geom.r_inner_m)))
    assert float(np.max(gd_2d[tip_idx, :])) > 1.8 * float(np.min(gd_2d[tip_idx, :]))

    assert len(erc.WANG_2023_CONTEC_TABLE2_3) == 9
    assert all(float(row["tau_0"]) > 0.0 for row in erc.WANG_2023_CONTEC_TABLE2_3)


def test_ch05_twofluid_zero_thickness_limit_and_config_validation() -> None:
    geom = erc.CouetteGeometry.contec_visco5()
    bulk = erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 25.0, 1.22)
    ll = erc.UnifiedYieldStressFluid.bingham(12.0, 2.0)
    cfg_zero = erc.TwoFluidCouetteConfig(bulk=bulk, ll=ll, geom=geom, ll_thickness_m=0.0)

    assert np.isclose(
        erc.two_fluid_couette_torque_for_speed(cfg_zero, 0.55),
        erc.couette_torque_for_speed(bulk, geom, 0.55),
        rtol=1e-13,
    )
    with pytest.raises(ValueError):
        erc.TwoFluidCouetteConfig(bulk=bulk, ll=ll, geom=geom, ll_thickness_m=geom.gap_m)


def test_lazy_plotting_helpers_and_palette() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    assert isinstance(erc.PALETTE, dict)
    assert {"navy", "green", "orange", "slate"}.issubset(erc.PALETTE.keys())
    erc.set_plot_style()
    fig, ax = plt.subplots(figsize=(3.2, 2.4))
    ax.loglog([1.0, 10.0], [1.0, 100.0], color=erc.PALETTE["navy"])
    erc.panel_label(ax, "(a)")
    erc.slope_triangle(ax, x0=2.0, y0=4.0, order=2.0, decade_span=0.3)
    assert len(ax.texts) >= 2
    plt.close(fig)
