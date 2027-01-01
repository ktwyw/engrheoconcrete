"""Atomic physical-admissibility, convergence, and Tier 1-3 checks for Part I (Ch 01-05)."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest

import engrheoconcrete as erc


def test_minimal_import_does_not_eagerly_load_matplotlib() -> None:
    code = (
        "import sys, engrheoconcrete as erc; "
        "assert 'matplotlib' not in sys.modules; "
        "fl = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, 0.3); "
        "assert abs(fl.shear_stress(2.0) - 161.2) < 1e-12"
    )
    env_cmd = [sys.executable, "-c", code]
    src_dir = Path(__file__).resolve().parents[1] / "src"
    res = subprocess.run(
        env_cmd,
        cwd=src_dir,
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def test_ch01_signed_parity_zero_limit_and_packing_bounds() -> None:
    fl = erc.UnifiedYieldStressFluid(tau_0=85.0, mu_p=18.0, k_cons=4.5, n_idx=1.35)

    # Odd shear stress & inverse shear rate; zero at rest
    assert fl.shear_stress(0.0) == 0.0
    assert fl.shear_rate(0.0) == 0.0
    assert fl.shear_rate(50.0) == 0.0
    assert fl.shear_rate(-50.0) == 0.0

    tp = float(fl.shear_stress(2.0))
    tm = float(fl.shear_stress(-2.0))
    assert np.isclose(tm, -tp, rtol=1e-14)
    assert np.isclose(float(fl.shear_rate(tp)), 2.0, rtol=1e-12)
    assert np.isclose(float(fl.shear_rate(tm)), -2.0, rtol=1e-12)

    # Even Papanastasiou viscosity with exact finite zero-rate limit (no 0/0 NaN)
    m_reg = 120.0
    eta_zero = float(fl.apparent_viscosity_papanastasiou(0.0, m_reg=m_reg))
    assert np.isclose(eta_zero, m_reg * fl.tau_0 + fl.mu_p, rtol=1e-14)
    assert np.isclose(
        float(fl.apparent_viscosity_papanastasiou(-2.0, m_reg=m_reg)),
        float(fl.apparent_viscosity_papanastasiou(2.0, m_reg=m_reg)),
        rtol=1e-14,
    )
    assert np.isclose(
        float(fl.shear_stress_papanastasiou(-2.0, m_reg=m_reg)),
        -float(fl.shear_stress_papanastasiou(2.0, m_reg=m_reg)),
        rtol=1e-14,
    )

    # Domain enforcement on Krieger-Dougherty & Chateau-Ovarlez packing
    with pytest.raises(ValueError):
        erc.krieger_dougherty_viscosity(1.0, 0.65, phi_max=0.65)
    with pytest.raises(ValueError):
        erc.chateau_ovarlez_yield_stress(10.0, -0.05, phi_max=0.65)


def test_ch02_thixotropy_rk4_fourth_order_convergence_and_hysteresis() -> None:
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

    order_1 = np.log2(errors[0] / errors[1])
    order_2 = np.log2(errors[1] / errors[2])
    assert order_1 > 3.9
    assert order_2 > 3.95

    comp = erc.simulate_stepped_vs_ramp_protocol(params, np.linspace(1.0, 20.0, 8), step_hold_s=45.0, pre_shear_s=45.0)
    assert float(comp["loop_area_pa_s"]) > 0.0  # type: ignore[arg-type]
    rel_ss = np.linalg.norm(comp["step_tau_measured_pa"] - comp["true_steady_tau_pa"]) / np.linalg.norm(  # type: ignore[operator]
        comp["true_steady_tau_pa"]  # type: ignore[arg-type]
    )
    assert float(rel_ss) < 2e-2


def test_ch03_couette_branches_scale_invariance_and_asymptotic_g_inf() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)

    for tau0, mu_p, c_q in (
        (100.0, 30.0, 0.30),   # A = +780 > 0
        (100.0, 20.0, 1.00),   # A = 0
        (100.0, 30.0, 4.00),   # A = -700 < 0
        (100.0, 30.0, -0.25),  # A = +1000 > 0, shear-thinning
    ):
        fl = erc.UnifiedYieldStressFluid.modified_bingham(tau0, mu_p, c_q)
        for t_nm in (-3.40, 1.25, 5.20):
            n_q = erc.couette_speed_rps(fl, geom, t_nm, allow_plug=True)
            n_c = erc.couette_speed_modified_bingham_closed_form(tau0, mu_p, c_q, geom, t_nm, allow_plug=True)
            assert np.isclose(n_q, n_c, rtol=1e-11, atol=1e-14)

    # 10^6 Pa <-> MPa unit-scale invariance
    scale = 1e-6
    fl_pa = erc.UnifiedYieldStressFluid.herschel_bulkley(95.0, 28.0, 1.35)
    fl_mpa = erc.UnifiedYieldStressFluid.herschel_bulkley(95.0 * scale, 28.0 * scale, 1.35)
    t_pa = erc.couette_torque_for_speed(fl_pa, geom, 0.42)
    t_mpa = erc.couette_torque_for_speed(fl_mpa, geom, 0.42)
    assert np.isclose(t_mpa / scale, t_pa, rtol=1e-12)

    # Exact high-speed asymptotic offset G_inf(n, kappa)
    for n_val in (0.55, 1.65):
        fl_as = erc.UnifiedYieldStressFluid.herschel_bulkley(80.0, 25.0, n_val)
        n_hi = 60.0
        t_hi = erc.couette_torque_for_speed(fl_as, geom, n_hi)
        h_part = float(erc.couette_torque_heirman_approx(0.0, 25.0, n_val, geom, n_hi))
        g_inf = erc.couette_high_speed_intercept_g_inf(80.0, n_val, geom)
        assert np.isclose(t_hi - h_part, g_inf, rtol=2e-3)


def test_ch04_partial_plug_tikhonov_and_literature_tables() -> None:
    geom_fann = erc.CouetteGeometry.fann35_r1b1()
    wbm = erc.SKADSEM_2019_FANN35_TABLE1["WBM"]
    rps = np.asarray(wbm["rpm"], dtype=float) / 60.0
    torques = 0.5107 * np.asarray(wbm["dial_deg"], dtype=float) * (
        2.0 * np.pi * geom_fann.h_eff_m * geom_fann.r_inner_m**2
    )
    fit = erc.fit_couette_parametric_exact(geom_fann, rps, torques, model="hb")
    fl_fit: erc.UnifiedYieldStressFluid = fit["fluid"]  # type: ignore[assignment]
    assert abs(fl_fit.tau_0 - 4.29) < 0.05
    assert abs(fl_fit.k_cons - 0.70) < 0.03
    assert abs(fl_fit.n_idx - 0.52) < 0.02

    # Model-free Tikhonov nonparametric recovery on wide-gap ConTec synthetic data
    geom_c = erc.CouetteGeometry.contec_visco5()
    fl_true = erc.UnifiedYieldStressFluid.herschel_bulkley(55.0, 18.0, 1.30)
    n_data = np.linspace(0.12, 0.85, 14)
    t_data = np.array([erc.couette_torque_for_speed(fl_true, geom_c, float(nv)) for nv in n_data])
    tik = erc.tikhonov_couette_nonparametric(geom_c, n_data, t_data, reg_lambda=2e-3, n_tau_nodes=65)
    tau_eval = np.asarray(tik["tau_pa"], dtype=float)
    gd_rec = np.asarray(tik["gdot_1_s"], dtype=float)
    # Interior stress band [1.25 * min, 0.85 * max] free of Volterra endpoint truncation
    interior = (tau_eval >= 1.25 * tau_eval[0]) & (tau_eval <= 0.85 * tau_eval[-1])
    gd_true = np.asarray(fl_true.shear_rate(tau_eval[interior]), dtype=float)
    rel_l2_int = float(np.linalg.norm(gd_rec[interior] - gd_true) / np.linalg.norm(gd_true))
    assert rel_l2_int < 0.04


def test_ch05_2d_polar_ribbed_couette_grid_convergence_and_twofluid_tribometry() -> None:
    geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    fl_newt = erc.UnifiedYieldStressFluid.newtonian(65.0)
    speed_rps = 0.45
    omega_out = 2.0 * np.pi * speed_rps

    # Exact 1D analytical Newtonian Couette velocity & Margules torque (rib_height_m = 0)
    r1, r2 = geom.r_inner_m, geom.r_outer_m
    t_exact = 4.0 * np.pi * geom.h_eff_m * 65.0 * omega_out / (1.0 / r1**2 - 1.0 / r2**2)

    errs_w = []
    errs_t = []
    for nr in (17, 33, 65):
        sol = erc.solve_2d_polar_ribbed_couette(geom, fl_newt, speed_rps=speed_rps, rib_height_m=0.0, nr=nr, ntheta=16)
        r_g = np.asarray(sol["r_m"], dtype=float)
        w_1d_ex = omega_out * (1.0 / r1**2 - 1.0 / r_g**2) / (1.0 / r1**2 - 1.0 / r2**2)
        w_mid = np.asarray(sol["omega_rad_s"], dtype=float)[:, 0]
        errs_w.append(float(np.linalg.norm(w_mid - w_1d_ex) / np.linalg.norm(w_1d_ex)))
        errs_t.append(abs(float(sol["torque_nm"]) - t_exact) / t_exact)

    # Verify O(dr^2) second-order convergence on both interior angular velocity and boundary torque
    assert np.log2(errs_w[0] / errs_w[1]) > 1.9
    assert np.log2(errs_w[1] / errs_w[2]) > 1.95
    assert np.log2(errs_t[0] / errs_t[1]) > 1.85
    assert errs_t[2] < 1.5e-3

    # Protruding anti-slip ribs create inter-rib pocket shielding and rib-tip shear localization
    sol_rib = erc.solve_2d_polar_ribbed_couette(
        geom,
        erc.UnifiedYieldStressFluid.bingham(80.0, 45.0),
        speed_rps=0.45,
        n_ribs_inner=10,
        rib_height_m=0.012,
        rib_arc_fraction=0.18,
        nr=33,
        ntheta=24,
    )
    gd_2d = np.asarray(sol_rib["gdot_1_s"], dtype=float)
    r_rib = np.asarray(sol_rib["r_m"], dtype=float)
    tip_idx = int(np.argmin(np.abs(r_rib - r1)))
    # Rib-tip shear rate exceeds inter-rib pocket shear rate at same radius
    assert float(np.max(gd_2d[tip_idx, :])) > 1.8 * float(np.min(gd_2d[tip_idx, :]))

    # Exact Two-Fluid Coaxial Couette Tribometer 3-term superposition
    bulk = erc.UnifiedYieldStressFluid.herschel_bulkley(115.0, 35.0, 1.20)
    ll = erc.UnifiedYieldStressFluid.herschel_bulkley(16.0, 3.0, 1.10)
    cfg = erc.TwoFluidCouetteConfig(bulk=bulk, ll=ll, geom=geom, ll_thickness_m=0.002)
    t_val = 3.4
    om_2f = 2.0 * np.pi * erc.two_fluid_couette_speed_rps(cfg, t_val)
    om_super = (
        erc.couette_angular_velocity_single(ll, r1, r2, geom.h_eff_m, t_val)
        - erc.couette_angular_velocity_single(ll, cfg.r_interface_m, r2, geom.h_eff_m, t_val)
        + erc.couette_angular_velocity_single(bulk, cfg.r_interface_m, r2, geom.h_eff_m, t_val)
    )
    assert np.isclose(om_2f, om_super, rtol=1e-13)
