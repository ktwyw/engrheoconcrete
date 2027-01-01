"""Atomic physical-admissibility, unification, and Tier 1-3 checks for Part III (Ch 11-15)."""

from __future__ import annotations

import numpy as np

import engrheoconcrete as erc


def test_ch11_single_fluid_tozzi_hartt_identities_scale_invariance_and_rabinowitsch() -> None:
    # 1. Modified pressure gradient Eq. 8 check on Burj Khalifa 576 m vertical + 83 m horizontal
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

    # 2. Tier 1 exact equivalence of 32-pt Tozzi-Hartt quadrature and closed-form Eqs. (14, 15, 17)
    r_pipe = 0.0625
    g_val = 22_000.0
    fluids = [
        erc.UnifiedYieldStressFluid.bingham(180.0, 32.0),
        erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 42.0, 0.74),
        erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 18.0, 1.36),
        erc.UnifiedYieldStressFluid.modified_bingham(110.0, 28.0, 0.55),
        erc.UnifiedYieldStressFluid.modified_bingham(110.0, 35.0, -0.18),
    ]
    for fl in fluids:
        q_cf = erc.q_hp_single_fluid(fl, r_pipe, g_val)
        q_th = erc.q_hp_tozzi_hartt(fl, r_pipe, g_val)
        assert q_cf > 0.0
        assert np.isclose(q_cf, q_th, rtol=1e-12, atol=1e-14)

    # 3. Stress unit scale invariance (10^6x scaling of tau_0, mu_p, and G leaves Q invariant)
    scale = 1.0e6
    fl_base = erc.UnifiedYieldStressFluid.bingham(140.0, 25.0)
    fl_scaled = erc.UnifiedYieldStressFluid.bingham(140.0 * scale, 25.0 * scale)
    assert np.isclose(
        erc.q_hp_single_fluid(fl_base, r_pipe, g_val),
        erc.q_hp_single_fluid(fl_scaled, r_pipe, g_val * scale),
        rtol=1e-13,
    )

    # 4. Radial velocity profile 2*pi*int u_z r dr consistency + Weissenberg-Rabinowitsch recovery
    fl_hb = erc.UnifiedYieldStressFluid.herschel_bulkley(60.0, 24.0, 1.25)
    prof = erc.single_fluid_radial_profile(fl_hb, r_pipe, g_val, n_pts=400)
    q_trap = float(2.0 * np.pi * np.trapezoid(np.asarray(prof["uz_m_s"]) * np.asarray(prof["r_m"]), np.asarray(prof["r_m"])))
    assert np.isclose(q_trap, float(prof["q_m3_s"]), rtol=2e-4)

    g_grid = np.geomspace(5_000.0, 45_000.0, 18)
    q_grid = np.array([erc.q_hp_single_fluid(fl_hb, r_pipe, float(gv)) for gv in g_grid])
    wr = erc.weissenberg_rabinowitsch_wall_shear_rate(g_grid, q_grid, r_pipe)
    gd_exact = np.asarray(fl_hb.shear_rate(wr["tau_w_pa"]), dtype=float)
    # Interior nodes free of spline boundary curvature recover true wall shear rate within 0.4%
    assert np.allclose(wr["gdot_true_s"][3:-3], gd_exact[3:-3], rtol=4e-3)


def test_ch12_twofluid_superposition_kwon_khatib_kaplan_unification_and_field() -> None:
    r_pipe, ell = 0.0625, 0.0020
    bulk_b = erc.UnifiedYieldStressFluid.bingham(240.0, 38.0)
    ll_b = erc.UnifiedYieldStressFluid.bingham(22.0, 2.2)
    cfg = erc.TwoFluidPipeConfig(bulk_b, ll_b, r_pipe, ell)

    # 1. Exact algebraic unification with Kwon et al. (2013 Eq. 9) across Case I & Case II
    for gv in (4_000.0, 7_500.0, 15_000.0, 32_000.0):
        q_zw = erc.two_fluid_flow_rate(cfg, gv)
        q_kw = erc.kwon_2013_bingham_flow_rate(240.0, 38.0, 22.0, 2.2, r_pipe, ell, gv)
        assert np.isclose(q_zw, q_kw, rtol=1e-13, atol=1e-15)

    # 2. Exact algebraic unification with Khatib & Khayat (2021 Eq. 29) in Case II (r_plug < R - ell)
    bulk_scc = erc.UnifiedYieldStressFluid.bingham(55.0, 30.0)
    cfg_scc = erc.TwoFluidPipeConfig(bulk_scc, ll_b, r_pipe, ell)
    for gv in (12_000.0, 25_000.0):
        assert (2.0 * bulk_scc.tau_0 / gv) < (r_pipe - ell)
        q_zw = erc.two_fluid_flow_rate(cfg_scc, gv)
        q_kk = erc.khatib_khayat_2021_eq29_flow_rate(55.0, 30.0, 22.0, 2.2, r_pipe, ell, gv)
        assert np.isclose(q_zw, q_kk, rtol=1e-12)

    # 3. Extended Kaplan tangent overprediction: pure O(ell^2) in Case I (CVC plug core) & O(ell) in Case II
    assert erc.kaplan_approx_flow_rate(cfg_scc, 20_000.0) > erc.two_fluid_flow_rate(cfg_scc, 20_000.0)
    abs_diffs_case1 = []
    for ell_test in (4.0e-3, 2.0e-3, 1.0e-3):
        c_t = erc.TwoFluidPipeConfig(bulk_b, ll_b, r_pipe, ell_test)
        q_ex = erc.two_fluid_flow_rate(c_t, 6_000.0)
        q_kp = erc.kaplan_approx_flow_rate(c_t, 6_000.0)
        abs_diffs_case1.append(q_kp - q_ex)
    assert abs_diffs_case1[1] < 0.27 * abs_diffs_case1[0] and abs_diffs_case1[2] < 0.27 * abs_diffs_case1[1]

    # 4. Burj Khalifa 576 m vertical test reproduction against Kwon (2013 Table 4)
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


def test_ch13_phillips_sipm_conservation_transient_convergence_and_effective_ll() -> None:
    bvp = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=80)
    assert float(bvp["phi_bar_rel_error"]) < 1e-11
    assert float(bvp["phi_wall"]) < 0.42 < float(bvp["phi_center"]) < 0.64

    pde = erc.simulate_phillips_sipm_transient_pde(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=80, strain_end=260.0)
    assert float(pde["phi_bar_rel_error"]) < 1e-12
    rel_l2 = float(np.linalg.norm(np.asarray(pde["phi"]) - np.asarray(bvp["phi"])) / np.linalg.norm(np.asarray(bvp["phi"])))
    assert rel_l2 < 1.5e-2

    strat = erc.stratified_sipm_flow_and_effective_ll(
        np.asarray(bvp["phi"]),
        np.asarray(bvp["r_edges_m"]),
        tau0_mortar_pa=18.0,
        mu_mortar_pa_s=1.8,
        grad_p_pa_m=18_000.0,
    )
    assert float(strat["q_sipm_m3_s"]) > 1.25 * float(strat["q_homogeneous_m3_s"])
    assert 0.5 < float(strat["ell_eff_mm"]) < 15.0


def test_ch14_two_pipe_ll_identifiability_and_covariance_propagation() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(280.0, 36.0)
    tau0_true, mu_true, ell_true = 16.0, 2.4, 1.8e-3
    ll_true = erc.UnifiedYieldStressFluid.bingham(tau0_true, mu_true)

    g_vals = [10_000.0, 16_000.0, 22_000.0, 28_000.0, 34_000.0, 40_000.0]
    r_single = [0.0625] * 6
    r_dual = [0.016, 0.016, 0.016, 0.0625, 0.0625, 0.0625]
    g_dual = [25_000.0, 45_000.0, 65_000.0, 14_000.0, 24_000.0, 34_000.0]

    fim_1 = erc.pumping_ll_fisher_information(bulk, tau0_true, mu_true, ell_true, r_single, g_vals)
    fim_2 = erc.pumping_ll_fisher_information(bulk, tau0_true, mu_true, ell_true, r_dual, g_dual)
    assert float(fim_2["condition_number"]) < 0.02 * float(fim_1["condition_number"])

    q_dual = [erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(bulk, ll_true, r, ell_true), g) for r, g in zip(r_dual, g_dual)]
    est = erc.estimate_lubrication_layer_multi_pipe(bulk, r_dual, g_dual, q_dual)
    assert np.isclose(est["tau_0_ll_pa"], tau0_true, rtol=1e-3)
    assert np.isclose(est["k_ll"], mu_true, rtol=1e-3)
    assert np.isclose(est["ell_m"], ell_true, rtol=1e-3)

    # First-order delta covariance propagation vs Monte Carlo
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


def test_ch15_rectangular_die_second_order_convergence_and_helical_annular_unblocking() -> None:
    # 1. Tier 1 O(h^2) grid convergence of 2D rectangular die solver on Newtonian duct
    mu = 25.0
    w_die, h_die, g_die = 0.060, 0.040, 18_000.0
    q_ex = erc.rectangular_duct_newtonian_exact_q(mu, w_die, h_die, g_die)
    fl_n = erc.UnifiedYieldStressFluid.newtonian(mu)
    errs = []
    for nh in (8, 16, 32):
        res = erc.solve_2d_rectangular_die_viscoplastic(fl_n, w_die, h_die, g_die, nx_half=nh, ny_half=nh, tol=1e-11)
        errs.append(abs(float(res["q_m3_s"]) - q_ex) / q_ex)
    order_obs = float(np.log2(errs[0] / errs[1]))
    assert order_obs > 1.85 and errs[2] < 0.28 * errs[1]

    # 2. Tier 1 Newtonian concentric-annulus axial discharge check
    r_in, r_out, g_ann = 0.015, 0.030, 12_000.0
    q_ann_ex = erc.concentric_annulus_newtonian_exact_q(mu, r_in, r_out, g_ann)
    ann_num = erc.solve_helical_annular_printhead(fl_n, r_in, r_out, g_ann, omega_inner_rad_s=0.0, nr=160)
    assert np.isclose(float(ann_num["q_axial_m3_s"]), q_ann_ex, rtol=1.5e-3)

    # 3. Physical rotational yield-unblocking in helical inline 3DCP printhead
    fl_paste = erc.UnifiedYieldStressFluid.bingham(450.0, 20.0)
    # Sub-yield axial pressure gradient: G * (R_out - R_in) / 2 = 30,000 * 0.015 / 2 = 225 Pa < tau_0 = 450 Pa
    g_sub = 30_000.0
    static_shaft = erc.solve_helical_annular_printhead(fl_paste, r_in, r_out, g_sub, omega_inner_rad_s=0.0, nr=100, m_reg=500.0)
    rot_shaft = erc.solve_helical_annular_printhead(fl_paste, r_in, r_out, g_sub, omega_inner_rad_s=30.0, nr=100, m_reg=500.0)
    assert float(rot_shaft["q_axial_m3_s"]) > 25.0 * max(float(static_shaft["q_axial_m3_s"]), 1e-12)
