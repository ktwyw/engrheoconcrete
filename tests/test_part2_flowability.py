"""Atomic physical-admissibility, conservation, scale-invariance, and Tier 1-3 checks for Part II (Ch 06-10)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.integrate import trapezoid

import engrheoconcrete as erc


# ============================================================================
# Chapter 06: Tall-Cone Gravitational Slump Mechanics
# ============================================================================


def test_ch06_cylindrical_slump_pashias_identity_and_domain() -> None:
    cyl = erc.SlumpConeGeometry.cylinder_mold(radius_m=0.050, height_m=0.150)
    rho, g = 2350.0, 9.81
    for ts in (0.0, 0.02, 0.12, 0.28, 0.46, 0.50, 0.55):
        tau0 = ts * rho * g * cyl.height_m
        s_quad = erc.conical_slump_1d_exact(cyl, tau0, rho, g, yield_factor=0.5)["slump_dimless"]
        s_pash = float(erc.cylindrical_slump_pashias_exact(ts))
        assert np.isclose(s_quad, s_pash, rtol=1e-12, atol=1e-13)

    with pytest.raises(ValueError):
        erc.cylindrical_slump_pashias_exact(-0.01)


def test_ch06_conical_slump_inverse_roundtrip_and_scale_invariance() -> None:
    abrams = erc.SlumpConeGeometry.abrams_cone()
    minicone = erc.SlumpConeGeometry.paste_minicone()
    assert abrams.volume_m3 > minicone.volume_m3 > 0.0

    rho, g = 2350.0, 9.81
    # Zero-slump threshold matches base hydrostatic yield stress
    tau_zero_slump = erc.invert_yield_stress_from_slump_1d(abrams, 0.0, rho, g)
    assert erc.conical_slump_1d_exact(abrams, tau_zero_slump, rho, g)["slump_m"] == 0.0

    s_m = erc.conical_slump_1d_exact(abrams, 950.0, rho, g)["slump_m"]
    tau_rec = erc.invert_yield_stress_from_slump_1d(abrams, s_m, rho, g)
    assert np.isclose(tau_rec, 950.0, rtol=1e-11)

    for scale in (1e-6, 1e6):
        tau_sc = erc.invert_yield_stress_from_slump_1d(abrams, s_m, rho * scale, g)
        assert np.isclose(tau_sc / scale, tau_rec, rtol=1e-11)


def test_ch06_empirical_abrams_slump_fits_and_bounds() -> None:
    rho = 2400.0
    # Exact Roussel (2006) linear Abrams correlation tau_0 = rho * (255 - S_mm) / 176
    assert np.isclose(erc.roussel_2006_abrams_yield_stress_fit(167.0, rho), rho * (255.0 - 167.0) / 176.0, rtol=1e-15)
    assert erc.ferraris_delarrard_abrams_yield_stress_fit(80.0, rho) > erc.ferraris_delarrard_abrams_yield_stress_fit(200.0, rho)

    with pytest.raises(ValueError):
        erc.ferraris_delarrard_abrams_yield_stress_fit(285.0, rho)
    with pytest.raises(ValueError):
        erc.roussel_2006_abrams_yield_stress_fit(25.0, rho)


def test_ch06_slump_yield_criterion_ordering_and_geometry_validation() -> None:
    abrams = erc.SlumpConeGeometry.abrams_cone()
    s_tresca = erc.conical_slump_1d_exact(abrams, 800.0, 2350.0, yield_factor=0.5)["slump_m"]
    s_vm = erc.conical_slump_1d_exact(abrams, 800.0, 2350.0, yield_factor=1.0 / np.sqrt(3.0))["slump_m"]
    assert s_vm > s_tresca > 0.0

    with pytest.raises(ValueError):
        erc.SlumpConeGeometry(0.0, 0.10, 0.30)
    with pytest.raises(ValueError):
        erc.invert_yield_stress_from_slump_1d(abrams, abrams.height_m, 2350.0)


# ============================================================================
# Chapter 07: Slump-Flow Spreading, Surface Tension & T500 Lubrication PDE
# ============================================================================


def test_ch07_roussel_coussot_spread_yield_stress_capillary_and_paste_table() -> None:
    vol = 0.006
    rho = 2350.0
    tau_true = 42.0
    r_inf = erc.roussel_coussot_arrest_radius(tau_true, vol, rho)
    tau_rec = erc.roussel_coussot_spread_yield_stress(2.0 * r_inf, vol, rho, surface_tension_coeff=0.0)
    assert np.isclose(tau_rec, tau_true, rtol=1e-14)

    # Capillary surface-tension term lowers inferred gravity yield stress
    tau_cap = erc.roussel_coussot_spread_yield_stress(2.0 * r_inf, vol, rho, surface_tension_coeff=0.05)
    assert tau_cap < tau_rec

    # Scale invariance under rho -> S * rho, surface_tension_coeff -> S * surface_tension_coeff
    for scale in (1e-6, 1e6):
        tau_sc = erc.roussel_coussot_spread_yield_stress(
            2.0 * r_inf, vol, rho * scale, surface_tension_coeff=0.05 * scale
        )
        assert np.isclose(tau_sc / scale, tau_cap, rtol=1e-14)

    assert len(erc.PENG_2021_PASTE_SPREAD_DATA) == 13
    vol_mini = erc.SlumpConeGeometry.paste_minicone().volume_m3
    taus_peng = [
        erc.roussel_coussot_spread_yield_stress(float(row["spread_mm"]) * 1e-3, vol_mini, float(row["rho"]))
        for row in erc.PENG_2021_PASTE_SPREAD_DATA
    ]
    assert all(t > 0.0 for t in taus_peng)


def test_ch07_viscoplastic_lubrication_flux_signed_parity_and_scale_invariance() -> None:
    h = np.array([0.04, 0.04, 0.04])
    slopes = np.array([-0.15, 0.0, 0.15])
    q_pa = erc.viscoplastic_lubrication_flux(h, slopes, tau_0_pa=40.0, k_cons=18.0, n_idx=1.25, rho_kg_m3=2350.0)
    assert q_pa[1] == 0.0
    assert q_pa[2] > 0.0
    assert np.isclose(q_pa[0], -q_pa[2], rtol=1e-15)

    # Sub-yield slope produces identically zero flux
    q_sub = erc.viscoplastic_lubrication_flux(np.array([0.02]), np.array([0.001]), 40.0, 18.0, 1.0, 2350.0)
    assert q_sub[0] == 0.0

    for scale in (1e-6, 1e6):
        q_sc = erc.viscoplastic_lubrication_flux(
            h, slopes, tau_0_pa=40.0 * scale, k_cons=18.0 * scale, n_idx=1.25, rho_kg_m3=2350.0 * scale
        )
        assert np.allclose(q_sc, q_pa, rtol=1e-14)


def test_ch07_axisymmetric_slump_flow_huppert_newtonian_similarity() -> None:
    vol = 0.006
    rho = 2350.0
    assert float(erc.huppert_1982_newtonian_radius(0.0, vol, rho, 45.0)) == 0.0
    r_1 = float(erc.huppert_1982_newtonian_radius(1.0, vol, rho, 45.0))
    r_16 = float(erc.huppert_1982_newtonian_radius(16.0, vol, rho, 45.0))
    assert np.isclose(r_16 / r_1, 16.0**0.125, rtol=1e-14)

    sim_newt = erc.simulate_axisymmetric_slump_flow_pde(
        volume_m3=vol,
        r_init_m=0.10,
        tau_0_pa=0.0,
        k_cons=45.0,
        n_idx=1.0,
        rho_kg_m3=rho,
        r_domain_m=0.60,
        nr=130,
        t_end_s=8.0,
    )
    assert float(sim_newt["volume_rel_error"]) < 1e-12
    r_hup = float(erc.huppert_1982_newtonian_radius(8.0, vol, rho, 45.0))
    assert abs(float(sim_newt["r_final_m"]) - r_hup) / r_hup < 0.035


def test_ch07_roussel_coussot_arrest_profile_exact_volume_integral() -> None:
    vol, tau0, rho = 0.006, 50.0, 2350.0
    r_inf = erc.roussel_coussot_arrest_radius(tau0, vol, rho)
    r_fine = np.linspace(0.0, r_inf, 4000)
    h_fine = erc.roussel_coussot_arrest_profile(r_fine, tau0, vol, rho)
    vol_num = float(2.0 * np.pi * trapezoid(r_fine * h_fine, r_fine))
    assert np.isclose(vol_num, vol, rtol=2e-5)


def test_ch07_axisymmetric_slump_flow_arrest_t500_scale_invariance_and_max_steps() -> None:
    vol = 0.006
    rho = 2350.0
    tau0 = 45.0
    r_inf_ex = erc.roussel_coussot_arrest_radius(tau0, vol, rho)

    sim_mu1 = erc.simulate_axisymmetric_slump_flow_pde(
        vol, 0.10, tau0, k_cons=20.0, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.45, nr=110, t_end_s=16.0
    )
    sim_mu2 = erc.simulate_axisymmetric_slump_flow_pde(
        vol, 0.10, tau0, k_cons=40.0, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.45, nr=110, t_end_s=24.0
    )
    assert abs(float(sim_mu1["r_final_m"]) - r_inf_ex) / r_inf_ex < 0.035
    h_ex = erc.roussel_coussot_arrest_profile(np.asarray(sim_mu1["r_m"]), tau0, vol, rho)
    rel_l2_h = float(np.linalg.norm(np.asarray(sim_mu1["h_m"]) - h_ex) / np.linalg.norm(h_ex))
    assert rel_l2_h < 0.045

    t50_1 = float(sim_mu1["t_target_s"])  # type: ignore[arg-type]
    t50_2 = float(sim_mu2["t_target_s"])  # type: ignore[arg-type]
    assert np.isclose(t50_2 / t50_1, 2.0, rtol=2e-2)

    # 10^{+/-6} unit-scale invariance (dimensionless zy_max arrest gate)
    scale = 1e-6
    sim_mpa = erc.simulate_axisymmetric_slump_flow_pde(
        vol, 0.10, tau0 * scale, k_cons=20.0 * scale, n_idx=1.0, rho_kg_m3=rho * scale, r_domain_m=0.45, nr=110, t_end_s=16.0
    )
    assert np.isclose(float(sim_mpa["r_final_m"]), float(sim_mu1["r_final_m"]), rtol=1e-13)
    assert np.isclose(float(sim_mpa["t_target_s"]), t50_1, rtol=1e-13)  # type: ignore[arg-type]

    with pytest.raises(RuntimeError):
        erc.simulate_axisymmetric_slump_flow_pde(vol, 0.10, tau0, k_cons=20.0, t_end_s=10.0, max_steps=3)


# ============================================================================
# Chapter 08: Planar Dam-Break, LCPC-Box & Formwork Pressure
# ============================================================================


def test_ch08_lcpc_box_analytical_profile_and_scale_invariance() -> None:
    tau0, vol, w_box, rho = 55.0, 0.006, 0.20, 2350.0
    an_sw = erc.lcpc_box_analytical_profile(tau0, vol, w_box, rho, include_sidewalls=True, n_pts=400)
    an_2d = erc.lcpc_box_analytical_profile(tau0, vol, w_box, rho, include_sidewalls=False, n_pts=400)
    assert float(an_sw["l_spread_m"]) < float(an_2d["l_spread_m"])
    vol_an = w_box * float(trapezoid(np.asarray(an_sw["h_m"]), np.asarray(an_sw["x_m"])))
    assert np.isclose(vol_an, vol, rtol=1e-4)

    for scale in (1e-6, 1e6):
        an_sc = erc.lcpc_box_analytical_profile(tau0 * scale, vol, w_box, rho * scale, include_sidewalls=True)
        assert np.isclose(float(an_sc["l_spread_m"]), float(an_sw["l_spread_m"]), rtol=1e-13)


def test_ch08_planar_channel_dambreak_pde_arrest_scale_invariance_and_max_steps() -> None:
    tau0, vol, w_box, rho = 55.0, 0.006, 0.20, 2350.0
    an_sw = erc.lcpc_box_analytical_profile(tau0, vol, w_box, rho, include_sidewalls=True)
    pde_sw = erc.simulate_planar_channel_dambreak_pde(
        vol, w_box, x_gate_m=0.12, tau_0_pa=tau0, k_cons=18.0, rho_kg_m3=rho,
        include_sidewalls=True, x_domain_m=1.10, nx=120, t_end_s=18.0,
    )
    assert float(pde_sw["area_rel_error"]) < 1e-12
    assert abs(float(pde_sw["l_spread_m"]) - float(an_sw["l_spread_m"])) / float(an_sw["l_spread_m"]) < 0.04

    scale = 1e6
    pde_sc = erc.simulate_planar_channel_dambreak_pde(
        vol, w_box, x_gate_m=0.12, tau_0_pa=tau0 * scale, k_cons=18.0 * scale, rho_kg_m3=rho * scale,
        include_sidewalls=True, x_domain_m=1.10, nx=120, t_end_s=18.0,
    )
    assert np.isclose(float(pde_sc["l_spread_m"]), float(pde_sw["l_spread_m"]), rtol=1e-13)

    with pytest.raises(RuntimeError):
        erc.simulate_planar_channel_dambreak_pde(vol, w_box, tau_0_pa=tau0, k_cons=18.0, t_end_s=12.0, max_steps=3)


def test_ch08_ovarlez_roussel_formwork_pressure_nondecreasing_plateau_and_scale_invariance() -> None:
    rho, g = 2350.0, 9.81
    z = np.linspace(0.0, 8.0, 200)

    # 1. Exact hydrostatic limit when A_thix = 0, tau_0 = 0
    fw_0 = erc.ovarlez_roussel_formwork_pressure(z, 0.25, 2.0, a_thix_pa_s=0.0, tau_0_init_pa=0.0, rho_kg_m3=rho, g_m_s2=g)
    assert np.allclose(fw_0["p_lateral_pa"], fw_0["p_hydrostatic_pa"], rtol=1e-14)

    # 2. Deep wall past self-supporting depth z*: dP_lat/dz >= 0 everywhere and plateaus at exact P_max
    e, v_mh, athix, t0 = 0.20, 1.8, 0.60, 30.0
    v_ms = v_mh / 3600.0
    perim_a = 2.0 / e
    z_star = (v_ms / athix) * ((rho * g / perim_a) - t0)
    assert z_star < 4.0  # Well inside [0, 8] m so z > 2*z* is tested
    p_max_exact = ((rho * g - perim_a * t0) ** 2) * v_ms / (2.0 * perim_a * athix)

    fw_deep = erc.ovarlez_roussel_formwork_pressure(z, e, v_mh, athix, t0, rho, g)
    p_lat = fw_deep["p_lateral_pa"]
    assert np.all(np.diff(p_lat) >= -1e-12)
    assert np.allclose(p_lat[z >= z_star], p_max_exact, rtol=1e-13)

    # 3. Initial yield stress exceeding unit weight self-supports from z = 0
    fw_self = erc.ovarlez_roussel_formwork_pressure(z, e, v_mh, athix, tau_0_init_pa=5000.0, rho_kg_m3=rho, g_m_s2=g)
    assert np.all(fw_self["p_lateral_pa"] == 0.0)

    # 4. Finite wall_length_m adds end-wall shear support and satisfies 10^{+/-6} scale invariance
    fw_fin = erc.ovarlez_roussel_formwork_pressure(z, e, v_mh, athix, t0, rho, g, wall_length_m=1.0)
    assert float(fw_fin["p_lateral_pa"][-1]) < float(p_lat[-1])
    scale = 1e-6
    fw_sc = erc.ovarlez_roussel_formwork_pressure(
        z, e, v_mh, athix * scale, t0 * scale, rho * scale, g, wall_length_m=1.0
    )
    assert np.allclose(fw_sc["p_lateral_pa"] / scale, fw_fin["p_lateral_pa"], rtol=1e-13)


def test_ch08_lcpc_box_wide_channel_asymptotic_convergence() -> None:
    area_per_w = 0.030
    l_2d = float(erc.lcpc_box_analytical_profile(55.0, area_per_w, 1.0, include_sidewalls=False)["l_spread_m"])
    err_w1 = abs(float(erc.lcpc_box_analytical_profile(55.0, area_per_w * 1.0, 1.0, include_sidewalls=True)["l_spread_m"]) - l_2d)
    err_w10 = abs(float(erc.lcpc_box_analytical_profile(55.0, area_per_w * 10.0, 10.0, include_sidewalls=True)["l_spread_m"]) - l_2d)
    assert err_w10 < 0.12 * err_w1


def test_ch08_ovarlez_roussel_zero_thixotropy_linear_relief_and_domain() -> None:
    z = np.linspace(0.0, 4.0, 41)
    fw_lin = erc.ovarlez_roussel_formwork_pressure(z, 0.25, 2.0, a_thix_pa_s=0.0, tau_0_init_pa=40.0, rho_kg_m3=2350.0, g_m_s2=9.81)
    expected = (2350.0 * 9.81 - (2.0 / 0.25) * 40.0) * z
    assert np.allclose(fw_lin["p_lateral_pa"], expected, rtol=1e-14)

    with pytest.raises(ValueError):
        erc.ovarlez_roussel_formwork_pressure(np.array([-0.1, 1.0]), 0.25, 2.0, 0.4)


# ============================================================================
# Chapter 09: V-Funnel Efflux & L-Box Rebar Passing Ability
# ============================================================================


def test_ch09_vfunnel_inviscid_torricelli_limit() -> None:
    vf = erc.VFunnelGeometry()
    fl_inv = erc.UnifiedYieldStressFluid(tau_0=0.0, mu_p=0.0, k_cons=0.0, n_idx=1.0)
    sim_inv = erc.simulate_vfunnel_efflux(fl_inv, geom=vf, discharge_loss_k=1.0, n_z_steps=160)
    z_fine = np.linspace(0.02 * vf.total_height_m, vf.total_height_m, 4000)
    a_out = float(vf.area_at_z(0.0))
    t_torr = float(trapezoid(np.asarray(vf.area_at_z(z_fine)) / (a_out * np.sqrt(2.0 * 9.81 * z_fine)), z_fine))
    assert np.isclose(float(sim_inv["efflux_time_s"]), t_torr, rtol=5e-3)


def test_ch09_vfunnel_exact_yield_threshold_and_scale_invariance() -> None:
    vf = erc.VFunnelGeometry()
    rho, g = 2350.0, 9.81
    r_hyd_neck = (vf.neck_width_m * vf.thickness_m) / (vf.neck_width_m + vf.thickness_m)
    tau_neck_exact = 0.5 * rho * g * r_hyd_neck

    # Exact blocking threshold without artificial 1.001 factor
    assert not bool(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(0.998 * tau_neck_exact, 25.0), rho, vf, g)["blocked"])
    assert bool(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(1.001 * tau_neck_exact, 25.0), rho, vf, g)["blocked"])

    fl_pa = erc.UnifiedYieldStressFluid.herschel_bulkley(45.0, 30.0, 1.18)
    t_pa = float(erc.simulate_vfunnel_efflux(fl_pa, rho_kg_m3=rho, geom=vf, g_m_s2=g)["efflux_time_s"])
    for scale in (1e-6, 1e6):
        fl_sc = erc.UnifiedYieldStressFluid.herschel_bulkley(45.0 * scale, 30.0 * scale, 1.18)
        t_sc = float(erc.simulate_vfunnel_efflux(fl_sc, rho_kg_m3=rho * scale, geom=vf, g_m_s2=g)["efflux_time_s"])
        assert np.isclose(t_sc, t_pa, rtol=1e-11)


def test_ch09_lbox_rebar_passing_grid_invariance_scale_invariance_and_max_steps() -> None:
    lb_0 = erc.simulate_lbox_rebar_passing_pde(tau_0_pa=80.0, mu_p_pa_s=30.0, n_rebars=0, nx=96, t_end_s=8.0)
    lb_3 = erc.simulate_lbox_rebar_passing_pde(tau_0_pa=80.0, mu_p_pa_s=30.0, n_rebars=3, nx=96, t_end_s=8.0)
    assert float(lb_0["area_rel_error"]) < 1e-12
    assert float(lb_3["passing_ratio_h2_h1"]) < float(lb_0["passing_ratio_h2_h1"])

    # Grid-invariant discrete rebar head drop across non-commensurate grids
    pas = [
        float(erc.simulate_lbox_rebar_passing_pde(85.0, 30.0, n_rebars=3, nx=nx_i, t_end_s=8.0)["passing_ratio_h2_h1"])
        for nx_i in (68, 96, 140)
    ]
    assert abs(pas[1] - pas[0]) / pas[2] < 0.025
    assert abs(pas[2] - pas[1]) / pas[2] < 0.02

    # 10^{+/-6} unit-scale invariance
    scale = 1e-6
    lb_sc = erc.simulate_lbox_rebar_passing_pde(
        tau_0_pa=80.0 * scale, mu_p_pa_s=30.0 * scale, rho_kg_m3=2350.0 * scale, n_rebars=3, nx=96, t_end_s=8.0
    )
    assert np.isclose(float(lb_sc["passing_ratio_h2_h1"]), float(lb_3["passing_ratio_h2_h1"]), rtol=1e-13)

    with pytest.raises(RuntimeError):
        erc.simulate_lbox_rebar_passing_pde(80.0, 30.0, n_rebars=3, nx=48, t_end_s=8.0, max_steps=3)


def test_ch09_vfunnel_viscosity_sensitivity_and_geometry_continuity() -> None:
    vf = erc.VFunnelGeometry()
    assert np.isclose(vf.total_height_m, vf.taper_height_m + vf.chute_height_m, rtol=1e-15)
    assert np.isclose(float(vf.width_at_z(vf.chute_height_m)), vf.neck_width_m, rtol=1e-15)
    assert np.isclose(float(vf.width_at_z(vf.total_height_m)), vf.top_width_m, rtol=1e-15)

    t_lo = float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(35.0, 20.0))["efflux_time_s"])
    t_hi = float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(35.0, 70.0))["efflux_time_s"])
    assert t_hi > 1.8 * t_lo


def test_ch09_lbox_rebar_complete_obstruction_validation() -> None:
    with pytest.raises(ValueError):
        erc.simulate_lbox_rebar_passing_pde(50.0, 20.0, n_rebars=20, rebar_diam_m=0.012, box_width_m=0.20)
    with pytest.raises(ValueError):
        erc.simulate_lbox_rebar_passing_pde(50.0, 20.0, nx=10)


# ============================================================================
# Chapter 10: Squeeze-Flow Plastometry & Torsional BTRHEOM Rheometry
# ============================================================================


def test_ch10_btrheom_closed_form_quadrature_parity_and_scale_invariance() -> None:
    geom_bt = erc.ParallelPlateGeometry(r_outer_m=0.120, r_inner_m=0.020, gap_h_m=0.100)
    fl_4p = erc.UnifiedYieldStressFluid(tau_0=75.0, mu_p=18.0, k_cons=9.5, n_idx=1.42)
    for nv in (-0.80, 0.0, 0.35, 1.10):
        t_cf = erc.btrheom_torque_closed_form(fl_4p, geom_bt, nv)
        t_gl = erc.btrheom_torque_quadrature(fl_4p, geom_bt, nv)
        assert np.isclose(t_cf, t_gl, rtol=1e-13, atol=1e-14)

    assert np.isclose(
        erc.btrheom_torque_closed_form(fl_4p, geom_bt, -0.65),
        -erc.btrheom_torque_closed_form(fl_4p, geom_bt, 0.65),
        rtol=1e-15,
    )


def test_ch10_fit_btrheom_rheology_recovery_and_scale_invariance() -> None:
    geom_bt = erc.ParallelPlateGeometry(r_outer_m=0.120, r_inner_m=0.020, gap_h_m=0.100)
    n_obs = np.array([-0.90, -0.30, 0.15, 0.55, 1.05])

    for model_name, fl_true in (
        ("bingham", erc.UnifiedYieldStressFluid.bingham(95.0, 28.0)),
        ("hb", erc.UnifiedYieldStressFluid.herschel_bulkley(85.0, 24.0, 1.34)),
    ):
        t_obs = np.array([erc.btrheom_torque_closed_form(fl_true, geom_bt, float(s)) for s in n_obs])
        fit_pa = erc.fit_btrheom_rheology(geom_bt, n_obs, t_obs, model=model_name)
        fl_pa: erc.UnifiedYieldStressFluid = fit_pa["fluid"]  # type: ignore[assignment]
        assert np.isclose(fl_pa.tau_0, fl_true.tau_0, rtol=1e-9)
        assert np.isclose(fl_pa.mu_p, fl_true.mu_p, rtol=1e-9, atol=1e-12)
        assert np.isclose(fl_pa.k_cons, fl_true.k_cons, rtol=1e-9, atol=1e-12)
        assert np.isclose(fl_pa.n_idx, fl_true.n_idx, rtol=1e-9)

        for scale in (1e-6, 1e6):
            fit_sc = erc.fit_btrheom_rheology(geom_bt, n_obs, t_obs * scale, model=model_name)
            fl_sc: erc.UnifiedYieldStressFluid = fit_sc["fluid"]  # type: ignore[assignment]
            assert np.isclose(fl_sc.tau_0 / scale, fl_pa.tau_0, rtol=1e-9)
            assert np.isclose(fl_sc.mu_p / scale, fl_pa.mu_p, rtol=1e-9, atol=1e-12)
            assert np.isclose(fl_sc.k_cons / scale, fl_pa.k_cons, rtol=1e-9, atol=1e-12)
            assert np.isclose(fl_sc.n_idx, fl_pa.n_idx, rtol=1e-9)


def test_ch10_squeeze_force_perfect_slip_limits_and_scale_invariance() -> None:
    r_disk, h_gap = 0.050, 0.010
    fl = erc.UnifiedYieldStressFluid.herschel_bulkley(200.0, 18.0, 1.25)
    f_rest = erc.squeeze_force_perfect_slip(fl, r_disk, h_gap, 0.0)
    assert np.isclose(f_rest, np.pi * (r_disk**2) * np.sqrt(3.0) * 200.0, rtol=1e-15)

    f_move = erc.squeeze_force_perfect_slip(fl, r_disk, h_gap, 0.005)
    assert f_move > f_rest
    for scale in (1e-6, 1e6):
        fl_sc = erc.UnifiedYieldStressFluid.herschel_bulkley(200.0 * scale, 18.0 * scale, 1.25)
        assert np.isclose(erc.squeeze_force_perfect_slip(fl_sc, r_disk, h_gap, 0.005) / scale, f_move, rtol=1e-14)

    with pytest.raises(ValueError):
        erc.squeeze_force_perfect_slip(fl, r_disk, h_gap, -0.001)


def test_ch10_squeeze_force_noslip_stefan_scott_fractional_n_gt_1_and_covey_stanmore() -> None:
    r_disk, h_gap, v_app = 0.050, 0.008, 0.002
    f_num_newt = erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.newtonian(35.0), r_disk, h_gap, v_app)
    f_stefan = erc.stefan_newtonian_squeeze_force(35.0, r_disk, h_gap, v_app)
    assert np.isclose(f_num_newt, f_stefan, rtol=1e-13)

    # Power-mapped quadrature achieves < 1e-13 accuracy across both n < 1 and fractional n > 1
    for n_pl in (0.55, 0.80, 1.37, 1.73):
        fl_pl = erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 22.0, n_pl)
        f_num_pl = erc.squeeze_force_noslip_lubrication(fl_pl, r_disk, h_gap, v_app)
        f_scott = erc.scott_powerlaw_squeeze_force(22.0, n_pl, r_disk, h_gap, v_app)
        assert np.isclose(f_num_pl, f_scott, rtol=1e-13)

    fl_vp = erc.UnifiedYieldStressFluid.bingham(120.0, 15.0)
    f_static = erc.squeeze_force_noslip_lubrication(fl_vp, r_disk, h_gap, 0.0)
    f_creeping = erc.squeeze_force_noslip_lubrication(fl_vp, r_disk, h_gap, 1e-8)
    assert np.isclose(f_creeping, f_static, rtol=2e-3)

    with pytest.raises(ValueError):
        erc.stefan_newtonian_squeeze_force(-1.0, r_disk, h_gap, v_app)
    with pytest.raises(ValueError):
        erc.scott_powerlaw_squeeze_force(22.0, 0.0, r_disk, h_gap, v_app)


def test_ch10_squeeze_force_noslip_ceiling_safety_and_scale_invariance() -> None:
    r_disk, h_gap = 0.045, 0.010
    fl_thin = erc.UnifiedYieldStressFluid.modified_bingham(150.0, 25.0, -0.35)

    # Moderate approach speed well below ceiling must succeed without bracket overshoot
    f_pa = erc.squeeze_force_noslip_lubrication(fl_thin, r_disk, h_gap, 0.001)
    assert f_pa > erc.squeeze_force_noslip_lubrication(fl_thin, r_disk, h_gap, 0.0)

    # Excessive approach speed exceeding rim slit-flux ceiling must raise ValueError cleanly
    with pytest.raises(ValueError):
        erc.squeeze_force_noslip_lubrication(fl_thin, r_disk, h_gap, 0.20)

    for scale in (1e-6, 1e6):
        fl_sc = erc.UnifiedYieldStressFluid.modified_bingham(150.0 * scale, 25.0 * scale, -0.35 * scale)
        f_sc = erc.squeeze_force_noslip_lubrication(fl_sc, r_disk, h_gap, 0.001)
        assert np.isclose(f_sc / scale, f_pa, rtol=1e-13)


def test_ch10_parallel_plate_solid_disk_and_geometry_validation() -> None:
    solid = erc.ParallelPlateGeometry(r_outer_m=0.100, r_inner_m=0.0, gap_h_m=0.050)
    fl = erc.UnifiedYieldStressFluid.bingham(100.0, 0.0)
    assert np.isclose(erc.btrheom_torque_closed_form(fl, solid, 0.1), (2.0 * np.pi / 3.0) * 100.0 * (0.100**3), rtol=1e-15)
    with pytest.raises(ValueError):
        erc.ParallelPlateGeometry(r_outer_m=0.05, r_inner_m=0.06, gap_h_m=0.05)


def test_ch10_constant_volume_newtonian_squeeze_h_minus_5_scaling() -> None:
    fl_n = erc.UnifiedYieldStressFluid.newtonian(30.0)
    v_vol = 20e-6
    f_10 = erc.squeeze_force_noslip_lubrication(fl_n, float(np.sqrt(v_vol / (np.pi * 0.010))), 0.010, 0.001)
    f_05 = erc.squeeze_force_noslip_lubrication(fl_n, float(np.sqrt(v_vol / (np.pi * 0.005))), 0.005, 0.001)
    assert np.isclose(f_05 / f_10, 32.0, rtol=1e-13)
