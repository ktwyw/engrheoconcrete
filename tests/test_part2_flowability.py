"""Atomic physical-admissibility, conservation, and Tier 1-3 checks for Part II (Ch 06-10)."""

from __future__ import annotations

import numpy as np
import pytest

import engrheoconcrete as erc


def test_ch06_tall_cone_slump_pashias_identity_and_fit_bounds() -> None:
    cyl = erc.SlumpConeGeometry.cylinder_mold(radius_m=0.050, height_m=0.150)
    rho, g = 2350.0, 9.81

    # Tier 1 exact equivalence of 1D frustum quadrature (at R_t == R_b) with Pashias closed form
    for ts in (0.02, 0.12, 0.28, 0.46, 0.55):
        tau0 = ts * rho * g * cyl.height_m
        s_quad = erc.conical_slump_1d_exact(cyl, tau0, rho, g, yield_factor=0.5)["slump_dimless"]
        s_pash = float(erc.cylindrical_slump_pashias_exact(ts))
        assert np.isclose(s_quad, s_pash, rtol=1e-12, atol=1e-13)

    # Inverse round-trip on Abrams cone
    abrams = erc.SlumpConeGeometry.abrams_cone()
    s_m = erc.conical_slump_1d_exact(abrams, 950.0, rho, g)["slump_m"]
    tau_rec = erc.invert_yield_stress_from_slump_1d(abrams, s_m, rho, g)
    assert np.isclose(tau_rec, 950.0, rtol=1e-10)

    # Tier 3 _fit domain enforcement (out-of-range raises ValueError)
    with pytest.raises(ValueError):
        erc.ferraris_delarrard_abrams_yield_stress_fit(285.0, rho)
    with pytest.raises(ValueError):
        erc.roussel_2006_abrams_yield_stress_fit(25.0, rho)


def test_ch07_axisymmetric_slump_flow_pde_huppert_and_roussel_coussot_arrest() -> None:
    vol = 0.006  # 6-liter Abrams cone volume
    rho = 2350.0

    # 1. Tier 1 Newtonian similarity check (tau_0 = 0, n = 1) vs Huppert (1982) R(t) ~ t^(1/8)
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

    # 2. Tier 1 viscoplastic arrest convergence to Roussel & Coussot (2005) profile & T500 viscosity linearity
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

    # Doubling plastic viscosity at fixed tau_0 doubles T500 spread time linearly
    t50_1 = float(sim_mu1["t_target_s"])  # type: ignore[arg-type]
    t50_2 = float(sim_mu2["t_target_s"])  # type: ignore[arg-type]
    assert np.isclose(t50_2 / t50_1, 2.0, rtol=2e-2)


def test_ch08_lcpc_channel_arrest_and_formwork_pressure_limits() -> None:
    tau0 = 55.0
    vol = 0.006
    w_box = 0.20
    rho = 2350.0

    # Tier 1: Wide-channel vs side-wall LCPC-box exact volume conservation & PDE arrest match
    an_sw = erc.lcpc_box_analytical_profile(tau0, vol, w_box, rho, include_sidewalls=True, n_pts=400)
    an_2d = erc.lcpc_box_analytical_profile(tau0, vol, w_box, rho, include_sidewalls=False, n_pts=400)
    # Side-wall drag shortens spread length relative to frictionless side walls
    assert float(an_sw["l_spread_m"]) < float(an_2d["l_spread_m"])
    vol_an = w_box * float(np.trapezoid(np.asarray(an_sw["h_m"]), np.asarray(an_sw["x_m"])))
    assert np.isclose(vol_an, vol, rtol=1e-4)

    pde_sw = erc.simulate_planar_channel_dambreak_pde(
        vol, w_box, x_gate_m=0.12, tau_0_pa=tau0, k_cons=18.0, rho_kg_m3=rho, include_sidewalls=True, x_domain_m=1.10, nx=120, t_end_s=18.0
    )
    assert float(pde_sw["area_rel_error"]) < 1e-12
    assert abs(float(pde_sw["l_spread_m"]) - float(an_sw["l_spread_m"])) / float(an_sw["l_spread_m"]) < 0.04

    # Ovarlez-Roussel formwork pressure: exact hydrostatic limit at A_thix = 0, tau_0 = 0
    z = np.linspace(0.0, 5.0, 50)
    fw_0 = erc.ovarlez_roussel_formwork_pressure(z, wall_thickness_m=0.25, casting_rate_m_h=2.0, a_thix_pa_s=0.0, tau_0_init_pa=0.0, rho_kg_m3=rho)
    assert np.allclose(fw_0["p_lateral_pa"], fw_0["p_hydrostatic_pa"], rtol=1e-14)
    fw_thix = erc.ovarlez_roussel_formwork_pressure(z, wall_thickness_m=0.25, casting_rate_m_h=2.0, a_thix_pa_s=0.45, tau_0_init_pa=20.0, rho_kg_m3=rho)
    assert np.all(fw_thix["p_lateral_pa"] <= fw_thix["p_hydrostatic_pa"] + 1e-12)
    assert float(fw_thix["p_lateral_pa"][-1]) < 0.65 * float(fw_thix["p_hydrostatic_pa"][-1])


def test_ch09_vfunnel_inviscid_torricelli_limit_and_lbox_rebar_blocking() -> None:
    vf = erc.VFunnelGeometry()
    # Tier 1 inviscid Torricelli limit (tau_0 = 0, mu_p = 0, k_cons = 0)
    fl_inv = erc.UnifiedYieldStressFluid(tau_0=0.0, mu_p=0.0, k_cons=0.0, n_idx=1.0)
    sim_inv = erc.simulate_vfunnel_efflux(fl_inv, geom=vf, discharge_loss_k=1.0, n_z_steps=160)
    # Analytical inviscid integral int_{0.02 H}^{H} [A(z) / (A_out * sqrt(2*g*z))] dz
    z_fine = np.linspace(0.02 * vf.total_height_m, vf.total_height_m, 4000)
    a_out = float(vf.area_at_z(0.0))
    t_torr = float(np.trapezoid(np.asarray(vf.area_at_z(z_fine)) / (a_out * np.sqrt(2.0 * 9.81 * z_fine)), z_fine))
    assert np.isclose(float(sim_inv["efflux_time_s"]), t_torr, rtol=5e-3)

    # Viscous V-funnel monotonic trend & yield blocking
    t_low_mu = float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(35.0, 25.0))["efflux_time_s"])
    t_hi_mu = float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(35.0, 75.0))["efflux_time_s"])
    assert t_hi_mu > 1.8 * t_low_mu
    assert bool(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(2500.0, 50.0))["blocked"])

    # L-box rebar passing ratio decreases monotonically as rebar count increases from 0 -> 3 -> 5
    lb_0 = erc.simulate_lbox_rebar_passing_pde(tau_0_pa=80.0, mu_p_pa_s=30.0, n_rebars=0, t_end_s=8.0)
    lb_3 = erc.simulate_lbox_rebar_passing_pde(tau_0_pa=80.0, mu_p_pa_s=30.0, n_rebars=3, t_end_s=8.0)
    assert float(lb_0["area_rel_error"]) < 1e-12
    assert float(lb_3["passing_ratio_h2_h1"]) < float(lb_0["passing_ratio_h2_h1"])


def test_ch10_btrheom_closed_form_and_stefan_scott_squeeze_limits() -> None:
    geom_bt = erc.ParallelPlateGeometry(r_outer_m=0.120, r_inner_m=0.020, gap_h_m=0.100)
    fl_4p = erc.UnifiedYieldStressFluid(tau_0=75.0, mu_p=18.0, k_cons=9.5, n_idx=1.42)
    for nv in (-0.80, 0.0, 0.35, 1.10):
        t_cf = erc.btrheom_torque_closed_form(fl_4p, geom_bt, nv)
        t_gl = erc.btrheom_torque_quadrature(fl_4p, geom_bt, nv)
        assert np.isclose(t_cf, t_gl, rtol=1e-13, atol=1e-14)

    # Tier 1 Stefan (1874) Newtonian no-slip squeeze limit
    r_disk, h_gap, v_app = 0.050, 0.008, 0.002
    f_num_newt = erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.newtonian(35.0), r_disk, h_gap, v_app)
    f_stefan = erc.stefan_newtonian_squeeze_force(35.0, r_disk, h_gap, v_app)
    assert np.isclose(f_num_newt, f_stefan, rtol=1e-11)

    # Tier 1 Scott (1931) Power-law no-slip squeeze limit (n = 0.65 and n = 1.40)
    for n_pl in (0.65, 1.40):
        fl_pl = erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 22.0, n_pl)
        f_num_pl = erc.squeeze_force_noslip_lubrication(fl_pl, r_disk, h_gap, v_app)
        f_scott = erc.scott_powerlaw_squeeze_force(22.0, n_pl, r_disk, h_gap, v_app)
        assert np.isclose(f_num_pl, f_scott, rtol=1e-9)

    # Static plastic Covey-Stanmore limit as V -> 0+
    fl_vp = erc.UnifiedYieldStressFluid.bingham(120.0, 15.0)
    f_static = erc.squeeze_force_noslip_lubrication(fl_vp, r_disk, h_gap, 0.0)
    f_creeping = erc.squeeze_force_noslip_lubrication(fl_vp, r_disk, h_gap, 1e-8)
    assert np.isclose(f_creeping, f_static, rtol=2e-3)
