"""Atomic physical-admissibility, conservation, scale-invariance, and duality checks for Part V (Ch 21-23)."""

from __future__ import annotations

import time
import numpy as np
import pytest
from scipy.integrate import trapezoid

import engrheoconcrete as erc


# ============================================================================
# Chapter 21: Discrete Coarse-Aggregate Jamming & 2D Soft-Sphere DEM
# ============================================================================


def test_ch21_fuller_thompson_grading_and_roussel_2009_blocking_limits() -> None:
    classes = erc.fuller_thompson_grading(0.004, 0.016, phi_coarse_total=0.34, n_classes=6, exponent=0.5)
    assert len(classes) == 6
    assert all(isinstance(c, erc.AggregateSizeClass) for c in classes)
    assert np.isclose(sum(c.volume_fraction for c in classes), 0.34, rtol=1e-15)
    diams = [c.diameter_m for c in classes]
    assert all(0.004 < a < b < 0.016 for a, b in zip(diams[:-1], diams[1:]))

    # Zero volume or zero volume fraction gives exact P_block = 0
    assert erc.roussel_2009_blocking_probability(classes, clear_gap_m=0.036, poured_volume_m3=0.0)["p_block"] == 0.0
    zero_cls = (erc.AggregateSizeClass(0.012, 0.0),)
    assert erc.roussel_2009_blocking_probability(zero_cls, clear_gap_m=0.020, poured_volume_m3=0.02)["p_block"] == 0.0

    # Oversize grain (D >= clear_gap) gives deterministic P_block = 1.0
    res_over = erc.roussel_2009_blocking_probability(classes, clear_gap_m=0.012, poured_volume_m3=0.006)
    assert res_over["p_block"] == 1.0

    # Monotonicity with poured concrete volume V and exact V50 median identity P_block(V50) == 0.5
    r_small_v = erc.roussel_2009_blocking_probability(classes, clear_gap_m=0.034, poured_volume_m3=0.002)
    r_large_v = erc.roussel_2009_blocking_probability(classes, clear_gap_m=0.034, poured_volume_m3=0.020)
    assert 0.0 < float(r_small_v["p_block"]) < float(r_large_v["p_block"]) < 1.0
    v50 = float(r_small_v["v50_m3"])
    r_v50 = erc.roussel_2009_blocking_probability(classes, clear_gap_m=0.034, poured_volume_m3=v50)
    assert np.isclose(float(r_v50["p_block"]), 0.5, rtol=1e-13)

    # Wide clear spacing (b / D_max > 5) suppresses blocking probability exponentially
    r_wide = erc.roussel_2009_blocking_probability(classes, clear_gap_m=0.090, poured_volume_m3=0.020)
    assert float(r_wide["p_block"]) < 1e-4

    with pytest.raises(ValueError):
        erc.AggregateSizeClass(-0.01, 0.2)
    with pytest.raises(ValueError):
        erc.fuller_thompson_grading(0.020, 0.010, 0.30)


def test_ch21_dem_two_sphere_elastic_energy_and_momentum_conservation() -> None:
    # Undamped, frictionless oblique collision in free space must conserve total momentum and energy
    contact_elastic = erc.DEMContactParams(
        k_normal_n_m=4.0e4,
        gamma_normal_kg_s=0.0,
        k_tangent_n_m=0.0,
        friction_mu=0.0,
        rho_solid_kg_m3=2650.0,
        slice_thickness_m=0.015,
    )
    pos0 = np.array([[-0.014, 0.003], [0.014, -0.003]], dtype=float)
    vel0 = np.array([[0.45, 0.0], [-0.30, 0.0]], dtype=float)
    rad = np.array([0.008, 0.010], dtype=float)

    sim = erc.simulate_2d_dem_particles(pos0, vel0, rad, contact=contact_elastic, dt_s=1.0e-5, n_steps=4500)
    masses = np.asarray(sim["masses_kg"], dtype=float)
    p_init = masses @ vel0
    p_final = masses @ np.asarray(sim["velocities_m_s"], dtype=float)
    assert np.allclose(p_final, p_init, atol=1e-14)

    e_hist = np.asarray(sim["total_energy_j"], dtype=float)
    assert np.isclose(e_hist[-1], e_hist[0], rtol=2e-4)
    assert float(sim["max_normal_force_n"]) > 1.0


def test_ch21_dem_normal_restitution_matches_analytical_formula() -> None:
    r = 0.010
    rho_s, h_sl = 2650.0, 0.015
    m_one = rho_s * np.pi * (r**2) * h_sl
    m_eff = 0.5 * m_one
    kn = 3.0e4
    gn = 2.2  # zeta = gn / (2*sqrt(kn * m_eff)) ~ 0.14
    e_exact = erc.analytical_spring_dashpot_restitution(kn, gn, m_eff)
    assert 0.55 < e_exact < 0.85

    contact_damped = erc.DEMContactParams(
        k_normal_n_m=kn,
        gamma_normal_kg_s=gn,
        k_tangent_n_m=0.0,
        friction_mu=0.0,
        rho_solid_kg_m3=rho_s,
        slice_thickness_m=h_sl,
    )
    pos0 = np.array([[-0.012, 0.0], [0.012, 0.0]], dtype=float)
    vel0 = np.array([[0.40, 0.0], [-0.40, 0.0]], dtype=float)
    sim = erc.simulate_2d_dem_particles(pos0, vel0, np.array([r, r]), contact=contact_damped, dt_s=5.0e-6, n_steps=5000)
    vf = np.asarray(sim["velocities_m_s"], dtype=float)
    e_num = float((vf[1, 0] - vf[0, 0]) / (vel0[0, 0] - vel0[1, 0]))
    assert np.isclose(e_num, e_exact, rtol=1.5e-2)


@pytest.mark.parametrize("scale", [1.0e-6, 1.0e6])
def test_ch21_dem_mass_stiffness_viscosity_scale_invariance(scale: float) -> None:
    c_base = erc.DEMContactParams(2.5e4, 15.0, 1.0e4, 0.45, 2650.0, 0.015)
    c_scl = erc.DEMContactParams(2.5e4 * scale, 15.0 * scale, 1.0e4 * scale, 0.45, 2650.0 * scale, 0.015)
    r_base = erc.simulate_rebar_gate_dem(
        clear_gap_m=0.022, particle_diameter_m=0.016, n_particles=14, t_end_s=0.25, dt_s=2.5e-4,
        contact=c_base, mortar_viscosity_pa_s=10.0,
    )
    r_scl = erc.simulate_rebar_gate_dem(
        clear_gap_m=0.022, particle_diameter_m=0.016, n_particles=14, t_end_s=0.25, dt_s=2.5e-4,
        contact=c_scl, mortar_viscosity_pa_s=10.0 * scale,
    )
    assert np.allclose(r_base["positions_m"], r_scl["positions_m"], rtol=1e-11, atol=1e-13)
    assert np.isclose(float(r_scl["max_normal_force_n"]) / scale, float(r_base["max_normal_force_n"]), rtol=1e-11)


def test_ch21_rebar_gate_dem_free_passage_vs_steric_arch_jamming() -> None:
    # Wide clear spacing (b / D = 2.625) passes freely; tight spacing (b = 18.5 mm > max(2*R_i) = 16.96 mm)
    # demonstrates genuine multi-particle frictional arch jamming even though every single grain fits individually
    wide = erc.simulate_rebar_gate_dem(
        clear_gap_m=0.042, particle_diameter_m=0.016, n_particles=28, n_rebars=3,
        t_end_s=1.20, dt_s=2.0e-4,
    )
    tight = erc.simulate_rebar_gate_dem(
        clear_gap_m=0.0185,
        particle_diameter_m=0.016,
        n_particles=32,
        n_rebars=3,
        t_end_s=1.20,
        dt_s=2.0e-4,
        mortar_viscosity_pa_s=3.5,
        contact=erc.DEMContactParams(3.0e4, 24.0, 1.8e4, friction_mu=0.65),
    )
    assert float(np.max(2.0 * np.asarray(tight["radii_m"]))) < 0.0185
    assert float(wide["passed_fraction"]) > 0.75
    assert not bool(wide["jammed"])
    assert float(tight["passed_fraction"]) < 0.45
    assert bool(tight["jammed"])


# ============================================================================
# Chapter 22: Boom-Pump Pipeline Networks & 1D MOC Piston-Stroke Transients
# ============================================================================


def test_ch22_boom_pipeline_circuit_additivity_elbow_curvature_and_scale_invariance() -> None:
    bulk = erc.UnifiedYieldStressFluid.bingham(180.0, 32.0)
    ll = erc.UnifiedYieldStressFluid.bingham(18.0, 2.2)
    q_nom = 0.014

    tight_90 = erc.ElbowBendSegment("Tight-90", pipe_radius_m=0.0625, bend_radius_m=0.35, angle_deg=90.0)
    sweep_90 = erc.ElbowBendSegment("Sweep-90", pipe_radius_m=0.0625, bend_radius_m=1.00, angle_deg=90.0)
    d_tight = erc.elbow_bend_pressure_drop(tight_90, bulk, ll, q_nom)
    d_sweep = erc.elbow_bend_pressure_drop(sweep_90, bulk, ll, q_nom)
    # Tight elbow has higher curvature loss per unit arc; both have equivalent straight lengths > physical arc length
    assert d_tight["p_curvature_pa"] > d_sweep["p_curvature_pa"]
    assert d_tight["equivalent_straight_length_m"] > tight_90.arc_length_m
    assert d_sweep["equivalent_straight_length_m"] > sweep_90.arc_length_m

    circuit = [
        erc.StraightPipeSegment("Deck-DN150", length_m=6.0, radius_m=0.075, delta_z_m=0.5),
        erc.TaperedReducerSegment("Reducer-150-125", length_m=1.2, r_in_m=0.075, r_out_m=0.0625),
        erc.StraightPipeSegment("Mast-1", length_m=12.0, radius_m=0.0625, delta_z_m=11.0),
        tight_90,
        erc.StraightPipeSegment("Boom-Tip", length_m=10.0, radius_m=0.0625, delta_z_m=-3.0, wall_roughness_factor=1.15),
    ]
    net_pa = erc.evaluate_boom_pipeline_circuit(circuit, bulk, ll, q_nom, rho_kg_m3=2350.0)
    sum_parts = (
        float(net_pa["p_straight_pa"])
        + float(net_pa["p_reducers_pa"])
        + float(net_pa["p_bends_pa"])
        + float(net_pa["p_gravity_pa"])
    )
    assert np.isclose(float(net_pa["p_pump_required_pa"]), sum_parts, rtol=1e-13)
    assert float(net_pa["p_reducers_pa"]) > 0.0 and float(net_pa["p_bends_pa"]) > 0.0

    for scale in (1.0e-6, 1.0e6):
        bulk_s = erc.UnifiedYieldStressFluid.bingham(180.0 * scale, 32.0 * scale)
        ll_s = erc.UnifiedYieldStressFluid.bingham(18.0 * scale, 2.2 * scale)
        net_s = erc.evaluate_boom_pipeline_circuit(circuit, bulk_s, ll_s, q_nom, rho_kg_m3=2350.0 * scale)
        assert np.isclose(float(net_s["p_pump_required_pa"]) / scale, float(net_pa["p_pump_required_pa"]), rtol=1e-10)


def test_ch22_wave_speed_air_entrainment_and_dual_piston_waveform_mean() -> None:
    c_deaer = erc.concrete_effective_wave_speed(air_void_fraction=0.0, p_abs_pa=2.0e5)["c_wave_m_s"]
    c_air_lo_p = erc.concrete_effective_wave_speed(air_void_fraction=0.02, p_abs_pa=1.5e5)["c_wave_m_s"]
    c_air_hi_p = erc.concrete_effective_wave_speed(air_void_fraction=0.02, p_abs_pa=6.0e5)["c_wave_m_s"]
    assert c_deaer > 2000.0
    assert 60.0 < c_air_lo_p < c_air_hi_p < 400.0

    t_cycle = np.linspace(0.0, 2.4, 2401)
    q_wf = np.asarray(erc.dual_piston_flow_waveform(t_cycle, q_mean_m3_s=0.015, stroke_period_s=2.4, switchover_dwell_fraction=0.20))
    assert np.isclose(float(trapezoid(q_wf, t_cycle) / 2.4), 0.015, rtol=1e-4)
    assert np.isclose(float(np.min(q_wf)), 0.0, atol=1e-14)
    assert float(np.max(q_wf)) > 0.015


def test_ch22_moc_transient_converges_to_exact_zhaidarbek_wang_steady_drop() -> None:
    cfg = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(180.0, 32.0),
        erc.UnifiedYieldStressFluid.bingham(18.0, 2.2),
        pipe_radius_m=0.0625,
        ll_thickness_m=0.0020,
    )
    # Smooth 0.4 s ramp to constant q_steady, then relax past line charging time (~5 s for 60 m at c = 180 m/s)
    length_m, dz_m, rho = 60.0, 10.0, 2350.0
    q_steady = 0.012
    g_exact = erc.solve_pressure_gradient_for_flow_rate(cfg, q_steady)
    p_in_exact = length_m * g_exact + rho * 9.81 * dz_m

    def q_ramp(t_val: float) -> float:
        return q_steady * min(1.0, t_val / 0.4)

    moc = erc.simulate_1d_moc_piston_pumping(
        cfg, length_m=length_m, t_end_s=18.0, q_inlet_func=q_ramp,
        c_wave_m_s=180.0, rho_kg_m3=rho, delta_elevation_m=dz_m, nx=20,
    )
    assert np.isclose(float(moc["p_inlet_pa"][-1]), p_in_exact, rtol=3e-3)
    assert np.allclose(np.asarray(moc["q_final_m3_s"]), q_steady, rtol=3e-3)


def test_ch22_moc_piston_pulsation_attenuation_and_scale_invariance() -> None:
    cfg = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(160.0, 30.0),
        erc.UnifiedYieldStressFluid.bingham(16.0, 2.2),
        pipe_radius_m=0.0625,
        ll_thickness_m=0.0020,
    )
    q_mean = 0.012
    moc = erc.simulate_1d_moc_piston_pumping(
        cfg,
        length_m=90.0,
        t_end_s=24.0,
        q_inlet_func=lambda t: float(erc.dual_piston_flow_waveform(t, q_mean, stroke_period_s=2.4, switchover_dwell_fraction=0.22)),
        c_wave_m_s=120.0,
        rho_kg_m3=2350.0,
        nx=20,
    )
    t_arr = np.asarray(moc["t_s"], dtype=float)
    last_cycle = t_arr >= 21.6
    qin_c = np.asarray(moc["q_inlet_m3_s"], dtype=float)[last_cycle]
    qout_c = np.asarray(moc["q_outlet_m3_s"], dtype=float)[last_cycle]
    # Compressible pipeline damps outlet stroke ripple while conserving cycle-mean flow rate
    assert float(np.ptp(qout_c)) < 0.78 * float(np.ptp(qin_c))
    assert np.isclose(float(np.mean(qout_c)), float(np.mean(qin_c)), rtol=3e-2)

    # 10^{+/-6} stress/pressure unit-scale invariance
    scale = 1.0e-6
    cfg_s = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(160.0 * scale, 30.0 * scale),
        erc.UnifiedYieldStressFluid.bingham(16.0 * scale, 2.2 * scale),
        pipe_radius_m=0.0625,
        ll_thickness_m=0.0020,
    )
    moc_s = erc.simulate_1d_moc_piston_pumping(
        cfg_s,
        length_m=160.0,
        t_end_s=3.0,
        q_inlet_func=lambda t: float(erc.dual_piston_flow_waveform(t, q_mean, stroke_period_s=2.4, switchover_dwell_fraction=0.22)),
        c_wave_m_s=105.0,
        rho_kg_m3=2350.0 * scale,
        nx=16,
    )
    moc_ref = erc.simulate_1d_moc_piston_pumping(
        cfg,
        length_m=160.0,
        t_end_s=3.0,
        q_inlet_func=lambda t: float(erc.dual_piston_flow_waveform(t, q_mean, stroke_period_s=2.4, switchover_dwell_fraction=0.22)),
        c_wave_m_s=105.0,
        rho_kg_m3=2350.0,
        nx=16,
    )
    assert np.allclose(moc_s["q_outlet_m3_s"], moc_ref["q_outlet_m3_s"], rtol=1e-8, atol=1e-12)
    assert np.allclose(np.asarray(moc_s["p_inlet_pa"]) / scale, moc_ref["p_inlet_pa"], rtol=1e-8, atol=1e-12)


# ============================================================================
# Chapter 23: Kinematic Upper-Bound FELA & Rigorous Dual Plasticity Bracketing
# ============================================================================


def test_ch23_directional_edge_slip_cohesion_anisotropic_identities() -> None:
    assert erc.directional_edge_slip_cohesion_ratio(0.0, 1.0, 1.0) == 1.0
    assert np.isclose(erc.directional_edge_slip_cohesion_ratio(0.0, 1.0, 0.35), 0.35, rtol=1e-15)
    assert np.isclose(erc.directional_edge_slip_cohesion_ratio(1.0, 0.0, 0.35), 0.35, rtol=1e-15)
    # 45-degree diagonal plane is unaffected by horizontal interlayer shear cap |tau_xy| <= chi * c_u
    s45 = 1.0 / np.sqrt(2.0)
    assert np.isclose(erc.directional_edge_slip_cohesion_ratio(s45, s45, 0.15), 1.0, rtol=1e-15)


def test_ch23_upper_bound_strict_prandtl_inequality_and_mesh_monotonicity() -> None:
    ub_coarse = erc.solve_2d_upper_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=3, nx_free=4, ny=4)
    ub_fine = erc.solve_2d_upper_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=5, nx_free=7, ny=7)
    nc_c = float(ub_coarse["nc_upper_bound"])
    nc_f = float(ub_fine["nc_upper_bound"])
    assert nc_c > nc_f >= erc.PRANDTL_EXACT_NC - 1e-9
    assert nc_f < 5.32


def test_ch23_certified_lb_ub_duality_bracket_across_anisotropic_3dcp_interlayers() -> None:
    # Isotropic Prandtl bracket: N_c^LB <= 2 + pi <= N_c^UB with tight relative duality gap < 4.5%
    br_iso = erc.bracket_2d_fela_punch(
        cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=6, nx_free=8, ny=8, n_yield_planes=32
    )
    assert float(br_iso["nc_lower_bound"]) <= erc.PRANDTL_EXACT_NC <= float(br_iso["nc_upper_bound"])
    assert float(br_iso["rel_duality_gap"]) < 0.045
    assert abs(float(br_iso["nc_midpoint"]) - erc.PRANDTL_EXACT_NC) / erc.PRANDTL_EXACT_NC < 0.008

    # Monotone decrease and certified LB <= UB across weak 3DCP interlayer bond ratios
    prev_mid = float(br_iso["nc_midpoint"])
    for chi in (0.65, 0.35, 0.15):
        br = erc.bracket_2d_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=chi, nx_punch=4, nx_free=6, ny=6)
        assert float(br["nc_lower_bound"]) <= float(br["nc_upper_bound"])
        assert float(br["rel_duality_gap"]) < 0.065
        assert float(br["nc_midpoint"]) < prev_mid
        prev_mid = float(br["nc_midpoint"])

    # Ultra-weak frictionless-sheet limit (chi = 0.02) brackets exact horizontal-laminate limit N_c^* = 4.0
    br_lam = erc.bracket_2d_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=0.02, nx_punch=5, nx_free=7, ny=7)
    assert float(br_lam["nc_lower_bound"]) <= 4.06
    assert float(br_lam["nc_lower_bound"]) <= float(br_lam["nc_upper_bound"])
    assert 3.95 < float(br_lam["nc_lower_bound"]) and float(br_lam["nc_upper_bound"]) < 4.22


@pytest.mark.parametrize("cu", [1.0, 1.0e3, 1.0e6, 1.0e7])
def test_ch23_upper_bound_cohesion_scale_invariance_and_speed(cu: float) -> None:
    ref = erc.bracket_2d_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=0.50, nx_punch=3, nx_free=4, ny=4)
    t0 = time.perf_counter()
    res = erc.bracket_2d_fela_punch(cohesion_cu=cu, interlayer_shear_ratio=0.50, nx_punch=3, nx_free=4, ny=4)
    elapsed = time.perf_counter() - t0

    assert elapsed < 0.45
    assert abs(float(res["nc_upper_bound"]) - float(ref["nc_upper_bound"])) < 1e-13
    assert abs(float(res["rel_duality_gap"]) - float(ref["rel_duality_gap"])) < 1e-13
    assert np.isclose(float(res["q_ub_pa"]), cu * float(ref["nc_upper_bound"]), rtol=1e-14)
