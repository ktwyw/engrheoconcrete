"""Defensive input-validation, NaN/Inf/bool rejection, and edge-case regression suite across Parts I-V."""

from __future__ import annotations

import numpy as np
import pytest

import engrheoconcrete as erc


@pytest.mark.parametrize("bad_scalar", [np.nan, np.inf, -np.inf])
def test_nan_and_inf_rejected_across_public_dataclasses_and_solvers(bad_scalar: float) -> None:
    fl_ok = erc.UnifiedYieldStressFluid.bingham(50.0, 20.0)
    ll_ok = erc.UnifiedYieldStressFluid.bingham(10.0, 2.0)
    cfg_ok = erc.TwoFluidPipeConfig(fl_ok, ll_ok, 0.0625, 0.0020)

    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid.bingham(bad_scalar, 20.0)
    with pytest.raises(ValueError):
        erc.UnifiedYieldStressFluid.herschel_bulkley(20.0, bad_scalar, 1.0)
    with pytest.raises(ValueError):
        erc.krieger_dougherty_viscosity(1.0, bad_scalar)
    with pytest.raises(ValueError):
        erc.chateau_ovarlez_yield_stress(10.0, bad_scalar)
    with pytest.raises(ValueError):
        erc.RousselThixotropyParams(bad_scalar, 0.5, 0.05, 10.0)
    with pytest.raises(ValueError):
        erc.CouetteGeometry(bad_scalar, 0.15, 0.12)
    with pytest.raises(ValueError):
        erc.SlumpConeGeometry(bad_scalar, 0.10, 0.30)
    with pytest.raises(ValueError):
        erc.cylindrical_slump_pashias_exact(bad_scalar)
    with pytest.raises(ValueError):
        erc.roussel_coussot_arrest_radius(bad_scalar, 0.0055, 2350.0)
    with pytest.raises(ValueError):
        erc.huppert_1982_newtonian_radius(bad_scalar, 0.001, 2100.0, 5.0)
    with pytest.raises(ValueError):
        erc.VFunnelGeometry(top_width_m=bad_scalar)
    with pytest.raises(ValueError):
        erc.ParallelPlateGeometry(r_outer_m=bad_scalar)
    with pytest.raises(ValueError):
        erc.stefan_newtonian_squeeze_force(bad_scalar, 0.05, 0.01, 0.001)
    with pytest.raises(ValueError):
        erc.q_hp_single_fluid(fl_ok, 0.0625, bad_scalar)
    with pytest.raises(ValueError):
        erc.two_fluid_flow_rate(cfg_ok, bad_scalar)
    with pytest.raises(ValueError):
        erc.solve_pressure_gradient_for_flow_rate(cfg_ok, bad_scalar)
    with pytest.raises(ValueError):
        erc.thin_layer_slip_conductance(bad_scalar, 2.0)
    with pytest.raises(ValueError):
        erc.nozzle_extrusion_pressure_drop(fl_ok, ll_ok, 0.075, 0.0625, 1.0, bad_scalar)
    with pytest.raises(ValueError):
        erc.tanner_planar_swell(bad_scalar)
    with pytest.raises(ValueError):
        erc.MortarEVPParams(tau_0=bad_scalar)
    with pytest.raises(ValueError):
        erc.greenhill_uniform_wall_critical_height(bad_scalar, 0.04, 2150.0)
    with pytest.raises(ValueError):
        erc.concrete_properties_from_cube(bad_scalar)
    with pytest.raises(ValueError):
        erc.AggregateSizeClass(bad_scalar, 0.2)
    with pytest.raises(ValueError):
        erc.DEMContactParams(k_normal_n_m=bad_scalar)
    with pytest.raises(ValueError):
        erc.StraightPipeSegment("seg", bad_scalar, 0.0625)
    with pytest.raises(ValueError):
        erc.TaperedReducerSegment("red", bad_scalar, 0.075, 0.0625)
    with pytest.raises(ValueError):
        erc.ElbowBendSegment("elb", 0.0625, bad_scalar, 90.0)
    with pytest.raises(ValueError):
        erc.directional_edge_slip_cohesion_ratio(bad_scalar, 1.0, 0.5)


def test_boolean_scalars_and_arrays_rejected() -> None:
    with pytest.raises(TypeError):
        erc.UnifiedYieldStressFluid.bingham(True, 20.0)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        erc.CouetteGeometry(True, 2.0, 0.12)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        erc.cylindrical_slump_pashias_exact(np.array([True, False]))
    with pytest.raises(TypeError):
        erc.fuller_thompson_grading(0.004, 0.016, 0.30, n_classes=True)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        erc.solve_2d_upper_bound_fela_punch(1.0, 1.0, nx_punch=True)  # type: ignore[arg-type]


def test_edge_normal_normalization_and_segment_elevation_guards() -> None:
    # Zero normal vector must raise ValueError; scaled non-unit normals must match unit normals identically
    with pytest.raises(ValueError):
        erc.directional_edge_slip_cohesion_ratio(0.0, 0.0, 0.5)
    r_unit = erc.directional_edge_slip_cohesion_ratio(0.6, 0.8, 0.35)
    r_scaled = erc.directional_edge_slip_cohesion_ratio(6.0, 8.0, 0.35)
    assert np.isclose(r_unit, r_scaled, rtol=1e-15)

    # Elevation rise |delta_z_m| exceeding physical segment length must raise ValueError on all 3 segment types
    with pytest.raises(ValueError):
        erc.StraightPipeSegment("s", length_m=2.0, radius_m=0.0625, delta_z_m=2.5)
    with pytest.raises(ValueError):
        erc.TaperedReducerSegment("r", length_m=1.2, r_in_m=0.075, r_out_m=0.0625, delta_z_m=-1.5)
    with pytest.raises(ValueError):
        erc.ElbowBendSegment("e", pipe_radius_m=0.0625, bend_radius_m=0.40, angle_deg=90.0, delta_z_m=0.80)


def test_roussel_2009_multi_gap_identities_and_dem_sidewall_energy_conservation() -> None:
    # Direct elementary arch-bridging probability checks (zero fraction, oversize plug, monotone gap decay)
    assert erc.single_arch_bridging_probability(0.012, 0.024, 0.0, 0.34) == 0.0
    assert erc.single_arch_bridging_probability(0.024, 0.020, 0.10, 0.34) == 1.0
    p_narrow = erc.single_arch_bridging_probability(0.016, 0.024, 0.12, 0.34)
    p_wide = erc.single_arch_bridging_probability(0.016, 0.048, 0.12, 0.34)
    assert 0.0 < p_wide < p_narrow < 1.0

    grading = erc.fuller_thompson_grading(0.004, 0.016, 0.34, n_classes=5)
    r1 = erc.roussel_2009_blocking_probability(grading, clear_gap_m=0.036, poured_volume_m3=0.025, n_gaps=1)
    r4 = erc.roussel_2009_blocking_probability(grading, clear_gap_m=0.036, poured_volume_m3=0.025, n_gaps=4)
    # Any-opening hazard depends on total poured volume V; all-openings stoppage decreases strictly with n_gaps
    assert np.isclose(float(r1["p_block"]), float(r4["p_block"]), rtol=1e-15)
    assert np.isclose(float(r1["p_all_gaps_blocked"]), float(r1["p_block"]), rtol=1e-15)
    assert 0.0 < float(r4["p_all_gaps_blocked"]) < float(r4["p_single_gap"]) < float(r4["p_block"]) < 1.0
    assert np.isclose(float(r4["p_all_gaps_blocked"]), float(r4["p_single_gap"]) ** 4, rtol=1e-15)

    # Elastic oblique rebound off confining sidewall at Maw-Barber-Fawcett commensurate stiffness k_t = k_n / 3
    # (for a 2D disk I = 0.5*m*R^2, effective tangential mass is m/3 so omega_t = sqrt(3*k_t/m) == omega_n = sqrt(k_n/m),
    # guaranteeing tangential spring displacement xi_t returns identically to zero at normal separation)
    c_wall_el = erc.DEMContactParams(
        k_normal_n_m=3.0e4,
        gamma_normal_kg_s=0.0,
        k_tangent_n_m=1.0e4,
        friction_mu=10.0,
        rho_solid_kg_m3=2650.0,
        slice_thickness_m=0.015,
    )
    sim_w = erc.simulate_2d_dem_particles(
        positions_m=np.array([[0.0, 0.018]]),
        velocities_m_s=np.array([[0.25, 0.40]]),
        radii_m=np.array([0.008]),
        contact=c_wall_el,
        dt_s=1.0e-5,
        n_steps=3000,
        channel_half_width_m=0.028,
    )
    eh = np.asarray(sim_w["total_energy_j"], dtype=float)
    assert np.allclose(eh, eh[0], rtol=4e-4)
