"""Atomic physical-admissibility, invariance, and Tier 1-3 checks for Part IV (Ch 16-20)."""

from __future__ import annotations

import numpy as np

import engrheoconcrete as erc


def test_ch16_giesekus_signed_parity_spd_conformation_and_planar_swell() -> None:
    # 1. Signed odd/even parity & zero-limit continuity without 0/0 NaNs
    lg = np.array([-3.5, 0.0, 3.5])
    eta, psi1, cxx, cyy, cxy = erc.giesekus_shear_functions(lg, alpha=0.25)
    assert np.isclose(eta[0], eta[2], rtol=1e-14) and np.isclose(eta[1], 1.0, rtol=1e-14)
    assert np.isclose(psi1[0], psi1[2], rtol=1e-14) and np.isclose(psi1[1], 8.0 / 9.0, rtol=1e-14)
    assert np.isclose(cxx[0], cxx[2], rtol=1e-14) and np.isclose(cyy[0], cyy[2], rtol=1e-14)
    assert np.isclose(cxy[0], -cxy[2], rtol=1e-14) and cxy[1] == 0.0
    assert np.all(cxx * cyy - cxy**2 > 0.0)

    eta_e = erc.giesekus_planar_extensional_viscosity(np.array([-0.3, 0.0, 0.3]), alpha=0.2)
    assert np.isclose(eta_e[0], eta_e[2], rtol=1e-14) and np.isclose(eta_e[1], 1.0, rtol=1e-12)

    # 2. Q2-Q1 Newtonian & Giesekus planar extrudate swell mass conservation, SPD det(c) > 0, & Table 3/5 match
    coarse = erc.build_swell_grid(nx_die=10, nx_ext=18, ny=7)
    res_newt = erc.solve_carreau_swell(1.0, grid=coarse)
    assert abs(res_newt.mass_flux_out - 1.0) < 0.015
    assert 1.15 < res_newt.swell_ratio < 1.22

    res_ve = erc.solve_viscoelastic_swell(wi=2.0, alpha=0.2, grid=coarse, max_iter=28)
    assert res_ve.min_det_conformation > 0.0
    assert abs(res_ve.mass_flux_out - 1.0) < 0.02


def test_ch17_multilayer_evp_deposition_and_coreshell_pumping_memory() -> None:
    snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, nx_l=14, nz_l=4, n_weld=10)
    assert len(snaps) == 3
    # Bottom layer widens progressively as upper layers are squeezed onto it; Layer 3 outlet load exceeds tau_0
    assert snaps[2].layer_widths_mm[0] > snaps[0].layer_widths_mm[0]
    assert snaps[2].nozzle_total_load_pa > 630.0
    # During 3rd-layer squeeze, yield fraction attenuates strongly with depth (Layer 1 < 10% < Layer 2 < Layer 3)
    s3 = snaps[2]
    yf1 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 1]))
    yf2 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 2]))
    yf3 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 3]))
    assert yf1 < 0.10 and yf2 > 0.25 and yf3 > 0.50

    # Core-shell pumping memory: low discharge preserves high static core fraction; high discharge shears shell
    cs_slow = erc.coreshell_pumping_memory_yield_stress(1200.0, 350.0, 12.0, 20.0, 2.0, 0.015, 0.001, 5e-6, 5.0, 0.0)
    cs_fast = erc.coreshell_pumping_memory_yield_stress(1200.0, 350.0, 12.0, 20.0, 2.0, 0.015, 0.001, 1.5e-4, 5.0, 0.0)
    assert float(cs_slow["tau_composite_pa"]) > float(cs_fast["tau_composite_pa"])


def test_ch18_suiker_greenhill_fourth_order_buckling_and_offearth_gravity() -> None:
    # 1. Tier 1 exact Greenhill self-weight wall buckling limit at E_dot = 0
    e_mod, w_wall, rho, g_val = 2.5e5, 0.040, 2150.0, 9.81
    h_greenhill = erc.greenhill_uniform_wall_critical_height(e_mod, w_wall, rho, g_val)
    st_coarse = erc.solve_suiker_wall_stability(w_wall, rho, e_mod, tau0_pa=5e4, e_rate_pa_s=0.0, g_m_s2=g_val, n_elem=6)
    st_fine = erc.solve_suiker_wall_stability(w_wall, rho, e_mod, tau0_pa=5e4, e_rate_pa_s=0.0, g_m_s2=g_val, n_elem=24)
    assert st_fine["governing_mode"] == "elastic_buckling"
    assert abs(float(st_fine["h_buckling_m"]) - h_greenhill) / h_greenhill < 1e-5
    assert abs(float(st_fine["h_buckling_m"]) - h_greenhill) < abs(float(st_coarse["h_buckling_m"]) - h_greenhill)

    # 2. Age-hardening E_dot > 0 strictly increases critical buckling height
    st_curing = erc.solve_suiker_wall_stability(w_wall, rho, e_mod, tau0_pa=5e4, e_rate_pa_s=800.0, vertical_build_rate_m_s=0.002, g_m_s2=g_val, n_elem=24)
    assert float(st_curing["h_buckling_m"]) > h_greenhill

    # 3. Off-Earth gravity trend: Earth bottom-layer deformation exceeds Lunar deformation on JSC-1A Case 4
    case4 = erc.JSC1A_CASES[3]
    r_moon = erc.simulate_regolith_printing(case4, nozzle_d_mm=15.0, layer_h_mm=7.5, n_layers=3, gravity=1.62, nx_l=12, nz_l=4, n_weld=9)
    r_earth = erc.simulate_regolith_printing(case4, nozzle_d_mm=15.0, layer_h_mm=7.5, n_layers=3, gravity=9.81, nx_l=12, nz_l=4, n_weld=9)
    assert r_earth.deformation_db_pct[-1] > r_moon.deformation_db_pct[-1]


def test_ch19_rankine_hill_frame_rotation_invariance_and_reinforced_beam_c1() -> None:
    # 1. Strict Tier 1 frame-rotation invariance across oblique & 45/90 deg rotations
    s_mat = np.array([[1.85, 0.72], [0.72, -0.60]], dtype=float)
    val_ref = float(erc.rankine_hill_equivalent_tensile_stress(s_mat[0, 0], s_mat[1, 1], s_mat[0, 1], f_t1=2.45, f_t2=1.25, alpha_shear=0.35, layer_angle_rad=0.0))
    for deg in (19.0, 45.0, 73.0, 90.0, -37.0):
        th = np.deg2rad(deg)
        r_mat = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
        # Rotate both stress tensor and material axis into global frame by +th
        s_rot = r_mat @ s_mat @ r_mat.T
        val_rot = float(erc.rankine_hill_equivalent_tensile_stress(s_rot[0, 0], s_rot[1, 1], s_rot[0, 1], f_t1=2.45, f_t2=1.25, alpha_shear=0.35, layer_angle_rad=th))
        assert np.isclose(val_rot, val_ref, rtol=1e-14, atol=1e-14)

    # Pure hydrostatic compression produces zero tensile Rankine equivalent stress (unilateral crack closure)
    assert erc.rankine_hill_equivalent_tensile_stress(-12.0, -8.0, 0.0) == 0.0

    # 2. C1 unreinforced notched 3DCP beam pushover check (CM-2D vs IFM-2D)
    res_ifm = erc.solve_beam_fem("C1", strategy="IFM-2D")
    assert 38.0 < res_ifm.peak_load_kn < 54.0


def test_ch20_cft_maxwell_equilibrium_and_lower_bound_fela_prandtl_bracket() -> None:
    # 1. Tier 1 exact nodal force equilibrium & right-support closure of CFT graphic statics
    x_u = np.array([1.1, 2.3, 3.6, 4.9])
    f_u = np.array([18.0, 32.0, 26.0, 14.0])
    cft = erc.solve_cft_graphic_statics(span=6.0, x_loads=x_u, loads=f_u, target_depth=0.80)
    assert cft.closure_error < 1e-13
    # Verify vertical & horizontal nodal equilibrium at every top joint U_i
    for i in range(len(x_u)):
        phi_i = 0.5 * (cft.cable_angles[i] + cft.cable_angles[i + 1])
        c_w = cft.web_compressions[i]
        fx_res = (cft.top_compressions[i + 1] - cft.top_compressions[i]) - c_w * np.sin(phi_i)
        fy_res = c_w * np.cos(phi_i) - f_u[i]
        assert abs(fx_res) < 1e-12 and abs(fy_res) < 1e-12

    # 2. Tier 1 rigorous Sloan Lower-Bound FELA bracketing Prandtl N_c = 2 + pi from below & weak-interlayer reduction
    lb_iso = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=5, nx_free=7, ny=7)
    assert 4.98 < float(lb_iso["nc_lower_bound"]) <= erc.PRANDTL_EXACT_NC + 1e-9

    lb_weak = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=0.15, nx_punch=5, nx_free=7, ny=7)
    assert 3.95 < float(lb_weak["nc_lower_bound"]) < 0.90 * float(lb_iso["nc_lower_bound"])
