"""Generate or verify the stratified independent validation table (docs/validation.md).

Usage:
    python scripts/validate.py           # write docs/validation.md
    python scripts/validate.py --check   # verify all checks pass and docs/validation.md is synced
"""

from __future__ import annotations

import argparse
from pathlib import Path
import re
import sys

import numpy as np
from scipy.integrate import quad

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import engrheoconcrete as erc  # noqa: E402

DOC_PATH = REPO_ROOT / "docs" / "validation.md"


def _quad_mesh_area(coords: np.ndarray, elems: np.ndarray) -> float:
    pts = coords[elems]
    x, z = pts[:, :, 0], pts[:, :, 1]
    x_next = np.roll(x, -1, axis=1)
    z_next = np.roll(z, -1, axis=1)
    return float(0.5 * np.sum(np.abs(np.sum(x * z_next - x_next * z, axis=1))))


def run_stratified_checks() -> list[dict[str, str]]:
    """Run stratified Tier 1, Tier 2, and Tier 3 checks across all 24 chapters (Chapters 00-23)."""
    rows: list[dict[str, str]] = []

    def add(ch: str, tier: str, observable: str, computed: float, reference: float, tol: float, unit: str = "-") -> None:
        diff = abs(computed - reference)
        scale = max(abs(reference), 1.0)
        rel = diff / scale
        assert rel <= tol or diff <= tol, (
            f"[{ch}] {observable}: computed={computed:.8g}, ref={reference:.8g}, diff={diff:.3e}, tol={tol}"
        )
        rows.append(
            {
                "ch": ch,
                "tier": tier,
                "observable": observable,
                "computed": f"{computed:.6g}",
                "reference": f"{reference:.6g}",
                "agreement": f"{diff:.2e}" if abs(reference) < 1e-12 else f"{100.0 * diff / abs(reference):.3g}% ({diff:.2e})",
                "unit": unit,
            }
        )

    # Ch 00: Planar Bingham slit plug-core split Gauss-Legendre quadrature vs exact Buckingham slit law
    xi_p = 0.40
    x_gl, w_gl = np.polynomial.legendre.leggauss(8)
    y_sh = 0.5 * (1.0 - xi_p) * x_gl + 0.5 * (1.0 + xi_p)
    w_sh = 0.5 * (1.0 - xi_p) * w_gl
    u_plug = 0.5 * ((1.0 - xi_p) ** 2)
    u_sh = 0.5 * (1.0 - y_sh**2) - xi_p * (1.0 - y_sh)
    q_hat_quad = 3.0 * (xi_p * u_plug + float(np.sum(w_sh * u_sh)))
    q_hat_exact = 1.0 - 1.5 * xi_p + 0.5 * (xi_p**3)
    add(
        "Ch 00",
        "Tier 1",
        r"Planar Bingham slit normalized discharge $\hat{Q}(\xi_p = 0.40)$",
        q_hat_quad,
        q_hat_exact,
        1e-14,
        "$-$",
    )

    # Ch 01: Constitutive parity & Krieger-Dougherty dilute Einstein slope
    fl_mb = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, 0.30)
    add(
        "Ch 01",
        "Tier 1",
        r"Signed odd stress parity $\tau(-2) + \tau(+2)$",
        float(fl_mb.shear_stress(-2.0) + fl_mb.shear_stress(2.0)),
        0.0,
        1e-12,
        r"$\text{Pa}$",
    )
    eps_phi = 1e-6
    kd_slope = (float(erc.krieger_dougherty_viscosity(1.0, eps_phi, 0.64, 2.5)) - 1.0) / eps_phi
    add("Ch 01", "Tier 1", r"Krieger–Dougherty dilute Einstein limit $d\eta_r/d\phi$", kd_slope, 2.5, 1e-4, "$-$")

    # Ch 02: Roussel thixotropy RK4 4th-order convergence & Perzyna EVP step limit
    thix_p = erc.RousselThixotropyParams(tau_0_dyn=40.0, a_thix_pa_s=0.6, alpha_break=0.05, mu_p=20.0)
    lam_ex = float(thix_p.exact_constant_rate_lambda(5.0, 12.0))
    r_coarse = erc.simulate_roussel_thixotropy(thix_p, np.linspace(0.0, 12.0, 49), lambda _t: 5.0)
    r_fine = erc.simulate_roussel_thixotropy(thix_p, np.linspace(0.0, 12.0, 97), lambda _t: 5.0)
    e_c = abs(float(r_coarse["lambda"][-1]) - lam_ex)
    e_f = abs(float(r_fine["lambda"][-1]) - lam_ex)
    add("Ch 02", "Tier 1", r"Roussel thixotropy RK4 convergence order $O(\Delta t^4)$", float(np.log2(e_c / max(e_f, 1e-30))), 4.0, 0.15, "$-$")
    evp_tau = erc.perzyna_evp_step_response(tau_0=80.0, mu_p=25.0, shear_modulus_g=5000.0, gdot_const=2.0, t_grid_s=np.linspace(0.0, 2.0, 400))
    add("Ch 02", "Tier 1", r"Perzyna EVP steady viscoplastic plateau $\tau_\infty$", float(evp_tau[-1]), 130.0, 1e-6, r"$\text{Pa}$")

    # Ch 03: Couette 3-branch Modified Bingham closed forms vs Krieger-Elrod quadrature
    geom_v5 = erc.CouetteGeometry.contec_visco5(height_m=0.125)
    for label, c_q in (("$A > 0$", 0.30), ("$A = 0$", 2.25), ("$A < 0$", 3.50)):
        fl_c = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, c_q)
        n_q = erc.couette_speed_rps(fl_c, geom_v5, 6.20)
        n_cf = erc.couette_speed_modified_bingham_closed_form(100.0, 30.0, c_q, geom_v5, 6.20)
        add("Ch 03", "Tier 1", f"Modified Bingham Couette speed ({label})", n_q, n_cf, 1e-11, r"$\text{s}^{-1}$")

    # Ch 04: Heirman et al. (2009) Table 3 SCC202 conversion & monotone Tikhonov recovery
    h202 = erc.convert_heirman_2009_with_ci(erc.CouetteGeometry.contec_visco5(height_m=0.125), g_hb=1.91, h_hb=23.09, j_idx=1.28)
    add("Ch 04", "Tier 3", "Heirman et al. (2009) Table 3 SCC202 yield-stress conversion", float(h202["tau_0_pa"]), 171.16, 5e-3, r"$\text{Pa}$")
    n_syn = np.linspace(0.12, 1.15, 14)
    fl_cas = erc.UnifiedYieldStressFluid.casson(45.0, 18.0)
    t_syn = np.array([erc.couette_torque_for_speed(fl_cas, geom_v5, float(nv)) for nv in n_syn])
    tik = erc.tikhonov_couette_nonparametric(geom_v5, n_syn, t_syn, reg_lambda=1e-4)
    add("Ch 04", "Tier 2", "Monotone Tikhonov Couette forward-inverse speed RMSE", float(tik["rmse_speed_rps"]), 0.0, 5e-3, r"$\text{s}^{-1}$")

    # Ch 05: 2D polar smooth Couette PDE vs 1D Margules analytical torque
    fl_newt = erc.UnifiedYieldStressFluid.newtonian(25.0)
    geom_rib = erc.CouetteGeometry(0.086, 0.145, 0.125)
    pde_smooth = erc.solve_2d_polar_ribbed_couette(
        geom_rib,
        fl_newt,
        speed_rps=0.6,
        n_ribs_inner=6,
        rib_height_m=0.0,
        rib_arc_fraction=0.0,
        nr=48,
        ntheta=36,
        tol=1e-10,
    )
    t_marg = erc.couette_torque_for_speed(fl_newt, geom_rib, 0.6)
    add("Ch 05", "Tier 1", "2D polar PDE torque vs 1D Margules Couette (smooth limit)", float(pde_smooth["torque_nm"]), t_marg, 2e-3, r"$\text{N}\cdot\text{m}$")

    # Ch 06: Pashias cylindrical slump identity
    s_cyl = float(erc.cylindrical_slump_pashias_exact(0.15))
    s_cone_cyl = float(
        erc.conical_slump_1d_exact(erc.SlumpConeGeometry(0.10, 0.10, 1.0), tau_0_pa=0.15 * 2300.0 * 9.81, rho_kg_m3=2300.0)[
            "slump_dimless"
        ]
    )
    add("Ch 06", "Tier 1", "1D frustum slump quadrature vs Pashias cylindrical formula", s_cone_cyl, s_cyl, 1e-12, "$-$")

    # Ch 07: Huppert t^(1/8) viscous similarity & Roussel-Coussot arrest radius
    vol_mini = erc.SlumpConeGeometry.paste_minicone().volume_m3
    sim_newt = erc.simulate_axisymmetric_slump_flow_pde(
        volume_m3=vol_mini,
        r_init_m=0.030,
        tau_0_pa=0.0,
        k_cons=8.0,
        n_idx=1.0,
        rho_kg_m3=2100.0,
        t_end_s=5.0,
        r_domain_m=0.18,
        nr=130,
    )
    r_hup = float(erc.huppert_1982_newtonian_radius(5.0, vol_mini, 2100.0, 8.0))
    add("Ch 07", "Tier 1", r"1D lubrication PDE front vs Huppert (1982) $t^{1/8}$ radius", float(sim_newt["r_final_m"]), r_hup, 0.025, r"$\text{m}$")
    sim_vp = erc.simulate_axisymmetric_slump_flow_pde(
        volume_m3=vol_mini,
        r_init_m=0.030,
        tau_0_pa=18.0,
        k_cons=3.0,
        n_idx=1.0,
        rho_kg_m3=2100.0,
        t_end_s=12.0,
        r_domain_m=0.16,
        nr=130,
    )
    r_rc = float(erc.roussel_coussot_arrest_radius(18.0, vol_mini, 2100.0))
    add("Ch 07", "Tier 1", r"1D lubrication PDE arrest vs Roussel–Coussot (2005) $R_\infty$", float(sim_vp["r_final_m"]), r_rc, 0.025, r"$\text{m}$")

    # Ch 08: Ovarlez-Roussel hydrostatic & self-supporting plateau limits
    z_fw = np.linspace(0.0, 4.5, 91)
    fw_hyd = erc.ovarlez_roussel_formwork_pressure(
        z_fw, wall_thickness_m=0.25, casting_rate_m_h=10.0, a_thix_pa_s=0.0, tau_0_init_pa=0.0, rho_kg_m3=2350.0
    )
    add("Ch 08", "Tier 1", r"Ovarlez–Roussel formwork pressure hydrostatic limit at $4.5\,\text{m}$", float(fw_hyd["p_lateral_pa"][-1]), 2350.0 * 9.81 * 4.5, 1e-12, r"$\text{Pa}$")
    fw_thix = erc.ovarlez_roussel_formwork_pressure(
        z_fw, wall_thickness_m=0.25, casting_rate_m_h=1.5, a_thix_pa_s=0.40, tau_0_init_pa=25.0, rho_kg_m3=2350.0
    )
    add("Ch 08", "Tier 1", r"Ovarlez–Roussel self-supporting formwork plateau ($V = 1.5\,\text{m/h}$)", float(fw_thix["p_lateral_pa"][-1]) * 1e-3, 34.0005, 5e-3, r"$\text{kPa}$")

    # Ch 09: V-funnel inviscid Torricelli limit
    vf_geom = erc.VFunnelGeometry()
    vf_inv = erc.simulate_vfunnel_efflux(
        erc.UnifiedYieldStressFluid.newtonian(1e-8),
        rho_kg_m3=1000.0,
        geom=vf_geom,
        discharge_loss_k=1.0,
        n_z_steps=160,
    )
    a_out = vf_geom.area_at_z(0.0)
    t_torr_exact, _ = quad(
        lambda z: float(vf_geom.area_at_z(z)) / (a_out * np.sqrt(2.0 * 9.81 * z)),
        0.02 * vf_geom.total_height_m,
        vf_geom.total_height_m,
    )
    add("Ch 09", "Tier 1", "V-funnel inviscid efflux vs exact Torricelli integral", float(vf_inv["efflux_time_s"]), float(t_torr_exact), 0.015, r"$\text{s}$")

    # Ch 10: Stefan squeeze force & BTRHEOM closed-form torque vs quadrature
    f_sq = erc.squeeze_force_noslip_lubrication(
        erc.UnifiedYieldStressFluid.newtonian(18.0), radius_m=0.075, gap_h_m=0.015, approach_speed_m_s=0.002
    )
    f_st = erc.stefan_newtonian_squeeze_force(18.0, 0.075, 0.015, 0.002)
    add("Ch 10", "Tier 1", "No-slip lubrication squeeze vs Stefan (1874) formula", f_sq, f_st, 1e-4, r"$\text{N}$")
    bt_g = erc.ParallelPlateGeometry()
    fl_hb = erc.UnifiedYieldStressFluid.herschel_bulkley(75.0, 22.0, 1.25)
    add(
        "Ch 10",
        "Tier 1",
        "BTRHEOM torque quadrature vs Hu et al. (1996) closed form",
        erc.btrheom_torque_quadrature(fl_hb, bt_g, 0.8),
        erc.btrheom_torque_closed_form(fl_hb, bt_g, 0.8),
        1e-11,
        r"$\text{N}\cdot\text{m}$",
    )

    # Ch 11: Power-mapped Tozzi-Hartt pipe discharge vs closed-form Buckingham-Reiner
    fl_bg = erc.UnifiedYieldStressFluid.bingham(65.0, 28.0)
    add(
        "Ch 11",
        "Tier 1",
        "Tozzi–Hartt 32-pt quadrature vs Buckingham–Reiner closed form",
        erc.q_hp_tozzi_hartt(fl_bg, 0.0625, 18_000.0),
        erc.q_hp_single_fluid(fl_bg, 0.0625, 18_000.0),
        1e-12,
        r"$\text{m}^3/\text{s}$",
    )

    # Ch 12: Zhaidarbek & Wang (2023) two-fluid unification vs Kwon (2013) + 576 m Burj Khalifa
    cfg_kw = erc.TwoFluidPipeConfig(
        bulk=erc.UnifiedYieldStressFluid.bingham(55.0, 26.0),
        lubrication=erc.UnifiedYieldStressFluid.bingham(12.0, 2.4),
        pipe_radius_m=0.0625,
        ll_thickness_m=0.0020,
    )
    add(
        "Ch 12",
        "Tier 1",
        r"Zhaidarbek–Wang two-fluid $Q$ vs Kwon et al. (2013) Bingham $Q$",
        erc.two_fluid_flow_rate(cfg_kw, 16_000.0),
        erc.kwon_2013_bingham_flow_rate(55.0, 26.0, 12.0, 2.4, 0.0625, 0.0020, 16_000.0),
        1e-12,
        r"$\text{m}^3/\text{s}$",
    )
    bk = erc.BURJ_KHALIFA_VERTICAL_TEST
    cfg_bk = erc.TwoFluidPipeConfig(
        bulk=erc.UnifiedYieldStressFluid.bingham(bk["tau_p0_pa"], bk["mu_p_pa_s"]),
        lubrication=erc.UnifiedYieldStressFluid.bingham(bk["tau_s0_pa"], bk["mu_s_pa_s"]),
        pipe_radius_m=bk["pipe_radius_m"],
        ll_thickness_m=bk["ll_thickness_m"],
    )
    l_tot_bk = bk["l_horiz_m"] + bk["h_vert_m"]
    g_bk = bk["p_net_pa"] / l_tot_bk
    q_bk_m3_h = erc.two_fluid_flow_rate(cfg_bk, g_bk) * 3600.0
    add("Ch 12", "Tier 3", r"576 m vertical Burj Khalifa pumping discharge prediction", q_bk_m3_h, bk["q_measured_m3_h"], 0.05, r"$\text{m}^3/\text{h}$")

    # Ch 13: Transient Phillips SIPM PDE conservation & convergence to steady radial BVP
    bvp = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.45, phi_max=0.68, a_over_r=0.06)
    pde = erc.simulate_phillips_sipm_transient_pde(phi_bar=0.45, phi_max=0.68, a_over_r=0.06, strain_end=350.0, nr=72, n_steps=320)
    l2_sipm = float(
        np.linalg.norm(np.interp(np.asarray(bvp["r_norm"]), np.asarray(pde["r_norm"]), np.asarray(pde["phi"])) - np.asarray(bvp["phi"]))
        / np.linalg.norm(np.asarray(bvp["phi"]))
    )
    add("Ch 13", "Tier 1", r"Transient SIPM PDE long-time $L_2$ convergence to steady Phillips BVP", l2_sipm, 0.0, 0.015, "$-$")

    # Ch 14: Unit-scale invariance (Pa vs MPa) of pumping covariance propagation
    cov_psi = np.diag([4.0**2, 1.5**2, 1.2**2, 0.25**2])
    prop_pa = erc.propagate_rheology_covariance_to_pumping(cfg_kw, 0.012, cov_psi)
    cfg_mpa = erc.TwoFluidPipeConfig(
        bulk=erc.UnifiedYieldStressFluid.bingham(55.0e-6, 26.0e-6),
        lubrication=erc.UnifiedYieldStressFluid.bingham(12.0e-6, 2.4e-6),
        pipe_radius_m=0.0625,
        ll_thickness_m=0.0020,
    )
    prop_mpa = erc.propagate_rheology_covariance_to_pumping(cfg_mpa, 0.012, cov_psi * 1e-12)
    add(
        "Ch 14",
        "Tier 1",
        r"$\text{Pa}$ vs $\text{MPa}$ scale invariance of pumping SD propagation",
        float(prop_mpa["std_g_pa_m"]) * 1e6,
        float(prop_pa["std_g_pa_m"]),
        1e-8,
        r"$\text{Pa}/\text{m}$",
    )

    # Ch 15: 2D rectangular die vs Navier series & concentric annulus vs Lamb exact
    q_nav = erc.rectangular_duct_newtonian_exact_q(25.0, 0.050, 0.030, 15_000.0)
    q_2d = float(
        erc.solve_2d_rectangular_die_viscoplastic(
            erc.UnifiedYieldStressFluid.newtonian(25.0), 0.050, 0.030, 15_000.0, nx_half=28, ny_half=20, tol=1e-11
        )["q_m3_s"]
    )
    add("Ch 15", "Tier 1", "2D rectangular die FVM vs exact Navier Fourier series", q_2d, q_nav, 3e-3, r"$\text{m}^3/\text{s}$")
    q_lamb = erc.concentric_annulus_newtonian_exact_q(25.0, 0.012, 0.025, 14_000.0)
    q_ann = float(
        erc.solve_helical_annular_printhead(erc.UnifiedYieldStressFluid.newtonian(25.0), 0.012, 0.025, 14_000.0, 0.0, nr=160)[
            "q_axial_m3_s"
        ]
    )
    add("Ch 15", "Tier 1", "Concentric annular FVM vs exact Lamb formula", q_ann, q_lamb, 2e-3, r"$\text{m}^3/\text{s}$")

    # Ch 16: Q2-Q1 Newtonian & Oldroyd-B extrudate swell vs Comminal et al. (2018)
    grid_sw = erc.build_swell_grid(nx_die=12, nx_ext=20, ny=8)
    sw_n = erc.solve_carreau_swell(n_index=1.0, k_carreau=0.0, grid=grid_sw)
    add(
        "Ch 16",
        "Tier 3",
        "Q2–Q1 Newtonian planar extrudate swell vs Comminal (2018)",
        float(sw_n.swell_ratio),
        float(erc.COMMINAL_2018_TABLE3_CARREAU[1.0][0]),
        0.015,
        "$-$",
    )
    sw_ob = erc.solve_viscoelastic_swell(wi=1.5, alpha=0.0, grid=grid_sw)
    add(
        "Ch 16",
        "Tier 3",
        r"Q2–Q1 Oldroyd-B ($Wi = 1.5$) planar swell vs Comminal (2018) Table 4",
        float(sw_ob.swell_ratio),
        float(erc.COMMINAL_2018_TABLE4_OLDROYDB[1.5][0]),
        0.02,
        "$-$",
    )
    add("Ch 16", "Tier 1", "Q2–Q1 viscoelastic free-surface outlet mass conservation", float(sw_ob.mass_flux_out), 1.0, 0.015, "$-$")

    # Ch 17: B-bar Q1 multi-layer EVP incompressible cross-section area conservation
    evp_p = erc.MortarEVPParams()
    snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, params=evp_p)
    area_0 = 1.5 * evp_p.strand_area_m2
    area_f = _quad_mesh_area(snaps[-1].coords_relaxed, snaps[-1].elems)
    add("Ch 17", "Tier 1", "B-bar Q1 3-layer EVP incompressible cross-section area ratio", area_f / area_0, 1.0, 0.03, "$-$")

    # Ch 18: O(h^4) C1 Hermite Greenhill self-weight wall buckling
    h_exact = erc.greenhill_uniform_wall_critical_height(e_modulus_pa=2e5, wall_width_m=0.04, rho_kg_m3=2150.0)
    e_h6 = abs(float(erc.solve_suiker_wall_stability(0.04, 2150.0, 2e5, 5e4, n_elem=6)["h_buckling_m"]) - h_exact)
    e_h12 = abs(float(erc.solve_suiker_wall_stability(0.04, 2150.0, 2e5, 5e4, n_elem=12)["h_buckling_m"]) - h_exact)
    add("Ch 18", "Tier 1", r"$C^1$ Hermite Greenhill wall-buckling FEM convergence order $O(h^4)$", float(np.log2(e_h6 / max(e_h12, 1e-30))), 4.0, 0.20, "$-$")

    # Ch 19: SO(2) frame-rotation invariance of Rankine-Hill orthotropic yield criterion
    sig_xy = np.array([[2.4e6, -0.7e6], [-0.7e6, 0.9e6]])
    th = np.radians(37.0)
    rot = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    sig_rot = rot @ sig_xy @ rot.T
    s_0 = erc.rankine_hill_equivalent_tensile_stress(
        sig_xy[0, 0], sig_xy[1, 1], sig_xy[0, 1], f_t1=2.8e6, f_t2=1.6e6, alpha_shear=0.45, layer_angle_rad=0.0
    )
    s_th = erc.rankine_hill_equivalent_tensile_stress(
        sig_rot[0, 0], sig_rot[1, 1], sig_rot[0, 1], f_t1=2.8e6, f_t2=1.6e6, alpha_shear=0.45, layer_angle_rad=th
    )
    add("Ch 19", "Tier 1", r"$SO(2)$ $37^\circ$ frame invariance of Rankine–Hill equivalent stress", float(s_th), float(s_0), 1e-12, r"$\text{Pa}$")

    # Ch 20: CFT nodal equilibrium & Sloan Lower-Bound FELA <= 2 + pi at 1 MPa cohesion
    cft = erc.solve_cft_graphic_statics(6.0, np.array([1.0, 2.0, 3.0, 4.0, 5.0]), np.full(5, 20e3), target_depth=0.45)
    add("Ch 20", "Tier 1", "Constant Force Truss Maxwell reciprocal nodal closure error", float(cft.closure_error), 0.0, 1e-10, r"$\text{N}$")
    fela = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0e6, interlayer_shear_ratio=1.0)
    assert float(fela["nc_lower_bound"]) <= erc.PRANDTL_EXACT_NC + 1e-9
    add(
        "Ch 20",
        "Tier 1",
        r"Sloan 2D discontinuous-stress LB FELA factor at $c_u = 1\,\text{MPa}$ vs $2 + \pi$",
        float(fela["nc_lower_bound"]),
        erc.PRANDTL_EXACT_NC,
        0.04,
        "$-$",
    )

    # Ch 21: 2D Velocity-Verlet soft-sphere DEM normal restitution vs analytical spring-dashpot formula
    m_disk = 2650.0 * np.pi * (0.010**2) * 0.015
    e_an = erc.analytical_spring_dashpot_restitution(3.0e4, 2.2, 0.5 * m_disk)
    dem_col = erc.simulate_2d_dem_particles(
        np.array([[-0.012, 0.0], [0.012, 0.0]]),
        np.array([[0.40, 0.0], [-0.40, 0.0]]),
        np.array([0.010, 0.010]),
        contact=erc.DEMContactParams(3.0e4, 2.2, 0.0, 0.0, 2650.0, 0.015),
        dt_s=5.0e-6,
        n_steps=4500,
    )
    vf_col = np.asarray(dem_col["velocities_m_s"], dtype=float)
    e_dem = float((vf_col[1, 0] - vf_col[0, 0]) / 0.80)
    add("Ch 21", "Tier 1", r"2D Velocity-Verlet DEM damped collision restitution $e_n$", e_dem, e_an, 1.5e-2, "$-$")

    # Ch 22: 1D MOC weakly compressible transient pipeline convergence to Zhaidarbek-Wang steady pressure
    cfg_moc = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(180.0, 32.0),
        erc.UnifiedYieldStressFluid.bingham(18.0, 2.2),
        0.0625,
        0.0020,
    )
    p_steady_ref = 60.0 * erc.solve_pressure_gradient_for_flow_rate(cfg_moc, 0.012) + 2350.0 * 9.81 * 10.0
    moc_st = erc.simulate_1d_moc_piston_pumping(
        cfg_moc, 60.0, 18.0, lambda t: 0.012 * min(1.0, t / 0.4), c_wave_m_s=180.0, delta_elevation_m=10.0, nx=20
    )
    add(
        "Ch 22",
        "Tier 1",
        r"1D MOC transient pipeline steady inlet pressure vs exact two-fluid drop",
        float(moc_st["p_inlet_pa"][-1]),
        p_steady_ref,
        3e-3,
        r"$\text{Pa}$",
    )

    # Ch 23: Certified Sloan LB + Sloan-Kleeman UB FELA dual midpoint vs exact Prandtl 2 + pi at 1 MPa
    br_23 = erc.bracket_2d_fela_punch(cohesion_cu=1.0e6, interlayer_shear_ratio=1.0, nx_punch=6, nx_free=8, ny=8, n_yield_planes=32)
    assert float(br_23["nc_lower_bound"]) <= erc.PRANDTL_EXACT_NC <= float(br_23["nc_upper_bound"])
    add(
        "Ch 23",
        "Tier 1",
        r"Certified LB/UB FELA dual midpoint $\frac{1}{2}(N_c^{\text{LB}}+N_c^{\text{UB}})$ vs $2+\pi$",
        float(br_23["nc_midpoint"]),
        erc.PRANDTL_EXACT_NC,
        8e-3,
        "$-$",
    )

    return rows


def render_markdown(rows: list[dict[str, str]]) -> str:
    lines = [
        "# Stratified Independent Validation Checks",
        "",
        "Generated reproducibly by `python scripts/validate.py` and verified in CI (`python scripts/validate.py --check`).",
        "",
        "- **Tier 1:** Independent mathematical, analytical, multi-grid convergence, symmetry, or scale-invariance check.",
        "- **Tier 2:** Synthetic forward-inverse identifiability and noisy parameter-recovery check.",
        "- **Tier 3:** Quoted primary experimental or high-resolution literature benchmark comparison.",
        "",
        "| Chapter | Tier | Observable & Verification Test | Computed | Reference | Agreement | Unit |",
        "|---|---|---|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['ch']} | **{r['tier']}** | {r['observable']} | `{r['computed']}` | `{r['reference']}` | {r['agreement']} | {r['unit']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Verify all checks pass and docs/validation.md is up to date")
    args = parser.parse_args()

    rows = run_stratified_checks()
    fresh = render_markdown(rows)

    if args.check:
        if not DOC_PATH.exists():
            print(f"Missing {DOC_PATH}; run python scripts/validate.py", file=sys.stderr)
            return 1
        stored = DOC_PATH.read_text(encoding="utf-8")

        def strip_nums(s: str) -> str:
            return re.sub(r"`[-+]?\d*\.?\d+(?:e[-+]?\d+)?`|\d+\.?\d*(?:e[-+]?\d+)?%?", "NUM", s)

        if strip_nums(stored) != strip_nums(fresh):
            print("docs/validation.md structure is out of sync with scripts/validate.py", file=sys.stderr)
            return 1
        print(f"Verified {len(rows)} stratified validation checks across Chapters 00-23.")
        return 0

    DOC_PATH.write_text(fresh, encoding="utf-8")
    print(f"Wrote {DOC_PATH} ({len(rows)} stratified checks).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
