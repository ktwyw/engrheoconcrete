"""Chapter 15: Converging nozzles, non-circular 3DCP dies, and helical annular printheads.

Implements:
    - Two-fluid lubrication + Basterfield-Cogswell extensional entry pressure integration
      along tapering conical 3DCP nozzles P_extrusion(Q).
    - 2D quadrant-symmetric finite-volume viscoplastic cross-section Poisson solver
      -div(eta_eff(|grad u_z|) grad u_z) = G for rectangular and square 3DCP dies
      (single-fluid or two-fluid peripheral lubrication layer), verified at O(h^2)
      against the exact Navier Fourier series for rectangular Newtonian ducts.
    - Exact Newtonian concentric-annulus axial Poiseuille discharge and coupled 1D
      radial finite-volume solver for laminar helical Couette-Poiseuille flow (u_z(r), u_theta(r))
      in rotating-inner-shaft inline 3DCP printheads (demonstrating rotational yield
      unblocking and Gould-number laminar stability checks).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from ._validation import as_int_param, as_real_float, trapezoid_compat
from .constitutive import UnifiedYieldStressFluid
from .pipe_twofluid import TwoFluidPipeConfig, solve_pressure_gradient_for_flow_rate


def nozzle_extrusion_pressure_drop(
    bulk: UnifiedYieldStressFluid,
    lubrication: UnifiedYieldStressFluid,
    r_inlet_m: float,
    r_outlet_m: float,
    nozzle_length_m: float,
    flow_rate_m3_s: float,
    ll_fraction: float = 0.024,
    include_extensional_loss: bool = False,
    n_stations: int = 32,
) -> dict[str, float]:
    """Integrate two-fluid shear pressure drop and optional Basterfield-Cogswell extensional loss in a conical nozzle.

    Combines coaxial two-fluid lubrication shear integration with converging extensional
    entry pressure following Cogswell (1972, Polym. Eng. Sci. 12, 64-73) and Basterfield,
    Lawrence & Adams (2005, Chem. Eng. Sci. 60, 2599-2607).
    """
    as_real_float(r_inlet_m, "r_inlet_m", positive=True)
    as_real_float(r_outlet_m, "r_outlet_m", positive=True)
    as_real_float(nozzle_length_m, "nozzle_length_m", positive=True)
    as_real_float(flow_rate_m3_s, "flow_rate_m3_s")
    as_real_float(ll_fraction, "ll_fraction", non_negative=True, exclusive_max=1.0)
    as_int_param(n_stations, "n_stations", min_value=4)
    if flow_rate_m3_s <= 0.0:
        return {"p_shear_pa": 0.0, "p_extensional_pa": 0.0, "p_total_pa": 0.0}

    z_pts = np.linspace(0.0, nozzle_length_m, n_stations)
    r_pts = r_inlet_m + (r_outlet_m - r_inlet_m) * (z_pts / nozzle_length_m)
    g_pts = np.empty_like(z_pts)
    for idx, r_loc in enumerate(r_pts):
        cfg_loc = TwoFluidPipeConfig(
            bulk=bulk,
            lubrication=lubrication,
            pipe_radius_m=float(r_loc),
            ll_thickness_m=float(ll_fraction * r_loc),
        )
        g_pts[idx] = solve_pressure_gradient_for_flow_rate(cfg_loc, flow_rate_m3_s)

    p_shear = float(trapezoid_compat(g_pts, z_pts))
    p_ext = 0.0
    if include_extensional_loss and r_outlet_m < r_inlet_m:
        # Uniaxial Hencky strain 2 * ln(R_in / R_out) with von Mises / Trouton yield factor sqrt(3) * tau_0
        hencky = 2.0 * np.log(r_inlet_m / r_outlet_m)
        tan_alpha = (r_inlet_m - r_outlet_m) / nozzle_length_m
        edot_exit = (flow_rate_m3_s / (np.pi * (r_outlet_m**3))) * tan_alpha
        sigma_ext = np.sqrt(3.0) * abs(float(bulk.shear_stress(np.sqrt(3.0) * edot_exit)))
        p_ext = float(hencky * sigma_ext)

    return {
        "p_shear_pa": p_shear,
        "p_extensional_pa": p_ext,
        "p_total_pa": p_shear + p_ext,
    }


def rectangular_duct_newtonian_exact_q(
    mu_pa_s: float,
    width_m: float,
    height_m: float,
    grad_p_pa_m: float,
    n_terms: int = 80,
) -> float:
    """Exact Navier Fourier-series volumetric flow rate Q [m^3/s] in a rectangular duct (width W x height H)."""
    as_real_float(mu_pa_s, "mu_pa_s", positive=True)
    as_real_float(width_m, "width_m", positive=True)
    as_real_float(height_m, "height_m", positive=True)
    as_real_float(grad_p_pa_m, "grad_p_pa_m")
    as_int_param(n_terms, "n_terms", min_value=1)
    if grad_p_pa_m <= 0.0:
        return 0.0
    # Ensure a >= b so tanh(k*pi*a/(2*b)) never overflows
    a = max(width_m, height_m)
    b = min(width_m, height_m)
    ks = 2 * np.arange(n_terms) + 1
    series = float(np.sum(np.tanh(0.5 * np.pi * ks * (a / b)) / (ks**5)))
    factor = 1.0 - (192.0 * b / ((np.pi**5) * a)) * series
    return float((grad_p_pa_m * a * (b**3) / (12.0 * mu_pa_s)) * factor)


def solve_2d_rectangular_die_viscoplastic(
    bulk: UnifiedYieldStressFluid,
    width_m: float,
    height_m: float,
    grad_p_pa_m: float,
    nx_half: int = 28,
    ny_half: int = 28,
    m_reg: float = 250.0,
    ll_fluid: UnifiedYieldStressFluid | None = None,
    ll_thickness_m: float = 0.0,
    max_picard: int = 90,
    tol: float = 1e-8,
) -> dict[str, np.ndarray | float]:
    """2D quadrant-symmetric finite-volume viscoplastic solver for rectangular 3DCP dies.

    Solves -div(eta_eff(|grad u_z|) grad u_z) = G on quadrant [0, W/2] x [0, H/2] with
    symmetry Neumann boundaries at x = 0, y = 0 and no-slip Dirichlet walls at x = W/2, y = H/2.
    Supports an optional peripheral lubrication layer of thickness ``ll_thickness_m`` adjacent
    to the outer die walls.
    """
    if width_m <= 0.0 or height_m <= 0.0 or nx_half < 6 or ny_half < 6:
        raise ValueError("Require positive die dimensions and nx_half, ny_half >= 6.")
    a_half = 0.5 * width_m
    b_half = 0.5 * height_m
    dx = a_half / nx_half
    dy = b_half / ny_half
    xc = (np.arange(nx_half) + 0.5) * dx
    yc = (np.arange(ny_half) + 0.5) * dy
    xx, yy = np.meshgrid(xc, yc, indexing="ij")

    if grad_p_pa_m <= 0.0:
        z2 = np.zeros((nx_half, ny_half), dtype=float)
        return {"x_m": xc, "y_m": yc, "uz_m_s": z2, "gdot_s": z2, "q_m3_s": 0.0, "unyielded_area_fraction": 1.0}

    is_ll_cell = np.zeros((nx_half, ny_half), dtype=bool)
    if ll_fluid is not None and ll_thickness_m > 0.0:
        dist_wall = np.minimum(a_half - xx, b_half - yy)
        is_ll_cell = dist_wall <= ll_thickness_m

    def eval_eta_cell(gd_grid: np.ndarray) -> np.ndarray:
        eta_b = np.asarray(bulk.apparent_viscosity_papanastasiou(gd_grid, m_reg=m_reg), dtype=float)
        if ll_fluid is None or ll_thickness_m <= 0.0:
            return eta_b
        eta_l = np.asarray(ll_fluid.apparent_viscosity_papanastasiou(gd_grid, m_reg=m_reg), dtype=float)
        return np.where(is_ll_cell, eta_l, eta_b)

    eta_floor = 1e-30 * max(
        bulk.mu_p,
        bulk.tau_0,
        abs(bulk.k_cons),
        0.0 if ll_fluid is None else max(ll_fluid.mu_p, ll_fluid.tau_0, abs(ll_fluid.k_cons)),
        1e-30,
    )
    u = np.zeros((nx_half, ny_half), dtype=float)
    gdot_c = np.ones((nx_half, ny_half), dtype=float)
    n_tot = nx_half * ny_half

    for it in range(max_picard):
        eta_c = np.maximum(eval_eta_cell(gdot_c), eta_floor)
        mat = lil_matrix((n_tot, n_tot), dtype=float)
        rhs = np.full(n_tot, grad_p_pa_m * dx * dy, dtype=float)

        for i in range(nx_half):
            for j in range(ny_half):
                p = i * ny_half + j
                diag = 0.0

                # West face (x = 0 symmetry if i == 0 => zero flux)
                if i > 0:
                    ew = 2.0 * eta_c[i, j] * eta_c[i - 1, j] / (eta_c[i, j] + eta_c[i - 1, j])
                    cw = ew * dy / dx
                    mat[p, (i - 1) * ny_half + j] -= cw
                    diag += cw

                # East face (x = a_half Dirichlet wall u = 0 at half-cell distance dx/2 if i == nx_half - 1)
                if i < nx_half - 1:
                    ee = 2.0 * eta_c[i, j] * eta_c[i + 1, j] / (eta_c[i, j] + eta_c[i + 1, j])
                    ce = ee * dy / dx
                    mat[p, (i + 1) * ny_half + j] -= ce
                    diag += ce
                else:
                    ce = eta_c[i, j] * dy / (0.5 * dx)
                    diag += ce

                # South face (y = 0 symmetry if j == 0 => zero flux)
                if j > 0:
                    es = 2.0 * eta_c[i, j] * eta_c[i, j - 1] / (eta_c[i, j] + eta_c[i, j - 1])
                    cs = es * dx / dy
                    mat[p, i * ny_half + (j - 1)] -= cs
                    diag += cs

                # North face (y = b_half Dirichlet wall u = 0 at half-cell distance dy/2 if j == ny_half - 1)
                if j < ny_half - 1:
                    en = 2.0 * eta_c[i, j] * eta_c[i, j + 1] / (eta_c[i, j] + eta_c[i, j + 1])
                    cn = en * dx / dy
                    mat[p, i * ny_half + (j + 1)] -= cn
                    diag += cn
                else:
                    cn = eta_c[i, j] * dx / (0.5 * dy)
                    diag += cn

                mat[p, p] = diag

        u_next = spsolve(mat.tocsr(), rhs).reshape((nx_half, ny_half))
        omega = 0.70 if it > 2 else 1.0
        u_upd = omega * u_next + (1.0 - omega) * u

        # Reconstruct cell-centered |grad u| honoring symmetry (du/dx=0 at x=0) and wall u=0 at x=a_half
        du_dx = np.empty_like(u_upd)
        du_dx[1:-1, :] = (u_upd[2:, :] - u_upd[:-2, :]) / (2.0 * dx)
        du_dx[0, :] = (u_upd[1, :] - u_upd[0, :]) / (2.0 * dx)
        du_dx[-1, :] = (-u_upd[-1, :] / (0.5 * dx) + (u_upd[-1, :] - u_upd[-2, :]) / dx) * 0.5

        du_dy = np.empty_like(u_upd)
        du_dy[:, 1:-1] = (u_upd[:, 2:] - u_upd[:, :-2]) / (2.0 * dy)
        du_dy[:, 0] = (u_upd[:, 1] - u_upd[:, 0]) / (2.0 * dy)
        du_dy[:, -1] = (-u_upd[:, -1] / (0.5 * dy) + (u_upd[:, -1] - u_upd[:, -2]) / dy) * 0.5

        gdot_next = np.hypot(du_dx, du_dy)
        rel_change = float(np.linalg.norm(u_upd - u) / max(float(np.linalg.norm(u_upd)), 1e-14))
        u = u_upd
        gdot_c = gdot_next
        if it > 1 and rel_change < tol:
            break

    q_total = 4.0 * float(np.sum(u) * dx * dy)
    tau_thresh = np.where(is_ll_cell, 0.0 if ll_fluid is None else ll_fluid.tau_0, bulk.tau_0)
    tau_mag = eval_eta_cell(gdot_c) * gdot_c
    unyielded_frac = float(np.mean((gdot_c < 2.5 / m_reg) | (tau_mag <= 1.02 * tau_thresh)))
    return {
        "x_m": xc,
        "y_m": yc,
        "uz_m_s": u,
        "gdot_s": gdot_c,
        "q_m3_s": q_total,
        "u_center_m_s": float(u[0, 0]),
        "unyielded_area_fraction": unyielded_frac,
    }


def concentric_annulus_newtonian_exact_q(
    mu_pa_s: float,
    r_inner_m: float,
    r_outer_m: float,
    grad_p_pa_m: float,
) -> float:
    """Exact Lamb / Bird-Stewart-Lightfoot axial Poiseuille discharge Q [m^3/s] in a concentric annulus."""
    if mu_pa_s <= 0.0 or r_inner_m <= 0.0 or r_outer_m <= r_inner_m:
        raise ValueError("Require 0 < r_inner_m < r_outer_m and mu_pa_s > 0.")
    if grad_p_pa_m <= 0.0:
        return 0.0
    kappa = r_inner_m / r_outer_m
    geom_term = 1.0 - (kappa**4) - ((1.0 - kappa**2) ** 2) / np.log(1.0 / kappa)
    return float((np.pi * grad_p_pa_m * (r_outer_m**4) / (8.0 * mu_pa_s)) * geom_term)


def solve_helical_annular_printhead(
    fluid: UnifiedYieldStressFluid,
    r_inner_m: float,
    r_outer_m: float,
    grad_p_pa_m: float,
    omega_inner_rad_s: float,
    rho_kg_m3: float = 2300.0,
    nr: int = 120,
    m_reg: float = 400.0,
    max_iter: int = 120,
    tol: float = 1e-10,
) -> dict[str, np.ndarray | float]:
    """Solve coupled laminar helical Couette-Poiseuille flow (u_z(r), u_theta(r)) in an annular printhead.

    Solves the coupled axisymmetric momentum equations on r in [R_i, R_o]:
        -(1/r) d/dr [ r * eta(gdot) * du_z/dr ]          = G,       u_z(R_i) = u_z(R_o) = 0,
        -(1/r^2) d/dr [ r^3 * eta(gdot) * d(u_theta/r)/dr ] = 0,    w(R_i) = Omega_i, w(R_o) = 0,
    coupled through the 3D second-invariant shear rate gdot(r) = hypot(du_z/dr, r * dw/dr), where w = u_theta / r.
    """
    if r_inner_m <= 0.0 or r_outer_m <= r_inner_m or nr < 16:
        raise ValueError("Require 0 < r_inner_m < r_outer_m and nr >= 16.")

    r_nodes = np.linspace(r_inner_m, r_outer_m, nr + 1)
    dr = float(r_nodes[1] - r_nodes[0])
    r_mid = 0.5 * (r_nodes[:-1] + r_nodes[1:])
    inv_r2_diff = 0.5 * ((1.0 / (r_nodes[:-1] ** 2)) - (1.0 / (r_nodes[1:] ** 2)))

    eta_floor = 1e-30 * max(fluid.mu_p, fluid.tau_0, abs(fluid.k_cons), 1e-30)
    uz = np.zeros(nr + 1, dtype=float)
    w_ang = np.linspace(omega_inner_rad_s, 0.0, nr + 1)
    gdot_mid = np.maximum(np.abs(r_mid * (w_ang[1:] - w_ang[:-1]) / dr), 1.0)

    n_int = nr - 1
    r_int = r_nodes[1:-1]

    for it in range(max_iter):
        eta_mid = np.maximum(np.asarray(fluid.apparent_viscosity_papanastasiou(gdot_mid, m_reg=m_reg), dtype=float), eta_floor)

        # 1. Axial momentum tridiagonal solve for interior nodes uz[1:-1]
        a_z = r_mid * eta_mid / dr
        mat_z = np.zeros((n_int, n_int), dtype=float)
        rhs_z = grad_p_pa_m * r_int * dr
        for k in range(n_int):
            mat_z[k, k] = a_z[k] + a_z[k + 1]
            if k > 0:
                mat_z[k, k - 1] = -a_z[k]
            if k < n_int - 1:
                mat_z[k, k + 1] = -a_z[k + 1]
        uz_int_new = np.linalg.solve(mat_z, rhs_z)

        # 2. Azimuthal angular-velocity solve: r^3 * eta * dw/dr = C_torque => exact radial integral
        shell_ang_comp = inv_r2_diff / eta_mid
        cum_int = np.concatenate([[0.0], np.cumsum(shell_ang_comp)])
        w_new = omega_inner_rad_s * (1.0 - cum_int / cum_int[-1])

        uz_new = np.zeros(nr + 1, dtype=float)
        uz_new[1:-1] = uz_int_new

        omega_rel = 0.75 if it > 2 else 1.0
        uz_upd = omega_rel * uz_new + (1.0 - omega_rel) * uz
        w_upd = omega_rel * w_new + (1.0 - omega_rel) * w_ang

        duz_dr = (uz_upd[1:] - uz_upd[:-1]) / dr
        r_dw_dr = (w_upd[1:] - w_upd[:-1]) / (inv_r2_diff * (r_mid**2))
        gdot_next = np.hypot(duz_dr, r_dw_dr)

        chg = float(
            (np.linalg.norm(uz_upd - uz) + r_outer_m * np.linalg.norm(w_upd - w_ang))
            / max(float(np.linalg.norm(uz_upd) + r_outer_m * np.linalg.norm(w_upd)), 1e-14)
        )
        uz, w_ang, gdot_mid = uz_upd, w_upd, gdot_next
        if it > 1 and chg < tol:
            break

    eta_mid_final = np.maximum(
        np.asarray(fluid.apparent_viscosity_papanastasiou(gdot_mid, m_reg=m_reg), dtype=float),
        eta_floor,
    )
    shell_comp_final = inv_r2_diff / eta_mid_final
    total_ang_comp = float(np.sum(shell_comp_final))
    w_ang = omega_inner_rad_s * (1.0 - np.concatenate([[0.0], np.cumsum(shell_comp_final)]) / total_ang_comp)
    utheta = r_nodes * w_ang
    q_axial = float(2.0 * np.pi * trapezoid_compat(uz * r_nodes, r_nodes))
    torque_per_length = float(2.0 * np.pi * abs(omega_inner_rad_s) / total_ang_comp)

    # Mean apparent Taylor / rotational Reynolds number check (Basso & Franco, 2024 laminar boundary)
    gap = r_outer_m - r_inner_m
    eta_mean = float(np.mean(eta_mid_final))
    re_rot = float(rho_kg_m3 * abs(omega_inner_rad_s) * r_inner_m * gap / max(eta_mean, eta_floor))
    ta_number = float(re_rot * np.sqrt(gap / r_inner_m))

    return {
        "r_m": r_nodes,
        "uz_m_s": uz,
        "utheta_m_s": utheta,
        "gdot_mid_s": gdot_mid,
        "q_axial_m3_s": q_axial,
        "torque_per_m_n": torque_per_length,
        "re_rotational": re_rot,
        "taylor_number": ta_number,
    }
