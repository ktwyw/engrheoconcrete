"""Chapter 16: Viscoelastic and pseudoplastic extrudate swell at the nozzle exit.

Implements:
    - Roussel (2018, CCR 112, 76-85) dimensionless gravity/yield regime classification
      distinguishing "infinite-brick" unsheared extrusion from "free-flow" spreading.
    - Exact analytical Giesekus (1982) and Oldroyd-B steady viscometric (eta, Psi_1, c)
      and planar extensional viscosity (eta_E) functions with strict signed odd/even
      parity and cancellation-free zero-rate limits, plus Tanner's planar swell relation.
    - Vectorized 2D Taylor-Hood (Q2-Q1) body-fitted free-surface creeping-flow FEM
      coupled with kinematic streamline free-surface iteration and unconditionally
      SPD-preserving Strang-split Lie-group conformation transport (F * c * F^T +
      exact Riccati eigen-relaxation) for Carreau, Oldroyd-B, and Giesekus fluids
      (Comminal, Pimenta, Hattel, Alves & Spangenberg, 2018, JNNFM 252, 1-18).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
import scipy.sparse as sp
import scipy.sparse.linalg as spla


COMMINAL_2018_TABLE3_CARREAU: dict[float, tuple[float, float]] = {
    1.0: (1.192, 1.181),
    0.9: (1.160, 1.150),
    0.8: (1.129, 1.122),
    0.7: (1.100, 1.095),
    0.6: (1.072, 1.069),
    0.5: (1.046, 1.043),
    0.4: (1.023, 1.021),
    0.3: (1.005, 1.005),
    0.2: (0.993, 0.993),
    0.1: (0.988, 0.989),
}

COMMINAL_2018_TABLE4_OLDROYDB: dict[float, tuple[float, float]] = {
    0.0: (1.193, 1.181),
    0.5: (1.184, 1.174),
    1.0: (1.237, 1.241),
    1.5: (1.335, 1.352),
    2.0: (1.450, 1.490),
    2.5: (1.590, 1.639),
}

COMMINAL_2018_TABLE5_GIESEKUS: dict[float, dict[float, tuple[float, float]]] = {
    0.2: {
        1.0: (1.152, 1.147),
        2.0: (1.165, 1.175),
        3.0: (1.187, 1.207),
        4.0: (1.210, 1.238),
        5.0: (1.230, 1.265),
        6.0: (1.256, 1.291),
    },
    0.5: {
        1.0: (1.110, 1.112),
        2.0: (1.103, 1.109),
        3.0: (1.111, 1.120),
        4.0: (1.126, 1.136),
        5.0: (1.138, 1.153),
        6.0: (1.151, 1.170),
    },
}


def roussel_3dcp_extrusion_regime(
    tau_0_pa: float,
    rho_kg_m3: float,
    layer_h_m: float,
    g_m_s2: float = 9.81,
) -> dict[str, float | str]:
    """Classify 3DCP single-layer deposition regime via Roussel (2018, CCR 112, 76-85).

    Compares gravitational shear stress scale tau_grav = rho * g * h / sqrt(3) against tau_0.
    """
    if tau_0_pa <= 0.0 or rho_kg_m3 <= 0.0 or layer_h_m <= 0.0:
        raise ValueError("Require positive yield stress, density, and layer thickness.")
    n_grav = (rho_kg_m3 * g_m_s2 * layer_h_m) / (np.sqrt(3.0) * tau_0_pa)
    if n_grav < 0.35:
        regime = "infinite-brick (unsheared stiff filament)"
    elif n_grav <= 1.0:
        regime = "elasto-visco-plastic transition"
    else:
        regime = "free-flow (gravity-slumping SCC filament)"
    return {"gravity_yield_number": float(n_grav), "regime": regime}


def giesekus_shear_functions(
    lam_gdot: np.ndarray | float,
    alpha: float,
    beta: float = 1.0 / 9.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Normalized steady simple-shear material functions and SPD conformation components.

    Satisfies exact even parity for (eta_norm, psi1_norm, c_xx, c_yy), exact odd parity
    for c_xy, and strict positive definiteness c_xx * c_yy - c_xy^2 > 0.
    """
    if not (0.0 <= alpha < 1.0) or not (0.0 <= beta <= 1.0):
        raise ValueError("Require 0 <= alpha < 1 and 0 <= beta <= 1.")
    lg = np.clip(np.asarray(lam_gdot, dtype=float), -80.0, 80.0)
    abs_lg = np.abs(lg)

    if alpha <= 1e-14:
        eta_norm = np.ones_like(lg, dtype=float)
        psi1_norm = np.full_like(lg, 1.0 - beta, dtype=float)
        c_yy = np.ones_like(lg, dtype=float)
        c_xy = lg.copy()
        c_xx = 1.0 + 2.0 * (lg**2)
        return eta_norm, psi1_norm, c_xx, c_yy, c_xy

    a_term = 16.0 * alpha * (1.0 - alpha) * (abs_lg**2)
    root_term = np.sqrt(1.0 + a_term)
    chi2 = 2.0 / (root_term + 1.0)
    chi = np.sqrt(chi2)
    one_m_chi2 = a_term / ((root_term + 1.0) ** 2)
    one_m_chi = one_m_chi2 / (1.0 + chi)
    f = one_m_chi / (1.0 + (1.0 - 2.0 * alpha) * chi)

    eta_p_ratio = ((1.0 - f) ** 2) / (1.0 + (1.0 - 2.0 * alpha) * f)
    eta_norm = beta + (1.0 - beta) * eta_p_ratio

    psi1_norm = np.where(
        abs_lg < 1e-6,
        1.0 - beta,
        (1.0 - beta) * f * (1.0 - alpha * f) / np.maximum((abs_lg**2) * alpha * (1.0 - f), 1e-30),
    )

    c_yy = 1.0 - f
    c_xy = eta_p_ratio * lg
    n1_over_g = np.where(
        abs_lg < 1e-6,
        2.0 * (abs_lg**2),
        2.0 * f * (1.0 - alpha * f) / np.maximum(alpha * (1.0 - f), 1e-30),
    )
    c_xx = c_yy + n1_over_g
    return eta_norm, psi1_norm, c_xx, c_yy, c_xy


def giesekus_planar_extensional_viscosity(
    lam_edot: np.ndarray | float,
    alpha: float,
    beta: float = 1.0 / 9.0,
) -> np.ndarray:
    """Normalized planar extensional viscosity eta_E / (4 * eta_0) (even in lam_edot)."""
    le = np.asarray(lam_edot, dtype=float)
    ale = np.abs(le)
    if alpha <= 1e-14:
        out = np.full_like(ale, np.nan, dtype=float)
        mask = ale < 0.4999
        lm = ale[mask]
        c_xx = 1.0 / (1.0 - 2.0 * lm)
        c_yy = 1.0 / (1.0 + 2.0 * lm)
        out[mask] = beta + (1.0 - beta) * np.where(
            lm < 1e-8, 1.0, (c_xx - c_yy) / np.maximum(4.0 * lm, 1e-30)
        )
        return out

    b_xx = 1.0 - 2.0 * alpha - 2.0 * ale
    b_yy = 1.0 - 2.0 * alpha + 2.0 * ale
    disc_xx = np.maximum(0.0, b_xx**2 - 4.0 * alpha * (alpha - 1.0))
    disc_yy = np.maximum(0.0, b_yy**2 - 4.0 * alpha * (alpha - 1.0))
    c_xx = (-b_xx + np.sqrt(disc_xx)) / (2.0 * alpha)
    c_yy = (-b_yy + np.sqrt(disc_yy)) / (2.0 * alpha)

    ratio = np.where(ale < 1e-7, 1.0, (c_xx - c_yy) / np.maximum(4.0 * ale, 1e-30))
    return beta + (1.0 - beta) * ratio


def tanner_planar_swell(wi: np.ndarray | float, beta: float = 1.0 / 9.0, s0: float = 0.19) -> np.ndarray | float:
    """Tanner analytical planar extrudate swell equation (Eqs. 41-42 of Comminal et al., 2018)."""
    w = np.asarray(wi, dtype=float)
    s_w = (1.0 - beta) * w
    val = s0 + (1.0 + (s_w**2) / 3.0) ** 0.25
    return float(val) if np.ndim(wi) == 0 else val


def solve_fully_developed_inlet(
    y_nodes: np.ndarray,
    eta_func,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute fully-developed half-channel velocity u_x(y) and shear rate gdot(y) on [0, 1] with mean U = 1."""
    y_quad = np.linspace(0.0, 1.0, 301)

    def _gdot_profile_vec(gp: float, y_arr: np.ndarray) -> np.ndarray:
        tau = gp * y_arr
        lo = np.zeros_like(tau)
        hi = np.maximum(10.0, tau * 2e4)
        for _ in range(8):
            f_hi = np.asarray(eta_func(hi), dtype=float) * hi
            need = f_hi < tau
            if not np.any(need):
                break
            hi = np.where(need, hi * 8.0, hi)
        for _ in range(44):
            mid = 0.5 * (lo + hi)
            f_mid = np.asarray(eta_func(mid), dtype=float) * mid
            lo = np.where(f_mid < tau, mid, lo)
            hi = np.where(f_mid >= tau, mid, hi)
        out = 0.5 * (lo + hi)
        out[tau <= 1e-15] = 0.0
        return out

    def _flux_residual(gp: float) -> float:
        gd = _gdot_profile_vec(gp, y_quad)
        return float(np.trapezoid(y_quad * gd, y_quad)) - 1.0

    gp_lo, gp_hi = 1e-3, 3.5
    while _flux_residual(gp_hi) < 0.0:
        gp_hi *= 2.5
    while _flux_residual(gp_lo) > 0.0:
        gp_lo *= 0.25

    gp_sol = float(brentq(_flux_residual, gp_lo, gp_hi, xtol=1e-9))
    gd_quad = _gdot_profile_vec(gp_sol, y_quad)

    dy = np.diff(y_quad)
    seg = 0.5 * (gd_quad[:-1] + gd_quad[1:]) * dy
    u_quad = np.zeros_like(y_quad)
    u_quad[:-1] = np.cumsum(seg[::-1])[::-1]

    u_nodes = np.interp(y_nodes, y_quad, u_quad)
    u_nodes[-1] = 0.0
    gd_nodes = _gdot_profile_vec(gp_sol, y_nodes)
    return u_nodes, gd_nodes


def _q2_q1_reference_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gp_1d = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
    gw_1d = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])

    def l_q2(s: float) -> np.ndarray:
        return np.array([0.5 * s * (s - 1.0), 1.0 - s * s, 0.5 * s * (s + 1.0)])

    def dl_q2(s: float) -> np.ndarray:
        return np.array([s - 0.5, -2.0 * s, s + 0.5])

    def l_q1(s: float) -> np.ndarray:
        return np.array([0.5 * (1.0 - s), 0.5 * (1.0 + s)])

    n_u = np.zeros((9, 9))
    dn_dxi = np.zeros((9, 9))
    dn_deta = np.zeros((9, 9))
    n_p = np.zeros((9, 4))
    weights = np.zeros(9)

    q = 0
    for j_g in range(3):
        eta = gp_1d[j_g]
        ly, dly = l_q2(eta), dl_q2(eta)
        my = l_q1(eta)
        for i_g in range(3):
            xi = gp_1d[i_g]
            lx, dlx = l_q2(xi), dl_q2(xi)
            mx = l_q1(xi)
            weights[q] = gw_1d[i_g] * gw_1d[j_g]
            for iy in range(3):
                for ix in range(3):
                    a = 3 * iy + ix
                    n_u[q, a] = lx[ix] * ly[iy]
                    dn_dxi[q, a] = dlx[ix] * ly[iy]
                    dn_deta[q, a] = lx[ix] * dly[iy]
            for iy in range(2):
                for ix in range(2):
                    b = 2 * iy + ix
                    n_p[q, b] = mx[ix] * my[iy]
            q += 1

    return n_u, dn_dxi, dn_deta, n_p, weights


_NU, _DN_DXI, _DN_DETA, _NP, _GW = _q2_q1_reference_tables()


@dataclass(frozen=True)
class StructuredQ2Q1Grid:
    """Lip-graded structured Q2-Q1 mesh topology on x in [-L_die, L_ext], xi in [0, 1]."""

    nx_die: int
    nx_ext: int
    ny: int
    x_vel: np.ndarray
    xi_vel: np.ndarray
    elem_u: np.ndarray
    elem_p: np.ndarray
    lip_col: int


def build_swell_grid(
    nx_die: int = 16,
    nx_ext: int = 26,
    ny: int = 10,
    l_die: float = 3.5,
    l_ext: float = 7.5,
) -> StructuredQ2Q1Grid:
    """Construct a structured Q2-Q1 mesh graded geometrically toward the die lip (x=0, y=1)."""
    s_die = np.linspace(0.0, 1.0, nx_die + 1)
    x_el_die = -l_die * (s_die[::-1] ** 1.85)
    s_ext = np.linspace(0.0, 1.0, nx_ext + 1)
    x_el_ext = l_ext * (s_ext**1.85)
    x_el = np.concatenate([x_el_die[:-1], x_el_ext])

    nx = nx_die + nx_ext
    x_vel = np.empty(2 * nx + 1, dtype=float)
    x_vel[0::2] = x_el
    x_vel[1::2] = 0.5 * (x_el[:-1] + x_el[1:])

    s_y = np.linspace(0.0, 1.0, ny + 1)
    xi_el = 1.0 - (1.0 - s_y) ** 1.30
    xi_vel = np.empty(2 * ny + 1, dtype=float)
    xi_vel[0::2] = xi_el
    xi_vel[1::2] = 0.5 * (xi_el[:-1] + xi_el[1:])

    nv_x = 2 * nx + 1
    np_x = nx + 1
    elem_u = np.empty((nx * ny, 9), dtype=int)
    elem_p = np.empty((nx * ny, 4), dtype=int)

    e = 0
    for ey in range(ny):
        for ex in range(nx):
            for iy in range(3):
                for ix in range(3):
                    elem_u[e, 3 * iy + ix] = (2 * ey + iy) * nv_x + (2 * ex + ix)
            for iy in range(2):
                for ix in range(2):
                    elem_p[e, 2 * iy + ix] = (ey + iy) * np_x + (ex + ix)
            e += 1

    return StructuredQ2Q1Grid(
        nx_die=nx_die,
        nx_ext=nx_ext,
        ny=ny,
        x_vel=x_vel,
        xi_vel=xi_vel,
        elem_u=elem_u,
        elem_p=elem_p,
        lip_col=2 * nx_die,
    )


@dataclass(frozen=True)
class PlanarSwellResult:
    """Converged free-surface profile and velocity/stress fields for 2D planar extrudate swell."""

    fluid_label: str
    swell_ratio: float
    max_half_width: float
    extra_swell_pct: float
    mass_flux_out: float
    x_free: np.ndarray
    y_free: np.ndarray
    x_grid: np.ndarray
    y_grid: np.ndarray
    ux_grid: np.ndarray
    uy_grid: np.ndarray
    tau_pxx_grid: np.ndarray
    tau_pyy_grid: np.ndarray
    min_det_conformation: float
    iterations: int


def _assemble_and_solve_stokes(
    grid: StructuredQ2Q1Grid,
    delta_x: np.ndarray,
    eta_gp: np.ndarray,
    rhs_stress_gp: np.ndarray | None,
    u_inlet: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    nx = grid.nx_die + grid.nx_ext
    ny = grid.ny
    nv_x, nv_y = 2 * nx + 1, 2 * ny + 1
    n_vel = nv_x * nv_y
    n_pres = (nx + 1) * (ny + 1)

    x_nodes = np.tile(grid.x_vel, nv_y)
    y_nodes = (grid.xi_vel[:, None] * delta_x[None, :]).ravel()

    xe = x_nodes[grid.elem_u]
    ye = y_nodes[grid.elem_u]

    dx_dxi = xe @ _DN_DXI.T
    dx_deta = xe @ _DN_DETA.T
    dy_dxi = ye @ _DN_DXI.T
    dy_deta = ye @ _DN_DETA.T
    det_j = dx_dxi * dy_deta - dx_deta * dy_dxi
    inv_det = 1.0 / det_j

    dn_dx = (dy_deta[:, :, None] * _DN_DXI[None, :, :] - dy_dxi[:, :, None] * _DN_DETA[None, :, :]) * inv_det[:, :, None]
    dn_dy = (-dx_deta[:, :, None] * _DN_DXI[None, :, :] + dx_dxi[:, :, None] * _DN_DETA[None, :, :]) * inv_det[:, :, None]

    w_det = det_j * _GW[None, :]
    w_eta = w_det * eta_gp

    k_xx = np.einsum("eq,eqi,eqj->eij", w_eta, 2.0 * dn_dx, dn_dx) + np.einsum("eq,eqi,eqj->eij", w_eta, dn_dy, dn_dy)
    k_yy = np.einsum("eq,eqi,eqj->eij", w_eta, dn_dx, dn_dx) + np.einsum("eq,eqi,eqj->eij", w_eta, 2.0 * dn_dy, dn_dy)
    k_xy = np.einsum("eq,eqi,eqj->eij", w_eta, dn_dy, dn_dx)
    k_yx = np.swapaxes(k_xy, 1, 2)

    b_x = -np.einsum("eq,eqi,qk->eik", w_det, dn_dx, _NP)
    b_y = -np.einsum("eq,eqi,qk->eik", w_det, dn_dy, _NP)

    eu = grid.elem_u
    ep = grid.elem_p + 2 * n_vel

    ii_99 = np.repeat(eu[:, :, None], 9, axis=2)
    jj_99 = np.repeat(eu[:, None, :], 9, axis=1)
    ii_94 = np.repeat(eu[:, :, None], 4, axis=2)
    jj_94 = np.repeat(ep[:, None, :], 9, axis=1)

    rows = np.concatenate([
        ii_99.ravel(),
        (ii_99 + n_vel).ravel(),
        ii_99.ravel(),
        (ii_99 + n_vel).ravel(),
        ii_94.ravel(),
        (ii_94 + n_vel).ravel(),
        jj_94.ravel(),
        jj_94.ravel(),
    ])
    cols = np.concatenate([
        jj_99.ravel(),
        (jj_99 + n_vel).ravel(),
        (jj_99 + n_vel).ravel(),
        jj_99.ravel(),
        jj_94.ravel(),
        jj_94.ravel(),
        ii_94.ravel(),
        (ii_94 + n_vel).ravel(),
    ])
    vals = np.concatenate([
        k_xx.ravel(),
        k_yy.ravel(),
        k_xy.ravel(),
        k_yx.ravel(),
        b_x.ravel(),
        b_y.ravel(),
        b_x.ravel(),
        b_y.ravel(),
    ])

    n_dof = 2 * n_vel + n_pres
    mat = sp.csc_matrix((vals, (rows, cols)), shape=(n_dof, n_dof))
    rhs = np.zeros(n_dof, dtype=float)

    if rhs_stress_gp is not None:
        dt_xx = rhs_stress_gp[:, :, 0]
        dt_yy = rhs_stress_gp[:, :, 1]
        dt_xy = rhs_stress_gp[:, :, 2]
        fe_x = -np.einsum("eq,eqi->ei", w_det, dt_xx[:, :, None] * dn_dx + dt_xy[:, :, None] * dn_dy)
        fe_y = -np.einsum("eq,eqi->ei", w_det, dt_xy[:, :, None] * dn_dx + dt_yy[:, :, None] * dn_dy)
        np.add.at(rhs, eu, fe_x)
        np.add.at(rhs, eu + n_vel, fe_y)

    dir_dofs: list[int] = []
    dir_vals: list[float] = []
    for j in range(nv_y):
        nid = j * nv_x
        dir_dofs.extend([nid, nid + n_vel])
        dir_vals.extend([float(u_inlet[j]), 0.0])
    for i in range(1, nv_x):
        dir_dofs.append(i + n_vel)
        dir_vals.append(0.0)
    top_row_offset = (nv_y - 1) * nv_x
    for i in range(1, grid.lip_col + 1):
        nid = top_row_offset + i
        dir_dofs.extend([nid, nid + n_vel])
        dir_vals.extend([0.0, 0.0])
    for j in range(1, nv_y):
        nid = j * nv_x + (nv_x - 1)
        dir_dofs.append(nid + n_vel)
        dir_vals.append(0.0)

    dir_dofs_arr = np.asarray(dir_dofs, dtype=int)
    dir_vals_arr = np.asarray(dir_vals, dtype=float)

    free_mask = np.ones(n_dof, dtype=bool)
    free_mask[dir_dofs_arr] = False
    free_dofs = np.where(free_mask)[0]

    rhs_free = rhs[free_dofs] - mat[free_dofs][:, dir_dofs_arr] @ dir_vals_arr
    sol = np.zeros(n_dof, dtype=float)
    sol[dir_dofs_arr] = dir_vals_arr
    sol[free_dofs] = spla.spsolve(mat[free_dofs][:, free_dofs], rhs_free)

    ux = sol[:n_vel]
    uy = sol[n_vel : 2 * n_vel]
    pres = sol[2 * n_vel :]

    uxe = ux[eu]
    uye = uy[eu]
    du_dx_gp = np.einsum("ei,eqi->eq", uxe, dn_dx)
    du_dy_gp = np.einsum("ei,eqi->eq", uxe, dn_dy)
    dv_dx_gp = np.einsum("ei,eqi->eq", uye, dn_dx)
    dv_dy_gp = np.einsum("ei,eqi->eq", uye, dn_dy)
    return ux, uy, pres, (du_dx_gp, du_dy_gp, dv_dx_gp, dv_dy_gp)


def _update_free_surface_kinematic(
    grid: StructuredQ2Q1Grid,
    delta_prev: np.ndarray,
    ux_2d: np.ndarray,
    uy_2d: np.ndarray,
    relax: float = 0.65,
) -> np.ndarray:
    lip = grid.lip_col
    x_f = grid.x_vel[lip:]
    ux_f = ux_2d[-1, lip:]
    uy_f = uy_2d[-1, lip:]

    slopes = np.zeros_like(x_f)
    valid = ux_f[1:] > 1e-4
    slopes[1:] = np.where(valid, uy_f[1:] / np.maximum(ux_f[1:], 1e-4), 0.0)
    slopes[0] = 1.35 * slopes[1] - 0.35 * slopes[2]

    delta_target = np.ones_like(delta_prev)
    for k in range(1, len(x_f)):
        dx = x_f[k] - x_f[k - 1]
        delta_target[lip + k] = delta_target[lip + k - 1] + 0.5 * (slopes[k - 1] + slopes[k]) * dx

    delta_new = delta_prev.copy()
    delta_new[lip + 1 :] = (1.0 - relax) * delta_prev[lip + 1 :] + relax * np.clip(delta_target[lip + 1 :], 0.80, 2.20)
    return delta_new


def solve_carreau_swell(
    n_index: float,
    k_carreau: float = 50.0,
    max_iter: int = 26,
    tol: float = 2e-5,
    grid: StructuredQ2Q1Grid | None = None,
) -> PlanarSwellResult:
    """Simulate 2D planar extrudate swell of a Carreau pseudoplastic fluid (Comminal et al., 2018 Table 3)."""
    if n_index <= 0.0 or k_carreau < 0.0:
        raise ValueError("Require n_index > 0 and k_carreau >= 0.")
    if grid is None:
        grid = build_swell_grid()

    nx = grid.nx_die + grid.nx_ext
    ny = grid.ny
    nv_x, nv_y = 2 * nx + 1, 2 * ny + 1
    n_elem = nx * ny

    def eta_carreau(gdot: np.ndarray | float) -> np.ndarray | float:
        return (1.0 + (k_carreau * np.asarray(gdot)) ** 2) ** (0.5 * (n_index - 1.0))

    u_inlet, _ = solve_fully_developed_inlet(grid.xi_vel, eta_carreau)

    delta_x = np.ones(nv_x, dtype=float)
    eta_gp = np.ones((n_elem, 9), dtype=float)
    ux = np.zeros(nv_x * nv_y)
    uy = np.zeros(nv_x * nv_y)
    it_done = 0

    for it in range(1, max_iter + 1):
        it_done = it
        ux, uy, _p, (du_dx, du_dy, dv_dx, dv_dy) = _assemble_and_solve_stokes(grid, delta_x, eta_gp, None, u_inlet)
        gdot_gp = np.sqrt(2.0 * (du_dx**2 + dv_dy**2) + (du_dy + dv_dx) ** 2 + 1e-16)
        eta_target = np.clip(eta_carreau(gdot_gp), 1e-4, 2.0)
        eta_gp = 0.30 * eta_gp + 0.70 * eta_target

        ux_2d = ux.reshape(nv_y, nv_x)
        uy_2d = uy.reshape(nv_y, nv_x)
        relax_fs = 0.65 if n_index >= 0.4 else 0.48
        delta_next = _update_free_surface_kinematic(grid, delta_x, ux_2d, uy_2d, relax=relax_fs)
        err = float(np.max(np.abs(delta_next - delta_x)))
        delta_x = delta_next
        if it >= 8 and err < tol:
            break

    ux_2d = ux.reshape(nv_y, nv_x)
    uy_2d = uy.reshape(nv_y, nv_x)
    y_grid = grid.xi_vel[:, None] * delta_x[None, :]
    x_grid = np.tile(grid.x_vel[None, :], (nv_y, 1))

    flux_out = float(np.trapezoid(ux_2d[:, -1], y_grid[:, -1]))
    d_extr = float(delta_x[-1])
    d_max = float(np.max(delta_x[grid.lip_col :]))
    es_pct = max(0.0, (d_max - d_extr) / d_extr * 100.0)

    return PlanarSwellResult(
        fluid_label=f"Carreau (n={n_index:.1f})",
        swell_ratio=d_extr,
        max_half_width=d_max,
        extra_swell_pct=es_pct,
        mass_flux_out=flux_out,
        x_free=grid.x_vel[grid.lip_col :].copy(),
        y_free=delta_x[grid.lip_col :].copy(),
        x_grid=x_grid,
        y_grid=y_grid,
        ux_grid=ux_2d,
        uy_grid=uy_2d,
        tau_pxx_grid=np.zeros_like(ux_2d),
        tau_pyy_grid=np.zeros_like(ux_2d),
        min_det_conformation=1.0,
        iterations=it_done,
    )


def _nodal_velocity_gradients(
    x_vel: np.ndarray,
    delta_x: np.ndarray,
    xi_vel: np.ndarray,
    ux_2d: np.ndarray,
    uy_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    ddelta_dx = np.gradient(delta_x, x_vel)
    du_dxi = np.gradient(ux_2d, xi_vel, axis=0)
    dv_dxi = np.gradient(uy_2d, xi_vel, axis=0)
    du_dx_xi = np.gradient(ux_2d, x_vel, axis=1)
    dv_dx_xi = np.gradient(uy_2d, x_vel, axis=1)

    du_dy = du_dxi / delta_x[None, :]
    dv_dy = dv_dxi / delta_x[None, :]
    shift = (xi_vel[:, None] * ddelta_dx[None, :]) / delta_x[None, :]
    du_dx = du_dx_xi - shift * du_dxi
    dv_dx = dv_dx_xi - shift * dv_dxi
    return du_dx, du_dy, dv_dx, dv_dy, ddelta_dx


def _relax_conformation_analytic_vec(
    cxx: np.ndarray,
    cyy: np.ndarray,
    cxy: np.ndarray,
    dt_over_lam: np.ndarray,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    tr = cxx + cyy
    diff = cxx - cyy
    r = np.hypot(0.5 * diff, cxy)
    lam1 = np.maximum(1e-7, 0.5 * tr + r)
    lam2 = np.maximum(1e-7, 0.5 * tr - r)

    exp_f = np.exp(-np.clip(dt_over_lam, 0.0, 40.0))
    y1 = lam1 - 1.0
    y2 = lam2 - 1.0
    if alpha <= 1e-14:
        lam1_new = 1.0 + exp_f * y1
        lam2_new = 1.0 + exp_f * y2
    else:
        denom1 = np.maximum(1e-6, 1.0 + alpha * (1.0 - exp_f) * y1)
        denom2 = np.maximum(1e-6, 1.0 + alpha * (1.0 - exp_f) * y2)
        lam1_new = 1.0 + (exp_f * y1) / denom1
        lam2_new = 1.0 + (exp_f * y2) / denom2

    avg = 0.5 * (lam1_new + lam2_new)
    slope = np.where(r > 1e-11, 0.5 * (lam1_new - lam2_new) / np.maximum(r, 1e-11), 0.0)
    return avg + slope * 0.5 * diff, avg - slope * 0.5 * diff, slope * cxy


def _exp_2x2_vec(
    l11: np.ndarray,
    l12: np.ndarray,
    l21: np.ndarray,
    l22: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    a11 = np.clip(l11, -1.8, 1.8) / 16.0
    a12 = np.clip(l12, -1.8, 1.8) / 16.0
    a21 = np.clip(l21, -1.8, 1.8) / 16.0
    a22 = np.clip(l22, -1.8, 1.8) / 16.0

    a2_11 = a11 * a11 + a12 * a21
    a2_12 = a11 * a12 + a12 * a22
    a2_21 = a21 * a11 + a22 * a21
    a2_22 = a21 * a12 + a22 * a22

    a3_11 = a2_11 * a11 + a2_12 * a21
    a3_12 = a2_11 * a12 + a2_12 * a22
    a3_21 = a2_21 * a11 + a2_22 * a21
    a3_22 = a2_21 * a12 + a2_22 * a22

    f11 = 1.0 + a11 + 0.5 * a2_11 + a3_11 / 6.0
    f12 = a12 + 0.5 * a2_12 + a3_12 / 6.0
    f21 = a21 + 0.5 * a2_21 + a3_21 / 6.0
    f22 = 1.0 + a22 + 0.5 * a2_22 + a3_22 / 6.0

    for _ in range(4):
        n11 = f11 * f11 + f12 * f21
        n12 = f11 * f12 + f12 * f22
        n21 = f21 * f11 + f22 * f21
        n22 = f21 * f12 + f22 * f22
        f11, f12, f21, f22 = n11, n12, n21, n22

    return f11, f12, f21, f22


def _march_log_conformation_nodal(
    grid: StructuredQ2Q1Grid,
    delta_x: np.ndarray,
    ux_2d: np.ndarray,
    uy_2d: np.ndarray,
    c_inlet: tuple[np.ndarray, np.ndarray, np.ndarray],
    lam: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    nv_y, nv_x = ux_2d.shape
    du_dx, du_dy, dv_dx, dv_dy, ddelta_dx = _nodal_velocity_gradients(grid.x_vel, delta_x, grid.xi_vel, ux_2d, uy_2d)

    x_2d = grid.x_vel[None, :]
    y_2d = grid.xi_vel[:, None] * delta_x[None, :]
    r_lip = np.hypot(x_2d, y_2d - 1.0)
    r_cut = 2.2 * (grid.x_vel[grid.lip_col + 1] - grid.x_vel[grid.lip_col])
    lip_damp = (r_lip**2) / (r_lip**2 + r_cut**2)
    du_dx = du_dx * lip_damp
    du_dy = np.where(x_2d < -0.12, du_dy, du_dy * np.sqrt(lip_damp))
    dv_dx = dv_dx * lip_damp
    dv_dy = dv_dy * lip_damp

    c_xx = np.zeros((nv_y, nv_x), dtype=float)
    c_yy = np.zeros((nv_y, nv_x), dtype=float)
    c_xy = np.zeros((nv_y, nv_x), dtype=float)
    c_xx[:, 0], c_yy[:, 0], c_xy[:, 0] = c_inlet

    w_xi = (uy_2d - grid.xi_vel[:, None] * ddelta_dx[None, :] * ux_2d) / delta_x[None, :]
    xi_col = grid.xi_vel

    for i in range(1, nv_x):
        dx = grid.x_vel[i] - grid.x_vel[i - 1]
        u_mid = np.maximum(0.06, 0.5 * (ux_2d[:, i - 1] + ux_2d[:, i]))
        dt = dx / u_mid

        w_mid = 0.5 * (w_xi[:, i - 1] + w_xi[:, i])
        xi_dep = np.clip(xi_col - dt * w_mid, 0.0, 1.0)

        tr_prev = c_xx[:, i - 1] + c_yy[:, i - 1]
        df_prev = c_xx[:, i - 1] - c_yy[:, i - 1]
        r_prev = np.hypot(0.5 * df_prev, c_xy[:, i - 1])
        ll1 = np.log(np.maximum(1e-7, 0.5 * tr_prev + r_prev))
        ll2 = np.log(np.maximum(1e-7, 0.5 * tr_prev - r_prev))
        avg_l = 0.5 * (ll1 + ll2)
        slp_l = np.where(r_prev > 1e-11, 0.5 * (ll1 - ll2) / np.maximum(r_prev, 1e-11), 0.0)
        pxx_p = np.interp(xi_dep, xi_col, avg_l + slp_l * 0.5 * df_prev)
        pyy_p = np.interp(xi_dep, xi_col, avg_l - slp_l * 0.5 * df_prev)
        pxy_p = np.interp(xi_dep, xi_col, slp_l * c_xy[:, i - 1])

        tr_p = pxx_p + pyy_p
        df_p = pxx_p - pyy_p
        rp = np.hypot(0.5 * df_p, pxy_p)
        el1 = np.exp(np.clip(0.5 * tr_p + rp, -10.0, 10.0))
        el2 = np.exp(np.clip(0.5 * tr_p - rp, -10.0, 10.0))
        avg_e = 0.5 * (el1 + el2)
        slp_e = np.where(rp > 1e-11, 0.5 * (el1 - el2) / np.maximum(rp, 1e-11), 0.0)
        cxx_0 = avg_e + slp_e * 0.5 * df_p
        cyy_0 = avg_e - slp_e * 0.5 * df_p
        cxy_0 = slp_e * pxy_p

        half_dt_lam = 0.5 * dt / lam
        cxx_1, cyy_1, cxy_1 = _relax_conformation_analytic_vec(cxx_0, cyy_0, cxy_0, half_dt_lam, alpha)

        l11 = 0.5 * (du_dx[:, i - 1] + du_dx[:, i]) * dt
        l12 = 0.5 * (du_dy[:, i - 1] + du_dy[:, i]) * dt
        l21 = 0.5 * (dv_dx[:, i - 1] + dv_dx[:, i]) * dt
        l22 = 0.5 * (dv_dy[:, i - 1] + dv_dy[:, i]) * dt
        f11, f12, f21, f22 = _exp_2x2_vec(l11, l12, l21, l22)

        fc_11 = f11 * cxx_1 + f12 * cxy_1
        fc_12 = f11 * cxy_1 + f12 * cyy_1
        fc_21 = f21 * cxx_1 + f22 * cxy_1
        fc_22 = f21 * cxy_1 + f22 * cyy_1

        cxx_2 = fc_11 * f11 + fc_12 * f12
        cxy_2 = fc_11 * f21 + fc_12 * f22
        cyy_2 = fc_21 * f21 + fc_22 * f22

        cxx_3, cyy_3, cxy_3 = _relax_conformation_analytic_vec(cxx_2, cyy_2, cxy_2, half_dt_lam, alpha)

        if i <= grid.lip_col:
            gdot_w = -float(du_dy[-1, i])
            _, _, cw_xx, cw_yy, cw_xy = giesekus_shear_functions(np.array([-lam * gdot_w]), alpha=alpha)
            cxx_3[-1] = float(cw_xx[0])
            cyy_3[-1] = float(cw_yy[0])
            cxy_3[-1] = float(cw_xy[0])

        cxy_3[0] = 0.0
        c_xx[:, i], c_yy[:, i], c_xy[:, i] = cxx_3, cyy_3, cxy_3

    return c_xx, c_yy, c_xy


def solve_viscoelastic_swell(
    wi: float,
    alpha: float = 0.0,
    beta: float = 1.0 / 9.0,
    max_iter: int = 38,
    tol: float = 3e-5,
    grid: StructuredQ2Q1Grid | None = None,
    init_delta_x: np.ndarray | None = None,
) -> PlanarSwellResult:
    """Simulate 2D planar extrudate swell of Oldroyd-B (alpha=0) or Giesekus (alpha>0) fluids."""
    if wi < 0.0:
        raise ValueError("Weissenberg number wi must be non-negative.")
    if wi <= 1e-10:
        res = solve_carreau_swell(n_index=1.0, grid=grid)
        return PlanarSwellResult(
            fluid_label="Oldroyd-B (Wi=0)",
            swell_ratio=res.swell_ratio,
            max_half_width=res.max_half_width,
            extra_swell_pct=res.extra_swell_pct,
            mass_flux_out=res.mass_flux_out,
            x_free=res.x_free,
            y_free=res.y_free,
            x_grid=res.x_grid,
            y_grid=res.y_grid,
            ux_grid=res.ux_grid,
            uy_grid=res.uy_grid,
            tau_pxx_grid=res.tau_pxx_grid,
            tau_pyy_grid=res.tau_pyy_grid,
            min_det_conformation=1.0,
            iterations=res.iterations,
        )

    if grid is None:
        grid = build_swell_grid()

    lam = float(wi) / 3.0
    g_mod = (1.0 - beta) / lam
    nx = grid.nx_die + grid.nx_ext
    ny = grid.ny
    nv_x, nv_y = 2 * nx + 1, 2 * ny + 1
    n_elem = nx * ny

    def eta_steady(gdot: np.ndarray | float) -> np.ndarray:
        e_norm, _, _, _, _ = giesekus_shear_functions(lam * np.asarray(gdot), alpha=alpha, beta=beta)
        return e_norm

    if alpha <= 1e-14:
        u_inlet = 1.5 * (1.0 - grid.xi_vel**2)
        gd_inlet = 3.0 * grid.xi_vel
    else:
        u_inlet, gd_inlet = solve_fully_developed_inlet(grid.xi_vel, eta_steady)
    _, _, cxx_in, cyy_in, cxy_in = giesekus_shear_functions(-lam * gd_inlet, alpha=alpha, beta=beta)
    c_inlet = (cxx_in, cyy_in, cxy_in)

    eta_lhs_gp = np.ones((n_elem, 9), dtype=float)
    if init_delta_x is not None and len(init_delta_x) == nv_x:
        delta_x = init_delta_x.copy()
    else:
        s_init = float(tanner_planar_swell(min(wi, 1.2), beta=beta)) if alpha == 0.0 else 1.12
        delta_x = np.ones(nv_x, dtype=float)
        x_f = grid.x_vel[grid.lip_col :]
        delta_x[grid.lip_col :] = 1.0 + (s_init - 1.0) * (1.0 - np.exp(-1.4 * x_f))

    ux, uy, _p, (du_dx_gp, du_dy_gp, dv_dx_gp, dv_dy_gp) = _assemble_and_solve_stokes(
        grid, delta_x, eta_lhs_gp, None, u_inlet
    )
    tau_pxx_nodal = np.zeros((nv_y, nv_x))
    tau_pyy_nodal = np.zeros((nv_y, nv_x))
    tau_pxy_nodal = np.zeros((nv_y, nv_x))
    min_det_c = 1.0

    it_done = 0
    for it in range(1, max_iter + 1):
        it_done = it
        ramp = min(1.0, it / 10.0) if (alpha == 0.0 and wi >= 1.5) else min(1.0, it / 6.0)
        ux_2d = ux.reshape(nv_y, nv_x)
        uy_2d = uy.reshape(nv_y, nv_x)

        cxx, cyy, cxy = _march_log_conformation_nodal(grid, delta_x, ux_2d, uy_2d, c_inlet, lam=lam, alpha=alpha)
        min_det_c = float(np.min(cxx * cyy - cxy**2))
        t_xx_new = g_mod * (cxx - 1.0)
        t_yy_new = g_mod * (cyy - 1.0)
        t_xy_new = g_mod * cxy

        w_s = 0.28 if (alpha == 0.0 and wi >= 1.5) else (0.42 if alpha == 0.0 else 0.55)
        tau_pxx_nodal = (1.0 - w_s) * tau_pxx_nodal + w_s * (ramp * t_xx_new)
        tau_pyy_nodal = (1.0 - w_s) * tau_pyy_nodal + w_s * (ramp * t_yy_new)
        tau_pxy_nodal = (1.0 - w_s) * tau_pxy_nodal + w_s * (ramp * t_xy_new)

        t_xx_gp = tau_pxx_nodal.ravel()[grid.elem_u] @ _NU.T
        t_yy_gp = tau_pyy_nodal.ravel()[grid.elem_u] @ _NU.T
        t_xy_gp = tau_pxy_nodal.ravel()[grid.elem_u] @ _NU.T

        one_m_beta = ramp * (1.0 - beta)
        dt_xx = t_xx_gp - 2.0 * one_m_beta * du_dx_gp
        dt_yy = t_yy_gp - 2.0 * one_m_beta * dv_dy_gp
        dt_xy = t_xy_gp - one_m_beta * (du_dy_gp + dv_dx_gp)
        rhs_stress_gp = np.stack([dt_xx, dt_yy, dt_xy], axis=-1)

        ux, uy, _p, (du_dx_gp, du_dy_gp, dv_dx_gp, dv_dy_gp) = _assemble_and_solve_stokes(
            grid, delta_x, eta_lhs_gp, rhs_stress_gp, u_inlet
        )
        ux_2d = ux.reshape(nv_y, nv_x)
        uy_2d = uy.reshape(nv_y, nv_x)

        relax_fs = 0.25 if (alpha == 0.0 and wi >= 1.5) else (0.40 if alpha == 0.0 else 0.50)
        delta_next = _update_free_surface_kinematic(grid, delta_x, ux_2d, uy_2d, relax=relax_fs)
        err = float(np.max(np.abs(delta_next - delta_x)))
        delta_x = delta_next
        if it >= 16 and err < tol:
            break

    ux_2d = ux.reshape(nv_y, nv_x)
    uy_2d = uy.reshape(nv_y, nv_x)
    y_grid = grid.xi_vel[:, None] * delta_x[None, :]
    x_grid = np.tile(grid.x_vel[None, :], (nv_y, 1))

    flux_out = float(np.trapezoid(ux_2d[:, -1], y_grid[:, -1]))
    d_extr = float(delta_x[-1])
    d_max = float(np.max(delta_x[grid.lip_col :]))
    es_pct = max(0.0, (d_max - d_extr) / d_extr * 100.0)
    label = f"Oldroyd-B (Wi={wi:g})" if alpha == 0.0 else f"Giesekus (alpha={alpha:g}, Wi={wi:g})"

    return PlanarSwellResult(
        fluid_label=label,
        swell_ratio=d_extr,
        max_half_width=d_max,
        extra_swell_pct=es_pct,
        mass_flux_out=flux_out,
        x_free=grid.x_vel[grid.lip_col :].copy(),
        y_free=delta_x[grid.lip_col :].copy(),
        x_grid=x_grid,
        y_grid=y_grid,
        ux_grid=ux_2d,
        uy_grid=uy_2d,
        tau_pxx_grid=tau_pxx_nodal,
        tau_pyy_grid=tau_pyy_nodal,
        min_det_conformation=min_det_c,
        iterations=it_done,
    )
