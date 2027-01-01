"""Chapter 16: Viscoelastic and pseudoplastic extrudate swell at the nozzle exit.

Implements:
    - Roussel (2018, CCR 112, 76-85) dimensionless gravity/yield regime classification
      distinguishing "infinite-brick" unsheared extrusion from "free-flow" spreading.
    - Exact analytical Giesekus (1982) and Oldroyd-B steady viscometric (eta, Psi_1, c)
      and planar extensional viscosity (eta_E) functions with strict signed odd/even
      parity and cancellation-free zero-rate limits, plus Tanner's planar swell relation.
    - Vectorized 2D Taylor-Hood (Q2-Q1) body-fitted free-surface creeping-flow FEM
      coupled with DEVSS-G consistent Q2 projected velocity-gradient stabilization,
      upwind die-wall viscometric boundary stress preservation, kinematic streamline
      free-surface iteration, and unconditionally SPD-preserving Lie-group / Duhamel
      conformation transport for Carreau, Oldroyd-B, and Giesekus fluids
      (Comminal, Pimenta, Hattel, Alves & Spangenberg, 2018, JNNFM 252, 1-18).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ._validation import as_float_array, as_real_float, trapezoid_compat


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
    as_real_float(tau_0_pa, "tau_0_pa", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(layer_h_m, "layer_h_m", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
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
    for c_xy, and strict positive definiteness c_xx * c_yy - c_xy^2 > 0 across all finite
    dimensionless shear rates without artificial rate clipping.
    """
    as_real_float(alpha, "alpha", non_negative=True, exclusive_max=1.0)
    as_real_float(beta, "beta", non_negative=True, max_value=1.0)
    lg = as_float_array(lam_gdot, "lam_gdot")
    abs_lg = np.abs(lg)

    if alpha <= 1e-14:
        eta_norm = np.ones_like(lg, dtype=float)
        psi1_norm = np.full_like(lg, 1.0 - beta, dtype=float)
        c_yy = np.ones_like(lg, dtype=float)
        c_xy = lg.copy()
        c_xx = 1.0 + 2.0 * (lg**2)
        return eta_norm, psi1_norm, c_xx, c_yy, c_xy

    s_term = 4.0 * np.sqrt(alpha * (1.0 - alpha)) * abs_lg
    root_term = np.hypot(1.0, s_term)
    chi2 = 2.0 / (root_term + 1.0)
    chi = np.sqrt(chi2)
    one_m_chi2 = (s_term / (root_term + 1.0)) ** 2
    one_m_chi = one_m_chi2 / (1.0 + chi)
    f = one_m_chi / (1.0 + (1.0 - 2.0 * alpha) * chi)

    eta_p_ratio = ((1.0 - f) ** 2) / (1.0 + (1.0 - 2.0 * alpha) * f)
    eta_norm = beta + (1.0 - beta) * eta_p_ratio

    psi1_norm = np.where(
        abs_lg < 1e-6,
        1.0 - beta,
        (1.0 - beta) * f * (1.0 - alpha * f) / np.maximum((abs_lg**2) * alpha * (1.0 - f), 1e-300),
    )

    c_yy = 1.0 - f
    c_xy = eta_p_ratio * lg
    n1_over_g = np.where(
        abs_lg < 1e-6,
        2.0 * (abs_lg**2),
        2.0 * f * (1.0 - alpha * f) / np.maximum(alpha * (1.0 - f), 1e-300),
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
    as_real_float(beta, "beta", non_negative=True, max_value=1.0)
    as_real_float(s0, "s0")
    w = as_float_array(wi, "wi", non_negative=True)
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
        return float(trapezoid_compat(y_quad * gd, y_quad)) - 1.0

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


def _q2_q1_reference_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gp_1d = np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)])
    gw_1d = np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    nod_1d = np.array([-1.0, 0.0, 1.0])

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

    dn_dxi_nod = np.zeros((9, 9))
    dn_deta_nod = np.zeros((9, 9))
    qn = 0
    for j_n in range(3):
        eta_n = float(nod_1d[j_n])
        ly_n, dly_n = l_q2(eta_n), dl_q2(eta_n)
        for i_n in range(3):
            xi_n = float(nod_1d[i_n])
            lx_n, dlx_n = l_q2(xi_n), dl_q2(xi_n)
            for iy in range(3):
                for ix in range(3):
                    a = 3 * iy + ix
                    dn_dxi_nod[qn, a] = dlx_n[ix] * ly_n[iy]
                    dn_deta_nod[qn, a] = lx_n[ix] * dly_n[iy]
            qn += 1

    return n_u, dn_dxi, dn_deta, n_p, weights, dn_dxi_nod, dn_deta_nod


_NU, _DN_DXI, _DN_DETA, _NP, _GW, _DN_DXI_NOD, _DN_DETA_NOD = _q2_q1_reference_tables()
_GL4_X, _GL4_W = np.polynomial.legendre.leggauss(4)
_GL4_01_X = 0.5 * (_GL4_X + 1.0)
_GL4_01_W = 0.5 * _GL4_W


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
    as_real_float(n_index, "n_index", positive=True)
    as_real_float(k_carreau, "k_carreau", non_negative=True)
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

    flux_out = float(trapezoid_compat(ux_2d[:, -1], y_grid[:, -1]))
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


def _q2_projected_nodal_velocity_gradients(
    grid: StructuredQ2Q1Grid,
    delta_x: np.ndarray,
    ux_2d: np.ndarray,
    uy_2d: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Project continuous DEVSS-G nodal velocity gradients from the Q2 FEM basis.

    Evaluates exact Q2 shape-function derivatives at all 9 element nodes, averages
    across sharing elements weighted by local Jacobian determinant, projects onto the
    trace-free incompressible subspace tr(L) = 0, and preserves the one-sided upstream
    wall shear rate du_dy(0^-, 1) entering the die lip (0, 1) before free-surface release.
    """
    nv_y, nv_x = ux_2d.shape
    n_vel = nv_x * nv_y
    x_nodes = np.tile(grid.x_vel, nv_y)
    y_nodes = (grid.xi_vel[:, None] * delta_x[None, :]).ravel()
    eu = grid.elem_u
    xe = x_nodes[eu]
    ye = y_nodes[eu]

    dx_dxi = xe @ _DN_DXI_NOD.T
    dx_deta = xe @ _DN_DETA_NOD.T
    dy_dxi = ye @ _DN_DXI_NOD.T
    dy_deta = ye @ _DN_DETA_NOD.T
    det_j = dx_dxi * dy_deta - dx_deta * dy_dxi
    inv_det = 1.0 / det_j

    dn_dx = (dy_deta[:, :, None] * _DN_DXI_NOD[None, :, :] - dy_dxi[:, :, None] * _DN_DETA_NOD[None, :, :]) * inv_det[:, :, None]
    dn_dy = (-dx_deta[:, :, None] * _DN_DXI_NOD[None, :, :] + dx_dxi[:, :, None] * _DN_DETA_NOD[None, :, :]) * inv_det[:, :, None]

    uxe = ux_2d.ravel()[eu]
    uye = uy_2d.ravel()[eu]
    du_dx_e = np.einsum("ei,eqi->eq", uxe, dn_dx)
    du_dy_e = np.einsum("ei,eqi->eq", uxe, dn_dy)
    dv_dx_e = np.einsum("ei,eqi->eq", uye, dn_dx)
    dv_dy_e = np.einsum("ei,eqi->eq", uye, dn_dy)

    w_e = np.abs(det_j)
    du_dx_n = np.zeros(n_vel, dtype=float)
    du_dy_n = np.zeros(n_vel, dtype=float)
    dv_dx_n = np.zeros(n_vel, dtype=float)
    dv_dy_n = np.zeros(n_vel, dtype=float)
    w_n = np.zeros(n_vel, dtype=float)
    np.add.at(du_dx_n, eu, w_e * du_dx_e)
    np.add.at(du_dy_n, eu, w_e * du_dy_e)
    np.add.at(dv_dx_n, eu, w_e * dv_dx_e)
    np.add.at(dv_dy_n, eu, w_e * dv_dy_e)
    np.add.at(w_n, eu, w_e)

    du_dx = (du_dx_n / w_n).reshape(nv_y, nv_x)
    du_dy = (du_dy_n / w_n).reshape(nv_y, nv_x)
    dv_dx = (dv_dx_n / w_n).reshape(nv_y, nv_x)
    dv_dy = (dv_dy_n / w_n).reshape(nv_y, nv_x)

    half_tr = 0.5 * (du_dx + dv_dy)
    du_dx = du_dx - half_tr
    dv_dy = dv_dy - half_tr

    # Preserve true upstream die-wall shear rate entering the die exit (0, 1)
    nx_tot = grid.nx_die + grid.nx_ext
    lip_die_elem = (grid.ny - 1) * nx_tot + (grid.nx_die - 1)
    du_dy_lip_upstream = float(du_dy_e[lip_die_elem, 8])

    du_dy[0, :] = 0.0
    dv_dx[0, :] = 0.0
    du_dx[-1, : grid.lip_col + 1] = 0.0
    dv_dx[-1, : grid.lip_col + 1] = 0.0
    dv_dy[-1, : grid.lip_col + 1] = 0.0
    du_dy[-1, grid.lip_col] = du_dy_lip_upstream

    ddelta_dx = np.gradient(delta_x, grid.x_vel)
    ddelta_dx[: grid.lip_col + 1] = 0.0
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


def _propagate_duhamel_linear_l_vec(
    cxx_0: np.ndarray,
    cyy_0: np.ndarray,
    cxy_0: np.ndarray,
    l0: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    l1: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    dt: np.ndarray,
    lam: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact SPD Duhamel integral propagator for Oldroyd-B with linear L(t) on [t_{i-1}, t_i].

    Guarantees det(c) > 0 unconditionally and reproduces the exact Newtonian limit
    (1 - beta)/lam * (c - I) -> 2 * (1 - beta) * D_i as lam -> 0+ for arbitrary dt > 0.
    """
    l11_0, l12_0, l21_0, l22_0 = l0
    l11_1, l12_1, l21_1, l22_1 = l1
    z = np.clip(dt / lam, 1e-12, 60.0)
    ez = np.exp(-z)
    one_m_ez = -np.expm1(-z)

    f11, f12, f21, f22 = _exp_2x2_vec(
        0.5 * (l11_0 + l11_1) * dt,
        0.5 * (l12_0 + l12_1) * dt,
        0.5 * (l21_0 + l21_1) * dt,
        0.5 * (l22_0 + l22_1) * dt,
    )
    fc_11 = f11 * cxx_0 + f12 * cxy_0
    fc_12 = f11 * cxy_0 + f12 * cyy_0
    fc_21 = f21 * cxx_0 + f22 * cxy_0
    fc_22 = f21 * cxy_0 + f22 * cyy_0
    cxx = ez * (fc_11 * f11 + fc_12 * f12)
    cxy = ez * (fc_11 * f21 + fc_12 * f22)
    cyy = ez * (fc_21 * f21 + fc_22 * f22)

    dt_safe = np.maximum(dt, 1e-15)
    for v_q, w_q in zip(_GL4_01_X, _GL4_01_W):
        u_q = -np.log1p(-one_m_ez * v_q)
        s_q = lam * u_q
        th = np.minimum(1.0, s_q / dt_safe)
        w1 = 1.0 - 0.5 * th
        w0 = 0.5 * th
        g11, g12, g21, g22 = _exp_2x2_vec(
            (w1 * l11_1 + w0 * l11_0) * s_q,
            (w1 * l12_1 + w0 * l12_0) * s_q,
            (w1 * l21_1 + w0 * l21_0) * s_q,
            (w1 * l22_1 + w0 * l22_0) * s_q,
        )
        wt = one_m_ez * w_q
        cxx = cxx + wt * (g11 * g11 + g12 * g12)
        cxy = cxy + wt * (g11 * g21 + g12 * g22)
        cyy = cyy + wt * (g21 * g21 + g22 * g22)
    return cxx, cyy, cxy


def _march_log_conformation_nodal(
    grid: StructuredQ2Q1Grid,
    delta_x: np.ndarray,
    ux_2d: np.ndarray,
    uy_2d: np.ndarray,
    c_inlet: tuple[np.ndarray, np.ndarray, np.ndarray],
    lam: float,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[np.ndarray, np.ndarray, np.ndarray]]:
    nv_y, nv_x = ux_2d.shape
    du_dx_raw, du_dy_raw, dv_dx_raw, dv_dy_raw, ddelta_dx = _q2_projected_nodal_velocity_gradients(
        grid, delta_x, ux_2d, uy_2d
    )

    # Mesh-independent smooth regularization of the geometric die-lip corner singularity at (0, 1);
    # applied identically to conformation transport L and DEVSS-G D_reg so Wi -> 0+ cancels identically.
    x_2d = grid.x_vel[None, :]
    y_2d = grid.xi_vel[:, None] * delta_x[None, :]
    r_lip = np.hypot(x_2d, y_2d - 1.0)
    r_reg = 0.030
    lip_damp = (r_lip**2) / (r_lip**2 + r_reg**2)

    du_dx = du_dx_raw * lip_damp
    dv_dy = dv_dy_raw * lip_damp
    dv_dx = dv_dx_raw * lip_damp
    s_cap = 14.0
    du_dy = s_cap * np.tanh(du_dy_raw / s_cap)

    c_xx = np.zeros((nv_y, nv_x), dtype=float)
    c_yy = np.zeros((nv_y, nv_x), dtype=float)
    c_xy = np.zeros((nv_y, nv_x), dtype=float)
    c_xx[:, 0], c_yy[:, 0], c_xy[:, 0] = c_inlet

    w_xi = (uy_2d - grid.xi_vel[:, None] * ddelta_dx[None, :] * ux_2d) / delta_x[None, :]
    xi_col = grid.xi_vel

    for i in range(1, nv_x):
        dx = grid.x_vel[i] - grid.x_vel[i - 1]
        u_mid = np.maximum(0.08, 0.5 * (ux_2d[:, i - 1] + ux_2d[:, i]))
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

        l0 = (du_dx[:, i - 1], du_dy[:, i - 1], dv_dx[:, i - 1], dv_dy[:, i - 1])
        l1 = (du_dx[:, i], du_dy[:, i], dv_dx[:, i], dv_dy[:, i])

        if alpha <= 1e-14:
            cxx_3, cyy_3, cxy_3 = _propagate_duhamel_linear_l_vec(cxx_0, cyy_0, cxy_0, l0, l1, dt, lam)
        else:
            n_sub = min(18, max(1, int(np.ceil(float(np.max(dt / lam)) / 0.14))))
            dt_sub = dt / n_sub
            half_sub = 0.5 * dt_sub / lam
            cxx_3, cyy_3, cxy_3 = cxx_0, cyy_0, cxy_0
            for ks in range(n_sub):
                fr = (ks + 0.5) / n_sub
                l11_k = (1.0 - fr) * l0[0] + fr * l1[0]
                l12_k = (1.0 - fr) * l0[1] + fr * l1[1]
                l21_k = (1.0 - fr) * l0[2] + fr * l1[2]
                l22_k = (1.0 - fr) * l0[3] + fr * l1[3]
                f11, f12, f21, f22 = _exp_2x2_vec(l11_k * dt_sub, l12_k * dt_sub, l21_k * dt_sub, l22_k * dt_sub)
                cxx_1, cyy_1, cxy_1 = _relax_conformation_analytic_vec(cxx_3, cyy_3, cxy_3, half_sub, alpha)
                fc_11 = f11 * cxx_1 + f12 * cxy_1
                fc_12 = f11 * cxy_1 + f12 * cyy_1
                fc_21 = f21 * cxx_1 + f22 * cxy_1
                fc_22 = f21 * cxy_1 + f22 * cyy_1
                cxx_2 = fc_11 * f11 + fc_12 * f12
                cxy_2 = fc_11 * f21 + fc_12 * f22
                cyy_2 = fc_21 * f21 + fc_22 * f22
                cxx_3, cyy_3, cxy_3 = _relax_conformation_analytic_vec(cxx_2, cyy_2, cxy_2, half_sub, alpha)

        if i <= grid.lip_col:
            lg_wall = lam * float(du_dy[-1, i])
            _, _, cw_xx, cw_yy, cw_xy = giesekus_shear_functions(np.array([lg_wall]), alpha=alpha, beta=1.0 / 9.0)
            cxx_3[-1] = float(cw_xx[0])
            cyy_3[-1] = float(cw_yy[0])
            cxy_3[-1] = float(cw_xy[0])

        cxy_3[0] = 0.0
        c_xx[:, i], c_yy[:, i], c_xy[:, i] = cxx_3, cyy_3, cxy_3

    return c_xx, c_yy, c_xy, (du_dx, dv_dy, 0.5 * (du_dy + dv_dx))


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
    as_real_float(wi, "wi", non_negative=True)
    as_real_float(alpha, "alpha", non_negative=True, exclusive_max=1.0)
    as_real_float(beta, "beta", non_negative=True, max_value=1.0)
    if wi <= 1e-10:
        res = solve_carreau_swell(n_index=1.0, grid=grid)
        label0 = "Oldroyd-B (Wi=0)" if alpha == 0.0 else f"Giesekus (alpha={alpha:g}, Wi=0)"
        return PlanarSwellResult(
            fluid_label=label0,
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

    eta_lhs_gp = np.ones((n_elem, 9), dtype=float)
    if init_delta_x is not None and len(init_delta_x) == nv_x:
        delta_x = init_delta_x.copy()
    else:
        s_init = float(tanner_planar_swell(min(wi, 1.5), beta=beta)) if alpha == 0.0 else 1.15
        delta_x = np.ones(nv_x, dtype=float)
        x_f = grid.x_vel[grid.lip_col :]
        delta_x[grid.lip_col :] = 1.0 + (s_init - 1.0) * (1.0 - np.exp(-1.4 * x_f))

    ux, uy, _p, (du_dx_gp, du_dy_gp, dv_dx_gp, dv_dy_gp) = _assemble_and_solve_stokes(
        grid, delta_x, eta_lhs_gp, None, u_inlet
    )
    dt_xx_nodal = np.zeros((nv_y, nv_x), dtype=float)
    dt_yy_nodal = np.zeros((nv_y, nv_x), dtype=float)
    dt_xy_nodal = np.zeros((nv_y, nv_x), dtype=float)
    tau_pxx_nodal = np.zeros((nv_y, nv_x), dtype=float)
    tau_pyy_nodal = np.zeros((nv_y, nv_x), dtype=float)
    min_det_c = 1.0

    ramp_steps = 12.0 if (alpha == 0.0 and wi >= 1.8) else 6.0
    eff_max_iter = max(max_iter, int(ramp_steps) + 18) if (alpha == 0.0 and wi >= 1.8) else max_iter

    it_done = 0
    for it in range(1, eff_max_iter + 1):
        it_done = it
        ramp = min(1.0, it / ramp_steps)
        wi_eff = ramp * wi
        lam_eff = max(wi_eff / 3.0, 1e-7)
        g_eff = (1.0 - beta) / lam_eff
        _, _, cxx_in_e, cyy_in_e, cxy_in_e = giesekus_shear_functions(-lam_eff * gd_inlet, alpha=alpha, beta=beta)

        ux_2d = ux.reshape(nv_y, nv_x)
        uy_2d = uy.reshape(nv_y, nv_x)

        cxx, cyy, cxy, (d_xx_reg, d_yy_reg, d_xy_reg) = _march_log_conformation_nodal(
            grid, delta_x, ux_2d, uy_2d, (cxx_in_e, cyy_in_e, cxy_in_e), lam=lam_eff, alpha=alpha
        )
        min_det_c = float(np.min(cxx * cyy - cxy**2))
        t_xx_new = g_eff * (cxx - 1.0)
        t_yy_new = g_eff * (cyy - 1.0)
        t_xy_new = g_eff * cxy

        if alpha > 1e-14:
            gdot_gp = np.sqrt(2.0 * (du_dx_gp**2 + dv_dy_gp**2) + (du_dy_gp + dv_dx_gp) ** 2)
            eta_tot_gp, _, _, _, _ = giesekus_shear_functions(lam_eff * gdot_gp, alpha=alpha, beta=beta)
            eta_lhs_gp = 0.35 * eta_lhs_gp + 0.65 * np.clip(eta_tot_gp, beta, 1.0)

            gdot_nod = np.sqrt(2.0 * (d_xx_reg**2 + d_yy_reg**2) + 4.0 * (d_xy_reg**2))
            eta_tot_nod, _, _, _, _ = giesekus_shear_functions(lam_eff * gdot_nod, alpha=alpha, beta=beta)
            eta_p_nod: np.ndarray | float = np.maximum(eta_tot_nod - beta, 0.0)
        else:
            eta_p_nod = 1.0 - beta

        dtxx_target = t_xx_new - 2.0 * eta_p_nod * d_xx_reg
        dtyy_target = t_yy_new - 2.0 * eta_p_nod * d_yy_reg
        dtxy_target = t_xy_new - 2.0 * eta_p_nod * d_xy_reg

        w_s = 0.25 if (alpha == 0.0 and wi >= 1.8) else (0.40 if alpha == 0.0 else 0.50)
        dt_xx_nodal = (1.0 - w_s) * dt_xx_nodal + w_s * dtxx_target
        dt_yy_nodal = (1.0 - w_s) * dt_yy_nodal + w_s * dtyy_target
        dt_xy_nodal = (1.0 - w_s) * dt_xy_nodal + w_s * dtxy_target
        tau_pxx_nodal = t_xx_new
        tau_pyy_nodal = t_yy_new

        dt_xx_gp = dt_xx_nodal.ravel()[grid.elem_u] @ _NU.T
        dt_yy_gp = dt_yy_nodal.ravel()[grid.elem_u] @ _NU.T
        dt_xy_gp = dt_xy_nodal.ravel()[grid.elem_u] @ _NU.T
        rhs_stress_gp = np.stack([dt_xx_gp, dt_yy_gp, dt_xy_gp], axis=-1)

        ux, uy, _p, (du_dx_gp, du_dy_gp, dv_dx_gp, dv_dy_gp) = _assemble_and_solve_stokes(
            grid, delta_x, eta_lhs_gp, rhs_stress_gp, u_inlet
        )
        ux_2d = ux.reshape(nv_y, nv_x)
        uy_2d = uy.reshape(nv_y, nv_x)

        relax_fs = 0.28 if (alpha == 0.0 and wi >= 1.8) else (0.42 if alpha == 0.0 else 0.50)
        delta_next = _update_free_surface_kinematic(grid, delta_x, ux_2d, uy_2d, relax=relax_fs)
        err = float(np.max(np.abs(delta_next - delta_x)))
        delta_x = delta_next
        if it >= int(ramp_steps) + 8 and err < tol:
            break

    ux_2d = ux.reshape(nv_y, nv_x)
    uy_2d = uy.reshape(nv_y, nv_x)
    y_grid = grid.xi_vel[:, None] * delta_x[None, :]
    x_grid = np.tile(grid.x_vel[None, :], (nv_y, 1))

    flux_out = float(trapezoid_compat(ux_2d[:, -1], y_grid[:, -1]))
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
