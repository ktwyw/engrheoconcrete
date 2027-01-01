"""Chapter 18: Curing kinetics, off-Earth regolith printing, and wall stability (buckling vs collapse).

Implements:
    - 2D Updated-Lagrangian B-bar Q1 incompressible bi-viscous Bingham + curing Stokes
      solver for terrestrial and off-Earth 3D printing across Phobos, Moon, Mars, Earth,
      and Ross 128b gravities (Mollah, Seta & Spangenberg, 2026, Acta Astronautica 244,
      524-538).
    - Exact Greenhill (1881) / Suiker (2018) self-weight critical buckling height
      H_cr = (7.83734743894348 * E * I / (rho * g * A))^(1/3) for uniform vertical walls.
    - 1D C^1 Hermite cubic Euler-Bernoulli beam FEM generalized eigenvalue solver for
      Suiker (2018, Int. J. Mech. Sci. 137, 145-170) & Roussel (2018) wall buildability,
      coupling age-hardening stiffness E(z) = E_0 + E_dot * (H - z)/V_up against plastic
      yield collapse tau_bottom(H) = rho * g * H / sqrt(3) vs tau_0 + A_thix * (H / V_up).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ._validation import as_real_float
from .evp_deposition import (
    _C_DEV,
    _DN0_DETA_Q1,
    _DN0_DXI_Q1,
    _DN_DETA_Q1,
    _DN_DXI_Q1,
    _N_Q1,
    _append_fresh_layer_mesh,
    _extract_symmetric_contour_mm,
    _polygon_area_elems,
)

# Exact Greenhill dimensionless self-weight cantilever buckling eigenvalue (3 * j_{-1/3, 1} / 2)^2
GREENHILL_SELF_WEIGHT_FACTOR: float = 7.83734743894348


@dataclass(frozen=True)
class RegolithMixture:
    """Rheological properties of lunar regolith slurries and geopolymers (Mollah et al., 2026 Table 1)."""

    case_id: str
    regolith_wt_pct: float
    rho: float
    tau_0: float
    eta_p: float


JSC1A_CASES: tuple[RegolithMixture, ...] = (
    RegolithMixture("Case 1", 74.6, 1970.0, 9.5, 0.6),
    RegolithMixture("Case 2", 75.8, 1995.0, 18.0, 1.3),
    RegolithMixture("Case 3", 76.3, 2015.0, 26.0, 2.4),
    RegolithMixture("Case 4", 76.9, 2031.0, 36.0, 3.4),
    RegolithMixture("Case 5", 77.3, 2042.0, 41.0, 4.4),
)

LMS1_GEOPOLYMER = RegolithMixture("LMS-1", 70.9, 2080.0, 329.51, 73.46)

CELESTIAL_BODIES: tuple[tuple[str, float], ...] = (
    ("Phobos", 0.0057),
    ("Moon", 1.62),
    ("Mars", 3.71),
    ("Earth", 9.81),
    ("Ross 128b", 10.95),
)

MOLLAH_2026_TABLE4_LMS1: dict[int, dict[str, float]] = {
    1: {"exp_area": 25.197, "cfd_area": 26.499, "exp_w": 7.328, "cfd_w": 7.940, "exp_h": 3.787, "cfd_h": 3.889},
    2: {"exp_area": 54.657, "cfd_area": 53.690, "exp_w": 8.315, "cfd_w": 8.683, "exp_h": 7.904, "cfd_h": 8.076},
    3: {"exp_area": 81.362, "cfd_area": 80.630, "exp_w": 9.061, "cfd_w": 9.680, "exp_h": 11.923, "cfd_h": 11.403},
}


@dataclass(frozen=True)
class RegolithPrintResult:
    """Layer contours and bottom-layer deformation history for a regolith print."""

    label: str
    contours_by_layer_mm: list[np.ndarray]
    areas_mm2: list[float]
    bottom_widths_mm: list[float]
    heights_mm: list[float]
    deformation_db_pct: list[float]
    time_history_s: np.ndarray
    db_history_pct: np.ndarray


def greenhill_uniform_wall_critical_height(
    e_modulus_pa: float,
    wall_width_m: float,
    rho_kg_m3: float,
    g_m_s2: float = 9.81,
) -> float:
    """Exact Greenhill (1881) / Suiker (2018) self-weight elastic buckling height H_cr [m] for uniform E."""
    as_real_float(e_modulus_pa, "e_modulus_pa", positive=True)
    as_real_float(wall_width_m, "wall_width_m", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    inertia_over_area = (wall_width_m**2) / 12.0
    return float(((GREENHILL_SELF_WEIGHT_FACTOR * e_modulus_pa * inertia_over_area) / (rho_kg_m3 * g_m_s2)) ** (1.0 / 3.0))


def _wall_buckling_load_multiplier(
    height_m: float,
    wall_width_m: float,
    rho_kg_m3: float,
    g_m_s2: float,
    e0_pa: float,
    e_rate_pa_s: float,
    vertical_build_rate_m_s: float,
    n_elem: int = 32,
) -> float:
    """Compute critical self-weight load multiplier lambda_cr(H) via C^1 Hermite beam FEM.

    Buckling occurs when lambda_cr(H) == 1.0 (lambda_cr > 1 is stable; lambda_cr < 1 is buckled).
    """
    le = height_m / n_elem
    i_unit = (wall_width_m**3) / 12.0
    n_dof = 2 * (n_elem + 1)
    k_bend = np.zeros((n_dof, n_dof), dtype=float)
    k_geom = np.zeros((n_dof, n_dof), dtype=float)

    # 3-point Gauss-Legendre on [0, 1] integrates cubic Hermite bending & axial N(z)*(dw/dz)^2 exactly
    xi_q = 0.5 * (np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]) + 1.0)
    w_q = 0.5 * np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])

    # Hermite shape functions for [w1, theta1, w2, theta2] on s in [0, 1] (z = z_e + s * le):
    # N(s) = [1 - 3s^2 + 2s^3, le*(s - 2s^2 + s^3), 3s^2 - 2s^3, le*(-s^2 + s^3)]
    d1_base = np.column_stack(
        [
            (-6.0 * xi_q + 6.0 * (xi_q**2)) / le,
            1.0 - 4.0 * xi_q + 3.0 * (xi_q**2),
            (6.0 * xi_q - 6.0 * (xi_q**2)) / le,
            -2.0 * xi_q + 3.0 * (xi_q**2),
        ]
    )
    d2_base = np.column_stack(
        [
            (-6.0 + 12.0 * xi_q) / (le**2),
            (-4.0 + 6.0 * xi_q) / le,
            (6.0 - 12.0 * xi_q) / (le**2),
            (-2.0 + 6.0 * xi_q) / le,
        ]
    )

    for e in range(n_elem):
        z_pts = (e + xi_q) * le
        t_age = np.maximum(height_m - z_pts, 0.0) / max(vertical_build_rate_m_s, 1e-30)
        e_loc = e0_pa + e_rate_pa_s * t_age
        n_comp = rho_kg_m3 * g_m_s2 * wall_width_m * np.maximum(height_m - z_pts, 0.0)

        ke_b = np.zeros((4, 4), dtype=float)
        ke_g = np.zeros((4, 4), dtype=float)
        for q in range(3):
            wq_dz = w_q[q] * le
            ke_b += wq_dz * e_loc[q] * i_unit * np.outer(d2_base[q], d2_base[q])
            ke_g += wq_dz * n_comp[q] * np.outer(d1_base[q], d1_base[q])

        idx = slice(2 * e, 2 * e + 4)
        k_bend[idx, idx] += ke_b
        k_geom[idx, idx] += ke_g

    # Clamped base at z = 0: w(0) = 0, dw/dz(0) = 0 => eliminate DOFs 0 and 1
    kb_ff = k_bend[2:, 2:]
    kg_ff = k_geom[2:, 2:]
    eigvals = eigh(kb_ff, kg_ff, eigvals_only=True, subset_by_index=[0, 0])
    return float(eigvals[0])


def solve_suiker_wall_stability(
    wall_width_m: float,
    rho_kg_m3: float,
    e0_pa: float,
    tau0_pa: float,
    vertical_build_rate_m_s: float = 0.002,
    e_rate_pa_s: float = 0.0,
    a_thix_pa_s: float = 0.0,
    g_m_s2: float = 9.81,
    n_elem: int = 32,
) -> dict[str, float | str]:
    """Compute competing elastic buckling height H_buckle and plastic collapse height H_plastic (Suiker, 2018)."""
    if wall_width_m <= 0.0 or rho_kg_m3 <= 0.0 or e0_pa <= 0.0 or tau0_pa <= 0.0 or vertical_build_rate_m_s <= 0.0:
        raise ValueError("Wall geometry, density, initial modulus/yield stress, and build rate must be positive.")

    # 1. Elastic self-weight buckling height H_buckle solving lambda_cr(H) = 1.0
    h_lo = 0.1 * greenhill_uniform_wall_critical_height(e0_pa, wall_width_m, rho_kg_m3, g_m_s2)
    h_hi = 2.0 * h_lo
    h_cap = 1e6 * max(h_lo, 1e-6)
    while _wall_buckling_load_multiplier(h_hi, wall_width_m, rho_kg_m3, g_m_s2, e0_pa, e_rate_pa_s, vertical_build_rate_m_s, n_elem) > 1.0:
        h_hi *= 2.2
        if h_hi > h_cap:
            break
    if _wall_buckling_load_multiplier(h_hi, wall_width_m, rho_kg_m3, g_m_s2, e0_pa, e_rate_pa_s, vertical_build_rate_m_s, n_elem) > 1.0:
        h_buckle = float("inf")
    else:
        def _buckling_res(hv: float) -> float:
            return (
                _wall_buckling_load_multiplier(
                    hv, wall_width_m, rho_kg_m3, g_m_s2, e0_pa, e_rate_pa_s, vertical_build_rate_m_s, n_elem
                )
                - 1.0
            )

        h_buckle = float(brentq(_buckling_res, h_lo, h_hi, xtol=1e-12 * max(h_lo, 1e-30), rtol=1e-11))

    # 2. Plastic bottom-layer collapse height: (rho * g / sqrt(3)) * H = tau_0 + (A_thix / V_up) * H
    grav_slope = rho_kg_m3 * g_m_s2 / np.sqrt(3.0)
    thix_slope = a_thix_pa_s / vertical_build_rate_m_s
    net_grav_slope = grav_slope - thix_slope
    slope_scale = max(grav_slope, abs(thix_slope), 1e-300)
    h_plastic = float(tau0_pa / net_grav_slope) if net_grav_slope > 1e-14 * slope_scale else float("inf")

    h_crit = min(h_buckle, h_plastic)
    mode = "elastic_buckling" if h_buckle <= h_plastic else "plastic_collapse"
    return {
        "h_buckling_m": h_buckle,
        "h_plastic_m": h_plastic,
        "h_critical_m": h_crit,
        "governing_mode": mode,
    }


def _biviscous_stokes_velocity(
    coords: np.ndarray,
    elems: np.ndarray,
    elem_tau_b: np.ndarray,
    eta_p: float,
    gdot_c: np.ndarray | float,
    rho: float,
    gravity: float,
    dir_dofs: np.ndarray,
    dir_vals: np.ndarray,
    out_of_plane_drag: np.ndarray | None = None,
    n_picard: int = 6,
) -> np.ndarray:
    n_nodes = len(coords)
    n_dof = 2 * n_nodes
    ne = len(elems)

    pe = coords[elems]
    ye = pe[:, :, 0]
    ze = pe[:, :, 1]

    dy_dxi = ye @ _DN_DXI_Q1.T
    dy_deta = ye @ _DN_DETA_Q1.T
    dz_dxi = ze @ _DN_DXI_Q1.T
    dz_deta = ze @ _DN_DETA_Q1.T
    det_j = np.maximum(1e-14, dy_dxi * dz_deta - dy_deta * dz_dxi)
    inv_det = 1.0 / det_j

    dn_dy = (dz_deta[:, :, None] * _DN_DXI_Q1[None, :, :] - dz_dxi[:, :, None] * _DN_DETA_Q1[None, :, :]) * inv_det[:, :, None]
    dn_dz = (-dy_deta[:, :, None] * _DN_DXI_Q1[None, :, :] + dy_dxi[:, :, None] * _DN_DETA_Q1[None, :, :]) * inv_det[:, :, None]

    dy0_dxi = ye @ _DN0_DXI_Q1
    dy0_deta = ye @ _DN0_DETA_Q1
    dz0_dxi = ze @ _DN0_DXI_Q1
    dz0_deta = ze @ _DN0_DETA_Q1
    det_j0 = np.maximum(1e-14, dy0_dxi * dz0_deta - dy0_deta * dz0_dxi)
    inv_det0 = 1.0 / det_j0
    dn0_dy = (dz0_deta[:, None] * _DN0_DXI_Q1[None, :] - dz0_dxi[:, None] * _DN0_DETA_Q1[None, :]) * inv_det0[:, None]
    dn0_dz = (-dy0_deta[:, None] * _DN0_DXI_Q1[None, :] + dy0_dxi[:, None] * _DN0_DETA_Q1[None, :]) * inv_det0[:, None]

    edofs = np.empty((ne, 8), dtype=int)
    edofs[:, 0::2] = 2 * elems
    edofs[:, 1::2] = 2 * elems + 1

    b_gp = np.zeros((ne, 4, 3, 8), dtype=float)
    b_gp[:, :, 0, 0::2] = dn_dy
    b_gp[:, :, 1, 1::2] = dn_dz
    b_gp[:, :, 2, 0::2] = dn_dz
    b_gp[:, :, 2, 1::2] = dn_dy

    b_vol = np.zeros((ne, 8), dtype=float)
    b_vol[:, 0::2] = dn0_dy
    b_vol[:, 1::2] = dn0_dz

    f_ext = np.zeros(n_dof, dtype=float)
    fe_z = np.sum(det_j[:, :, None] * _N_Q1[None, :, :], axis=1) * (-rho * gravity)
    np.add.at(f_ext, 2 * elems + 1, fe_z)

    ii = np.repeat(edofs[:, :, None], 8, axis=2).ravel()
    jj = np.repeat(edofs[:, None, :], 8, axis=1).ravel()

    free_mask = np.ones(n_dof, dtype=bool)
    free_mask[dir_dofs] = False
    free_dofs = np.where(free_mask)[0]

    gdot_c_el = np.broadcast_to(np.asarray(gdot_c, dtype=float), (ne,))
    mu_gp = np.repeat((eta_p + elem_tau_b / gdot_c_el)[:, None], 4, axis=1)
    vel = np.zeros(n_dof, dtype=float)
    vel[dir_dofs] = dir_vals
    mass_lump = np.sum(det_j[:, :, None] * _N_Q1[None, :, :], axis=1)

    for _it in range(n_picard):
        mu_el_mean = np.mean(mu_gp, axis=1)
        # Stiff selective-reduced B-bar bulk penalty enforces div(v) ~ 0 natively without post-step area hacks
        kappa_pen = 5000.0 * mu_el_mean
        k_vol_el = (4.0 * det_j0 * kappa_pen)[:, None, None] * (b_vol[:, :, None] * b_vol[:, None, :])

        w_2mu = det_j * (2.0 * mu_gp)
        cb_mat = np.einsum("st,eqtj->eqsj", _C_DEV, b_gp)
        k_dev_el = np.einsum("eq,eqsi,eqsj->eij", w_2mu, b_gp, cb_mat)
        k_el = k_dev_el + k_vol_el

        if out_of_plane_drag is not None:
            for a in range(4):
                drag_w = out_of_plane_drag * mass_lump[:, a]
                k_el[:, 2 * a, 2 * a] += drag_w
                k_el[:, 2 * a + 1, 2 * a + 1] += drag_w

        # Normalize linear system by median viscosity scale so SuperLU pivoting is strictly invariant to stress unit scaling
        mu_scale = max(float(np.median(mu_el_mean)), 1e-300)
        k_mat = sp.csc_matrix(((k_el / mu_scale).ravel(), (ii, jj)), shape=(n_dof, n_dof))
        rhs_free = (f_ext[free_dofs] / mu_scale) - k_mat[free_dofs][:, dir_dofs] @ dir_vals

        vel_next = np.zeros(n_dof, dtype=float)
        vel_next[dir_dofs] = dir_vals
        vel_next[free_dofs] = spla.spsolve(k_mat[free_dofs][:, free_dofs], rhs_free)

        ve = vel_next[edofs]
        d_2d = np.einsum("eqsi,ei->eqs", b_gp, ve)
        gdot = np.sqrt(2.0 * (d_2d[:, :, 0] ** 2 + d_2d[:, :, 1] ** 2) + d_2d[:, :, 2] ** 2)
        mu_target = eta_p + elem_tau_b[:, None] / np.maximum(gdot, gdot_c_el[:, None])
        mu_gp = 0.35 * mu_gp + 0.65 * mu_target
        vel = vel_next

    return vel


def _smooth_layer_interiors(
    coords: np.ndarray,
    layer_maps: list[np.ndarray],
) -> np.ndarray:
    """Apply boundary-preserving Coons transfinite interior mesh quality smoothing without altering boundary contour."""
    out = coords.copy()
    for mp in layer_maps:
        nz_l, nx_l = mp.shape[0] - 1, mp.shape[1] - 1
        blk = out[mp].copy()
        s = np.linspace(0.0, 1.0, nx_l + 1)[None, :, None]
        t = np.linspace(0.0, 1.0, nz_l + 1)[:, None, None]

        bot = blk[0:1, :, :]
        top = blk[-1:, :, :]
        left = blk[:, 0:1, :]
        right = blk[:, -1:, :]

        coons = (
            (1.0 - t) * bot
            + t * top
            + (1.0 - s) * left
            + s * right
            - (1.0 - s) * (1.0 - t) * blk[0:1, 0:1, :]
            - s * (1.0 - t) * blk[0:1, -1:, :]
            - (1.0 - s) * t * blk[-1:, 0:1, :]
            - s * t * blk[-1:, -1:, :]
        )
        blk[1:-1, 1:-1, :] = 0.35 * blk[1:-1, 1:-1, :] + 0.65 * coons[1:-1, 1:-1, :]
        out[mp[1:-1, 1:-1]] = blk[1:-1, 1:-1]
    return out


def _measure_bottom_layer_width_mm(coords: np.ndarray, mp0: np.ndarray) -> float:
    return float(2.0 * np.max(coords[mp0.ravel(), 0]) * 1000.0)


def simulate_regolith_printing(
    mixture: RegolithMixture,
    nozzle_d_mm: float,
    layer_h_mm: float,
    n_layers: int = 3,
    print_speed_mm_s: float = 40.0,
    extrude_speed_mm_s: float = 40.0,
    gravity: float = 1.62,
    gdot_c: float = 0.10,
    curing_alpha_pa_s: float = 0.0,
    layer_length_factor: float = 8.0,
    post_layer_wait_s: float = 0.0,
    nx_l: int = 16,
    nz_l: int = 5,
    n_weld: int = 12,
    label: str = "",
) -> RegolithPrintResult:
    """Simulate multi-layer regolith extrusion and curing under arbitrary planetary gravity g."""
    d_m = nozzle_d_mm * 1e-3
    h_m = layer_h_mm * 1e-3
    r_noz = 0.5 * d_m
    v_m = print_speed_mm_s * 1e-3
    u_m = extrude_speed_mm_s * 1e-3

    strand_area_m2 = 0.25 * np.pi * (d_m**2) * (u_m / v_m)
    half_area = 0.5 * strand_area_m2
    pass_time_s = (layer_length_factor * d_m) / v_m

    coords = np.zeros((0, 2), dtype=float)
    elems = np.zeros((0, 4), dtype=int)
    elem_layer_id = np.zeros(0, dtype=int)

    top_row_nodes: np.ndarray | None = None
    layer_maps: list[np.ndarray] = []
    layer_birth_times: list[float] = []

    contours_mm: list[np.ndarray] = []
    areas_mm2: list[float] = []
    b_widths_mm: list[float] = []
    heights_mm: list[float] = []

    time_hist: list[float] = []
    w_hist: list[float] = []
    t_now = 0.0
    w_b1_ref: float | None = None

    for k in range(1, n_layers + 1):
        coords, elems, elem_layer_id, top_row_nodes, mp_k = _append_fresh_layer_mesh(
            coords=coords,
            elems=elems,
            elem_layer_id=elem_layer_id,
            top_row_nodes=top_row_nodes,
            layer_idx=k,
            nx_l=nx_l,
            nz_l=nz_l,
            n_weld=n_weld,
            half_area_target=half_area,
            h_nom=h_m,
            r_noz=r_noz,
        )
        layer_maps.append(mp_k)
        layer_birth_times.append(t_now)

        sym_nodes = sorted({int(mp[j, 0]) for mp in layer_maps for j in range(mp.shape[0])})

        n_sq = 6
        dt_sq = (0.35 * d_m / v_m) / n_sq
        z_base_mean = 0.0 if k == 1 else float(np.mean(coords[layer_maps[k - 2][-1, : n_weld + 1], 1]))
        z_start = float(np.max(coords[top_row_nodes, 1]))
        z_target = min(k * h_m, z_base_mean + 0.96 * h_m)

        for step in range(1, n_sq + 1):
            t_now += dt_sq
            z_platen = z_start + (z_target - z_start) * (step / n_sq)

            elem_tau_b = np.empty(len(elems), dtype=float)
            for lid in range(1, k + 1):
                tc_l = max(0.0, t_now - layer_birth_times[lid - 1])
                elem_tau_b[elem_layer_id == lid] = mixture.tau_0 + curing_alpha_pa_s * tc_l

            mu_char = mixture.eta_p + elem_tau_b / gdot_c
            drag_3d = np.where(elem_layer_id < k, 0.45 * mu_char / (r_noz**2), 0.0)

            dir_map: dict[int, float] = {}
            for nid in sym_nodes:
                dir_map[2 * nid] = 0.0
            for i in range(nx_l + 1):
                nid = int(layer_maps[0][0, i])
                if i <= n_weld or coords[nid, 1] <= 1e-6 * h_m:
                    dir_map[2 * nid] = 0.0
                    dir_map[2 * nid + 1] = -coords[nid, 1] / dt_sq

            for nid in top_row_nodes:
                nid_i = int(nid)
                if coords[nid_i, 0] <= 1.04 * r_noz and coords[nid_i, 1] > z_platen:
                    dir_map[2 * nid_i + 1] = (z_platen - coords[nid_i, 1]) / dt_sq

            d_dofs = np.asarray(sorted(dir_map.keys()), dtype=int)
            d_vals = np.asarray([dir_map[d] for d in d_dofs], dtype=float)

            vel = _biviscous_stokes_velocity(
                coords,
                elems,
                elem_tau_b,
                mixture.eta_p,
                gdot_c,
                mixture.rho,
                gravity,
                d_dofs,
                d_vals,
                out_of_plane_drag=drag_3d,
            )
            coords = coords + dt_sq * vel.reshape(-1, 2)
            coords[:, 0] = np.maximum(0.0, coords[:, 0])
            coords[:, 1] = np.maximum(0.0, coords[:, 1])
            coords = _smooth_layer_interiors(coords, layer_maps)

        if k == 1 and w_b1_ref is None:
            w_b1_ref = _measure_bottom_layer_width_mm(coords, layer_maps[0])
            time_hist.append(t_now)
            w_hist.append(w_b1_ref)
        elif w_b1_ref is not None:
            time_hist.append(t_now)
            w_hist.append(_measure_bottom_layer_width_mm(coords, layer_maps[0]))

        rem_travel_s = max(0.0, pass_time_s - (0.35 * d_m / v_m))
        total_hold_s = rem_travel_s + post_layer_wait_s
        if total_hold_s > 1e-9:
            p_h_est = mixture.rho * gravity * (k * h_m)
            slump_ratio = p_h_est / max(mixture.tau_0, 1e-30 * max(p_h_est, 1e-30))
            n_hold_nom = 24 if (post_layer_wait_s > 10.0 or slump_ratio > 6.0) else 10
            dt_nom = total_hold_s / n_hold_nom
            cfl_cap = 0.14 * h_m
            t_rem = total_hold_s
            n_sub_guard = 0

            while t_rem > 1e-12 * total_hold_s and n_sub_guard < 400:
                n_sub_guard += 1
                dt_try = min(dt_nom, t_rem)
                elem_tau_b = np.empty(len(elems), dtype=float)
                for lid in range(1, k + 1):
                    tc_l = max(0.0, (t_now + 0.5 * dt_try) - layer_birth_times[lid - 1])
                    elem_tau_b[elem_layer_id == lid] = mixture.tau_0 + curing_alpha_pa_s * tc_l

                z_top_cur = float(np.max(coords[:, 1]))
                el_zc = np.mean(coords[elems, 1], axis=1)
                p_hydro_local = mixture.rho * gravity * np.maximum(0.0, z_top_cur - el_zc)
                ratio_tau = elem_tau_b / np.maximum(p_hydro_local, 1e-30 * np.maximum(elem_tau_b, 1e-300))
                eff_gdot_c = gdot_c * (0.12 + 0.88 / (1.0 + np.minimum(ratio_tau, 1e6) ** 4))

                dir_map = {}
                for nid in sym_nodes:
                    dir_map[2 * nid] = 0.0
                for i in range(nx_l + 1):
                    nid = int(layer_maps[0][0, i])
                    if i <= n_weld or coords[nid, 1] <= 1e-6 * h_m:
                        dir_map[2 * nid] = 0.0
                        dir_map[2 * nid + 1] = 0.0

                d_dofs = np.asarray(sorted(dir_map.keys()), dtype=int)
                d_vals = np.asarray([dir_map[d] for d in d_dofs], dtype=float)

                vel = _biviscous_stokes_velocity(
                    coords,
                    elems,
                    elem_tau_b,
                    mixture.eta_p,
                    float(np.mean(eff_gdot_c)),
                    mixture.rho,
                    gravity,
                    d_dofs,
                    d_vals,
                    out_of_plane_drag=None,
                )
                v_xy = vel.reshape(-1, 2)
                v_max = float(np.max(np.linalg.norm(v_xy, axis=1)))
                if v_max * dt_try > cfl_cap:
                    dt_actual = max(cfl_cap / v_max, 1e-3 * total_hold_s)
                    dt_actual = min(dt_actual, dt_try)
                else:
                    dt_actual = dt_try

                coords = coords + dt_actual * v_xy
                coords[:, 0] = np.maximum(0.0, coords[:, 0])
                coords[:, 1] = np.maximum(0.0, coords[:, 1])
                coords = _smooth_layer_interiors(coords, layer_maps)
                t_now += dt_actual
                t_rem -= dt_actual
                if w_b1_ref is not None:
                    time_hist.append(t_now)
                    w_hist.append(_measure_bottom_layer_width_mm(coords, layer_maps[0]))

        contours_mm.append(_extract_symmetric_contour_mm(coords, layer_maps, n_weld))
        areas_mm2.append(2.0 * _polygon_area_elems(coords, elems) * 1e6)
        b_widths_mm.append(_measure_bottom_layer_width_mm(coords, layer_maps[0]))
        heights_mm.append(float(np.max(coords[:, 1]) * 1000.0))

    assert w_b1_ref is not None
    w0 = b_widths_mm[0]
    db_layers = [(w - w0) / w0 * 100.0 for w in b_widths_mm]
    w_hist_arr = np.asarray(w_hist, dtype=float)
    db_hist_arr = (w_hist_arr - w_b1_ref) / w_b1_ref * 100.0

    return RegolithPrintResult(
        label=label or f"{mixture.case_id} (D={nozzle_d_mm}mm, g={gravity})",
        contours_by_layer_mm=contours_mm,
        areas_mm2=areas_mm2,
        bottom_widths_mm=b_widths_mm,
        heights_mm=heights_mm,
        deformation_db_pct=db_layers,
        time_history_s=np.asarray(time_hist, dtype=float),
        db_history_pct=db_hist_arr,
    )
