"""Chapter 17: Multi-layer EVP deposition, filament tearing, and core-shell printability.

Implements:
    - 2D Updated-Lagrangian selective-reduced-integration (B-bar Q1) Elasto-Visco-Plastic
      (Perzyna / Bingham-Maxwell EVP) cross-sectional continuum FEM modeling sequential
      multi-layer 3DCP filament deposition (Spangenberg, Leal da Silva, Comminal, Mollah,
      Andersen & Stang, 2021, RILEM Technical Letters 6, 119-123). During active nozzle
      squeezing of layer k > 1, underlying filaments (layer_id < k) experience 2.5D
      out-of-plane elastic shear confinement k_3D proportional to G / R_noz^2 representing
      longitudinal continuity of the printed bead outside the nozzle footprint; during
      inter-layer dwell, the cross-section relaxes freely via Perzyna viscoplasticity.
    - Kinematic filament extrusion-to-print speed ratio U / V regime diagnostics
      (tearing/discontinuous beads vs nominal width vs over-extruded coiling).
    - Coaxial core-shell pumping-memory printability model coupling Chapter 12's
      two-fluid plug-radius ratio xi_plug = min(1, 2*tau_0 / (G*(R - ell))) with
      Chapter 02's two-stage thixotropy (static core tau_s + broken-down outer shell
      tau_d + A_thix * t), alongside verified filler-modified printable cement paste
      benchmarks from Haghighat, Montazerian, Spangenberg & Jacobsen (2027,
      Construction and Building Materials 554, 149067).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from ._validation import as_real_float
from .constitutive import UnifiedYieldStressFluid
from .pipe_twofluid import TwoFluidPipeConfig, solve_pressure_gradient_for_flow_rate


@dataclass(frozen=True)
class MortarEVPParams:
    """Material and process parameters from Spangenberg et al. (2021) Section 2."""

    rho: float = 2100.0
    gravity: float = 9.81
    tau_0: float = 630.0
    mu_p: float = 7.5
    shear_modulus_g: float = 1e5
    bulk_modulus_k: float = 8e5
    nozzle_d: float = 0.025
    layer_h: float = 0.0125
    print_speed_v: float = 0.030
    extrude_speed_u: float = 0.0336

    def __post_init__(self) -> None:
        as_real_float(self.rho, "rho", positive=True)
        as_real_float(self.gravity, "gravity", non_negative=True)
        as_real_float(self.tau_0, "tau_0", positive=True)
        as_real_float(self.mu_p, "mu_p", positive=True)
        as_real_float(self.shear_modulus_g, "shear_modulus_g", positive=True)
        as_real_float(self.bulk_modulus_k, "bulk_modulus_k", positive=True)
        as_real_float(self.nozzle_d, "nozzle_d", positive=True)
        as_real_float(self.layer_h, "layer_h", positive=True)
        as_real_float(self.print_speed_v, "print_speed_v", positive=True)
        as_real_float(self.extrude_speed_u, "extrude_speed_u", positive=True)

    @property
    def strand_area_m2(self) -> float:
        return 0.25 * np.pi * (self.nozzle_d**2) * (self.extrude_speed_u / self.print_speed_v)


@dataclass(frozen=True)
class LayerDepositionSnapshot:
    """Post-squeeze and post-relaxation state after depositing layer N_L."""

    n_layers: int
    coords_squeeze: np.ndarray
    coords_relaxed: np.ndarray
    elems: np.ndarray
    elem_layer_id: np.ndarray
    tau_ii_squeeze: np.ndarray
    yielded_squeeze: np.ndarray
    nozzle_pressure_pa: float
    nozzle_ezz_pa: float
    nozzle_total_load_pa: float
    outer_contour_mm: np.ndarray
    layer_widths_mm: list[float]
    total_height_mm: float

    @property
    def nozzle_extra_zz_pa(self) -> float:
        """Upward compressive deviatoric vertical normal stress component -s_zz [Pa]."""
        return self.nozzle_ezz_pa


def filament_speed_ratio_diagnostics(
    extrude_speed_u_m_s: float,
    print_speed_v_m_s: float,
    nozzle_d_m: float,
    layer_h_m: float,
) -> dict[str, float | str]:
    """Evaluate mass-conserving filament width W_eq = (pi * D^2 / (4 * h)) * (U / V) and print regime."""
    as_real_float(extrude_speed_u_m_s, "extrude_speed_u_m_s", positive=True)
    as_real_float(print_speed_v_m_s, "print_speed_v_m_s", positive=True)
    as_real_float(nozzle_d_m, "nozzle_d_m", positive=True)
    as_real_float(layer_h_m, "layer_h_m", positive=True)
    ratio_uv = extrude_speed_u_m_s / print_speed_v_m_s
    area = 0.25 * np.pi * (nozzle_d_m**2) * ratio_uv
    w_eq = area / layer_h_m
    w_over_d = w_eq / nozzle_d_m
    if w_over_d < 0.72:
        regime = "tearing / discontinuous bead (under-extrusion)"
    elif w_over_d <= 1.65:
        regime = "continuous stable bead"
    else:
        regime = "over-extrusion lateral bulging / coiling"
    return {
        "speed_ratio_u_over_v": float(ratio_uv),
        "strand_area_m2": float(area),
        "equivalent_width_m": float(w_eq),
        "width_to_nozzle_ratio": float(w_over_d),
        "regime": regime,
    }


def coreshell_pumping_memory_yield_stress(
    tau_static_pa: float,
    tau_dynamic_pa: float,
    mu_p_bulk_pa_s: float,
    tau0_ll_pa: float,
    mu_p_ll_pa_s: float,
    nozzle_radius_m: float,
    ll_thickness_m: float,
    flow_rate_m3_s: float,
    a_thix_pa_s: float,
    rest_time_s: np.ndarray | float,
) -> dict[str, np.ndarray | float]:
    """Compute composite filament yield stress coupling Ch 12 coaxial plug core with Ch 02 thixotropy.

    During pumping/extrusion at discharge Q, bulk paste inside r <= r_plug = 2 * tau_dynamic / G
    remains unyielded at static yield stress tau_static_pa (area fraction f_core = xi_plug^2),
    whereas the sheared outer shell r_plug < r <= R - ell exits at tau_dynamic_pa and rebuilds via
    tau_shell(t) = tau_dynamic_pa + a_thix_pa_s * t (Roussel, 2018; Perrot et al., 2016).
    """
    if tau_static_pa < tau_dynamic_pa or tau_dynamic_pa <= 0.0:
        raise ValueError("Require tau_static_pa >= tau_dynamic_pa > 0.")
    cfg = TwoFluidPipeConfig(
        bulk=UnifiedYieldStressFluid.bingham(tau_dynamic_pa, mu_p_bulk_pa_s),
        lubrication=UnifiedYieldStressFluid.bingham(tau0_ll_pa, mu_p_ll_pa_s),
        pipe_radius_m=nozzle_radius_m,
        ll_thickness_m=ll_thickness_m,
    )
    g_req = solve_pressure_gradient_for_flow_rate(cfg, flow_rate_m3_s)
    r_core = nozzle_radius_m - ll_thickness_m
    r_plug = (2.0 * tau_dynamic_pa / g_req) if g_req > 0.0 else r_core
    xi_plug = float(np.clip(r_plug / max(r_core, 1e-12), 0.0, 1.0))
    f_core = xi_plug**2

    t_arr = np.asarray(rest_time_s, dtype=float)
    tau_shell = tau_dynamic_pa + a_thix_pa_s * np.maximum(t_arr, 0.0)
    tau_core = np.maximum(tau_static_pa, tau_shell)
    tau_comp = f_core * tau_core + (1.0 - f_core) * tau_shell

    return {
        "grad_p_pa_m": g_req,
        "xi_plug": xi_plug,
        "core_area_fraction": f_core,
        "tau_shell_pa": float(tau_shell) if np.ndim(rest_time_s) == 0 else tau_shell,
        "tau_composite_pa": float(tau_comp) if np.ndim(rest_time_s) == 0 else tau_comp,
    }


# Tier 2 synthetic mortar-scale core-shell pumping-memory cases (Roussel, 2018; Perrot et al., 2016)
SYNTHETIC_CORESHELL_MORTARS: tuple[dict[str, float | str], ...] = (
    {"id": "Ref-OPC", "tau_d_pa": 320.0, "tau_s_pa": 680.0, "mu_p_pa_s": 14.0, "a_thix_pa_s": 1.4},
    {"id": "SP-Dispersed", "tau_d_pa": 145.0, "tau_s_pa": 290.0, "mu_p_pa_s": 6.5, "a_thix_pa_s": 0.55},
    {"id": "NC-Flocculated", "tau_d_pa": 540.0, "tau_s_pa": 1420.0, "mu_p_pa_s": 16.5, "a_thix_pa_s": 6.8},
    {"id": "VMA-Viscous", "tau_d_pa": 460.0, "tau_s_pa": 910.0, "mu_p_pa_s": 34.0, "a_thix_pa_s": 2.1},
    {"id": "SP+NC-Hybrid", "tau_d_pa": 280.0, "tau_s_pa": 1150.0, "mu_p_pa_s": 8.5, "a_thix_pa_s": 5.4},
)

# Tier 3 primary experimental printable filler-modified cement pastes from
# Haghighat, Montazerian, Spangenberg & Jacobsen (2027, Constr. Build. Mater. 554, 149067, pp. 7-20)
HAGHIGHAT_2027_PRINTABLE_PASTES: tuple[dict[str, float | str], ...] = (
    {"id": "04-1C0.85", "wb": 0.4, "sp_pct": 1.0, "filler": "C", "filler_b": 0.85, "sof_pct": 75.0, "hyst_loop_pa_s": 61.98, "eta_fluid_mpa_s": 1.209},
    {"id": "04-1C0.44", "wb": 0.4, "sp_pct": 1.0, "filler": "C", "filler_b": 0.44, "sof_pct": 62.0, "hyst_loop_pa_s": 324.43, "eta_fluid_mpa_s": 1.396},
    {"id": "04-0.75F0.15", "wb": 0.4, "sp_pct": 0.75, "filler": "F", "filler_b": 0.15, "sof_pct": 61.0, "hyst_loop_pa_s": 191.06, "eta_fluid_mpa_s": 1.228},
    {"id": "04-1.5F0.44", "wb": 0.4, "sp_pct": 1.5, "filler": "F", "filler_b": 0.44, "sof_pct": 56.0, "hyst_loop_pa_s": 456.84, "eta_fluid_mpa_s": 1.178},
    {"id": "04-0.75F0.44", "wb": 0.4, "sp_pct": 0.75, "filler": "F", "filler_b": 0.44, "sof_pct": 37.0, "hyst_loop_pa_s": 258.61, "eta_fluid_mpa_s": 1.226},
    {"id": "06-1.5F0.44", "wb": 0.6, "sp_pct": 1.5, "filler": "F", "filler_b": 0.44, "sof_pct": 52.0, "hyst_loop_pa_s": 1.93, "eta_fluid_mpa_s": 1.180},
)


def _q1_reference_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    g = 1.0 / np.sqrt(3.0)
    pts = [(-g, -g), (g, -g), (g, g), (-g, g)]
    n_gp = np.zeros((4, 4))
    dn_dxi = np.zeros((4, 4))
    dn_deta = np.zeros((4, 4))

    signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    for q, (xi, eta) in enumerate(pts):
        for a, (sx, se) in enumerate(signs):
            n_gp[q, a] = 0.25 * (1.0 + sx * xi) * (1.0 + se * eta)
            dn_dxi[q, a] = 0.25 * sx * (1.0 + se * eta)
            dn_deta[q, a] = 0.25 * se * (1.0 + sx * xi)

    dn0_dxi = np.array([-0.25, 0.25, 0.25, -0.25])
    dn0_deta = np.array([-0.25, -0.25, 0.25, 0.25])
    n0 = np.array([0.25, 0.25, 0.25, 0.25])
    return n_gp, dn_dxi, dn_deta, n0, dn0_dxi, dn0_deta


_N_Q1, _DN_DXI_Q1, _DN_DETA_Q1, _N0_Q1, _DN0_DXI_Q1, _DN0_DETA_Q1 = _q1_reference_tables()

_C_DEV = np.array(
    [
        [2.0 / 3.0, -1.0 / 3.0, 0.0],
        [-1.0 / 3.0, 2.0 / 3.0, 0.0],
        [0.0, 0.0, 0.5],
    ],
    dtype=float,
)


def _polygon_area_elems(coords: np.ndarray, elems: np.ndarray) -> float:
    p = coords[elems]
    x0, y0 = p[:, 0, 0], p[:, 0, 1]
    x1, y1 = p[:, 1, 0], p[:, 1, 1]
    x2, y2 = p[:, 2, 0], p[:, 2, 1]
    x3, y3 = p[:, 3, 0], p[:, 3, 1]
    area2 = (x0 * y1 - x1 * y0) + (x1 * y2 - x2 * y1) + (x2 * y3 - x3 * y2) + (x3 * y0 - x0 * y3)
    return float(0.5 * np.sum(area2))


def _append_fresh_layer_mesh(
    coords: np.ndarray,
    elems: np.ndarray,
    elem_layer_id: np.ndarray,
    top_row_nodes: np.ndarray | None,
    layer_idx: int,
    nx_l: int,
    nz_l: int,
    n_weld: int,
    half_area_target: float,
    h_nom: float,
    r_noz: float,
    initial_overshoot: float = 1.14,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    h_init = initial_overshoot * h_nom
    r_cap = 0.36 * h_init
    w_shelf_est = max(0.85 * r_noz, (half_area_target - 0.5 * np.pi * r_cap * (0.5 * h_init)) / h_init)

    def _build_layer_grid(width_scale: float) -> np.ndarray:
        w_sh = w_shelf_est * width_scale
        grid_yz = np.zeros((nz_l + 1, nx_l + 1, 2), dtype=float)

        if top_row_nodes is None:
            z_base_weld = np.zeros(n_weld + 1)
            y_base_weld = np.linspace(0.0, w_sh, n_weld + 1)
            w_top = w_sh
        else:
            base_pts = coords[top_row_nodes[: n_weld + 1]]
            y_base_weld = base_pts[:, 0].copy()
            z_base_weld = base_pts[:, 1].copy()
            w_top = w_shelf_est * width_scale

        z_ref = float(np.mean(z_base_weld))
        for j in range(nz_l + 1):
            eta = j / nz_l
            bulge = np.sin(np.pi * eta)
            for i in range(nx_l + 1):
                if i <= n_weld:
                    frac = i / n_weld
                    if top_row_nodes is None:
                        y_b = frac * w_sh
                        z_b = 0.0
                    else:
                        y_b = y_base_weld[i]
                        z_b = z_base_weld[i]
                    dome = 0.04 * h_init * np.cos(0.5 * np.pi * frac)
                    z_t = z_ref + h_init + dome
                    y_t = frac * w_top
                    grid_yz[j, i, 0] = (1.0 - eta) * y_b + eta * y_t
                    grid_yz[j, i, 1] = (1.0 - eta) * z_b + eta * z_t
                else:
                    u_out = (i - n_weld) / (nx_l - n_weld)
                    y_edge = (1.0 - eta) * y_base_weld[-1] + eta * w_top
                    z_edge_b = z_base_weld[-1]
                    z_edge_t = z_ref + h_init
                    lift_b = 0.16 * h_init * (u_out**1.4)
                    drop_t = 0.16 * h_init * (u_out**1.4)
                    z_lo = z_edge_b + lift_b
                    z_hi = z_edge_t - drop_t
                    y_out = y_edge + width_scale * r_cap * (0.30 * u_out + 0.70 * u_out * bulge)
                    grid_yz[j, i, 0] = y_out
                    grid_yz[j, i, 1] = (1.0 - eta) * z_lo + eta * z_hi
        return grid_yz

    def _area_of_scale(sc: float) -> float:
        g_yz = _build_layer_grid(sc)
        flat_pts = g_yz.reshape(-1, 2)
        loc_el = []
        for j in range(nz_l):
            for i in range(nx_l):
                n00 = j * (nx_l + 1) + i
                loc_el.append([n00, n00 + 1, n00 + nx_l + 2, n00 + nx_l + 1])
        return _polygon_area_elems(flat_pts, np.asarray(loc_el, dtype=int))

    lo_s, hi_s = 0.4, 2.6
    for _ in range(32):
        mid_s = 0.5 * (lo_s + hi_s)
        if _area_of_scale(mid_s) < half_area_target:
            lo_s = mid_s
        else:
            hi_s = mid_s
    grid_yz = _build_layer_grid(0.5 * (lo_s + hi_s))

    node_map = np.empty((nz_l + 1, nx_l + 1), dtype=int)
    new_pts: list[np.ndarray] = []
    next_id = len(coords)

    for j in range(nz_l + 1):
        for i in range(nx_l + 1):
            if j == 0 and top_row_nodes is not None and i <= n_weld:
                node_map[j, i] = int(top_row_nodes[i])
            else:
                node_map[j, i] = next_id
                new_pts.append(grid_yz[j, i])
                next_id += 1

    coords_out = np.vstack([coords, np.asarray(new_pts)]) if len(coords) > 0 else np.asarray(new_pts)

    new_elems = np.empty((nx_l * nz_l, 4), dtype=int)
    e = 0
    for j in range(nz_l):
        for i in range(nx_l):
            new_elems[e] = [
                node_map[j, i],
                node_map[j, i + 1],
                node_map[j + 1, i + 1],
                node_map[j + 1, i],
            ]
            e += 1

    elems_out = np.vstack([elems, new_elems]) if len(elems) > 0 else new_elems
    layer_ids_out = np.concatenate([elem_layer_id, np.full(len(new_elems), layer_idx, dtype=int)])
    return coords_out, elems_out, layer_ids_out, node_map[-1, :].copy(), node_map


def _solve_evp_increment(
    coords: np.ndarray,
    coords_ref_layer: np.ndarray,
    elems: np.ndarray,
    elem_layer_id: np.ndarray,
    active_layer: int,
    s_gp_prev: np.ndarray,
    p_c_prev: np.ndarray,
    params: MortarEVPParams,
    dt: float,
    dir_dofs: np.ndarray,
    dir_vals: np.ndarray,
    out_of_plane_support: bool = True,
    n_sub_iter: int = 10,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_nodes = len(coords)
    n_dof = 2 * n_nodes
    ne = len(elems)

    g_mod = params.shear_modulus_g
    k_mod = params.bulk_modulus_k
    tau_0 = params.tau_0
    alpha_vp = (g_mod * dt) / params.mu_p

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
    body_fz = -params.rho * params.gravity
    fe_z = np.sum(det_j[:, :, None] * _N_Q1[None, :, :], axis=1) * body_fz
    np.add.at(f_ext, 2 * elems + 1, fe_z)

    ii = np.repeat(edofs[:, :, None], 8, axis=2).ravel()
    jj = np.repeat(edofs[:, None, :], 8, axis=1).ravel()

    free_mask = np.ones(n_dof, dtype=bool)
    free_mask[dir_dofs] = False
    free_dofs = np.where(free_mask)[0]

    du = np.zeros(n_dof, dtype=float)
    du[dir_dofs] = dir_vals

    s_gp_new = s_gp_prev.copy()
    p_c_new = p_c_prev.copy()
    tau_ii_el = np.zeros(ne, dtype=float)
    f_int = np.zeros(n_dof, dtype=float)

    k_vol_el = (4.0 * det_j0 * k_mod)[:, None, None] * (b_vol[:, :, None] * b_vol[:, None, :])

    k_3d_el = np.zeros((ne, 8, 8), dtype=float)
    if out_of_plane_support and active_layer > 1:
        r_noz = 0.5 * params.nozzle_d
        depth_layers = np.maximum(0, active_layer - elem_layer_id).astype(float)
        k_spring = np.where(depth_layers > 0, (1.85 * g_mod / (r_noz**2)) * (depth_layers**2.2), 0.0)
        mass_lump = np.sum(det_j[:, :, None] * _N_Q1[None, :, :], axis=1)
        for a in range(4):
            k_3d_el[:, 2 * a, 2 * a] += k_spring * mass_lump[:, a]
            k_3d_el[:, 2 * a + 1, 2 * a + 1] += k_spring * mass_lump[:, a]
    u_cum_all = (coords - coords_ref_layer).ravel()

    # Scale-covariant force and stiffness normalization for strict Pa <-> MPa invariance
    f_scale = max(float(np.linalg.norm(f_ext)), tau_0 * params.nozzle_d, g_mod * (params.nozzle_d**2) * 1e-4, 1e-300)
    stiff_scale = max(g_mod, k_mod, 1e-300)

    for _it in range(n_sub_iter):
        du_e = du[edofs]
        deps_2d = np.einsum("eqsi,ei->eqs", b_gp, du_e)
        deps_v0 = np.einsum("ei,ei->e", b_vol, du_e)

        p_c_new = p_c_prev - k_mod * deps_v0

        tr_2d = deps_2d[:, :, 0] + deps_2d[:, :, 1]
        de_yy = deps_2d[:, :, 0] - tr_2d / 3.0
        de_zz = deps_2d[:, :, 1] - tr_2d / 3.0
        de_xx = -tr_2d / 3.0
        de_yz = 0.5 * deps_2d[:, :, 2]

        s_tr_yy = s_gp_prev[:, :, 0] + 2.0 * g_mod * de_yy
        s_tr_zz = s_gp_prev[:, :, 1] + 2.0 * g_mod * de_zz
        s_tr_xx = s_gp_prev[:, :, 2] + 2.0 * g_mod * de_xx
        s_tr_yz = s_gp_prev[:, :, 3] + 2.0 * g_mod * de_yz

        tau_tr = np.sqrt(0.5 * (s_tr_yy**2 + s_tr_zz**2 + s_tr_xx**2 + 2.0 * s_tr_yz**2))
        yielded = tau_tr > tau_0
        tau_new = np.where(yielded, (tau_tr + alpha_vp * tau_0) / (1.0 + alpha_vp), tau_tr)
        scale = np.where(yielded, tau_new / np.maximum(tau_tr, 1e-300), 1.0)

        s_gp_new[:, :, 0] = scale * s_tr_yy
        s_gp_new[:, :, 1] = scale * s_tr_zz
        s_gp_new[:, :, 2] = scale * s_tr_xx
        s_gp_new[:, :, 3] = scale * s_tr_yz
        tau_ii_el = np.mean(tau_new, axis=1)

        g_alg = g_mod * scale

        s_vec = np.stack([s_gp_new[:, :, 0], s_gp_new[:, :, 1], s_gp_new[:, :, 3]], axis=-1)
        f_dev_el = np.einsum("eq,eqsi,eqs->ei", det_j, b_gp, s_vec)
        f_vol_el = -(4.0 * det_j0 * p_c_new)[:, None] * b_vol
        f_3d_el = np.einsum("eij,ej->ei", k_3d_el, u_cum_all[edofs] + du_e)
        f_int = np.zeros(n_dof, dtype=float)
        np.add.at(f_int, edofs, f_dev_el + f_vol_el + f_3d_el)

        res_free = f_ext[free_dofs] - f_int[free_dofs]
        if _it >= 1 and float(np.linalg.norm(res_free)) < 1e-5 * f_scale:
            break

        w_2g = det_j * (2.0 * g_alg)
        cb = np.einsum("st,eqtj->eqsj", _C_DEV, b_gp)
        k_dev_el = np.einsum("eq,eqsi,eqsj->eij", w_2g, b_gp, cb)
        k_el = (k_dev_el + k_vol_el + k_3d_el) / stiff_scale

        k_mat = sp.csc_matrix((k_el.ravel(), (ii, jj)), shape=(n_dof, n_dof))
        delta_du_free = spla.spsolve(k_mat[free_dofs][:, free_dofs], res_free / stiff_scale)
        du[free_dofs] += 0.88 * delta_du_free

    return du, s_gp_new, p_c_new, tau_ii_el, f_int


def _extract_symmetric_contour_mm(
    coords: np.ndarray,
    layer_maps: list[np.ndarray],
    n_weld: int,
) -> np.ndarray:
    right_pts: list[np.ndarray] = []

    m0 = layer_maps[0]
    for i in range(m0.shape[1]):
        right_pts.append(coords[m0[0, i]])

    for k, mp in enumerate(layer_maps):
        nz_k, nx_k = mp.shape[0] - 1, mp.shape[1] - 1
        for j in range(1, nz_k + 1):
            right_pts.append(coords[mp[j, nx_k]])
        if k < len(layer_maps) - 1:
            for i in range(nx_k - 1, n_weld - 1, -1):
                right_pts.append(coords[mp[nz_k, i]])
            mp_next = layer_maps[k + 1]
            for i in range(n_weld + 1, nx_k + 1):
                right_pts.append(coords[mp_next[0, i]])
        else:
            for i in range(nx_k - 1, -1, -1):
                right_pts.append(coords[mp[nz_k, i]])

    right_arr = np.asarray(right_pts) * 1000.0
    left_arr = right_arr[::-1].copy()
    left_arr[:, 0] *= -1.0
    return np.vstack([right_arr, left_arr[1:]])


def simulate_multilayer_3dcp(
    n_layers_max: int = 3,
    params: MortarEVPParams | None = None,
    nx_l: int = 20,
    nz_l: int = 6,
    n_weld: int = 15,
    dwell_time_s: float | None = None,
) -> list[LayerDepositionSnapshot]:
    """Run sequential 1..N_L-layer EVP deposition simulation (Spangenberg et al., 2021).

    During nozzle passage on layer ``k``, active nozzle-platen contact DOFs compress the
    fresh bead to target height ``z_base + h_nom`` while underlying layers ``1..k-1`` are
    supported by 2.5D out-of-plane elastic shear confinement ``k_3D`` representing
    longitudinal continuity of the printed wall outside the local nozzle footprint.
    ``nozzle_total_load_pa`` is extracted directly from vertical equilibrium nodal
    reaction forces ``sum(-f_int[platen_zdofs]) / contact_area``, and decomposed
    consistently across the active contact elements via ``-sigma_zz = p_c - s_zz``.
    Over the subsequent inter-layer dwell interval ``dwell_time_s`` (defaulting to
    ``10 * nozzle_d / print_speed_v``), platen contact and 2.5D nozzle confinement are
    released so stresses relax physically via Perzyna viscoplasticity under self-weight.
    """
    if params is None:
        params = MortarEVPParams()

    r_noz = 0.5 * params.nozzle_d
    h_nom = params.layer_h
    half_area = 0.5 * params.strand_area_m2
    if dwell_time_s is None:
        dwell_time_s = 10.0 * params.nozzle_d / params.print_speed_v

    coords = np.zeros((0, 2), dtype=float)
    elems = np.zeros((0, 4), dtype=int)
    elem_layer_id = np.zeros(0, dtype=int)
    s_gp = np.zeros((0, 4, 4), dtype=float)
    p_c = np.zeros(0, dtype=float)

    top_row_nodes: np.ndarray | None = None
    layer_maps: list[np.ndarray] = []
    snapshots: list[LayerDepositionSnapshot] = []

    for k in range(1, n_layers_max + 1):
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
            h_nom=h_nom,
            r_noz=r_noz,
            initial_overshoot=1.08,
        )
        layer_maps.append(mp_k)
        n_new_el = nx_l * nz_l
        s_gp = np.concatenate([s_gp, np.zeros((n_new_el, 4, 4), dtype=float)], axis=0)
        p_c = np.concatenate([p_c, np.zeros(n_new_el, dtype=float)], axis=0)

        sym_nodes = sorted({int(mp[j, 0]) for mp in layer_maps for j in range(mp.shape[0])})
        base_nodes = [int(layer_maps[0][0, i]) for i in range(n_weld + 1)]

        coords_ref_layer = coords.copy()
        z_base_mean = 0.0 if k == 1 else float(np.mean(coords[layer_maps[k - 2][-1, : n_weld + 1], 1]))
        z_start = float(np.max(coords[top_row_nodes, 1]))
        z_target = z_base_mean + h_nom
        n_squeeze = 16
        dt_sq = (0.35 * params.nozzle_d / params.print_speed_v) / n_squeeze

        tau_ii_sq = np.zeros(len(elems))
        f_int = np.zeros(2 * len(coords), dtype=float)
        platen_nids_active: set[int] = set()

        for step in range(1, n_squeeze + 1):
            z_platen = z_start + (z_target - z_start) * (step / n_squeeze)

            dir_map: dict[int, float] = {}
            for nid in sym_nodes:
                dir_map[2 * nid] = 0.0
            for nid in base_nodes:
                dir_map[2 * nid] = 0.0
                dir_map[2 * nid + 1] = 0.0

            for i in range(n_weld + 1, nx_l + 1):
                nid = int(layer_maps[0][0, i])
                if coords[nid, 1] < 0.0:
                    dir_map[2 * nid + 1] = -coords[nid, 1]

            step_platen: set[int] = set()
            for nid in top_row_nodes:
                nid_i = int(nid)
                if coords[nid_i, 0] <= 1.05 * r_noz and coords[nid_i, 1] > z_platen:
                    dir_map[2 * nid_i + 1] = z_platen - coords[nid_i, 1]
                    step_platen.add(nid_i)
            if step_platen:
                platen_nids_active = step_platen

            d_dofs = np.asarray(sorted(dir_map.keys()), dtype=int)
            d_vals = np.asarray([dir_map[d] for d in d_dofs], dtype=float)

            du, s_gp, p_c, tau_ii_sq, f_int = _solve_evp_increment(
                coords,
                coords_ref_layer,
                elems,
                elem_layer_id,
                k,
                s_gp,
                p_c,
                params,
                dt_sq,
                d_dofs,
                d_vals,
                out_of_plane_support=True,
            )
            coords = coords + du.reshape(-1, 2)

        coords_at_squeeze = coords.copy()
        tau_at_squeeze = tau_ii_sq.copy()
        yielded_at_squeeze = tau_at_squeeze > params.tau_0

        # Physical nozzle load from equilibrium reaction forces sum(-f_int[platen_zdofs]) / contact_area
        # and consistent Cauchy decomposition -sigma_zz = p_c - s_zz across tributary top contact elements.
        k_el_start = (k - 1) * n_new_el + (nz_l - 1) * nx_l
        top_el_ids = np.arange(k_el_start, k_el_start + nx_l)
        top_n3 = elems[top_el_ids, 3]
        top_n2 = elems[top_el_ids, 2]
        top_edge_w = np.abs(coords[top_n2, 0] - coords[top_n3, 0])
        in_p3 = np.array([int(n) in platen_nids_active for n in top_n3], dtype=float)
        in_p2 = np.array([int(n) in platen_nids_active for n in top_n2], dtype=float)
        trib_weights = 0.5 * (in_p3 + in_p2) * top_edge_w
        contact_area = max(float(np.sum(trib_weights)), 1e-12 * r_noz)

        platen_zdofs = np.asarray([2 * nid + 1 for nid in sorted(platen_nids_active)], dtype=int)
        tot_noz = float(np.sum(-f_int[platen_zdofs]) / contact_area) if len(platen_zdofs) > 0 else 0.0

        szz_top_el = 0.5 * (s_gp[top_el_ids, 2, 1] + s_gp[top_el_ids, 3, 1])
        ezz_noz = float(np.sum(trib_weights * (-szz_top_el)) / contact_area)
        p_noz = float(np.sum(trib_weights * p_c[top_el_ids]) / contact_area)

        # Physical Perzyna relaxation over the inter-layer dwell interval (no artificial stress erasure)
        n_relax = 8
        dt_rel = max(float(dwell_time_s), 1e-6) / n_relax
        for _step in range(n_relax):
            dir_map = {}
            for nid in sym_nodes:
                dir_map[2 * nid] = 0.0
            for nid in base_nodes:
                dir_map[2 * nid] = 0.0
                dir_map[2 * nid + 1] = 0.0
            for i in range(n_weld + 1, nx_l + 1):
                nid = int(layer_maps[0][0, i])
                if coords[nid, 1] <= 0.0:
                    dir_map[2 * nid + 1] = -coords[nid, 1]

            d_dofs = np.asarray(sorted(dir_map.keys()), dtype=int)
            d_vals = np.asarray([dir_map[d] for d in d_dofs], dtype=float)
            du, s_gp, p_c, _, _ = _solve_evp_increment(
                coords,
                coords,
                elems,
                elem_layer_id,
                k,
                s_gp,
                p_c,
                params,
                dt_rel,
                d_dofs,
                d_vals,
                out_of_plane_support=False,
            )
            coords = coords + du.reshape(-1, 2)

        contour_mm = _extract_symmetric_contour_mm(coords, layer_maps, n_weld)
        widths_mm = [float(2.0 * np.max(coords[mp.ravel(), 0]) * 1000.0) for mp in layer_maps]
        h_tot_mm = float(np.max(coords[:, 1]) * 1000.0)

        snapshots.append(
            LayerDepositionSnapshot(
                n_layers=k,
                coords_squeeze=coords_at_squeeze,
                coords_relaxed=coords.copy(),
                elems=elems.copy(),
                elem_layer_id=elem_layer_id.copy(),
                tau_ii_squeeze=tau_at_squeeze,
                yielded_squeeze=yielded_at_squeeze,
                nozzle_pressure_pa=p_noz,
                nozzle_ezz_pa=ezz_noz,
                nozzle_total_load_pa=tot_noz,
                outer_contour_mm=contour_mm,
                layer_widths_mm=widths_mm,
                total_height_mm=h_tot_mm,
            )
        )

    return snapshots
