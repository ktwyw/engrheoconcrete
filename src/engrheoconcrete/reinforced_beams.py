"""Chapter 19: Hardened reinforced 3DCP elements — anisotropic damage vs cohesive-frictional interlayers.

Implements:
    - Frame-invariant orthotropic Rankine-Hill tensile failure surface evaluation in
      rotated print-layer coordinates (e_1, e_2) with unilateral crack-closure parity.
    - 2D plane-stress nonlinear secant damage-plasticity FEM comparing homogenized
      anisotropic continuum smeared cracking (CM-2D, wiring Rankine-Hill tensile alpha
      and Lourenco-Hill compressive gamma with Feenstra-de Borst compressive fracture
      energy softening) against discrete zero-thickness 4-node cohesive-frictional
      Mohr-Coulomb interlayers (IFM-2D) and embedded 1D elastoplastic steel rebars
      across deep beams C1, C2, and C3 (van den Heever, Bester, Kruger & van Zijl,
      2022, Additive Manufacturing 50, 102569).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla


@dataclass(frozen=True)
class ContinuumCM2DParams:
    """Table 2 material parameters for the Anisotropic Rankine-Hill continuum model."""

    e_mpa: float = 21_900.0
    nu: float = 0.20
    t_eff_mm: float = 141.0
    f_tx: float = 2.45
    f_ty: float = 1.25
    f_cx: float = 45.1
    f_cy: float = 38.2
    alpha: float = 0.35
    gamma: float = 0.525
    g_fx: float = 0.956
    g_fy: float = 0.063
    g_fcx: float = 27.07
    g_fcy: float = 26.17


@dataclass(frozen=True)
class InterfaceIFM2DParams:
    """Table 3 material parameters for the Interface-Based Micro-Model (IFM-2D)."""

    e_mpa: float = 21_900.0
    nu: float = 0.20
    t_eff_mm: float = 141.0
    f_t_intra: float = 2.45
    g_f_intra: float = 0.956
    f_c_intra: float = 45.1
    g_fc_intra: float = 27.07
    k_nc: float = 4.0e4
    k_sc: float = 2.0e4
    f_tj: float = 1.25
    g_fj_i: float = 0.063
    c_c: float = 2.96
    tan_phi: float = 0.75
    g_fc_ii: float = 0.296


@dataclass(frozen=True)
class RebarParams:
    """Table 4 steel reinforcement properties (2 x Y10 bars at y = 30 mm)."""

    area_mm2: float = 157.08
    e_mpa: float = 200_000.0
    f_y_mpa: float = 500.0
    e_sh_mpa: float = 8074.0


@dataclass(frozen=True)
class BeamConfigSpec:
    """Table 1 geometric and loading specification for beams C1, C2, and C3."""

    code: str
    has_rebar: bool
    has_notch: bool
    notch_height_mm: float
    load_x_positions_mm: tuple[float, ...]
    lvdt_x_mm: float
    max_disp_mm: float
    n_steps: int
    exp_peak_kn: float
    paper_cm_peak_kn: float
    paper_ifm_peak_kn: float
    length_mm: float = 910.0
    height_mm: float = 260.0
    sup_left_x_mm: float = 35.0
    sup_right_x_mm: float = 875.0
    rebar_y_mm: float = 30.0


BEAM_CONFIGS: dict[str, BeamConfigSpec] = {
    "C1": BeamConfigSpec(
        code="C1",
        has_rebar=False,
        has_notch=True,
        notch_height_mm=25.0,
        load_x_positions_mm=(315.0, 595.0),
        lvdt_x_mm=455.0,
        max_disp_mm=6.0,
        n_steps=75,
        exp_peak_kn=45.3,
        paper_cm_peak_kn=53.0,
        paper_ifm_peak_kn=46.2,
    ),
    "C2": BeamConfigSpec(
        code="C2",
        has_rebar=True,
        has_notch=True,
        notch_height_mm=20.0,
        load_x_positions_mm=(315.0, 595.0),
        lvdt_x_mm=455.0,
        max_disp_mm=12.0,
        n_steps=80,
        exp_peak_kn=164.0,
        paper_cm_peak_kn=186.0,
        paper_ifm_peak_kn=178.0,
    ),
    "C3": BeamConfigSpec(
        code="C3",
        has_rebar=True,
        has_notch=False,
        notch_height_mm=0.0,
        load_x_positions_mm=(537.0,),
        lvdt_x_mm=595.0,
        max_disp_mm=5.5,
        n_steps=70,
        exp_peak_kn=124.0,
        paper_cm_peak_kn=138.0,
        paper_ifm_peak_kn=138.0,
    ),
}


@dataclass(frozen=True)
class BeamFEMResult:
    """Load-displacement curve and maximum principal strain localization map."""

    config_code: str
    strategy: str
    disp_mm: np.ndarray
    load_kn: np.ndarray
    peak_load_kn: float
    coords: np.ndarray
    elems: np.ndarray
    elem_max_prin_strain: np.ndarray
    rebar_yielded: bool


def rankine_hill_equivalent_tensile_stress(
    sigma_xx: np.ndarray | float,
    sigma_yy: np.ndarray | float,
    tau_xy: np.ndarray | float,
    f_t1: float = 2.45,
    f_t2: float = 1.25,
    alpha_shear: float = 0.35,
    layer_angle_rad: float = 0.0,
) -> np.ndarray | float:
    """Frame-invariant orthotropic Rankine equivalent tensile stress sigma_eq,t (van den Heever Eq. 4).

    Transforms global stress tensor [[sigma_xx, tau_xy], [tau_xy, sigma_yy]] into the material
    filament coordinate frame rotated by ``layer_angle_rad`` and evaluates:
        sigma_eq,t = sqrt(max(0, s_11)^2 + ((f_t1/f_t2) * max(0, s_22))^2 + alpha * (f_t1/f_t2) * s_12^2),
    normalized so uniaxial intralayer tension s_11 = f_t1 or interlayer tension s_22 = f_t2 gives sigma_eq,t = f_t1.
    """
    if f_t1 <= 0.0 or f_t2 <= 0.0 or alpha_shear < 0.0:
        raise ValueError("Require positive tensile strengths and non-negative alpha_shear.")
    sxx = np.asarray(sigma_xx, dtype=float)
    syy = np.asarray(sigma_yy, dtype=float)
    txy = np.asarray(tau_xy, dtype=float)

    c = np.cos(layer_angle_rad)
    s = np.sin(layer_angle_rad)
    c2, s2, cs = c * c, s * s, c * s

    s11 = c2 * sxx + s2 * syy + 2.0 * cs * txy
    s22 = s2 * sxx + c2 * syy - 2.0 * cs * txy
    s12 = -cs * sxx + cs * syy + (c2 - s2) * txy

    ratio = f_t1 / f_t2
    s11_p = np.maximum(0.0, s11)
    s22_p = np.maximum(0.0, s22)
    val = np.sqrt(s11_p**2 + (ratio * s22_p) ** 2 + alpha_shear * ratio * (s12**2))
    scalar = np.ndim(sigma_xx) == 0 and np.ndim(sigma_yy) == 0 and np.ndim(tau_xy) == 0
    return float(val) if scalar else val


def _q1_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = 1.0 / np.sqrt(3.0)
    pts = [(-g, -g), (g, -g), (g, g), (-g, g)]
    signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    n_gp = np.zeros((4, 4))
    dn_dxi = np.zeros((4, 4))
    dn_deta = np.zeros((4, 4))
    for q, (xi, eta) in enumerate(pts):
        for a, (sx, se) in enumerate(signs):
            n_gp[q, a] = 0.25 * (1.0 + sx * xi) * (1.0 + se * eta)
            dn_dxi[q, a] = 0.25 * sx * (1.0 + se * eta)
            dn_deta[q, a] = 0.25 * se * (1.0 + sx * xi)
    return n_gp, dn_dxi, dn_deta


_NQ1, _DNDXI, _DNDETA = _q1_tables()


def _build_x_grid(cfg: BeamConfigSpec) -> np.ndarray:
    key_x = {0.0, cfg.sup_left_x_mm, cfg.sup_right_x_mm, cfg.length_mm}
    for lx in cfg.load_x_positions_mm:
        key_x.add(lx)
    mid = 0.5 * cfg.length_mm
    if cfg.has_notch:
        key_x.add(mid - 1.75)
        key_x.add(mid + 1.75)
        if abs(cfg.lvdt_x_mm - mid) > 2.5:
            key_x.add(cfg.lvdt_x_mm)
    else:
        key_x.add(cfg.lvdt_x_mm)

    pts = sorted(key_x)
    x_all: list[float] = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        span = b - a
        n_sub = 1 if span <= 4.5 else max(1, int(round(span / 10.0)))
        seg = np.linspace(a, b, n_sub + 1)[1:]
        x_all.extend(seg.tolist())
    return np.asarray(x_all, dtype=float)


def _build_y_grid(cfg: BeamConfigSpec) -> np.ndarray:
    y_set = {0.0, 10.0, 20.0, 30.0, 260.0}
    if cfg.has_notch:
        y_set.add(cfg.notch_height_mm)
    for y_v in np.arange(50.0, 260.0, 20.0):
        y_set.add(float(y_v))
    y_set.add(245.0)
    return np.asarray(sorted(y_set), dtype=float)


def _build_beam_mesh(
    cfg: BeamConfigSpec,
    with_interfaces: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int, list[int], int]:
    x_arr = _build_x_grid(cfg)
    y_arr = _build_y_grid(cfg)
    nx = len(x_arr) - 1
    ny = len(y_arr) - 1
    mid_x = 0.5 * cfg.length_mm

    if not with_interfaces:
        node_grid = np.arange((ny + 1) * (nx + 1), dtype=int).reshape(ny + 1, nx + 1)
        xx, yy = np.meshgrid(x_arr, y_arr)
        coords = np.column_stack([xx.ravel(), yy.ravel()])

        el_list: list[list[int]] = []
        for j in range(ny):
            yc = 0.5 * (y_arr[j] + y_arr[j + 1])
            for i in range(nx):
                xc = 0.5 * (x_arr[i] + x_arr[i + 1])
                if cfg.has_notch and abs(xc - mid_x) < 1.8 and yc < cfg.notch_height_mm - 1e-6:
                    continue
                el_list.append([
                    int(node_grid[j, i]),
                    int(node_grid[j, i + 1]),
                    int(node_grid[j + 1, i + 1]),
                    int(node_grid[j + 1, i]),
                ])

        elems = np.asarray(el_list, dtype=int)
        interfaces = np.zeros((0, 4), dtype=int)

        j_reb = int(np.argmin(np.abs(y_arr - cfg.rebar_y_mm)))
        if cfg.has_rebar:
            reb_nodes = node_grid[j_reb, :]
            rebar_segs = np.column_stack([reb_nodes[:-1], reb_nodes[1:]])
        else:
            rebar_segs = np.zeros((0, 2), dtype=int)

        bot_row = node_grid[0, :]
        top_row = node_grid[-1, :]
        mid_row = node_grid[ny // 2, :]
    else:
        coords_list: list[list[float]] = []
        strip_bot = np.empty((ny, nx + 1), dtype=int)
        strip_top = np.empty((ny, nx + 1), dtype=int)
        nid = 0
        for j in range(ny):
            for i in range(nx + 1):
                strip_bot[j, i] = nid
                coords_list.append([float(x_arr[i]), float(y_arr[j])])
                nid += 1
            for i in range(nx + 1):
                strip_top[j, i] = nid
                coords_list.append([float(x_arr[i]), float(y_arr[j + 1])])
                nid += 1
        coords = np.asarray(coords_list, dtype=float)

        el_list = []
        active_col = np.zeros((ny, nx), dtype=bool)
        for j in range(ny):
            yc = 0.5 * (y_arr[j] + y_arr[j + 1])
            for i in range(nx):
                xc = 0.5 * (x_arr[i] + x_arr[i + 1])
                if cfg.has_notch and abs(xc - mid_x) < 1.8 and yc < cfg.notch_height_mm - 1e-6:
                    continue
                active_col[j, i] = True
                el_list.append([
                    int(strip_bot[j, i]),
                    int(strip_bot[j, i + 1]),
                    int(strip_top[j, i + 1]),
                    int(strip_top[j, i]),
                ])
        elems = np.asarray(el_list, dtype=int)

        intf_list: list[list[int]] = []
        for j in range(ny - 1):
            for i in range(nx):
                if active_col[j, i] and active_col[j + 1, i]:
                    intf_list.append([
                        int(strip_top[j, i]),
                        int(strip_top[j, i + 1]),
                        int(strip_bot[j + 1, i + 1]),
                        int(strip_bot[j + 1, i]),
                    ])
        interfaces = np.asarray(intf_list, dtype=int)

        j_reb = int(np.argmin(np.abs(y_arr[:-1] - cfg.rebar_y_mm)))
        if cfg.has_rebar:
            reb_nodes = strip_bot[j_reb, :]
            rebar_segs = np.column_stack([reb_nodes[:-1], reb_nodes[1:]])
        else:
            rebar_segs = np.zeros((0, 2), dtype=int)

        bot_row = strip_bot[0, :]
        top_row = strip_top[-1, :]
        mid_row = strip_bot[ny // 2, :]

    i_sup_l = int(np.argmin(np.abs(x_arr - cfg.sup_left_x_mm)))
    i_sup_r = int(np.argmin(np.abs(x_arr - cfg.sup_right_x_mm)))
    load_nodes = [int(top_row[int(np.argmin(np.abs(x_arr - lx)))]) for lx in cfg.load_x_positions_mm]
    i_lvdt = int(np.argmin(np.abs(x_arr - cfg.lvdt_x_mm)))
    lvdt_node = int(mid_row[i_lvdt])

    return (
        coords,
        elems,
        interfaces,
        rebar_segs,
        int(bot_row[i_sup_l]),
        int(bot_row[i_sup_r]),
        load_nodes,
        lvdt_node,
    )


def solve_beam_fem(
    config_code: str,
    strategy: str = "CM-2D",
    cm_params: ContinuumCM2DParams | None = None,
    ifm_params: InterfaceIFM2DParams | None = None,
    rebar_params: RebarParams | None = None,
) -> BeamFEMResult:
    """Run displacement-controlled 2D nonlinear plane-stress pushover analysis (CM-2D or IFM-2D)."""
    cfg = BEAM_CONFIGS[config_code]
    if rebar_params is None:
        rebar_params = RebarParams()

    use_ifm = strategy.upper().startswith("IFM")
    if use_ifm:
        if ifm_params is None:
            ifm_params = InterfaceIFM2DParams()
        e_mod = ifm_params.e_mpa
        nu = ifm_params.nu
        t_eff = ifm_params.t_eff_mm
        f_tx = ifm_params.f_t_intra
        f_ty = ifm_params.f_t_intra
        f_cx = ifm_params.f_c_intra
        f_cy = ifm_params.f_c_intra
        alpha_sh = 1.0
        gamma_comp = 1.0
        g_fx = ifm_params.g_f_intra
        g_fy = ifm_params.g_f_intra
        g_fcx = ifm_params.g_fc_intra
        g_fcy = ifm_params.g_fc_intra
    else:
        if cm_params is None:
            cm_params = ContinuumCM2DParams()
        e_mod = cm_params.e_mpa
        nu = cm_params.nu
        t_eff = cm_params.t_eff_mm
        f_tx = cm_params.f_tx
        f_ty = cm_params.f_ty
        f_cx = cm_params.f_cx
        f_cy = cm_params.f_cy
        alpha_sh = cm_params.alpha
        gamma_comp = cm_params.gamma
        g_fx = cm_params.g_fx
        g_fy = cm_params.g_fy
        g_fcx = cm_params.g_fcx
        g_fcy = cm_params.g_fcy

    coords, elems, interfaces, rebar_segs, sup_l, sup_r, load_nodes, lvdt_node = _build_beam_mesh(cfg, with_interfaces=use_ifm)

    n_nodes = len(coords)
    n_dof = 2 * n_nodes
    ne = len(elems)
    n_intf = len(interfaces)
    n_reb = len(rebar_segs)

    pe = coords[elems]
    xe, ye = pe[:, :, 0], pe[:, :, 1]
    dx_dxi = xe @ _DNDXI.T
    dx_deta = xe @ _DNDETA.T
    dy_dxi = ye @ _DNDXI.T
    dy_deta = ye @ _DNDETA.T
    det_j = dx_dxi * dy_deta - dx_deta * dy_dxi
    inv_det = 1.0 / det_j

    dn_dx = (dy_deta[:, :, None] * _DNDXI[None, :, :] - dy_dxi[:, :, None] * _DNDETA[None, :, :]) * inv_det[:, :, None]
    dn_dy = (-dx_deta[:, :, None] * _DNDXI[None, :, :] + dx_dxi[:, :, None] * _DNDETA[None, :, :]) * inv_det[:, :, None]

    el_hx = np.max(xe, axis=1) - np.min(xe, axis=1)
    el_hy = np.max(ye, axis=1) - np.min(ye, axis=1)
    el_hdiag = np.hypot(el_hx, el_hy)
    el_h_rots = np.sqrt(np.sum(det_j, axis=1))

    el_xc = np.mean(xe, axis=1)
    el_yc = np.mean(ye, axis=1)
    # 50 mm steel roller bearing platen zones at load and support rollers (van den Heever et al., 2022 Fig. 2)
    pad_mask = (np.hypot(el_xc - cfg.sup_left_x_mm, el_yc) < 26.0) | (np.hypot(el_xc - cfg.sup_right_x_mm, el_yc) < 26.0)
    for lx in cfg.load_x_positions_mm:
        pad_mask = pad_mask | (np.hypot(el_xc - lx, el_yc - cfg.height_mm) < 26.0)

    dn0_dxi = np.array([-0.25, 0.25, 0.25, -0.25])
    dn0_deta = np.array([-0.25, -0.25, 0.25, 0.25])
    dx0_dxi = xe @ dn0_dxi
    dx0_deta = xe @ dn0_deta
    dy0_dxi = ye @ dn0_dxi
    dy0_deta = ye @ dn0_deta
    det_j0 = dx0_dxi * dy0_deta - dx0_deta * dy0_dxi
    inv_det0 = 1.0 / det_j0
    dn0_dx = (dy0_deta[:, None] * dn0_dxi[None, :] - dy0_dxi[:, None] * dn0_deta[None, :]) * inv_det0[:, None]
    dn0_dy = (-dx0_deta[:, None] * dn0_dxi[None, :] + dx0_dxi[:, None] * dn0_deta[None, :]) * inv_det0[:, None]

    edofs = np.empty((ne, 8), dtype=int)
    edofs[:, 0::2] = 2 * elems
    edofs[:, 1::2] = 2 * elems + 1

    b_gp = np.zeros((ne, 4, 3, 8), dtype=float)
    b_gp[:, :, 0, 0::2] = dn_dx
    b_gp[:, :, 1, 1::2] = dn_dy
    b_gp[:, :, 2, 0::2] = dn0_dy[:, None, :]
    b_gp[:, :, 2, 1::2] = dn0_dx[:, None, :]

    ii_el = np.repeat(edofs[:, :, None], 8, axis=2).ravel()
    jj_el = np.repeat(edofs[:, None, :], 8, axis=1).ravel()

    g0 = 0.5 * e_mod / (1.0 + nu)

    if n_intf > 0:
        intf_len = np.abs(coords[interfaces[:, 1], 0] - coords[interfaces[:, 0], 0])
        intf_dofs = np.empty((n_intf, 8), dtype=int)
        intf_dofs[:, 0::2] = 2 * interfaces
        intf_dofs[:, 1::2] = 2 * interfaces + 1
        ii_in = np.repeat(intf_dofs[:, :, None], 8, axis=2).ravel()
        jj_in = np.repeat(intf_dofs[:, None, :], 8, axis=1).ravel()
    else:
        intf_len = np.zeros(0)
        intf_dofs = np.zeros((0, 8), dtype=int)
        ii_in = np.zeros(0, dtype=int)
        jj_in = np.zeros(0, dtype=int)

    if n_reb > 0:
        reb_len = np.abs(coords[rebar_segs[:, 1], 0] - coords[rebar_segs[:, 0], 0])
        reb_xdofs = np.column_stack([2 * rebar_segs[:, 0], 2 * rebar_segs[:, 1]])
        ii_rb = np.repeat(reb_xdofs[:, :, None], 2, axis=2).ravel()
        jj_rb = np.repeat(reb_xdofs[:, None, :], 2, axis=1).ravel()
    else:
        reb_len = np.zeros(0)
        reb_xdofs = np.zeros((0, 2), dtype=int)
        ii_rb = np.zeros(0, dtype=int)
        jj_rb = np.zeros(0, dtype=int)

    dmg_x = np.zeros((ne, 4), dtype=float)
    dmg_y = np.zeros((ne, 4), dtype=float)
    dmg_s = np.zeros((ne, 4), dtype=float)

    intf_dmg_n = np.zeros((n_intf, 2), dtype=float)
    intf_dmg_s = np.zeros((n_intf, 2), dtype=float)

    reb_eps_p = np.zeros(n_reb, dtype=float)
    reb_alpha_h = np.zeros(n_reb, dtype=float)

    load_ydofs = np.asarray([2 * nid + 1 for nid in load_nodes], dtype=int)
    if cfg.code == "C3":
        fixed_zero_dofs = [2 * sup_l + 1, 2 * sup_r + 1, 2 * load_nodes[0]]
    else:
        fixed_zero_dofs = [2 * sup_l, 2 * sup_l + 1, 2 * sup_r + 1]

    dir_dofs = np.asarray(sorted(set(fixed_zero_dofs + load_ydofs.tolist())), dtype=int)
    free_mask = np.ones(n_dof, dtype=bool)
    free_mask[dir_dofs] = False
    free_dofs = np.where(free_mask)[0]

    u = np.zeros(n_dof, dtype=float)
    disp_steps = np.linspace(0.0, cfg.max_disp_mm, cfg.n_steps + 1)
    out_disp = np.zeros(cfg.n_steps + 1, dtype=float)
    out_load_kn = np.zeros(cfg.n_steps + 1, dtype=float)

    eps0_x = f_tx / e_mod
    eps0_cx = f_cx / e_mod
    eps0_cy = f_cy / e_mod
    eps_cp_x = 2.0 * eps0_cx
    eps_cp_y = 2.0 * eps0_cy
    du_cx = np.maximum(1e-3, 1.5 * g_fcx / np.maximum(el_hx[:, None] * f_cx, 1e-30 * max(g_fcx, 1e-30)))
    du_cy = np.maximum(1e-3, 1.5 * g_fcy / np.maximum(el_hy[:, None] * f_cy, 1e-30 * max(g_fcy, 1e-30)))

    hb_x = el_h_rots[:, None] if use_ifm else el_hx[:, None]
    eps_fx = np.maximum(1e-4, g_fx / np.maximum(hb_x * f_tx, 1e-30 * max(g_fx, 1e-30)))
    eps_fy = np.maximum(1e-4, g_fy / np.maximum(el_hdiag[:, None] * f_ty, 1e-30 * max(g_fy, 1e-30)))
    stiff_scale = max(e_mod * t_eff, 1e-300)

    for step_idx in range(1, cfg.n_steps + 1):
        target_uy = -float(disp_steps[step_idx])
        dir_vals = np.zeros(len(dir_dofs), dtype=float)
        for idx_d, dof_id in enumerate(dir_dofs):
            if dof_id in load_ydofs:
                dir_vals[idx_d] = target_uy

        dx_prev, dy_prev, ds_prev = dmg_x.copy(), dmg_y.copy(), dmg_s.copy()
        idn_prev, ids_prev = intf_dmg_n.copy(), intf_dmg_s.copy()
        rep_prev, rah_prev = reb_eps_p.copy(), reb_alpha_h.copy()

        n_sub = 9
        k_global: sp.csc_matrix | None = None

        for sub in range(n_sub):
            ue = u[edofs]
            eps_gp = np.einsum("eqsi,ei->eqs", b_gp, ue)
            nu_eff = nu * np.sqrt(np.maximum(0.0, (1.0 - dmg_x) * (1.0 - dmg_y)))
            denom_nu = 1.0 - nu_eff**2
            sxx_tr = (e_mod / denom_nu) * (eps_gp[:, :, 0] + nu_eff * eps_gp[:, :, 1])
            syy_tr = (e_mod / denom_nu) * (eps_gp[:, :, 1] + nu_eff * eps_gp[:, :, 0])
            txy_tr = g0 * eps_gp[:, :, 2]

            if sub > 0:
                if use_ifm:
                    # Isotropic Rankine maximum principal tensile stress in intralayer concrete strips
                    s_mean = 0.5 * (sxx_tr + syy_tr)
                    s_rad = np.hypot(0.5 * (sxx_tr - syy_tr), txy_tr)
                    seq_t = np.maximum(0.0, s_mean + s_rad)
                    eps_eq_tx = seq_t / e_mod
                    eps_eq_ty = eps_eq_tx
                else:
                    # Orthotropic Rankine-Hill tensile surface via rankine_hill_equivalent_tensile_stress
                    seq_t = np.asarray(
                        rankine_hill_equivalent_tensile_stress(
                            sxx_tr, syy_tr, txy_tr, f_t1=f_tx, f_t2=f_ty, alpha_shear=alpha_sh
                        ),
                        dtype=float,
                    )
                    seq_tx = np.asarray(
                        rankine_hill_equivalent_tensile_stress(
                            sxx_tr, 0.0, txy_tr, f_t1=f_tx, f_t2=f_ty, alpha_shear=alpha_sh
                        ),
                        dtype=float,
                    )
                    eps_eq_tx = seq_tx / e_mod
                    eps_eq_ty = seq_t / e_mod

                d_tx = np.where(
                    eps_eq_tx > eps0_x,
                    1.0 - (eps0_x / np.maximum(eps_eq_tx, 1e-12)) * np.exp(-np.maximum(0.0, eps_eq_tx - eps0_x) / eps_fx),
                    0.0,
                )
                d_ty = np.where(
                    eps_eq_ty > eps0_x,
                    1.0 - (eps0_x / np.maximum(eps_eq_ty, 1e-12)) * np.exp(-np.maximum(0.0, eps_eq_ty - eps0_x) / eps_fy),
                    0.0,
                )

                # Lourenco-Hill orthotropic compressive yield (gamma) + Feenstra-de Borst G_fc softening
                sxx_neg = np.maximum(0.0, -sxx_tr)
                syy_neg = np.maximum(0.0, -syy_tr)
                ratio_fc = f_cx / f_cy
                seq_c = np.sqrt(
                    np.maximum(
                        0.0,
                        sxx_neg**2
                        + (ratio_fc * syy_neg) ** 2
                        - ratio_fc * sxx_neg * syy_neg
                        + gamma_comp * ratio_fc * (txy_tr**2),
                    )
                )
                eps_eq_cx = seq_c / e_mod
                sig_cx_cap = np.where(
                    eps_eq_cx <= eps_cp_x,
                    f_cx,
                    f_cx * np.maximum(0.10, 1.0 - ((eps_eq_cx - eps_cp_x) / du_cx) ** 2),
                )
                dc_x = np.where(
                    eps_eq_cx > eps0_cx,
                    1.0 - sig_cx_cap / np.maximum(seq_c, 1e-30 * max(f_cx, 1e-30)),
                    0.0,
                )

                seq_cy = seq_c / ratio_fc
                eps_eq_cy = seq_cy / e_mod
                sig_cy_cap = np.where(
                    eps_eq_cy <= eps_cp_y,
                    f_cy,
                    f_cy * np.maximum(0.10, 1.0 - ((eps_eq_cy - eps_cp_y) / du_cy) ** 2),
                )
                dc_y = np.where(
                    eps_eq_cy > eps0_cy,
                    1.0 - sig_cy_cap / np.maximum(seq_cy, 1e-30 * max(f_cy, 1e-30)),
                    0.0,
                )

                tar_dx = np.where(sxx_tr > 0.0, np.clip(d_tx, 0.0, 1.0 - 1e-7), np.clip(dc_x, 0.0, 0.995))
                tar_dy = np.where(syy_tr > 0.0, np.clip(d_ty, 0.0, 1.0 - 1e-7), np.clip(dc_y, 0.0, 0.995))
                tar_dx[pad_mask, :] = 0.0
                tar_dy[pad_mask, :] = 0.0

                tau_cap = np.sqrt((f_tx * f_ty) / max(alpha_sh, 1e-4))
                gam_abs = np.abs(eps_gp[:, :, 2])
                gam_0 = tau_cap / g0
                gam_f = np.maximum(2e-4, (2.0 * g_fy) / np.maximum(el_hdiag[:, None] * tau_cap, 1e-30 * max(g_fy, 1e-30)))
                d_shear_only = np.where(
                    gam_abs > gam_0,
                    1.0 - (gam_0 / np.maximum(gam_abs, 1e-12)) * np.exp(-np.maximum(0.0, gam_abs - gam_0) / gam_f),
                    0.0,
                )
                d_s_raw = np.maximum(d_shear_only, np.maximum(tar_dx, tar_dy))
                d_s_raw[pad_mask, :] = 0.0
                # Uniform aggregate-interlock residual shear retention beta_s = 0.020 across all beam configurations
                tar_ds = np.clip(d_s_raw, 0.0, 0.980)

                dmg_x = np.maximum(dx_prev, 0.45 * dmg_x + 0.55 * tar_dx)
                dmg_y = np.maximum(dy_prev, 0.45 * dmg_y + 0.55 * tar_dy)
                dmg_s = np.maximum(ds_prev, 0.45 * dmg_s + 0.55 * tar_ds)

            rx = np.maximum(1e-7, 1.0 - dmg_x)
            ry = np.maximum(1e-7, 1.0 - dmg_y)
            rs = np.maximum(1e-7, 1.0 - dmg_s)
            nu_sec = nu * np.sqrt(np.maximum(0.0, rx * ry))
            c_sec = e_mod / (1.0 - nu_sec**2)

            d_sec = np.zeros((ne, 4, 3, 3), dtype=float)
            d_sec[:, :, 0, 0] = rx * c_sec
            d_sec[:, :, 1, 1] = ry * c_sec
            d_sec[:, :, 0, 1] = np.sqrt(rx * ry) * c_sec * nu_sec
            d_sec[:, :, 1, 0] = d_sec[:, :, 0, 1]
            d_sec[:, :, 2, 2] = rs * g0

            w_gp = det_j * t_eff
            db = np.einsum("eqst,eqtj->eqsj", d_sec, b_gp)
            k_cont_el = np.einsum("eq,eqsi,eqsj->eij", w_gp, b_gp, db)

            all_rows = [ii_el]
            all_cols = [jj_el]
            all_vals = [k_cont_el.ravel()]

            if n_intf > 0 and ifm_params is not None:
                ui = u[intf_dofs]
                ds_0 = ui[:, 6] - ui[:, 0]
                dn_0 = ui[:, 7] - ui[:, 1]
                ds_1 = ui[:, 4] - ui[:, 2]
                dn_1 = ui[:, 5] - ui[:, 3]
                dn_pts = np.column_stack([dn_0, dn_1])
                ds_pts = np.column_stack([ds_0, ds_1])

                if sub > 0:
                    tn_tr = ifm_params.k_nc * np.maximum(0.0, dn_pts)
                    sig_n_comp = np.maximum(0.0, -ifm_params.k_nc * dn_pts)
                    tau_mc_cap = ifm_params.c_c + sig_n_comp * ifm_params.tan_phi
                    ts_tr = ifm_params.k_sc * np.abs(ds_pts)

                    ratio_mode = tn_tr / ifm_params.f_tj
                    ratio_sh = ts_tr / np.maximum(tau_mc_cap, 1e-6 * max(ifm_params.c_c, 1e-30))
                    eq_idx = np.hypot(ratio_mode, ratio_sh)

                    dn_0_cr = ifm_params.f_tj / ifm_params.k_nc
                    dn_f = ifm_params.g_fj_i / ifm_params.f_tj
                    ds_0_cr = tau_mc_cap / ifm_params.k_sc
                    ds_f = ifm_params.g_fc_ii / ifm_params.c_c

                    d_n_tar = np.where(
                        (dn_pts > 0.0) & (eq_idx > 1.0),
                        1.0 - (1.0 / np.maximum(eq_idx, 1.0)) * np.exp(-np.maximum(0.0, dn_pts - dn_0_cr) / dn_f),
                        0.0,
                    )
                    fric_floor = np.clip(
                        (sig_n_comp * ifm_params.tan_phi) / np.maximum(ts_tr, 1e-12 * max(ifm_params.c_c, 1e-30)),
                        0.0,
                        0.85,
                    )
                    d_s_raw_i = np.where(
                        eq_idx > 1.0,
                        1.0 - (1.0 / np.maximum(eq_idx, 1.0)) * np.exp(-np.maximum(0.0, np.abs(ds_pts) - ds_0_cr) / ds_f),
                        0.0,
                    )
                    d_s_tar = np.where(dn_pts < 0.0, np.minimum(d_s_raw_i, 1.0 - fric_floor), d_s_raw_i)

                    intf_dmg_n = np.maximum(idn_prev, 0.45 * intf_dmg_n + 0.55 * np.clip(d_n_tar, 0.0, 0.999))
                    intf_dmg_s = np.maximum(ids_prev, 0.45 * intf_dmg_s + 0.55 * np.clip(d_s_tar, 0.0, 0.9985))

                kn_eff = np.where(dn_pts >= 0.0, (1.0 - intf_dmg_n) * ifm_params.k_nc, ifm_params.k_nc)
                ks_eff = (1.0 - intf_dmg_s) * ifm_params.k_sc

                w_lob = 0.5 * intf_len * t_eff
                k_in_el = np.zeros((n_intf, 8, 8), dtype=float)
                ks0, kn0 = w_lob * ks_eff[:, 0], w_lob * kn_eff[:, 0]
                for a, b, sgn in ((0, 0, 1.0), (6, 6, 1.0), (0, 6, -1.0), (6, 0, -1.0)):
                    k_in_el[:, a, b] += sgn * ks0
                for a, b, sgn in ((1, 1, 1.0), (7, 7, 1.0), (1, 7, -1.0), (7, 1, -1.0)):
                    k_in_el[:, a, b] += sgn * kn0

                ks1, kn1 = w_lob * ks_eff[:, 1], w_lob * kn_eff[:, 1]
                for a, b, sgn in ((2, 2, 1.0), (4, 4, 1.0), (2, 4, -1.0), (4, 2, -1.0)):
                    k_in_el[:, a, b] += sgn * ks1
                for a, b, sgn in ((3, 3, 1.0), (5, 5, 1.0), (3, 5, -1.0), (5, 3, -1.0)):
                    k_in_el[:, a, b] += sgn * kn1

                all_rows.append(ii_in)
                all_cols.append(jj_in)
                all_vals.append(k_in_el.ravel())

            if n_reb > 0:
                ur = u[reb_xdofs]
                eps_r = (ur[:, 1] - ur[:, 0]) / reb_len
                sig_r_tr = rebar_params.e_mpa * (eps_r - rep_prev)
                f_yield = np.abs(sig_r_tr) - (rebar_params.f_y_mpa + rebar_params.e_sh_mpa * rah_prev)
                pl_mask = f_yield > 0.0
                d_gam = np.where(pl_mask, f_yield / (rebar_params.e_mpa + rebar_params.e_sh_mpa), 0.0)
                reb_eps_p = rep_prev + d_gam * np.sign(sig_r_tr)
                reb_alpha_h = rah_prev + d_gam
                sig_r = rebar_params.e_mpa * (eps_r - reb_eps_p)

                e_sec_r = np.where(
                    np.abs(eps_r) > 1e-9,
                    np.clip(sig_r / np.where(np.abs(eps_r) > 1e-9, eps_r, 1.0), rebar_params.e_sh_mpa, rebar_params.e_mpa),
                    rebar_params.e_mpa,
                )
                k_bar = (rebar_params.area_mm2 * e_sec_r / reb_len)[:, None, None] * np.array([[1.0, -1.0], [-1.0, 1.0]])[None, :, :]
                all_rows.append(ii_rb)
                all_cols.append(jj_rb)
                all_vals.append(k_bar.ravel())

            k_global = sp.csc_matrix(
                (np.concatenate(all_vals), (np.concatenate(all_rows), np.concatenate(all_cols))),
                shape=(n_dof, n_dof),
            )
            k_scaled = k_global / stiff_scale
            rhs_free = -(k_scaled[free_dofs][:, dir_dofs] @ dir_vals)
            u_next = np.zeros(n_dof, dtype=float)
            u_next[dir_dofs] = dir_vals
            u_next[free_dofs] = spla.spsolve(k_scaled[free_dofs][:, free_dofs], rhs_free)

            rel_change = float(np.linalg.norm(u_next - u)) / max(1e-12, float(np.linalg.norm(u_next)))
            u = 0.25 * u + 0.75 * u_next
            u[dir_dofs] = dir_vals
            if sub >= 3 and rel_change < 1.5e-3:
                break

        assert k_global is not None
        f_react = k_global @ u
        total_downward_kn = float(-np.sum(f_react[load_ydofs]) / 1000.0)
        out_disp[step_idx] = float(-u[2 * lvdt_node + 1])
        out_load_kn[step_idx] = max(0.0, total_downward_kn)

    ue_fin = u[edofs]
    eps_fin = np.mean(np.einsum("eqsi,ei->eqs", b_gp, ue_fin), axis=1)
    exx, eyy, gxy = eps_fin[:, 0], eps_fin[:, 1], eps_fin[:, 2]
    e_prin_1 = 0.5 * (exx + eyy) + np.hypot(0.5 * (exx - eyy), 0.5 * gxy)

    rebar_yielded = bool(n_reb > 0 and np.max(reb_alpha_h) > 1e-5)

    return BeamFEMResult(
        config_code=cfg.code,
        strategy=strategy,
        disp_mm=out_disp,
        load_kn=out_load_kn,
        peak_load_kn=float(np.max(out_load_kn)),
        coords=coords,
        elems=elems,
        elem_max_prin_strain=e_prin_1,
        rebar_yielded=rebar_yielded,
    )
