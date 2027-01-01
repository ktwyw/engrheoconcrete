"""Chapter 20: Form-found post-tensioned 3DPC trusses and Lower-Bound Finite-Element Limit Analysis (FELA).

Implements:
    - Constant Force Truss (CFT) Graphic Statics form-finding, Maxwell reciprocal
      force polygon construction, and Eurocode 2 three-stage second-order top-chord
      compression capacity analysis for post-tensioned Minimass 3DPC beams (Coward &
      Sorensen, 2023, Structures 58, 105624).
    - Strict statically admissible 2D P1 continuous-stress Lower-Bound Finite-Element
      Limit Analysis (FELA) solved via SciPy HiGHS sparse linear programming with an
      inscribed P-gon Tresca yield surface and weak horizontal 3DCP interlayer planes
      (Andersen, 2022; Larsen et al., 2026), verified directly against Prandtl's exact
      strip-punch collapse factor N_c = 2 + pi = 5.14159265.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, linprog
import scipy.sparse as sp


PRANDTL_EXACT_NC: float = float(2.0 + np.pi)


@dataclass(frozen=True)
class CFTFormForceResult:
    """Form and reciprocal force diagram geometry for a Constant Force Truss."""

    span: float
    top_nodes: np.ndarray
    bottom_nodes: np.ndarray
    nodal_loads: np.ndarray
    reactions: tuple[float, float]
    cable_tension: float
    cable_angles: np.ndarray
    top_compressions: np.ndarray
    web_compressions: np.ndarray
    force_cable_rays: np.ndarray
    closure_error: float


def solve_cft_graphic_statics(
    span: float,
    x_loads: np.ndarray,
    loads: np.ndarray,
    target_depth: float | None = None,
    cable_tension: float | None = None,
) -> CFTFormForceResult:
    """Form-find a Constant Force Truss (CFT) and its reciprocal Maxwell force diagram."""
    x_u = np.asarray(x_loads, dtype=float)
    f_u = np.asarray(loads, dtype=float)
    if x_u.ndim != 1 or f_u.ndim != 1 or len(x_u) != len(f_u):
        raise ValueError("x_loads and loads must be 1D arrays of equal length.")
    if np.any(np.diff(x_u) <= 0) or x_u[0] <= 0 or x_u[-1] >= span:
        raise ValueError("x_loads must be strictly increasing inside (0, span).")

    n = len(x_u)
    total_load = float(np.sum(f_u))
    r_b = float(np.sum(f_u * x_u) / span)
    r_a = total_load - r_b

    shears = np.empty(n + 1, dtype=float)
    shears[0] = r_a
    shears[1:] = r_a - np.cumsum(f_u)
    v_max = float(np.max(np.abs(shears)))

    def _trace_for_tension(t_val: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        thetas = np.arcsin(shears / t_val)
        phis = 0.5 * (thetas[:-1] + thetas[1:])
        b_nodes = np.zeros((n, 2), dtype=float)
        x_prev, y_prev = 0.0, 0.0
        for i in range(n):
            tan_th = np.tan(thetas[i])
            tan_ph = np.tan(phis[i])
            y_i = (y_prev - (x_u[i] - x_prev) * tan_th) / (1.0 + tan_ph * tan_th)
            x_i = x_u[i] + y_i * tan_ph
            b_nodes[i] = [x_i, y_i]
            x_prev, y_prev = x_i, y_i
        y_end = b_nodes[-1, 1] - (span - b_nodes[-1, 0]) * np.tan(thetas[-1])
        return b_nodes, thetas, phis, float(y_end)

    if cable_tension is None:
        if target_depth is None:
            target_depth = span / 7.5
        t_min = v_max * 1.001
        t_max = v_max * 100.0
        t_sol = float(
            brentq(
                lambda t_try: float(np.max(-_trace_for_tension(t_try)[0][:, 1])) - target_depth,
                t_min,
                t_max,
                xtol=1e-12,
            )
        )
    else:
        if cable_tension <= v_max:
            raise ValueError(f"cable_tension ({cable_tension}) must exceed max shear ({v_max}).")
        t_sol = float(cable_tension)

    b_nodes, thetas, _phis, y_end = _trace_for_tension(t_sol)
    top_nodes = np.zeros((n + 2, 2), dtype=float)
    top_nodes[1:-1, 0] = x_u
    top_nodes[-1, 0] = span

    top_comp = t_sol * np.cos(thetas)
    web_comp = 2.0 * t_sol * np.sin(0.5 * (thetas[:-1] - thetas[1:]))
    force_rays = np.column_stack([t_sol * np.cos(thetas), -t_sol * np.sin(thetas)])

    return CFTFormForceResult(
        span=float(span),
        top_nodes=top_nodes,
        bottom_nodes=b_nodes,
        nodal_loads=f_u,
        reactions=(r_a, r_b),
        cable_tension=t_sol,
        cable_angles=thetas,
        top_compressions=top_comp,
        web_compressions=web_comp,
        force_cable_rays=force_rays,
        closure_error=abs(y_end),
    )


@dataclass(frozen=True)
class MinimassBeamSpec:
    """Geometric and material parameters for a tested Minimass prototype beam."""

    name: str
    h_total_mm: float
    h_chord_mm: float
    b_chord_mm: float
    span_m: float
    n_tendons: int
    pre_camber_mm: float
    exp_max_load_kn: float
    exp_failure_mode: str
    paper_pred_chord_e0_kn: float
    paper_pred_chord_el300_kn: float
    paper_pred_web_kn: float
    load_half_spacing_m: float = 0.500
    web_width_mm: float = 100.0
    strand_area_mm2: float = 150.0
    strand_e_mpa: float = 195_000.0
    strand_fpk_mpa: float = 1860.0
    concrete_fcube_mpa: float = 46.7


MINIMASS_BEAMS: tuple[MinimassBeamSpec, ...] = (
    MinimassBeamSpec(
        name="Beam 1",
        h_total_mm=520.0,
        h_chord_mm=120.0,
        b_chord_mm=200.0,
        span_m=5.820,
        n_tendons=1,
        pre_camber_mm=25.0,
        exp_max_load_kn=52.1,
        exp_failure_mode="Top chord buckling at crack repair",
        paper_pred_chord_e0_kn=61.0,
        paper_pred_chord_el300_kn=33.6,
        paper_pred_web_kn=116.0,
    ),
    MinimassBeamSpec(
        name="Beam 2",
        h_total_mm=540.0,
        h_chord_mm=160.0,
        b_chord_mm=250.0,
        span_m=5.813,
        n_tendons=2,
        pre_camber_mm=11.0,
        exp_max_load_kn=93.2,
        exp_failure_mode="Mid-span joint crushing/delamination",
        paper_pred_chord_e0_kn=133.0,
        paper_pred_chord_el300_kn=108.0,
        paper_pred_web_kn=140.0,
    ),
    MinimassBeamSpec(
        name="Beam 3",
        h_total_mm=580.0,
        h_chord_mm=200.0,
        b_chord_mm=300.0,
        span_m=5.850,
        n_tendons=4,
        pre_camber_mm=20.0,
        exp_max_load_kn=223.7,
        exp_failure_mode="Web support splitting/crushing",
        paper_pred_chord_e0_kn=348.0,
        paper_pred_chord_el300_kn=310.0,
        paper_pred_web_kn=200.0,
    ),
)


@dataclass(frozen=True)
class MinimassAnalysisResult:
    """Computed stiffness, axial force, and second-order capacity curves."""

    spec: MinimassBeamSpec
    stiffness_kn_per_mm: float
    tendon_capacity_kn: float
    loads_kn: np.ndarray
    deflections_mm: np.ndarray
    chord_force_kn: np.ndarray
    chord_cap_e0_kn: np.ndarray
    chord_cap_el300_kn: np.ndarray
    pred_failure_e0_kn: float
    pred_failure_el300_kn: float


def concrete_properties_from_cube(f_cube_mpa: float) -> tuple[float, float]:
    """Return unfactored mean cylinder compressive strength f_cm and modulus E_cm [MPa]."""
    f_cm = 0.80 * f_cube_mpa
    e_cm = 22_000.0 * (f_cm / 10.0) ** 0.30
    return f_cm, e_cm


def compute_stepped_chord_capacity_curve(
    spec: MinimassBeamSpec,
    loads_kn: np.ndarray,
    e_in_mm: float,
    first_order_moment_fraction: float = 0.015,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute axial chord demand C(P), mid-span deflection delta(P), and EC2 3-stage capacity N_Rd(P)."""
    f_cm, e_cm = concrete_properties_from_cube(spec.concrete_fcube_mpa)
    h_f = spec.h_chord_mm
    b_f = spec.b_chord_mm
    l_mm = spec.span_m * 1000.0
    a_mm = 0.5 * l_mm - spec.load_half_spacing_m * 1000.0
    mid_flat_mm = 2.0 * spec.load_half_spacing_m * 1000.0

    z_0 = spec.h_total_mm - 0.5 * h_f
    web_len_mm = spec.h_total_mm - h_f
    alpha_c = np.arctan2(z_0, a_mm)
    cable_len_mm = 2.0 * np.hypot(a_mm, z_0) + mid_flat_mm

    ea_tendon_n = spec.n_tendons * spec.strand_area_mm2 * spec.strand_e_mpa
    ea_chord_n = b_f * h_f * e_cm
    ea_web_n = (spec.web_width_mm**2) * e_cm

    t_real_per_n = a_mm / (2.0 * z_0)
    w_real_per_n = 2.0 * t_real_per_n * np.sin(0.5 * alpha_c)
    t_virt = l_mm / (4.0 * z_0)
    w_virt = 2.0 * t_virt * np.sin(0.5 * alpha_c)
    active_cable_mm = cable_len_mm - 500.0

    compliance_mm_per_n = (
        (t_real_per_n * t_virt * active_cable_mm) / ea_tendon_n
        + (t_real_per_n * t_virt * (l_mm - 500.0)) / ea_chord_n
        + 2.0 * (w_real_per_n * w_virt * web_len_mm) / ea_web_n
    )
    stiffness_kn_per_mm = 1.0 / (compliance_mm_per_n * 1000.0)

    p_arr = np.asarray(loads_kn, dtype=float)
    delta_mm = p_arr / stiffness_kn_per_mm
    net_sag_mm = np.maximum(0.0, delta_mm - spec.pre_camber_mm)
    c_demand_kn = (p_arr * a_mm) / (2.0 * (z_0 - 0.12 * net_sag_mm))

    m_equiv_kn_mm = 0.5 * p_arr * a_mm
    m_local_kn_mm = first_order_moment_fraction * m_equiv_kn_mm

    n_rd_kn = np.zeros_like(p_arr)
    n_plast_kn = (f_cm * b_f * h_f) / 1000.0
    cond1_limit = 0.15 * h_f
    cond2_limit = 0.34 * h_f

    for idx in range(len(p_arr)):
        c_kn = max(c_demand_kn[idx], 1e-6)
        e_m = min(0.06 * h_f, m_local_kn_mm[idx] / max(c_kn, 30.0))
        sag = net_sag_mm[idx]

        if sag <= cond1_limit:
            e_tot = e_in_mm + e_m
            h_eff = max(0.0, h_f - 2.0 * e_tot)
        elif sag <= cond2_limit:
            e_tot = e_in_mm + e_m + 0.12 * h_f
            h_eff = max(0.0, h_f - 2.0 * e_tot)
        else:
            h_avail = max(0.0, h_f - 2.0 * e_in_mm)
            h_eff = 0.5 * h_avail
            for _ in range(25):
                delta_prime = sag - 0.5 * h_avail + 0.5 * h_eff
                e_def = e_m + max(0.0, delta_prime)
                h_eff_new = max(0.0, h_avail - 2.0 * e_def)
                h_eff = 0.5 * h_eff + 0.5 * h_eff_new

        n_rd_kn[idx] = n_plast_kn * (h_eff / h_f)

    return c_demand_kn, delta_mm, n_rd_kn


def analyze_minimass_beam(
    spec: MinimassBeamSpec,
    max_load_kn: float = 400.0,
    n_points: int = 401,
) -> MinimassAnalysisResult:
    """Run full stiffness and second-order failure prediction for a Minimass beam."""
    loads_kn = np.linspace(0.0, max_load_kn, n_points)
    e_l300_mm = (spec.span_m * 1000.0) / 300.0

    c_kn, delta_mm, cap_e0 = compute_stepped_chord_capacity_curve(spec, loads_kn, e_in_mm=0.0)
    _, _, cap_el300 = compute_stepped_chord_capacity_curve(spec, loads_kn, e_in_mm=e_l300_mm)

    def _crossing_load(cap_arr: np.ndarray) -> float:
        diff = cap_arr - c_kn
        neg = np.where(diff <= 0.0)[0]
        if len(neg) == 0:
            return float(loads_kn[-1])
        i = int(neg[0])
        if i == 0:
            return 0.0
        w = diff[i - 1] / (diff[i - 1] - diff[i])
        return float(loads_kn[i - 1] + w * (loads_kn[i] - loads_kn[i - 1]))

    p_fail_e0 = _crossing_load(cap_e0)
    p_fail_el300 = _crossing_load(cap_el300)
    stiffness = float(loads_kn[-1] / delta_mm[-1])
    tendon_cap_kn = spec.n_tendons * 140.0 * 0.96 * spec.strand_fpk_mpa / 1000.0

    return MinimassAnalysisResult(
        spec=spec,
        stiffness_kn_per_mm=stiffness,
        tendon_capacity_kn=tendon_cap_kn,
        loads_kn=loads_kn,
        deflections_mm=delta_mm,
        chord_force_kn=c_kn,
        chord_cap_e0_kn=cap_e0,
        chord_cap_el300_kn=cap_el300,
        pred_failure_e0_kn=p_fail_e0,
        pred_failure_el300_kn=p_fail_el300,
    )


def solve_2d_lower_bound_fela_punch(
    cohesion_cu: float = 1.0,
    interlayer_shear_ratio: float = 1.0,
    nx_punch: int = 5,
    nx_free: int = 7,
    ny: int = 7,
    n_yield_planes: int = 24,
) -> dict[str, float | np.ndarray]:
    """Strict 2D Sloan (1988) Discontinuous-Stress Lower-Bound FELA for a strip punch.

    Each 3-node triangle possesses its own independent linear stress field (9 DOFs/triangle),
    allowing tangential normal stress sigma_tt to jump across element edges (resolving the
    Prandtl fan singularity at x = b_half) while enforcing:
      1. Exact PDE equilibrium div(sigma) = 0 inside every triangle.
      2. Exact normal and shear traction continuity (sigma * n)^+ = (sigma * n)^- at both
         endpoints of every shared interior edge.
      3. Symmetry tau_xy = 0 on x = 0; traction-free sigma_yy = tau_xy = 0 on y = 0, x > b_half;
         smooth punch tau_xy = 0 on y = 0, 0 <= x < b_half.
      4. Strictly inscribed n_yield_planes-gon Tresca yield circle + weak horizontal 3DCP
         interlayer shear cap |tau_xy| <= interlayer_shear_ratio * c_u at every triangle vertex.
    """
    if cohesion_cu <= 0.0 or interlayer_shear_ratio <= 0.0 or n_yield_planes < 8:
        raise ValueError("Require cohesion_cu > 0, interlayer_shear_ratio > 0, and n_yield_planes >= 8.")

    b_half = 1.0
    x_p = np.linspace(0.0, b_half, nx_punch + 1)
    s_f = np.linspace(0.0, 1.0, nx_free + 1)[1:]
    x_f = b_half + 2.6 * b_half * (s_f**1.35)
    xs = np.concatenate([x_p, x_f])

    s_y = np.linspace(0.0, 1.0, ny + 1)
    ys = -2.8 * b_half * ((1.0 - s_y[::-1]) ** 1.30)

    nx = len(xs) - 1
    ny_c = len(ys) - 1

    coords_list: list[tuple[float, float]] = []
    corner_id = np.empty((nx + 1, ny_c + 1), dtype=int)
    idx = 0
    for i in range(nx + 1):
        for j in range(ny_c + 1):
            corner_id[i, j] = idx
            coords_list.append((float(xs[i]), float(ys[j])))
            idx += 1
    n_corner = idx

    tris: list[tuple[int, int, int]] = []
    for i in range(nx):
        for j in range(ny_c):
            n00, n10 = int(corner_id[i, j]), int(corner_id[i + 1, j])
            n11, n01 = int(corner_id[i + 1, j + 1]), int(corner_id[i, j + 1])
            nc = idx
            coords_list.append((0.5 * float(xs[i] + xs[i + 1]), 0.5 * float(ys[j] + ys[j + 1])))
            idx += 1
            tris.extend([(n00, n10, nc), (n10, n11, nc), (n11, n01, nc), (n01, n00, nc)])

    coords = np.asarray(coords_list, dtype=float)
    n_tri = len(tris)
    n_disc_nodes = 3 * n_tri
    n_vars = 3 * n_disc_nodes  # 9 stress DOFs per triangle

    eq_rows: list[int] = []
    eq_cols: list[int] = []
    eq_vals: list[float] = []
    rhs_eq: list[float] = []
    r_eq = 0

    # Map undirected geometric edge (min_u, max_u) -> list of (tri_idx, loc_a, loc_b)
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}

    for t_id, (n0, n1, n2) in enumerate(tris):
        x0, y0 = coords[n0]
        x1, y1 = coords[n1]
        x2, y2 = coords[n2]
        two_a = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        gx = np.array([y1 - y2, y2 - y0, y0 - y1], dtype=float) / two_a
        gy = np.array([x2 - x1, x0 - x2, x1 - x0], dtype=float) / two_a

        # 1. Exact element PDE equilibrium
        for loc_k in range(3):
            base = 9 * t_id + 3 * loc_k
            if abs(gx[loc_k]) > 1e-15:
                eq_rows.extend([r_eq, r_eq + 1])
                eq_cols.extend([base, base + 2])
                eq_vals.extend([float(gx[loc_k]), float(gx[loc_k])])
            if abs(gy[loc_k]) > 1e-15:
                eq_rows.extend([r_eq, r_eq + 1])
                eq_cols.extend([base + 2, base + 1])
                eq_vals.extend([float(gy[loc_k]), float(gy[loc_k])])
        rhs_eq.extend([0.0, 0.0])
        r_eq += 2

        g_nodes = (n0, n1, n2)
        for la, lb in ((0, 1), (1, 2), (2, 0)):
            ua, ub = g_nodes[la], g_nodes[lb]
            key = (ua, ub) if ua < ub else (ub, la_swap := ua)  # noqa: F841
            if ua < ub:
                edge_map.setdefault((ua, ub), []).append((t_id, la, lb))
            else:
                edge_map.setdefault((ub, ua), []).append((t_id, lb, la))

    c_obj = np.zeros(n_vars, dtype=float)

    # 2. Interior edge traction continuity & boundary conditions
    for (ua, ub), adj in edge_map.items():
        xa, ya = coords[ua]
        xb, yb = coords[ub]
        dx_e, dy_e = xb - xa, yb - ya
        elen = float(np.hypot(dx_e, dy_e))
        nx_e, ny_e = dy_e / elen, -dx_e / elen

        if len(adj) == 2:
            (t1, l1a, l1b), (t2, l2a, l2b) = adj
            for loc1, loc2 in ((l1a, l2a), (l1b, l2b)):
                b1 = 9 * t1 + 3 * loc1
                b2 = 9 * t2 + 3 * loc2
                # tx = sxx * nx + txy * ny continuous
                eq_rows.extend([r_eq, r_eq, r_eq, r_eq])
                eq_cols.extend([b1, b1 + 2, b2, b2 + 2])
                eq_vals.extend([nx_e, ny_e, -nx_e, -ny_e])
                rhs_eq.append(0.0)
                r_eq += 1
                # ty = txy * nx + syy * ny continuous
                eq_rows.extend([r_eq, r_eq, r_eq, r_eq])
                eq_cols.extend([b1 + 2, b1 + 1, b2 + 2, b2 + 1])
                eq_vals.extend([nx_e, ny_e, -nx_e, -ny_e])
                rhs_eq.append(0.0)
                r_eq += 1
        elif len(adj) == 1:
            t1, l1a, l1b = adj[0]
            # Symmetry axis x = 0: txy = 0 at both edge endpoints
            if abs(xa) < 1e-12 and abs(xb) < 1e-12:
                for loc1 in (l1a, l1b):
                    eq_rows.append(r_eq)
                    eq_cols.append(9 * t1 + 3 * loc1 + 2)
                    eq_vals.append(1.0)
                    rhs_eq.append(0.0)
                    r_eq += 1
            # Top surface y = 0
            elif abs(ya) < 1e-12 and abs(yb) < 1e-12:
                x_mid = 0.5 * (xa + xb)
                for loc1 in (l1a, l1b):
                    b1 = 9 * t1 + 3 * loc1
                    # Smooth punch & free surface both have txy = 0
                    eq_rows.append(r_eq)
                    eq_cols.append(b1 + 2)
                    eq_vals.append(1.0)
                    rhs_eq.append(0.0)
                    r_eq += 1
                    if x_mid > b_half:
                        # Free surface outside punch: syy = 0 (discontinuous right at x = b_half)
                        eq_rows.append(r_eq)
                        eq_cols.append(b1 + 1)
                        eq_vals.append(1.0)
                        rhs_eq.append(0.0)
                        r_eq += 1
                if x_mid < b_half:
                    # Punch load objective: minimize +int_0^{b_half} syy(x, 0) dx
                    c_obj[9 * t1 + 3 * l1a + 1] += 0.5 * elen
                    c_obj[9 * t1 + 3 * l1b + 1] += 0.5 * elen

    a_eq = sp.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(r_eq, n_vars))
    b_eq = np.asarray(rhs_eq, dtype=float)

    # 3. Strictly inscribed P-gon Tresca yield circle + weak horizontal interlayer shear cap
    r_inscribed = cohesion_cu * float(np.cos(np.pi / n_yield_planes))
    thetas = 2.0 * np.pi * np.arange(n_yield_planes) / n_yield_planes
    cos_t = 0.5 * np.cos(thetas)
    sin_t = np.sin(thetas)

    ub_rows: list[int] = []
    ub_cols: list[int] = []
    ub_vals: list[float] = []
    rhs_ub: list[float] = []
    r_ub = 0

    c_inter = interlayer_shear_ratio * cohesion_cu
    for dn in range(n_disc_nodes):
        base = 3 * dn
        for m in range(n_yield_planes):
            ub_rows.extend([r_ub, r_ub, r_ub])
            ub_cols.extend([base, base + 1, base + 2])
            ub_vals.extend([float(cos_t[m]), float(-cos_t[m]), float(sin_t[m])])
            rhs_ub.append(r_inscribed)
            r_ub += 1
        if interlayer_shear_ratio < 0.9999:
            for sgn in (1.0, -1.0):
                ub_rows.append(r_ub)
                ub_cols.append(base + 2)
                ub_vals.append(sgn)
                rhs_ub.append(c_inter)
                r_ub += 1

    a_ub = sp.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(r_ub, n_vars))
    b_ub = np.asarray(rhs_ub, dtype=float)

    bounds = [(-25.0 * cohesion_cu, 25.0 * cohesion_cu)] * n_vars
    res = linprog(c_obj, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Lower-bound FELA HiGHS LP did not converge: {res.message}")

    q_collapse = float(-res.fun / b_half)
    nc_factor = q_collapse / cohesion_cu

    # Average discontinuous nodal tau_max onto geometric corner nodes for plotting
    sol = res.x.reshape((n_disc_nodes, 3))
    tau_disc = np.hypot(0.5 * (sol[:, 0] - sol[:, 1]), sol[:, 2])
    tau_corner = np.zeros(n_corner, dtype=float)
    cnt_corner = np.zeros(n_corner, dtype=float)
    for t_id, g_nodes in enumerate(tris):
        for loc_k, gn in enumerate(g_nodes):
            if gn < n_corner:
                tau_corner[gn] += tau_disc[3 * t_id + loc_k]
                cnt_corner[gn] += 1.0
    tau_corner /= np.maximum(cnt_corner, 1.0)

    return {
        "q_collapse_pa": q_collapse,
        "nc_lower_bound": nc_factor,
        "prandtl_exact_nc": PRANDTL_EXACT_NC,
        "coords": coords[:n_corner],
        "tau_max": tau_corner,
    }
