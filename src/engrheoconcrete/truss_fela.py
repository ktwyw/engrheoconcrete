"""Chapter 20: Form-found post-tensioned 3DPC trusses and Lower-Bound Finite-Element Limit Analysis (FELA).

Implements:
    - Constant Force Truss (CFT) Graphic Statics form-finding, Maxwell reciprocal
      force polygon construction, and Eurocode 2 three-stage second-order top-chord
      compression capacity analysis for post-tensioned Minimass 3DPC beams (Coward &
      Sorensen, 2023, Structures 58, 105624).
    - Strict statically admissible 2D Sloan (1988) discontinuous-stress Lower-Bound
      Finite-Element Limit Analysis (FELA) solved via SciPy HiGHS sparse linear
      programming with an inscribed P-gon Tresca yield surface and weak horizontal 3DCP
      interlayer planes (Andersen, 2022; Larsen et al., 2026), verified directly against
      Prandtl's exact strip-punch collapse factor N_c = 2 + pi = 5.14159265.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, linprog
import scipy.sparse as sp

from ._validation import as_float_array, as_int_param, as_real_float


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
    as_real_float(span, "span", positive=True)
    x_u = as_float_array(x_loads, "x_loads")
    f_u = as_float_array(loads, "loads", positive=True)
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
    strand_area_mm2: float = 140.0
    strand_e_mpa: float = 195_000.0
    strand_fpk_mpa: float = 1860.0
    concrete_fcube_mpa: float = 46.7
    end_block_mm: float = 500.0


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
    fc_f = as_real_float(f_cube_mpa, "f_cube_mpa", positive=True)
    f_cm = 0.80 * fc_f
    e_cm = 22_000.0 * (f_cm / 10.0) ** 0.30
    return f_cm, e_cm


def compute_stepped_chord_capacity_curve(
    spec: MinimassBeamSpec,
    loads_kn: np.ndarray,
    e_in_mm: float,
    first_order_moment_fraction: float = 0.015,
    end_block_mm: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute axial chord demand C(P), mid-span deflection delta(P), and EC2 3-stage capacity N_Rd(P)."""
    f_cm, e_cm = concrete_properties_from_cube(spec.concrete_fcube_mpa)
    h_f = spec.h_chord_mm
    b_f = spec.b_chord_mm
    l_mm = spec.span_m * 1000.0
    half_s_mm = min(spec.load_half_spacing_m * 1000.0, 0.45 * l_mm)
    a_mm = 0.5 * l_mm - half_s_mm
    mid_flat_mm = 2.0 * half_s_mm

    z_0 = spec.h_total_mm - 0.5 * h_f
    web_len_mm = spec.h_total_mm - h_f
    alpha_c = np.arctan2(z_0, a_mm)
    cable_len_mm = 2.0 * np.hypot(a_mm, z_0) + mid_flat_mm

    ea_tendon_n = spec.n_tendons * spec.strand_area_mm2 * spec.strand_e_mpa
    ea_chord_n = b_f * h_f * e_cm
    ea_web_n = (spec.web_width_mm**2) * e_cm

    eb_raw = spec.end_block_mm if end_block_mm is None else float(end_block_mm)
    eb_clamped = min(max(eb_raw, 0.0), 0.24 * l_mm)

    t_real_per_n = a_mm / (2.0 * z_0)
    w_real_per_n = 2.0 * t_real_per_n * np.sin(0.5 * alpha_c)
    t_virt = l_mm / (4.0 * z_0)
    w_virt = 2.0 * t_virt * np.sin(0.5 * alpha_c)
    active_cable_mm = max(cable_len_mm - eb_clamped, 0.5 * cable_len_mm)

    compliance_mm_per_n = (
        (t_real_per_n * t_virt * active_cable_mm) / ea_tendon_n
        + (t_real_per_n * t_virt * (l_mm - eb_clamped)) / ea_chord_n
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
    end_block_mm: float | None = None,
) -> MinimassAnalysisResult:
    """Run full stiffness and second-order failure prediction for a Minimass beam."""
    loads_kn = np.linspace(0.0, max_load_kn, n_points)
    e_l300_mm = (spec.span_m * 1000.0) / 300.0

    c_kn, delta_mm, cap_e0 = compute_stepped_chord_capacity_curve(
        spec, loads_kn, e_in_mm=0.0, end_block_mm=end_block_mm
    )
    _, _, cap_el300 = compute_stepped_chord_capacity_curve(
        spec, loads_kn, e_in_mm=e_l300_mm, end_block_mm=end_block_mm
    )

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
    tendon_cap_kn = spec.n_tendons * spec.strand_area_mm2 * 0.96 * spec.strand_fpk_mpa / 1000.0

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
    as_real_float(cohesion_cu, "cohesion_cu", positive=True)
    as_real_float(interlayer_shear_ratio, "interlayer_shear_ratio", positive=True)
    as_int_param(nx_punch, "nx_punch", min_value=1)
    as_int_param(nx_free, "nx_free", min_value=1)
    as_int_param(ny, "ny", min_value=1)
    as_int_param(n_yield_planes, "n_yield_planes", min_value=8)

    b_half = 1.0
    x_p = np.linspace(0.0, b_half, nx_punch + 1)
    s_f = np.linspace(0.0, 1.0, nx_free + 1)[1:]
    x_f = b_half + 2.6 * b_half * (s_f**1.35)
    xs = np.concatenate([x_p, x_f])

    s_y = np.linspace(0.0, 1.0, ny + 1)
    ys = -2.8 * b_half * ((1.0 - s_y[::-1]) ** 1.30)

    nx = len(xs) - 1
    ny_c = len(ys) - 1

    xx, yy = np.meshgrid(xs, ys, indexing="ij")
    corner_coords = np.column_stack([xx.ravel(), yy.ravel()])
    n_corner = len(corner_coords)
    corner_id = np.arange(n_corner, dtype=int).reshape(nx + 1, ny_c + 1)

    xc = 0.5 * (xs[:-1] + xs[1:])
    yc = 0.5 * (ys[:-1] + ys[1:])
    xxc, yyc = np.meshgrid(xc, yc, indexing="ij")
    coords = np.vstack([corner_coords, np.column_stack([xxc.ravel(), yyc.ravel()])])

    n00 = corner_id[:-1, :-1].ravel()
    n10 = corner_id[1:, :-1].ravel()
    n11 = corner_id[1:, 1:].ravel()
    n01 = corner_id[:-1, 1:].ravel()
    nc = n_corner + np.arange(nx * ny_c, dtype=int)
    tris_arr = np.empty((4 * nx * ny_c, 3), dtype=int)
    tris_arr[0::4] = np.column_stack([n00, n10, nc])
    tris_arr[1::4] = np.column_stack([n10, n11, nc])
    tris_arr[2::4] = np.column_stack([n11, n01, nc])
    tris_arr[3::4] = np.column_stack([n01, n00, nc])

    n_tri = len(tris_arr)
    n_disc_nodes = 3 * n_tri
    # Dimensionless stress basis per vertex: (p, d1, d2) with tilde_sxx = p + d1, tilde_syy = p - d1, tilde_txy = d2
    n_vars = 3 * n_disc_nodes

    p0 = coords[tris_arr[:, 0]]
    p1 = coords[tris_arr[:, 1]]
    p2 = coords[tris_arr[:, 2]]
    two_a = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    gx = np.column_stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]]) / two_a[:, None]
    gy = np.column_stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]]) / two_a[:, None]

    # 1. Vectorized element PDE equilibrium div(sigma) = 0
    bases = 9 * np.arange(n_tri, dtype=int)[:, None] + 3 * np.arange(3, dtype=int)[None, :]
    eq_r0 = np.repeat(2 * np.arange(n_tri, dtype=int), 9)
    eq_c0 = np.column_stack([
        bases[:, 0], bases[:, 0] + 1, bases[:, 0] + 2,
        bases[:, 1], bases[:, 1] + 1, bases[:, 1] + 2,
        bases[:, 2], bases[:, 2] + 1, bases[:, 2] + 2,
    ]).ravel()
    eq_v0 = np.column_stack([
        gx[:, 0], gx[:, 0], gy[:, 0],
        gx[:, 1], gx[:, 1], gy[:, 1],
        gx[:, 2], gx[:, 2], gy[:, 2],
    ]).ravel()
    eq_r1 = eq_r0 + 1
    eq_c1 = eq_c0
    eq_v1 = np.column_stack([
        gy[:, 0], -gy[:, 0], gx[:, 0],
        gy[:, 1], -gy[:, 1], gx[:, 1],
        gy[:, 2], -gy[:, 2], gx[:, 2],
    ]).ravel()

    r_eq = 2 * n_tri
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    tris_list = tris_arr.tolist()
    for t_id, (u0, u1, u2) in enumerate(tris_list):
        for la, lb, ua, ub in ((0, 1, u0, u1), (1, 2, u1, u2), (2, 0, u2, u0)):
            if ua < ub:
                edge_map.setdefault((ua, ub), []).append((t_id, la, lb))
            else:
                edge_map.setdefault((ub, ua), []).append((t_id, lb, la))

    bc_rows: list[int] = []
    bc_cols: list[int] = []
    bc_vals: list[float] = []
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
                bc_rows.extend([r_eq] * 6 + [r_eq + 1] * 6)
                bc_cols.extend([b1, b1 + 1, b1 + 2, b2, b2 + 1, b2 + 2, b1, b1 + 1, b1 + 2, b2, b2 + 1, b2 + 2])
                bc_vals.extend([nx_e, nx_e, ny_e, -nx_e, -nx_e, -ny_e, ny_e, -ny_e, nx_e, -ny_e, ny_e, -nx_e])
                r_eq += 2
        elif len(adj) == 1:
            t1, l1a, l1b = adj[0]
            if abs(xa) < 1e-12 and abs(xb) < 1e-12:
                for loc1 in (l1a, l1b):
                    bc_rows.append(r_eq)
                    bc_cols.append(9 * t1 + 3 * loc1 + 2)
                    bc_vals.append(1.0)
                    r_eq += 1
            elif abs(ya) < 1e-12 and abs(yb) < 1e-12:
                x_mid = 0.5 * (xa + xb)
                for loc1 in (l1a, l1b):
                    b1 = 9 * t1 + 3 * loc1
                    bc_rows.append(r_eq)
                    bc_cols.append(b1 + 2)
                    bc_vals.append(1.0)
                    r_eq += 1
                    if x_mid > b_half:
                        bc_rows.extend([r_eq, r_eq])
                        bc_cols.extend([b1, b1 + 1])
                        bc_vals.extend([1.0, -1.0])
                        r_eq += 1
                if x_mid < b_half:
                    for loc1 in (l1a, l1b):
                        b1 = 9 * t1 + 3 * loc1
                        c_obj[b1] += 0.5 * elen
                        c_obj[b1 + 1] -= 0.5 * elen

    a_eq = sp.csc_matrix(
        (
            np.concatenate([eq_v0, eq_v1, np.asarray(bc_vals, dtype=float)]),
            (
                np.concatenate([eq_r0, eq_r1, np.asarray(bc_rows, dtype=int)]),
                np.concatenate([eq_c0, eq_c1, np.asarray(bc_cols, dtype=int)]),
            ),
        ),
        shape=(r_eq, n_vars),
    )

    # 3. Dimensionless inscribed P-gon Tresca yield circle + weak horizontal interlayer shear cap
    #    Solve via exact Lagrangian Dual HiGHS-IPM in tilde_sigma = sigma / cohesion_cu.
    r_inscribed = float(np.cos(np.pi / n_yield_planes))
    thetas = 2.0 * np.pi * np.arange(n_yield_planes) / n_yield_planes
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    dn_idx = np.arange(n_disc_nodes, dtype=int)[:, None]
    m_idx = np.arange(n_yield_planes, dtype=int)[None, :]
    row_grid = dn_idx * n_yield_planes + m_idx
    b_d1 = np.broadcast_to(3 * dn_idx + 1, (n_disc_nodes, n_yield_planes))
    b_d2 = b_d1 + 1

    ub_r_list = [row_grid.ravel(), row_grid.ravel()]
    ub_c_list = [b_d1.ravel(), b_d2.ravel()]
    ub_v_list = [
        np.broadcast_to(cos_t[None, :], (n_disc_nodes, n_yield_planes)).ravel(),
        np.broadcast_to(sin_t[None, :], (n_disc_nodes, n_yield_planes)).ravel(),
    ]
    r_ub = n_disc_nodes * n_yield_planes
    b_ub_parts = [np.full(r_ub, r_inscribed, dtype=float)]

    if interlayer_shear_ratio < 1.0:
        r_inter = r_ub + np.arange(2 * n_disc_nodes, dtype=int)
        c_inter_cols = np.repeat(3 * np.arange(n_disc_nodes, dtype=int) + 2, 2)
        v_inter = np.tile(np.array([1.0, -1.0]), n_disc_nodes)
        ub_r_list.append(r_inter)
        ub_c_list.append(c_inter_cols)
        ub_v_list.append(v_inter)
        b_ub_parts.append(np.full(2 * n_disc_nodes, float(interlayer_shear_ratio), dtype=float))
        r_ub += 2 * n_disc_nodes

    a_ub = sp.csc_matrix(
        (np.concatenate(ub_v_list), (np.concatenate(ub_r_list), np.concatenate(ub_c_list))),
        shape=(r_ub, n_vars),
    )
    b_ub = np.concatenate(b_ub_parts)

    # Box bounds [-25, 25] on mean stress p (deviatoric (d1, d2) are already bounded to [-1, 1] by yield polygon)
    p_cols = 3 * np.arange(n_disc_nodes, dtype=int)
    e_p = sp.csc_matrix((np.ones(n_disc_nodes), (p_cols, np.arange(n_disc_nodes))), shape=(n_vars, n_disc_nodes))
    a_dual = sp.hstack([a_ub.T, a_eq.T, e_p, -e_p], format="csc")
    c_dual = np.concatenate([b_ub, np.zeros(r_eq, dtype=float), np.full(2 * n_disc_nodes, 25.0, dtype=float)])
    lb_d = np.concatenate([np.zeros(r_ub, dtype=float), np.full(r_eq, -np.inf), np.zeros(2 * n_disc_nodes, dtype=float)])
    ub_d = np.full(len(c_dual), np.inf, dtype=float)
    bounds_dual = np.column_stack([lb_d, ub_d])

    res = linprog(c_dual, A_eq=a_dual, b_eq=-c_obj, bounds=bounds_dual, method="highs-ipm")
    if not res.success:
        raise RuntimeError(f"Lower-bound FELA HiGHS LP did not converge: {res.message}")

    nc_factor = float(res.fun / b_half)
    q_collapse = nc_factor * cohesion_cu

    # Recover exact primal dimensionless stresses (p, d1, d2) from dual equality multipliers
    sol = (-np.asarray(res.eqlin.marginals, dtype=float)).reshape((n_disc_nodes, 3))
    tau_disc = np.hypot(sol[:, 1], sol[:, 2])
    tau_xy_disc = sol[:, 2]
    tau_corner = np.zeros(n_corner, dtype=float)
    tau_xy_corner = np.zeros(n_corner, dtype=float)
    cnt_corner = np.zeros(n_corner, dtype=float)
    for t_id, g_nodes in enumerate(tris_list):
        for loc_k, gn in enumerate(g_nodes):
            if gn < n_corner:
                tau_corner[gn] += tau_disc[3 * t_id + loc_k]
                tau_xy_corner[gn] += tau_xy_disc[3 * t_id + loc_k]
                cnt_corner[gn] += 1.0
    denom_c = np.maximum(cnt_corner, 1.0)
    tau_corner_pa = (tau_corner / denom_c) * cohesion_cu
    tau_xy_corner_pa = (tau_xy_corner / denom_c) * cohesion_cu

    return {
        "q_collapse_pa": q_collapse,
        "nc_lower_bound": nc_factor,
        "prandtl_exact_nc": PRANDTL_EXACT_NC,
        "coords": coords[:n_corner],
        "tau_max": tau_corner_pa,
        "tau_xy_corner_pa": tau_xy_corner_pa,
    }
