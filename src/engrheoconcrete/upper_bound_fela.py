"""Chapter 23: Kinematic Upper-Bound FELA and dual plasticity bracketing for layered 3DCP.

Implements:
    - Rigorous 2D Sloan & Kleeman (1995, Comput. Methods Appl. Mech. Eng. 127, 293-314)
      discontinuous-velocity Upper-Bound Finite-Element Limit Analysis (UB-FELA) on
      locking-free 4-triangle crossed-diagonal macro-cells with affine incompressible
      element velocities and tangential shear velocity discontinuities along all shared
      inter-element edges.
    - Exact circumscribed P-gon outer yield envelope + exact directional edge slip
      cohesion c_edge(n_f; c_int / c_u) guaranteeing STRICT mathematical upper-bound
      bracketing N_c^UB >= N_c^*(c_int / c_u) across both isotropic Prandtl (2 + pi)
      and anisotropic weak-interlayer 3DCP regimes.
    - Coupled Lower-Bound (Sloan, 1988, Chapter 20) + Upper-Bound (Sloan & Kleeman, 1995)
      duality bracket N_c^LB <= N_c^* <= N_c^UB with certified relative duality gap
      and 0-ULP stress/cohesion unit-scale invariance via dimensionless HiGHS LP.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linprog
import scipy.sparse as sp

from ._validation import as_int_param, as_real_float
from .truss_fela import PRANDTL_EXACT_NC, solve_2d_lower_bound_fela_punch


def directional_edge_slip_cohesion_ratio(
    nx_e: float,
    ny_e: float,
    interlayer_shear_ratio: float,
) -> float:
    """Exact dimensionless slip cohesion c_edge / c_u along an edge with normal (nx_e, ny_e).

    Maximizes shear traction |tau_nt| / c_u = | -d1 * (2*nx*ny) + d2 * (ny^2 - nx^2) |
    over the exact anisotropic 3DCP yield set {d1^2 + d2^2 <= 1, |d2| <= chi}:
      - If |ny^2 - nx^2| <= chi: unconstrained unit-circle maximum equals 1.0.
      - If |ny^2 - nx^2| > chi: constrained corner maximum equals
        sqrt(1 - chi^2) * |2 * nx * ny| + chi * |ny^2 - nx^2|.
    """
    nxf = as_real_float(nx_e, "nx_e")
    nyf = as_real_float(ny_e, "ny_e")
    chi = as_real_float(interlayer_shear_ratio, "interlayer_shear_ratio", positive=True)
    norm = float(np.hypot(nxf, nyf))
    if norm <= 0.0:
        raise ValueError("Edge normal (nx_e, ny_e) must be non-zero.")
    nxf /= norm
    nyf /= norm
    if chi >= 1.0:
        return 1.0
    a_term = abs(2.0 * nxf * nyf)
    b_term = abs(nyf * nyf - nxf * nxf)
    if b_term <= chi:
        return 1.0
    return float(np.sqrt(max(1.0 - chi * chi, 0.0)) * a_term + chi * b_term)


def solve_2d_upper_bound_fela_punch(
    cohesion_cu: float = 1.0,
    interlayer_shear_ratio: float = 1.0,
    nx_punch: int = 5,
    nx_free: int = 7,
    ny: int = 7,
    n_yield_planes: int = 24,
) -> dict[str, float | np.ndarray]:
    """Strict 2D Sloan & Kleeman (1995) Discontinuous-Velocity Upper-Bound FELA for a strip punch.

    Formulated on the identical crossed-diagonal triangular mesh as ``solve_2d_lower_bound_fela_punch``
    so Lower-Bound and Upper-Bound collapse multipliers bracket the exact continuum limit load
    on the very same discretization:
      1. Each 3-node triangle possesses 6 independent velocity DOFs (u_x, u_y at 3 vertices)
         with exact element incompressibility eps_xx + eps_yy = 0.
      2. Continuum dissipation is bounded from above via the dual support function of the
         circumscribed n_yield_planes-gon + horizontal interlayer cap |tau_xy| <= chi * c_u:
             A_out^T * lambda_e = [2 * eps_xx, gamma_xy]^T,  lambda_e >= 0.
      3. Across every shared interior edge, normal velocity jump vanishes at both endpoints
         (Delta u_n = 0, zero cavitation) while tangential velocity jumps Delta u_{t,a}, Delta u_{t,b}
         dissipate (ell_e / 2) * c_edge(n_e; chi) * (|Delta u_{t,a}| + |Delta u_{t,b}|).
      4. Far-field boundaries x = x_max and y = y_min are fixed (u_x = u_y = 0, extending by 0
         to the infinite half-space), symmetry plane x = 0 has u_x = 0, free surface x > b_half
         is unconstrained, and smooth rigid punch (0 <= x < b_half, y = 0) moves at u_y = -1
         (unit external work rate int_0^{b_half} (-u_y) dx = b_half = 1).
    """
    cu_f = as_real_float(cohesion_cu, "cohesion_cu", positive=True)
    chi_in = as_real_float(interlayer_shear_ratio, "interlayer_shear_ratio", positive=True)
    as_int_param(nx_punch, "nx_punch", min_value=1)
    as_int_param(nx_free, "nx_free", min_value=1)
    as_int_param(ny, "ny", min_value=1)
    as_int_param(n_yield_planes, "n_yield_planes", min_value=8)

    chi = min(chi_in, 1.0)
    b_half = 1.0
    x_p = np.linspace(0.0, b_half, nx_punch + 1)
    s_f = np.linspace(0.0, 1.0, nx_free + 1)[1:]
    x_f = b_half + 2.6 * b_half * (s_f**1.35)
    xs = np.concatenate([x_p, x_f])

    s_y = np.linspace(0.0, 1.0, ny + 1)
    ys = -2.8 * b_half * ((1.0 - s_y[::-1]) ** 1.30)
    x_max = float(np.max(xs))
    y_min = float(np.min(ys))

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
    p0 = coords[tris_arr[:, 0]]
    p1 = coords[tris_arr[:, 1]]
    p2 = coords[tris_arr[:, 2]]
    two_a = (p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1])
    areas = 0.5 * np.abs(two_a)
    gx = np.column_stack([p1[:, 1] - p2[:, 1], p2[:, 1] - p0[:, 1], p0[:, 1] - p1[:, 1]]) / two_a[:, None]
    gy = np.column_stack([p2[:, 0] - p1[:, 0], p0[:, 0] - p2[:, 0], p1[:, 0] - p0[:, 0]]) / two_a[:, None]

    # Discover interior and boundary edges
    edge_map: dict[tuple[int, int], list[tuple[int, int, int]]] = {}
    tris_list = tris_arr.tolist()
    for t_id, (u0, u1, u2) in enumerate(tris_list):
        for la, lb, ua, ub in ((0, 1, u0, u1), (1, 2, u1, u2), (2, 0, u2, u0)):
            if ua < ub:
                edge_map.setdefault((ua, ub), []).append((t_id, la, lb))
            else:
                edge_map.setdefault((ub, ua), []).append((t_id, lb, la))

    interior_edges: list[tuple[int, int, tuple[int, int, int], tuple[int, int, int]]] = []
    boundary_edges: list[tuple[int, int, tuple[int, int, int]]] = []
    for (ua, ub), adj in edge_map.items():
        if len(adj) == 2:
            interior_edges.append((ua, ub, adj[0], adj[1]))
        elif len(adj) == 1:
            boundary_edges.append((ua, ub, adj[0]))

    # Outer circumscribed polygon planes: P circle tangents + 2 horizontal interlayer planes (0, +/-1) if chi < 1
    thetas = 2.0 * np.pi * np.arange(n_yield_planes) / n_yield_planes
    if chi < 1.0:
        a_cos = np.concatenate([np.cos(thetas), np.array([0.0, 0.0])])
        a_sin = np.concatenate([np.sin(thetas), np.array([1.0, -1.0])])
        b_plane = np.concatenate([np.ones(n_yield_planes, dtype=float), np.array([chi, chi])])
    else:
        a_cos = np.cos(thetas)
        a_sin = np.sin(thetas)
        b_plane = np.ones(n_yield_planes, dtype=float)
    n_planes = len(b_plane)

    # LP variable layout:
    #   [0 .. 6*n_tri): discontinuous nodal velocities (ux_0, uy_0, ux_1, uy_1, ux_2, uy_2) per triangle
    #   [6*n_tri .. 6*n_tri + n_tri*n_planes): continuum plastic multipliers lambda_{e, m} >= 0
    #   [6*n_tri + n_tri*n_planes .. + 4*n_int_edges): edge tangential slip variables (va+, va-, vb+, vb-) >= 0
    n_vel = 6 * n_tri
    n_lam = n_tri * n_planes
    n_int = len(interior_edges)
    n_slip = 4 * n_int
    n_vars = n_vel + n_lam + n_slip

    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[n_vel : n_vel + n_lam] = (areas[:, None] * b_plane[None, :]).ravel()

    lb = np.zeros(n_vars, dtype=float)
    lb[:n_vel] = -np.inf
    ub = np.full(n_vars, np.inf, dtype=float)

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    rhs: list[float] = []
    r_eq = 0

    # 1. Per-triangle incompressibility + 2 strain-rate dual compatibility equations
    m_offsets = np.arange(n_planes, dtype=int)
    for e in range(n_tri):
        v_base = 6 * e
        l_base = n_vel + e * n_planes
        ux_cols = [v_base, v_base + 2, v_base + 4]
        uy_cols = [v_base + 1, v_base + 3, v_base + 5]
        gxe = gx[e]
        gye = gy[e]

        # (a) eps_xx + eps_yy = 0
        rows.extend([r_eq] * 6)
        cols.extend(ux_cols + uy_cols)
        vals.extend([gxe[0], gxe[1], gxe[2], gye[0], gye[1], gye[2]])
        rhs.append(0.0)
        r_eq += 1

        # (b) sum_m a_cos[m] * lambda_{e,m} - 2 * eps_xx = 0
        lam_cols = (l_base + m_offsets).tolist()
        rows.extend([r_eq] * (n_planes + 3))
        cols.extend(lam_cols + ux_cols)
        vals.extend(a_cos.tolist() + (-2.0 * gxe).tolist())
        rhs.append(0.0)
        r_eq += 1

        # (c) sum_m a_sin[m] * lambda_{e,m} - gamma_xy = 0
        rows.extend([r_eq] * (n_planes + 6))
        cols.extend(lam_cols + ux_cols + uy_cols)
        vals.extend(a_sin.tolist() + (-gye).tolist() + (-gxe).tolist())
        rhs.append(0.0)
        r_eq += 1

    # 2. Interior edge zero-cavitation (Delta u_n = 0) and tangential slip decomposition
    slip_base0 = n_vel + n_lam
    for idx_e, (ua, ub_node, (t1, l1a, l1b), (t2, l2a, l2b)) in enumerate(interior_edges):
        xa, ya = coords[ua]
        xb, yb = coords[ub_node]
        dx_e, dy_e = xb - xa, yb - ya
        elen = float(np.hypot(dx_e, dy_e))
        nx_e, ny_e = dy_e / elen, -dx_e / elen
        tx_e, ty_e = -ny_e, nx_e

        c_ratio = directional_edge_slip_cohesion_ratio(nx_e, ny_e, chi)
        sb = slip_base0 + 4 * idx_e
        c_obj[sb : sb + 4] = 0.5 * elen * c_ratio

        for end_k, (loc1, loc2) in enumerate(((l1a, l2a), (l1b, l2b))):
            u1x, u1y = 6 * t1 + 2 * loc1, 6 * t1 + 2 * loc1 + 1
            u2x, u2y = 6 * t2 + 2 * loc2, 6 * t2 + 2 * loc2 + 1

            # Normal velocity continuity: (u2 - u1) . n = 0
            rows.extend([r_eq] * 4)
            cols.extend([u2x, u2y, u1x, u1y])
            vals.extend([nx_e, ny_e, -nx_e, -ny_e])
            rhs.append(0.0)
            r_eq += 1

            # Tangential jump: (u2 - u1) . t - (v+ - v-) = 0
            vp_col = sb + 2 * end_k
            vm_col = vp_col + 1
            rows.extend([r_eq] * 6)
            cols.extend([u2x, u2y, u1x, u1y, vp_col, vm_col])
            vals.extend([tx_e, ty_e, -tx_e, -ty_e, -1.0, 1.0])
            rhs.append(0.0)
            r_eq += 1

    # 3. Kinematic boundary conditions (applied via variable bounds for clean presolve)
    for ua, ub_node, (t1, l1a, l1b) in boundary_edges:
        xa, ya = coords[ua]
        xb, yb = coords[ub_node]
        x_mid = 0.5 * (xa + xb)

        # Symmetry plane x = 0: u_x = 0
        if abs(xa) < 1e-12 and abs(xb) < 1e-12:
            for loc1 in (l1a, l1b):
                ux_c = 6 * t1 + 2 * loc1
                lb[ux_c] = 0.0
                ub[ux_c] = 0.0
        # Far-field right wall x = x_max or bottom wall y = y_min: fixed u_x = u_y = 0
        elif (abs(xa - x_max) < 1e-12 and abs(xb - x_max) < 1e-12) or (
            abs(ya - y_min) < 1e-12 and abs(yb - y_min) < 1e-12
        ):
            for loc1 in (l1a, l1b):
                ux_c, uy_c = 6 * t1 + 2 * loc1, 6 * t1 + 2 * loc1 + 1
                lb[ux_c] = 0.0
                ub[ux_c] = 0.0
                lb[uy_c] = 0.0
                ub[uy_c] = 0.0
        # Smooth rigid punch y = 0, 0 <= x < b_half: prescribed downward velocity u_y = -1
        elif abs(ya) < 1e-12 and abs(yb) < 1e-12 and x_mid < b_half:
            for loc1 in (l1a, l1b):
                uy_c = 6 * t1 + 2 * loc1 + 1
                lb[uy_c] = -1.0
                ub[uy_c] = -1.0

    a_eq = sp.csc_matrix(
        (np.asarray(vals, dtype=float), (np.asarray(rows, dtype=int), np.asarray(cols, dtype=int))),
        shape=(r_eq, n_vars),
    )
    b_eq = np.asarray(rhs, dtype=float)
    bounds = np.column_stack([lb, ub])

    res = linprog(c_obj, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"Upper-bound FELA HiGHS LP did not converge: {res.message}")

    # Unit downward punch velocity on width b_half = 1 gives external work rate = b_half = 1
    nc_ub = float(res.fun / b_half)
    q_collapse = nc_ub * cu_f

    x_sol = np.asarray(res.x, dtype=float)
    vel_disc = x_sol[:n_vel].reshape((n_tri, 3, 2))
    lam_sol = x_sol[n_vel : n_vel + n_lam].reshape((n_tri, n_planes))
    slip_sol = x_sol[slip_base0:].reshape((n_int, 4))

    dissip_continuum = float(np.sum(areas * (lam_sol @ b_plane))) * cu_f
    dissip_slip = float(q_collapse * b_half - dissip_continuum)

    # Corner-averaged collapse velocity mechanism for visualization
    vel_corner = np.zeros((n_corner, 2), dtype=float)
    cnt_corner = np.zeros(n_corner, dtype=float)
    for t_id, g_nodes in enumerate(tris_list):
        for loc_k, gn in enumerate(g_nodes):
            if gn < n_corner:
                vel_corner[gn] += vel_disc[t_id, loc_k]
                cnt_corner[gn] += 1.0
    vel_corner /= np.maximum(cnt_corner[:, None], 1.0)

    return {
        "q_collapse_pa": q_collapse,
        "nc_upper_bound": nc_ub,
        "prandtl_exact_nc": PRANDTL_EXACT_NC,
        "dissipation_continuum_w_m": dissip_continuum,
        "dissipation_slip_w_m": max(dissip_slip, 0.0),
        "slip_fraction": float(max(dissip_slip, 0.0) / max(q_collapse * b_half, 1e-30)),
        "coords": coords[:n_corner],
        "velocity_corner": vel_corner,
        "max_edge_slip": float(np.max(slip_sol[:, 0] + slip_sol[:, 1])) if n_int > 0 else 0.0,
        "grid_shape": np.array([nx + 1, ny_c + 1]),
    }


def bracket_2d_fela_punch(
    cohesion_cu: float = 1.0,
    interlayer_shear_ratio: float = 1.0,
    nx_punch: int = 5,
    nx_free: int = 7,
    ny: int = 7,
    n_yield_planes: int = 24,
) -> dict[str, object]:
    """Compute certified Lower-Bound and Upper-Bound FELA bracket N_c^LB <= N_c^* <= N_c^UB."""
    lb = solve_2d_lower_bound_fela_punch(
        cohesion_cu=cohesion_cu,
        interlayer_shear_ratio=interlayer_shear_ratio,
        nx_punch=nx_punch,
        nx_free=nx_free,
        ny=ny,
        n_yield_planes=n_yield_planes,
    )
    ub = solve_2d_upper_bound_fela_punch(
        cohesion_cu=cohesion_cu,
        interlayer_shear_ratio=interlayer_shear_ratio,
        nx_punch=nx_punch,
        nx_free=nx_free,
        ny=ny,
        n_yield_planes=n_yield_planes,
    )
    nc_lb = float(lb["nc_lower_bound"])
    nc_ub = float(ub["nc_upper_bound"])
    nc_mid = 0.5 * (nc_lb + nc_ub)
    rel_gap = (nc_ub - nc_lb) / nc_mid
    return {
        "nc_lower_bound": nc_lb,
        "nc_upper_bound": nc_ub,
        "nc_midpoint": nc_mid,
        "rel_duality_gap": float(rel_gap),
        "q_lb_pa": float(lb["q_collapse_pa"]),
        "q_ub_pa": float(ub["q_collapse_pa"]),
        "q_midpoint_pa": 0.5 * (float(lb["q_collapse_pa"]) + float(ub["q_collapse_pa"])),
        "lb_result": lb,
        "ub_result": ub,
    }
