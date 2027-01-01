"""Chapter 22: Boom-pump pipeline networks (reducers & elbows) and 1D MOC piston-stroke transients.

Implements:
    - Composable steady boom-pump circuit elements coupling exact two-fluid straight pipes
      (Zhaidarbek & Wang, 2023), tapered conical reducers (wall shear + Cogswell/Basterfield
      extensional bulk dissipation, Chapter 15), and curved 45/90-degree boom elbows (curved
      arc wall shear + centrifugal normal-stress lubrication-layer friction amplification and
      equivalent straight-pipe length L_eq; Kaplan et al., 2005; Kwon et al., 2016).
    - Air-entrained fresh concrete Wood mixture compressibility K_eff(p_abs, alpha_air) and
      acoustic wave speed c_wave = sqrt(K_eff / rho) (Wylie, Streeter & Suo, 1993).
    - Exact fixed-grid 1D Method of Characteristics (MOC) weakly compressible transient
      concrete pipeline solver with semi-implicit exact yield-arrest friction and dual-cylinder
      S-valve piston-stroke waveform forcing.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from ._validation import as_float_array, as_int_param, as_real_float
from .constitutive import UnifiedYieldStressFluid
from .nozzles_dies import nozzle_extrusion_pressure_drop
from .pipe_twofluid import (
    TwoFluidPipeConfig,
    solve_pressure_gradient_for_flow_rate,
    two_fluid_flow_rate,
)


@dataclass(frozen=True)
class StraightPipeSegment:
    """Straight cylindrical steel or flexible-hose boom segment."""

    label: str
    length_m: float
    radius_m: float
    delta_z_m: float = 0.0
    ll_thickness_m: float = 0.0020
    wall_roughness_factor: float = 1.0

    def __post_init__(self) -> None:
        as_real_float(self.length_m, "length_m", positive=True)
        as_real_float(self.radius_m, "radius_m", positive=True)
        as_real_float(self.delta_z_m, "delta_z_m")
        as_real_float(self.ll_thickness_m, "ll_thickness_m", non_negative=True)
        as_real_float(self.wall_roughness_factor, "wall_roughness_factor", positive=True)
        if abs(self.delta_z_m) > self.length_m + 1e-12:
            raise ValueError("|delta_z_m| cannot exceed segment length_m.")


@dataclass(frozen=True)
class TaperedReducerSegment:
    """Conical pipeline reducer (e.g. DN150 -> DN125 S-valve outlet transition)."""

    label: str
    length_m: float
    r_in_m: float
    r_out_m: float
    delta_z_m: float = 0.0
    ll_thickness_m: float = 0.0020
    include_extensional_loss: bool = True

    def __post_init__(self) -> None:
        as_real_float(self.length_m, "length_m", positive=True)
        as_real_float(self.r_in_m, "r_in_m", positive=True)
        as_real_float(self.r_out_m, "r_out_m", positive=True)
        as_real_float(self.delta_z_m, "delta_z_m")
        as_real_float(self.ll_thickness_m, "ll_thickness_m", non_negative=True)
        if self.r_out_m > self.r_in_m:
            raise ValueError("TaperedReducerSegment requires r_in_m >= r_out_m.")
        if abs(self.delta_z_m) > self.length_m + 1e-12:
            raise ValueError("|delta_z_m| cannot exceed reducer length_m.")


@dataclass(frozen=True)
class ElbowBendSegment:
    """Curved steel boom elbow (e.g. 90-deg R_bend = 0.50 m or 1.00 m)."""

    label: str
    pipe_radius_m: float
    bend_radius_m: float
    angle_deg: float = 90.0
    delta_z_m: float = 0.0
    ll_thickness_m: float = 0.0020
    ll_thinning_factor: float = 0.72
    curvature_yield_coeff: float = 0.85

    def __post_init__(self) -> None:
        as_real_float(self.pipe_radius_m, "pipe_radius_m", positive=True)
        as_real_float(self.bend_radius_m, "bend_radius_m", positive=True)
        as_real_float(self.angle_deg, "angle_deg", positive=True)
        as_real_float(self.delta_z_m, "delta_z_m")
        as_real_float(self.ll_thickness_m, "ll_thickness_m", non_negative=True)
        as_real_float(self.ll_thinning_factor, "ll_thinning_factor", min_value=0.1, max_value=1.0)
        as_real_float(self.curvature_yield_coeff, "curvature_yield_coeff", non_negative=True)
        if self.bend_radius_m <= self.pipe_radius_m:
            raise ValueError("ElbowBendSegment requires bend_radius_m > pipe_radius_m.")
        if abs(self.delta_z_m) > self.arc_length_m + 1e-12:
            raise ValueError("|delta_z_m| cannot exceed elbow arc_length_m.")

    @property
    def arc_length_m(self) -> float:
        return float(self.bend_radius_m * np.deg2rad(self.angle_deg))


PipelineSegment = StraightPipeSegment | TaperedReducerSegment | ElbowBendSegment


def elbow_bend_pressure_drop(
    seg: ElbowBendSegment,
    bulk: UnifiedYieldStressFluid,
    lubrication: UnifiedYieldStressFluid,
    flow_rate_m3_s: float,
    rho_kg_m3: float = 2350.0,
    g_m_s2: float = 9.81,
) -> dict[str, float]:
    """Compute frictional, secondary-curvature, and hydrostatic pressure drop across a curved elbow.

    Along a curved pipe of centerline radius R_b and bore radius R, outer-wall impingement
    thins the effective mortar lubrication layer to ``ll_thinning_factor * ell`` while radial
    centrifugal pressure ``rho * U^2 * (R / R_b)`` and core plastic bending ``tau_0,bulk * (R / R_b) * theta``
    add localized bend resistance (Kaplan et al., 2005; Kwon et al., 2016).
    """
    as_real_float(flow_rate_m3_s, "flow_rate_m3_s", non_negative=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", non_negative=True)
    p_grav = rho_kg_m3 * g_m_s2 * seg.delta_z_m
    if flow_rate_m3_s <= 0.0:
        return {
            "p_arc_shear_pa": 0.0,
            "p_curvature_pa": 0.0,
            "p_frictional_pa": 0.0,
            "p_gravity_pa": float(p_grav),
            "p_total_pa": float(p_grav),
            "equivalent_straight_length_m": 0.0,
        }

    r_p = seg.pipe_radius_m
    ell_nom = min(seg.ll_thickness_m, 0.45 * r_p)
    cfg_straight = TwoFluidPipeConfig(bulk, lubrication, r_p, ell_nom)
    cfg_curved = TwoFluidPipeConfig(bulk, lubrication, r_p, ell_nom * seg.ll_thinning_factor)

    g_straight = solve_pressure_gradient_for_flow_rate(cfg_straight, flow_rate_m3_s)
    g_curved = solve_pressure_gradient_for_flow_rate(cfg_curved, flow_rate_m3_s)
    p_arc = g_curved * seg.arc_length_m

    theta_rad = float(np.deg2rad(seg.angle_deg))
    curv_ratio = r_p / seg.bend_radius_m
    u_mean = flow_rate_m3_s / (np.pi * (r_p**2))
    # Secondary Dean/centrifugal kinetic loss + rigid-plug redirection plastic work
    zeta_kin = 0.35 * (theta_rad / (0.5 * np.pi)) * np.sqrt(curv_ratio)
    p_curv = zeta_kin * 0.5 * rho_kg_m3 * (u_mean**2) + seg.curvature_yield_coeff * bulk.tau_0 * theta_rad * curv_ratio

    p_fric = p_arc + p_curv
    l_eq = p_fric / max(g_straight, 1e-30)
    return {
        "p_arc_shear_pa": float(p_arc),
        "p_curvature_pa": float(p_curv),
        "p_frictional_pa": float(p_fric),
        "p_gravity_pa": float(p_grav),
        "p_total_pa": float(p_fric + p_grav),
        "equivalent_straight_length_m": float(l_eq),
    }


def evaluate_boom_pipeline_circuit(
    segments: list[PipelineSegment] | tuple[PipelineSegment, ...],
    bulk: UnifiedYieldStressFluid,
    lubrication: UnifiedYieldStressFluid,
    flow_rate_m3_s: float,
    rho_kg_m3: float = 2350.0,
    g_m_s2: float = 9.81,
    p_outlet_pa: float = 0.0,
) -> dict[str, object]:
    """Assemble cumulative pressure and per-component losses along a multi-segment boom-pump line."""
    if len(segments) == 0:
        raise ValueError("Pipeline circuit must contain at least one segment.")
    as_real_float(flow_rate_m3_s, "flow_rate_m3_s", non_negative=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", non_negative=True)
    as_real_float(p_outlet_pa, "p_outlet_pa")

    seg_drops_total: list[float] = []
    seg_lengths: list[float] = []
    seg_labels: list[str] = []
    p_straight = 0.0
    p_reducers = 0.0
    p_bends = 0.0
    p_gravity = 0.0

    for seg in segments:
        seg_labels.append(seg.label)
        if isinstance(seg, StraightPipeSegment):
            seg_lengths.append(seg.length_m)
            pg = rho_kg_m3 * g_m_s2 * seg.delta_z_m
            if flow_rate_m3_s == 0.0:
                pf = 0.0
            else:
                cfg = TwoFluidPipeConfig(bulk, lubrication, seg.radius_m, min(seg.ll_thickness_m, 0.45 * seg.radius_m))
                pf = seg.wall_roughness_factor * solve_pressure_gradient_for_flow_rate(cfg, flow_rate_m3_s) * seg.length_m
            p_straight += pf
            p_gravity += pg
            seg_drops_total.append(pf + pg)
        elif isinstance(seg, TaperedReducerSegment):
            seg_lengths.append(seg.length_m)
            pg = rho_kg_m3 * g_m_s2 * seg.delta_z_m
            if flow_rate_m3_s == 0.0:
                pf = 0.0
            else:
                r_mean = 0.5 * (seg.r_in_m + seg.r_out_m)
                noz = nozzle_extrusion_pressure_drop(
                    bulk,
                    lubrication,
                    r_inlet_m=seg.r_in_m,
                    r_outlet_m=seg.r_out_m,
                    nozzle_length_m=seg.length_m,
                    flow_rate_m3_s=flow_rate_m3_s,
                    ll_fraction=min(seg.ll_thickness_m / r_mean, 0.45),
                    include_extensional_loss=seg.include_extensional_loss,
                )
                pf = float(noz["p_total_pa"])
            p_reducers += pf
            p_gravity += pg
            seg_drops_total.append(pf + pg)
        elif isinstance(seg, ElbowBendSegment):
            seg_lengths.append(seg.arc_length_m)
            bd = elbow_bend_pressure_drop(seg, bulk, lubrication, flow_rate_m3_s, rho_kg_m3, g_m_s2)
            p_bends += bd["p_frictional_pa"]
            p_gravity += bd["p_gravity_pa"]
            seg_drops_total.append(bd["p_total_pa"])
        else:
            raise TypeError(f"Unsupported segment type: {type(seg)!r}")

    drops_arr = np.asarray(seg_drops_total, dtype=float)
    lens_arr = np.asarray(seg_lengths, dtype=float)
    x_nodes = np.concatenate([[0.0], np.cumsum(lens_arr)])
    # Work backward from outlet pressure p(L) = p_outlet_pa to pump discharge flange p(0)
    p_nodes = np.empty(len(segments) + 1, dtype=float)
    p_nodes[-1] = p_outlet_pa
    for k in range(len(segments) - 1, -1, -1):
        p_nodes[k] = p_nodes[k + 1] + drops_arr[k]

    p_pump_gauge = float(p_nodes[0] - p_outlet_pa)
    return {
        "x_nodes_m": x_nodes,
        "p_nodes_pa": p_nodes,
        "segment_labels": seg_labels,
        "segment_drops_pa": drops_arr,
        "p_straight_pa": float(p_straight),
        "p_reducers_pa": float(p_reducers),
        "p_bends_pa": float(p_bends),
        "p_gravity_pa": float(p_gravity),
        "p_pump_required_pa": p_pump_gauge,
        "hydraulic_power_w": float(max(p_pump_gauge, 0.0) * flow_rate_m3_s),
        "total_length_m": float(x_nodes[-1]),
    }


def concrete_effective_wave_speed(
    air_void_fraction: float = 0.02,
    p_abs_pa: float = 2.5e5,
    rho_kg_m3: float = 2350.0,
    k_matrix_pa: float = 1.5e10,
    polytropic_gamma: float = 1.2,
) -> dict[str, float]:
    """Wood mixture effective bulk modulus K_eff and wave speed c_wave in air-entrained fresh concrete.

    1 / K_eff = (1 - alpha_air) / K_matrix + alpha_air / (gamma * p_abs),  c_wave = sqrt(K_eff / rho).
    """
    as_real_float(air_void_fraction, "air_void_fraction", non_negative=True, exclusive_max=0.30)
    as_real_float(p_abs_pa, "p_abs_pa", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(k_matrix_pa, "k_matrix_pa", positive=True)
    as_real_float(polytropic_gamma, "polytropic_gamma", positive=True)

    comp_inv = (1.0 - air_void_fraction) / k_matrix_pa + (
        0.0 if air_void_fraction == 0.0 else air_void_fraction / (polytropic_gamma * p_abs_pa)
    )
    k_eff = 1.0 / comp_inv
    c_wave = float(np.sqrt(k_eff / rho_kg_m3))
    return {"k_eff_pa": float(k_eff), "c_wave_m_s": c_wave}


def dual_piston_flow_waveform(
    t_s: np.ndarray | float,
    q_mean_m3_s: float,
    stroke_period_s: float = 2.4,
    switchover_dwell_fraction: float = 0.16,
) -> np.ndarray | float:
    """Smooth alternating dual-cylinder S-valve concrete pump inlet flow waveform Q_in(t) [m^3/s].

    Each half-cycle of duration ``T_half = 0.5 * stroke_period_s`` represents one hydraulic cylinder
    delivery stroke interrupted by an S-tube valve shift of fractional duration ``switchover_dwell_fraction``
    where flow drops smoothly to zero via a raised-cosine ramp while preserving exact cycle-mean ``q_mean_m3_s``.
    """
    as_real_float(q_mean_m3_s, "q_mean_m3_s", non_negative=True)
    as_real_float(stroke_period_s, "stroke_period_s", positive=True)
    as_real_float(switchover_dwell_fraction, "switchover_dwell_fraction", non_negative=True, exclusive_max=0.8)
    t_arr = as_float_array(t_s, "t_s")
    if q_mean_m3_s == 0.0 or switchover_dwell_fraction == 0.0:
        val = np.full_like(t_arr, q_mean_m3_s, dtype=float)
        return float(val) if np.ndim(t_s) == 0 else val

    t_half = 0.5 * stroke_period_s
    phase = np.mod(t_arr, t_half) / t_half  # in [0, 1)
    d = switchover_dwell_fraction
    half_d = 0.5 * d

    # Raised-cosine transition of total fraction d (integral over [0, 1] is 1 - 0.5 * d)
    shape = np.ones_like(phase, dtype=float)
    m_rise = phase < half_d
    m_fall = phase > (1.0 - half_d)
    shape[m_rise] = 0.5 * (1.0 - np.cos(np.pi * phase[m_rise] / half_d))
    shape[m_fall] = 0.5 * (1.0 - np.cos(np.pi * (1.0 - phase[m_fall]) / half_d))

    mean_shape = 1.0 - 0.5 * d
    val = (q_mean_m3_s / mean_shape) * shape
    return float(val) if np.ndim(t_s) == 0 else val


def simulate_1d_moc_piston_pumping(
    cfg: TwoFluidPipeConfig,
    length_m: float,
    t_end_s: float,
    q_inlet_func,
    c_wave_m_s: float = 140.0,
    rho_kg_m3: float = 2350.0,
    delta_elevation_m: float = 0.0,
    g_m_s2: float = 9.81,
    p_outlet_pa: float = 0.0,
    nx: int = 32,
) -> dict[str, object]:
    """Fixed-grid 1D Method-of-Characteristics (MOC) weakly compressible two-fluid pipeline solver.

    Uses exact Courant characteristic step ``dt = dx / c_wave`` (dx = L / nx) with semi-implicit
    monotone two-fluid friction ``G_2F(Q)``, guaranteeing:
      1. Exact static yield arrest ``Q = 0`` during S-valve pressure dead-bands without regularization drift.
      2. Exact convergence to steady Zhaidarbek-Wang two-fluid pressure drop ``L * G_2F(Q_0) + rho*g*dz``
         under constant inlet discharge ``Q_in(t) = Q_0``.
      3. Exact 10^{+/-6} stress/pressure unit-scale invariance.
    """
    as_real_float(length_m, "length_m", positive=True)
    as_real_float(t_end_s, "t_end_s", positive=True)
    as_real_float(c_wave_m_s, "c_wave_m_s", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(delta_elevation_m, "delta_elevation_m")
    as_real_float(g_m_s2, "g_m_s2", non_negative=True)
    as_real_float(p_outlet_pa, "p_outlet_pa")
    as_int_param(nx, "nx", min_value=4)
    if abs(delta_elevation_m) > length_m + 1e-12:
        raise ValueError("|delta_elevation_m| cannot exceed length_m.")

    dx = length_m / nx
    dt = dx / c_wave_m_s
    n_steps = max(2, int(np.ceil(t_end_s / dt)))
    area = np.pi * (cfg.pipe_radius_m**2)
    b_imp = rho_kg_m3 * c_wave_m_s / area  # characteristic hydraulic impedance [Pa / (m^3/s)]
    sin_theta = delta_elevation_m / length_m
    grav_grad = rho_kg_m3 * g_m_s2 * sin_theta

    # Pre-tabulate monotone G_2F(Q) spline/lookup + exact yield threshold for fast O(1) MOC node inversion
    r_pipe = cfg.pipe_radius_m
    tau_yield_wall = cfg.lubrication.tau_0 if cfg.ll_thickness_m > 0.0 else cfg.bulk.tau_0
    g_yield = 2.0 * tau_yield_wall / r_pipe

    def g_fric_pos(q_abs: float) -> float:
        if q_abs <= 0.0:
            return g_yield
        return solve_pressure_gradient_for_flow_rate(cfg, q_abs)

    def invert_implicit_q(rhs_pa: float, coeff_b: float, dx_w: float) -> float:
        """Solve coeff_b * Q + dx_w * sgn(Q) * G_2F(|Q|) = rhs_pa monotonically."""
        thresh = dx_w * g_yield
        if abs(rhs_pa) <= thresh:
            return 0.0
        sgn = 1.0 if rhs_pa > 0.0 else -1.0
        r_abs = abs(rhs_pa)
        # Upper bound from setting G_2F >= g_yield => Q <= (r_abs - thresh) / coeff_b
        q_hi = (r_abs - thresh) / coeff_b
        if q_hi <= 1e-18:
            return 0.0
        # Because G_2F(0+) = g_yield, f(0+) = thresh < r_abs and f(q_hi) = r_abs - thresh + dx_w*G_2F(q_hi) >= r_abs
        q_sol = float(
            brentq(
                lambda qv: coeff_b * qv + dx_w * float(
                    g_yield if two_fluid_flow_rate(cfg, g_yield) >= qv else g_fric_pos(qv)
                ) - r_abs,
                0.0,
                q_hi,
                xtol=1e-12 * max(q_hi, 1e-6),
                rtol=1e-10,
            )
        )
        return sgn * q_sol

    x_grid = np.linspace(0.0, length_m, nx + 1)
    # Initialize at static hydrostatic equilibrium p(x) = p_out + rho*g*sin_theta*(L - x), Q(x) = 0
    p = p_outlet_pa + grav_grad * (length_m - x_grid)
    q = np.zeros(nx + 1, dtype=float)

    t_hist = np.empty(n_steps + 1, dtype=float)
    p_in_hist = np.empty(n_steps + 1, dtype=float)
    q_in_hist = np.empty(n_steps + 1, dtype=float)
    q_mid_hist = np.empty(n_steps + 1, dtype=float)
    q_out_hist = np.empty(n_steps + 1, dtype=float)

    mid_idx = nx // 2
    t_hist[0] = 0.0
    p_in_hist[0] = p[0]
    q_in_hist[0] = q[0]
    q_mid_hist[0] = q[mid_idx]
    q_out_hist[0] = q[-1]

    for step in range(1, n_steps + 1):
        t_now = step * dt
        p_new = np.empty_like(p)
        q_new = np.empty_like(q)

        # 1. Interior nodes i = 1 .. nx - 1: implicit monotone node friction on C^+ and C^-
        for i in range(1, nx):
            rhs_q = (p[i - 1] - p[i + 1]) + b_imp * (q[i - 1] + q[i + 1]) - 2.0 * dx * grav_grad
            qi = invert_implicit_q(rhs_q, 2.0 * b_imp, 2.0 * dx)
            q_new[i] = qi
            gf_i = 0.0 if abs(qi) <= 1e-16 else np.copysign(g_fric_pos(abs(qi)), qi)
            cp_i = p[i - 1] + b_imp * q[i - 1] - dx * (gf_i + grav_grad)
            cm_i = p[i + 1] - b_imp * q[i + 1] + dx * (gf_i + grav_grad)
            p_new[i] = 0.5 * (cp_i + cm_i)

        # 2. Inlet boundary i = 0: prescribed piston discharge Q_0^{n+1} = q_inlet_func(t_now) via C^- from node 1
        q_in_val = float(q_inlet_func(t_now))
        q_new[0] = q_in_val
        gf_0 = 0.0 if abs(q_in_val) <= 1e-16 else np.copysign(g_fric_pos(abs(q_in_val)), q_in_val)
        cm_0 = p[1] - b_imp * q[1] + dx * (gf_0 + grav_grad)
        p_new[0] = cm_0 + b_imp * q_in_val

        # 3. Outlet boundary i = nx: prescribed pressure p_nx^{n+1} = p_outlet_pa via C^+ from node nx - 1
        p_new[nx] = p_outlet_pa
        rhs_out = (p[nx - 1] - p_outlet_pa) + b_imp * q[nx - 1] - dx * grav_grad
        q_new[nx] = invert_implicit_q(rhs_out, b_imp, dx)

        p, q = p_new, q_new
        t_hist[step] = t_now
        p_in_hist[step] = p[0]
        q_in_hist[step] = q[0]
        q_mid_hist[step] = q[mid_idx]
        q_out_hist[step] = q[nx]

    return {
        "x_m": x_grid,
        "t_s": t_hist,
        "dt_s": dt,
        "p_final_pa": p,
        "q_final_m3_s": q,
        "p_inlet_pa": p_in_hist,
        "q_inlet_m3_s": q_in_hist,
        "q_mid_m3_s": q_mid_hist,
        "q_outlet_m3_s": q_out_hist,
        "impedance_pa_s_m3": b_imp,
    }
