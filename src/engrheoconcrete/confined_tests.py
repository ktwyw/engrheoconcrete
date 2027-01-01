"""Chapter 09: Confined efflux (Marsh cone, V-funnel) and rebar-obstructed L-box passing ability.

Implements:
    - Unsteady converging-channel / conical-hopper viscoplastic efflux solver for the
      EN 12350-9 V-funnel and axisymmetric Marsh cone, coupling driving gravity head
      with inertial Bernoulli exit loss and local viscoplastic wall-shear resistance.
    - 1D viscoplastic shallow-layer L-box passing-ability PDE solver incorporating
      Vasilic, Meng, Kuhne & Roussel (2011, CCR 41, 496-503) reinforcing-bar porous
      drag across the rebar gate to predict blocking ratio H_2 / H_1.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from .constitutive import UnifiedYieldStressFluid
from .spreading import viscoplastic_lubrication_flux

_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)
_GL01_X = 0.5 * (_GL_X + 1.0)
_GL01_W = 0.5 * _GL_W


@dataclass(frozen=True)
class VFunnelGeometry:
    """EN 12350-9 planar-wedge V-funnel with rectangular lower outlet chute."""

    top_width_m: float = 0.515
    neck_width_m: float = 0.065
    thickness_m: float = 0.075
    taper_height_m: float = 0.450
    chute_height_m: float = 0.150

    @property
    def total_height_m(self) -> float:
        return self.taper_height_m + self.chute_height_m

    def width_at_z(self, z_from_bottom_m: np.ndarray | float) -> np.ndarray | float:
        z = np.asarray(z_from_bottom_m, dtype=float)
        w = np.where(
            z <= self.chute_height_m,
            self.neck_width_m,
            self.neck_width_m + (self.top_width_m - self.neck_width_m) * ((z - self.chute_height_m) / self.taper_height_m),
        )
        return float(w) if np.ndim(z_from_bottom_m) == 0 else w

    def area_at_z(self, z_from_bottom_m: np.ndarray | float) -> np.ndarray | float:
        return self.thickness_m * self.width_at_z(z_from_bottom_m)


def _phi_pipe_scaled_rate(fluid: UnifiedYieldStressFluid, tau_w: np.ndarray | float) -> np.ndarray | float:
    """Exact Weissenberg-Rabinowitsch / Tozzi-Hartt scaled pipe discharge Phi(tau_w) = Q_pipe / (pi * R^3) [1/s]."""
    tw_arr = np.asarray(tau_w, dtype=float)
    scalar = np.ndim(tau_w) == 0
    tw_1d = np.atleast_1d(tw_arr)
    out = np.zeros_like(tw_1d, dtype=float)
    act = tw_1d > fluid.tau_0
    if not np.any(act):
        return 0.0 if scalar else out.reshape(tw_arr.shape)

    tw_a = tw_1d[act]
    gd_w = np.asarray(fluid.shear_rate(tw_a), dtype=float)
    # Quadrature nodes shape: (n_active, 24)
    gd_grid = gd_w[:, None] * _GL01_X[None, :]
    f_grid = np.abs(np.asarray(fluid.shear_stress(gd_grid), dtype=float))
    int_norm = np.sum(_GL01_W[None, :] * ((f_grid / tw_a[:, None]) ** 3), axis=1)
    out[act] = (gd_w / 3.0) * (1.0 - int_norm)
    res = out.reshape(tw_arr.shape)
    return float(res) if scalar else res


def _rectangular_duct_pressure_gradient(
    fluid: UnifiedYieldStressFluid,
    width_m: float,
    thickness_m: float,
    q_m3_s: float,
) -> float:
    """Hydraulic-radius viscoplastic pressure gradient G [Pa/m] in a rectangular section (width x thickness)."""
    if q_m3_s <= 0.0:
        return 0.0
    area = width_m * thickness_m
    perim = 2.0 * (width_m + thickness_m)
    r_hyd = 2.0 * area / perim
    target_phi = q_m3_s / (area * r_hyd)

    tw_low = fluid.tau_0
    tw_high = max(tw_low * 2.0 + 1.0, 50.0)
    while float(_phi_pipe_scaled_rate(fluid, tw_high)) < target_phi:
        tw_high *= 2.5
    tw_sol = float(brentq(lambda tw: float(_phi_pipe_scaled_rate(fluid, tw)) - target_phi, tw_low, tw_high, xtol=1e-10, rtol=1e-10))
    return float(2.0 * tw_sol / r_hyd)


def simulate_vfunnel_efflux(
    fluid: UnifiedYieldStressFluid,
    rho_kg_m3: float = 2350.0,
    geom: VFunnelGeometry | None = None,
    g_m_s2: float = 9.81,
    discharge_loss_k: float = 1.25,
    n_z_steps: int = 80,
) -> dict[str, np.ndarray | float | bool]:
    """Simulate EN 12350-9 V-funnel emptying time T_V [s] via quasi-steady energy-dissipation balance.

    At instantaneous fill elevation ``z_top in (0, H_tot]``, driving hydrostatic pressure
    ``rho * g * z_top`` balances kinetic exit loss ``0.5 * discharge_loss_k * rho * (Q / A_out)^2``
    plus integrated viscoplastic wall-shear pressure drop ``int_0^{z_top} G(Q, z) dz``.
    When ``tau_0`` exceeds the static yield arch threshold, the funnel blocks before emptying.
    """
    vf = VFunnelGeometry() if geom is None else geom
    a_out = float(vf.area_at_z(0.0))
    is_inviscid = (fluid.mu_p == 0.0 and fluid.k_cons == 0.0 and fluid.tau_0 == 0.0)

    # Pre-tabulate monotone log-space inverse of Phi(tau_w) = Q / (A * R_h) once for vectorized quadrature
    if not is_inviscid:
        p_max_head = rho_kg_m3 * g_m_s2 * vf.total_height_m
        r_hyd_min = (vf.neck_width_m * vf.thickness_m) / (vf.neck_width_m + vf.thickness_m)
        dtau_hi = max(10.0 * p_max_head * r_hyd_min, 5000.0)
        q_torr_max = a_out * np.sqrt(2.0 * p_max_head / (max(discharge_loss_k, 1e-6) * rho_kg_m3))
        phi_need = 4.0 * q_torr_max / (a_out * r_hyd_min)
        while float(_phi_pipe_scaled_rate(fluid, fluid.tau_0 + dtau_hi)) < phi_need:
            dtau_hi *= 4.0
        dtau_tab = np.geomspace(1e-7, dtau_hi, 140)
        phi_tab = np.asarray(_phi_pipe_scaled_rate(fluid, fluid.tau_0 + dtau_tab), dtype=float)
        log_phi_tab = np.log(np.maximum(phi_tab, 1e-300))
        log_dtau_tab = np.log(dtau_tab)

        def invert_tau_w_vec(phi_target: np.ndarray) -> np.ndarray:
            dt_guess = np.exp(np.interp(np.log(np.maximum(phi_target, 1e-300)), log_phi_tab, log_dtau_tab))
            tw = fluid.tau_0 + dt_guess
            # Two vectorized secant-finite-difference polish steps to machine accuracy
            for _ in range(2):
                f0 = np.asarray(_phi_pipe_scaled_rate(fluid, tw), dtype=float) - phi_target
                eps = np.maximum(1e-6 * (tw - fluid.tau_0), 1e-9)
                f1 = np.asarray(_phi_pipe_scaled_rate(fluid, tw + eps), dtype=float) - phi_target
                df = np.maximum((f1 - f0) / eps, 1e-18)
                tw = np.maximum(fluid.tau_0 + 1e-11, tw - f0 / df)
            return tw

    z_levels = np.linspace(vf.total_height_m, 0.02 * vf.total_height_m, n_z_steps)
    q_levels = np.zeros_like(z_levels)
    blocked = False

    for idx, z_top in enumerate(z_levels):
        p_avail = rho_kg_m3 * g_m_s2 * float(z_top)
        z_quad = float(z_top) * _GL01_X
        w_quad = np.asarray(vf.width_at_z(z_quad), dtype=float)
        a_quad = vf.thickness_m * w_quad
        r_hyd_quad = (w_quad * vf.thickness_m) / (w_quad + vf.thickness_m)

        p_yield_min = float(z_top) * float(np.sum(_GL01_W * (2.0 * fluid.tau_0 / r_hyd_quad)))
        if p_avail <= p_yield_min * 1.001:
            blocked = True
            q_levels[idx:] = 0.0
            break

        def p_loss(qv: float) -> float:
            if qv <= 0.0:
                return p_yield_min if not is_inviscid else 0.0
            p_kin = 0.5 * discharge_loss_k * rho_kg_m3 * ((qv / a_out) ** 2)
            if is_inviscid:
                return p_kin
            tw_nodes = invert_tau_w_vec(qv / (a_quad * r_hyd_quad))
            g_nodes = 2.0 * tw_nodes / r_hyd_quad
            p_visc = float(z_top) * float(np.sum(_GL01_W * g_nodes))
            return p_kin + p_visc

        q_torr = a_out * np.sqrt(2.0 * p_avail / (max(discharge_loss_k, 1e-6) * rho_kg_m3))
        q_hi = max(q_torr, 1e-5)
        while p_loss(q_hi) < p_avail:
            q_hi *= 2.0
        q_levels[idx] = float(brentq(lambda qv: p_loss(qv) - p_avail, 0.0, q_hi, xtol=1e-9, rtol=1e-8))

    if blocked:
        return {"blocked": True, "efflux_time_s": float("inf"), "z_top_m": z_levels, "q_m3_s": q_levels}

    areas = np.asarray(vf.area_at_z(z_levels), dtype=float)
    dt_dz = areas / np.maximum(q_levels, 1e-12)
    t_cum = np.zeros_like(z_levels)
    for i in range(1, len(z_levels)):
        dz = float(z_levels[i - 1] - z_levels[i])
        t_cum[i] = t_cum[i - 1] + 0.5 * dz * (dt_dz[i - 1] + dt_dz[i])

    return {
        "blocked": False,
        "efflux_time_s": float(t_cum[-1]),
        "z_top_m": z_levels,
        "t_s": t_cum,
        "q_m3_s": q_levels,
    }


def simulate_lbox_rebar_passing_pde(
    tau_0_pa: float,
    mu_p_pa_s: float,
    rho_kg_m3: float = 2350.0,
    n_rebars: int = 3,
    rebar_diam_m: float = 0.012,
    box_width_m: float = 0.20,
    box_length_m: float = 0.85,
    gate_x_m: float = 0.15,
    initial_head_m: float = 0.60,
    nx: int = 96,
    t_end_s: float = 9.0,
    g_m_s2: float = 9.81,
) -> dict[str, object]:
    """1D viscoplastic shallow-layer L-box passing-ability solver with Vasilic-Roussel porous rebar drag.

    Models the EN 12350-10 L-box (0.15 m vertical reservoir + 0.70 m horizontal trough,
    total domain 0.85 m) with ``n_rebars`` vertical bars at ``x = gate_x_m`` creating a
    localized yield + Darcy-Forchheimer drag threshold across the rebar screen.
    """
    if nx < 24 or n_rebars < 0:
        raise ValueError("Require nx >= 24 and n_rebars >= 0.")

    x_edges = np.linspace(0.0, box_length_m, nx + 1)
    dx = float(x_edges[1] - x_edges[0])
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    x_faces = x_edges[1:-1]

    # Initial concrete column inside reservoir [0, gate_x_m]
    h = np.where(x_centers <= gate_x_m, initial_head_m, 0.0)
    area_init = float(np.sum(h) * dx)

    # Clear spacing between rebars and grid-independent Vasilic et al. (2011) porous screen drag
    s_clear = (box_width_m - n_rebars * rebar_diam_m) / (n_rebars + 1)
    if s_clear <= 0.0:
        raise ValueError("Rebars completely block box_width_m.")
    screen_half_w = max(2.0 * rebar_diam_m, 1.2 * dx)
    gate_mask = np.abs(x_faces - gate_x_m) <= screen_half_w
    # Porous yield body force f_y [Pa/m] distributed over screen thickness 2*screen_half_w:
    # Total screen head drop Delta_p_bar ~ 3.5 * n_rebars * tau_0 * (d_bar / s_clear)
    f_bar_yield_pa_m = (
        (9.5 * n_rebars * tau_0_pa * (rebar_diam_m / s_clear)) / (2.0 * screen_half_w) if n_rebars > 0 else 0.0
    )
    rebar_visc_boost = 1.0 + (4.0 * n_rebars * (rebar_diam_m**2) / (s_clear**2) if n_rebars > 0 else 0.0)

    t_cur = 0.0
    for _ in range(90_000):
        if t_cur >= t_end_s:
            break
        slope_face = -(h[1:] - h[:-1]) / dx
        h_upw = np.where(slope_face >= 0.0, h[:-1], h[1:])
        s_abs = np.abs(slope_face)

        # Effective wall + porous-bar yield resistance [Pa]: tau_0*(1 + 2*h/W) + h * f_bar_yield_pa_m
        tau_eff = tau_0_pa * (1.0 + 2.0 * h_upw / box_width_m) + np.where(gate_mask, h_upw * f_bar_yield_pa_m, 0.0)
        mu_eff = mu_p_pa_s * np.where(gate_mask, rebar_visc_boost, 1.0)

        tau_base = rho_kg_m3 * g_m_s2 * h_upw * s_abs
        q_face = np.zeros_like(h_upw)
        act = (h_upw > 1e-12) & (s_abs > 1e-14) & (tau_base > tau_eff)
        if np.any(act):
            ha, sa, te, me = h_upw[act], s_abs[act], tau_eff[act], mu_eff[act]
            zy = np.maximum(ha - te / (rho_kg_m3 * g_m_s2 * sa), 0.0)
            q_face[act] = np.sign(slope_face[act]) * (rho_kg_m3 * g_m_s2 * sa / (2.0 * me)) * (zy**2) * (ha - zy / 3.0)

        max_q = float(np.max(np.abs(q_face)))
        if t_cur > 0.0 and (max_q / max(float(np.max(h)), 1e-8)) <= 5e-6:
            break
        d_eff = float(np.max(np.abs(q_face) / np.maximum(np.abs(slope_face), 1e-4)))
        dt = min(0.20 * (dx**2) / max(d_eff, 1e-10), t_end_s - t_cur, 0.015)

        # Reflecting end walls at x = 0 and x = box_length_m (zero boundary flux)
        flux = np.zeros(nx + 1, dtype=float)
        flux[1:-1] = q_face
        h = np.maximum(h - (dt / dx) * (flux[1:] - flux[:-1]), 0.0)
        t_cur += dt

    # Standard L-box blocking ratio PA = H_2 / H_1 (downstream end vs just past gate)
    idx_h1 = int(np.argmin(np.abs(x_centers - (gate_x_m + 0.05))))
    idx_h2 = int(np.argmin(np.abs(x_centers - (box_length_m - 0.04))))
    h1 = float(h[idx_h1])
    h2 = float(h[idx_h2])
    area_final = float(np.sum(h) * dx)
    return {
        "x_m": x_centers,
        "h_m": h,
        "h1_m": h1,
        "h2_m": h2,
        "passing_ratio_h2_h1": float(h2 / h1) if h1 > 1e-6 else 0.0,
        "area_rel_error": abs(area_final - area_init) / area_init,
    }
