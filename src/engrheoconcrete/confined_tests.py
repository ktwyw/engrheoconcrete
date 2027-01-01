"""Chapter 09: Confined V-funnel efflux and rebar-obstructed L-box passing ability.

Implements:
    - Quasi-steady converging-channel viscoplastic efflux solver for the EN 12350-9
      V-funnel, coupling driving gravity head with kinetic Bernoulli exit loss and
      local viscoplastic wall-shear resistance evaluated via the equivalent circular
      radius ``r_hyd = D_h / 2 = 2 * A / P = W * B / (W + B)``.
    - 1D viscoplastic shallow-layer L-box passing-ability PDE solver incorporating a
      grid-invariant 1D localized porous-rebar screen drag proxy motivated by
      Vasilic, Meng, Kuhne & Roussel (2011, CCR 41, 496-503) to predict the
      leveling passing ratio ``H_2 / H_1``.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from ._validation import as_int_param, as_real_float
from .constitutive import UnifiedYieldStressFluid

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

    def __post_init__(self) -> None:
        as_real_float(self.top_width_m, "top_width_m", positive=True)
        as_real_float(self.neck_width_m, "neck_width_m", positive=True)
        as_real_float(self.thickness_m, "thickness_m", positive=True)
        as_real_float(self.taper_height_m, "taper_height_m", positive=True)
        as_real_float(self.chute_height_m, "chute_height_m", non_negative=True)
        if self.top_width_m < self.neck_width_m:
            raise ValueError("Require top_width_m >= neck_width_m.")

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
    plus integrated viscoplastic wall-shear pressure drop ``int_0^{z_top} (2 * tau_w(Q, z) / r_hyd(z)) dz``,
    where ``r_hyd(z) = D_h / 2 = 2 * A / P = W(z) * B / (W(z) + B)`` is the equivalent circular
    hydraulic radius. When ``tau_0`` exceeds the static yield arch threshold, the funnel blocks.
    """
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    as_real_float(discharge_loss_k, "discharge_loss_k", non_negative=True)
    as_int_param(n_z_steps, "n_z_steps", min_value=5)

    vf = VFunnelGeometry() if geom is None else geom
    a_out = float(vf.area_at_z(0.0))
    is_inviscid = fluid.mu_p == 0.0 and fluid.k_cons == 0.0 and fluid.tau_0 == 0.0
    if not is_inviscid and fluid.mu_p == 0.0 and fluid.k_cons == 0.0:
        raise ValueError("Nonzero yield-stress fluid requires nonzero viscous resistance (mu_p or k_cons).")

    ceil_gd = fluid.monotonicity_ceiling_gdot
    dtau_ceil = float("inf")
    if np.isfinite(ceil_gd):
        if ceil_gd <= 0.0:
            raise ValueError("Constitutive law has zero monotonicity ceiling.")
        dtau_ceil = float(fluid.shear_stress(ceil_gd)) - fluid.tau_0

    # Pre-tabulate monotone scale-invariant log-space inverse of Phi(tau_w) = Q / (A * r_hyd)
    if not is_inviscid:
        p_max_head = rho_kg_m3 * g_m_s2 * vf.total_height_m
        r_hyd_min = (vf.neck_width_m * vf.thickness_m) / (vf.neck_width_m + vf.thickness_m)
        dtau_hi = min(10.0 * p_max_head, dtau_ceil)
        q_torr_max = a_out * np.sqrt(2.0 * p_max_head / (max(discharge_loss_k, 1e-6) * rho_kg_m3))
        phi_need = 4.0 * q_torr_max / (a_out * r_hyd_min)
        while float(_phi_pipe_scaled_rate(fluid, fluid.tau_0 + dtau_hi)) < phi_need:
            if np.isfinite(dtau_ceil):
                dtau_hi = dtau_ceil
                break
            dtau_hi *= 4.0
        dtau_lo = 1e-11 * dtau_hi
        dtau_tab = np.geomspace(dtau_lo, dtau_hi, 160)
        phi_tab = np.asarray(_phi_pipe_scaled_rate(fluid, fluid.tau_0 + dtau_tab), dtype=float)
        log_phi_tab = np.log(np.maximum(phi_tab, 1e-300))
        log_dtau_tab = np.log(dtau_tab)
        dt_floor = 1e-14 * dtau_hi

        def invert_tau_w_vec(phi_target: np.ndarray) -> np.ndarray:
            if np.isfinite(dtau_ceil) and np.any(phi_target > phi_tab[-1]):
                raise ValueError("V-funnel shear rate exceeds constitutive monotonicity ceiling.")
            dt_guess = np.exp(np.interp(np.log(np.maximum(phi_target, 1e-300)), log_phi_tab, log_dtau_tab))
            tw = fluid.tau_0 + dt_guess
            # Two vectorized scale-invariant secant-finite-difference polish steps
            for _ in range(2):
                f0 = np.asarray(_phi_pipe_scaled_rate(fluid, tw), dtype=float) - phi_target
                eps = np.maximum(1e-6 * (tw - fluid.tau_0), 1e-10 * dtau_hi)
                if np.isfinite(dtau_ceil):
                    eps = np.minimum(eps, np.maximum(0.5 * (fluid.tau_0 + dtau_ceil - tw), dt_floor))
                f1 = np.asarray(_phi_pipe_scaled_rate(fluid, tw + eps), dtype=float) - phi_target
                df = (f1 - f0) / np.maximum(eps, 1e-300)
                step = np.where(df > 0.0, f0 / np.where(df > 0.0, df, 1.0), 0.0)
                tw = np.maximum(fluid.tau_0 + dt_floor, tw - step)
                if np.isfinite(dtau_ceil):
                    tw = np.minimum(tw, fluid.tau_0 + dtau_ceil)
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
        if p_avail <= p_yield_min:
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
        if not is_inviscid and np.isfinite(dtau_ceil):
            q_ceil = float(np.min(a_quad * r_hyd_quad * phi_tab[-1]))
            if p_loss(q_ceil) < p_avail:
                raise ValueError("V-funnel driving head exceeds constitutive monotonicity ceiling.")
            q_hi = min(q_torr, q_ceil)
            while p_loss(q_hi) < p_avail:
                q_hi = min(q_hi + 0.5 * (q_ceil - q_hi), q_ceil)
                if q_ceil - q_hi <= 1e-15 * q_ceil:
                    q_hi = q_ceil
                    break
        else:
            q_hi = q_torr
            while p_loss(q_hi) < p_avail:
                q_hi *= 2.0

        q_levels[idx] = float(
            brentq(
                lambda qv: (p_loss(qv) - p_avail) / p_avail,
                0.0,
                q_hi,
                xtol=1e-11 * max(q_hi, 1e-300),
                rtol=1e-10,
            )
        )

    if blocked:
        return {"blocked": True, "efflux_time_s": float("inf"), "z_top_m": z_levels, "q_m3_s": q_levels}

    areas = np.asarray(vf.area_at_z(z_levels), dtype=float)
    dt_dz = areas / np.maximum(q_levels, 1e-300)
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
    max_steps: int = 300_000,
) -> dict[str, object]:
    """1D viscoplastic shallow-layer L-box passing-ability solver with localized porous rebar drag proxy.

    Models the EN 12350-10 L-box (0.15 m vertical reservoir + 0.70 m horizontal trough,
    total domain 0.85 m) with ``n_rebars`` vertical bars at ``x = gate_x_m`` represented via
    a 1D localized porous-screen yield and viscous drag proxy motivated by Vasilic et al. (2011).
    """
    if nx < 24 or n_rebars < 0:
        raise ValueError("Require nx >= 24 and n_rebars >= 0.")
    if tau_0_pa < 0.0 or mu_p_pa_s <= 0.0 or rho_kg_m3 <= 0.0 or g_m_s2 <= 0.0:
        raise ValueError("Require tau_0_pa >= 0 and positive mu_p_pa_s, rho_kg_m3, and g_m_s2.")

    x_edges = np.linspace(0.0, box_length_m, nx + 1)
    dx = float(x_edges[1] - x_edges[0])
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])
    x_faces = x_edges[1:-1]

    # Initial concrete column inside reservoir [0, gate_x_m]
    h = np.where(x_centers <= gate_x_m, initial_head_m, 0.0)
    area_init = float(np.sum(h) * dx)

    # Clear spacing between rebars and grid-invariant 1D localized porous-screen drag proxy
    s_clear = (box_width_m - n_rebars * rebar_diam_m) / (n_rebars + 1)
    if s_clear <= 0.0:
        raise ValueError("Rebars completely block box_width_m.")
    screen_half_w = max(2.0 * rebar_diam_m, 1.2 * dx)
    gate_mask = np.abs(x_faces - gate_x_m) <= screen_half_w
    w_eff_m = max(float(np.sum(gate_mask)) * dx, dx)
    # Porous yield body force f_y [Pa/m] normalized over discrete active screen width w_eff_m:
    # Total screen yield head drop Delta_p_bar = 9.5 * n_rebars * tau_0 * (d_bar / s_clear)
    f_bar_yield_pa_m = (
        (9.5 * n_rebars * tau_0_pa * (rebar_diam_m / s_clear)) / w_eff_m if n_rebars > 0 else 0.0
    )
    rebar_visc_boost = 1.0 + (4.0 * n_rebars * (rebar_diam_m**2) / (s_clear**2) if n_rebars > 0 else 0.0)

    t_cur = 0.0
    for _ in range(max_steps):
        if t_cur >= t_end_s:
            break
        slope_face = -(h[1:] - h[:-1]) / dx
        h_upw = np.where(slope_face >= 0.0, h[:-1], h[1:])
        s_abs = np.abs(slope_face)
        h_peak = max(float(np.max(h)), 1e-12)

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
            zy_max = float(np.max(zy))
        else:
            zy_max = 0.0

        if (tau_0_pa > 0.0 and zy_max <= 1e-6 * h_peak) or not np.any(act):
            t_cur = t_end_s
            break

        d_max = float(np.max((rho_kg_m3 * g_m_s2 / me) * zy * (ha**2 - ha * zy + (zy**2) / 3.0)))
        dt = min(0.42 * (dx**2) / max(d_max, 1e-300), t_end_s - t_cur)

        # Reflecting end walls at x = 0 and x = box_length_m (zero boundary flux)
        flux = np.zeros(nx + 1, dtype=float)
        flux[1:-1] = q_face
        h = np.maximum(h - (dt / dx) * (flux[1:] - flux[:-1]), 0.0)
        t_cur += dt

    if t_cur < t_end_s - 1e-9:
        raise RuntimeError(
            f"L-box lubrication PDE reached max_steps={max_steps} at t={t_cur:.4f}s < {t_end_s}s."
        )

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
