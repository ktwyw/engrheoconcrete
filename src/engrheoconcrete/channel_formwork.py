"""Chapter 08: Planar dam-break, the LCPC channel box, and thixotropic formwork pressure.

Implements:
    - Exact analytical free-surface arrest profile and spread-length relation for the
      rectangular LCPC channel box including side-wall yield drag (Roussel, 2007,
      Mater. Struct. 40, 889-896; Roussel et al., 2016 CCR multi-solver benchmark).
    - Conservative 1D planar viscoplastic lubrication dam-break PDE solver converging
      to the analytical channel arrest profile as t -> inf.
    - Ovarlez & Roussel (2006) / Perrot et al. (2015) thixotropic lateral formwork
      pressure model recovering exact hydrostatic pressure as A_thix, tau_0 -> 0.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq

from ._validation import as_float_array, as_int_param, as_real_float
from .spreading import viscoplastic_lubrication_flux


def lcpc_box_analytical_profile(
    tau_0_pa: float,
    volume_m3: float = 0.006,
    width_m: float = 0.20,
    rho_kg_m3: float = 2350.0,
    g_m_s2: float = 9.81,
    include_sidewalls: bool = True,
    n_pts: int = 200,
) -> dict[str, np.ndarray | float]:
    """Exact static arrest profile x(h) and spread length L_inf in a rectangular channel (Roussel, 2007).

    Integrates ``-rho * g * W * h * dh/dx = tau_0 * (W + 2*h)`` (or ``tau_0 * W`` when
    ``include_sidewalls=False``) subject to total volume ``W * int_0^{L_inf} h(x) dx = volume_m3``.
    """
    as_real_float(tau_0_pa, "tau_0_pa", positive=True)
    as_real_float(volume_m3, "volume_m3", positive=True)
    as_real_float(width_m, "width_m", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    as_int_param(n_pts, "n_pts", min_value=2)

    area_target = volume_m3 / width_m
    if not include_sidewalls:
        # Pure 2D wide-channel exact closed-form: A = (2/3) * sqrt(2*tau_0/(rho*g)) * L^(3/2)
        l_inf = float(((9.0 * rho_kg_m3 * g_m_s2 * (area_target**2)) / (8.0 * tau_0_pa)) ** (1.0 / 3.0))
        x_grid = np.linspace(0.0, l_inf, n_pts)
        h_grid = np.sqrt(2.0 * tau_0_pa * np.maximum(l_inf - x_grid, 0.0) / (rho_kg_m3 * g_m_s2))
        return {"x_m": x_grid, "h_m": h_grid, "l_spread_m": l_inf, "h_back_m": float(h_grid[0])}

    # With side-wall shear drag: -dx/dh = (rho * g * W / tau_0) * h / (W + 2*h)
    # Volume integral A(h_0) = int_0^{h_0} h * (-dx/dh) dh = (rho*g*W / tau_0) * int_0^{h_0} h^2 / (W + 2*h) dh
    # Exact antiderivative of h^2 / (W + 2*h): u = W + 2*h => (1/16)*(u^2 - 4*W*u + 2*W^2*ln(u))
    pref = rho_kg_m3 * g_m_s2 * width_m / tau_0_pa

    def area_for_h0(h0: float) -> float:
        u0 = width_m + 2.0 * h0
        uw = width_m
        integral_h2 = ((u0**2 - uw**2) - 4.0 * uw * (u0 - uw) + 2.0 * (uw**2) * np.log(u0 / uw)) / 16.0
        return float(pref * integral_h2)

    h_hi = max(np.sqrt(3.0 * area_target), 0.05)
    while area_for_h0(h_hi) < area_target:
        h_hi *= 2.0
    h_back = float(brentq(lambda hv: area_for_h0(hv) - area_target, 0.0, h_hi, xtol=1e-14, rtol=1e-14))

    # Integrate -dx/dh = pref * h / (W + 2*h) => l(h) = pref * [h/2 - (W/4)*ln(1 + 2*h/W)]
    def dist_from_nose(hv: np.ndarray | float) -> np.ndarray | float:
        ha = np.asarray(hv, dtype=float)
        val = pref * (0.5 * ha - 0.25 * width_m * np.log(1.0 + 2.0 * ha / width_m))
        return float(val) if np.ndim(hv) == 0 else val

    l_inf = float(dist_from_nose(h_back))
    h_samples = np.linspace(h_back, 0.0, n_pts)
    x_samples = l_inf - np.asarray(dist_from_nose(h_samples), dtype=float)
    return {"x_m": x_samples, "h_m": h_samples, "l_spread_m": l_inf, "h_back_m": h_back}


def simulate_planar_channel_dambreak_pde(
    volume_m3: float = 0.006,
    width_m: float = 0.20,
    x_gate_m: float = 0.15,
    tau_0_pa: float = 60.0,
    k_cons: float = 25.0,
    n_idx: float = 1.0,
    rho_kg_m3: float = 2350.0,
    g_m_s2: float = 9.81,
    include_sidewalls: bool = True,
    x_domain_m: float = 1.20,
    nx: int = 120,
    t_end_s: float = 12.0,
    max_steps: int = 300_000,
) -> dict[str, object]:
    """Conservative 1D planar viscoplastic lubrication PDE solver for channel dam-break / LCPC-Box."""
    if nx < 20 or x_domain_m <= x_gate_m:
        raise ValueError("Require nx >= 20 and x_domain_m > x_gate_m.")
    if tau_0_pa < 0.0 or k_cons <= 0.0 or n_idx <= 0.0 or rho_kg_m3 <= 0.0 or g_m_s2 <= 0.0:
        raise ValueError("Require tau_0_pa >= 0 and positive k_cons, n_idx, rho_kg_m3, and g_m_s2.")

    x_edges = np.linspace(0.0, x_domain_m, nx + 1)
    dx = float(x_edges[1] - x_edges[0])
    x_centers = 0.5 * (x_edges[:-1] + x_edges[1:])

    area_target = volume_m3 / width_m
    h = np.where(x_centers <= x_gate_m, 1.0, 0.0)
    h *= area_target / (float(np.sum(h)) * dx)

    t_cur = 0.0
    for _ in range(max_steps):
        if t_cur >= t_end_s:
            break
        slope_face = -(h[1:] - h[:-1]) / dx
        h_upw = np.where(slope_face >= 0.0, h[:-1], h[1:])
        s_abs = np.abs(slope_face)
        h_peak = max(float(np.max(h)), 1e-12)

        # Side-wall yield drag increases effective threshold tau_eff = tau_0 * (1 + 2*h_upw / W)
        tau_eff_vec = tau_0_pa * (1.0 + 2.0 * h_upw / width_m) if include_sidewalls else np.full_like(h_upw, tau_0_pa)
        tau_base = rho_kg_m3 * g_m_s2 * h_upw * s_abs
        act = (h_upw > 1e-12) & (s_abs > 1e-14) & (tau_base > tau_eff_vec)

        if include_sidewalls:
            q_face = np.zeros_like(h_upw)
            if np.any(act):
                ha, sa, te = h_upw[act], s_abs[act], tau_eff_vec[act]
                zy = np.maximum(ha - te / (rho_kg_m3 * g_m_s2 * sa), 0.0)
                pref = (n_idx / (n_idx + 1.0)) * np.power(rho_kg_m3 * g_m_s2 * sa / k_cons, 1.0 / n_idx)
                q_face[act] = np.sign(slope_face[act]) * pref * np.power(zy, (n_idx + 1.0) / n_idx) * (
                    ha - (n_idx / (2.0 * n_idx + 1.0)) * zy
                )
        else:
            q_face = viscoplastic_lubrication_flux(h_upw, slope_face, tau_0_pa, k_cons, n_idx, rho_kg_m3, g_m_s2)

        if np.any(act):
            ha, sa, te = h_upw[act], s_abs[act], tau_eff_vec[act]
            zy = np.maximum(ha - te / (rho_kg_m3 * g_m_s2 * sa), 0.0)
            zy_max = float(np.max(zy))
        else:
            zy_max = 0.0

        if (tau_0_pa > 0.0 and zy_max <= 1e-6 * h_peak) or not np.any(act):
            t_cur = t_end_s
            break

        d_poly = (
            ((ha - zy) ** 2) * (zy ** (1.0 / n_idx))
            + (2.0 / (n_idx + 1.0)) * (ha - zy) * (zy ** ((n_idx + 1.0) / n_idx))
            + (1.0 / (2.0 * n_idx + 1.0)) * (zy ** ((2.0 * n_idx + 1.0) / n_idx))
        )
        d_face = ((rho_kg_m3 * g_m_s2 / k_cons) ** (1.0 / n_idx)) * (sa ** ((1.0 - n_idx) / n_idx)) * d_poly
        d_max = float(np.max(d_face))
        dt = min(0.40 * (dx**2) / max(d_max, 1e-300), t_end_s - t_cur)

        flux = np.zeros(nx + 1, dtype=float)
        flux[1:-1] = q_face
        h = np.maximum(h - (dt / dx) * (flux[1:] - flux[:-1]), 0.0)
        t_cur += dt

    if t_cur < t_end_s - 1e-9:
        raise RuntimeError(
            f"Planar channel lubrication PDE reached max_steps={max_steps} at t={t_cur:.4f}s < {t_end_s}s."
        )

    thresh = 1.5e-4
    wet = np.nonzero(h > thresh)[0]
    if len(wet) == 0:
        l_front = 0.0
    else:
        i_last = int(wet[-1])
        if i_last >= nx - 1:
            l_front = float(x_edges[-1])
        else:
            h_hi, h_lo = float(h[i_last]), float(h[i_last + 1])
            frac = np.clip((h_hi - thresh) / max(h_hi - h_lo, 1e-15), 0.0, 1.0)
            l_front = float(x_centers[i_last] + frac * dx)
    area_final = float(np.sum(h) * dx)
    return {
        "x_m": x_centers,
        "h_m": h,
        "l_spread_m": l_front,
        "area_rel_error": abs(area_final - area_target) / area_target,
    }


def ovarlez_roussel_formwork_pressure(
    z_depth_m: np.ndarray,
    wall_thickness_m: float,
    casting_rate_m_h: float,
    a_thix_pa_s: float,
    tau_0_init_pa: float = 0.0,
    rho_kg_m3: float = 2350.0,
    g_m_s2: float = 9.81,
    wall_length_m: float | None = None,
) -> dict[str, np.ndarray]:
    """Ovarlez & Roussel (2006, Mater. Struct. 39, 269-279) thixotropic lateral formwork pressure.

    Integrates vertical Janssen equilibrium ``d(sigma_z)/dz = max(rho*g - (P/A) * tau_0(t_rest(z)), 0)``
    with ``t_rest(z) = z / V_cast`` and ``tau_0(t) = tau_0_init + A_thix * t``. Passive wall shear
    cannot exceed local concrete unit weight ``rho * g``: below the self-supporting depth ``z*``
    where ``(P/A) * tau_0(z*) == rho * g``, ``dP_lat/dz = 0`` and lateral pressure plateaus at
    ``P_max = P_lat(z*)``.
    """
    as_real_float(wall_thickness_m, "wall_thickness_m", positive=True)
    as_real_float(casting_rate_m_h, "casting_rate_m_h", positive=True)
    as_real_float(a_thix_pa_s, "a_thix_pa_s", non_negative=True)
    as_real_float(tau_0_init_pa, "tau_0_init_pa", non_negative=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    if wall_length_m is not None:
        as_real_float(wall_length_m, "wall_length_m", positive=True)

    z = as_float_array(z_depth_m, "z_depth_m", non_negative=True)

    v_m_s = casting_rate_m_h / 3600.0
    perim_over_area = (2.0 / wall_thickness_m) + (0.0 if wall_length_m is None else 2.0 / wall_length_m)
    gamma_w = rho_kg_m3 * g_m_s2
    p_hydro = gamma_w * z

    if perim_over_area * tau_0_init_pa >= gamma_w:
        p_lat = np.zeros_like(z, dtype=float)
    elif a_thix_pa_s == 0.0:
        p_lat = (gamma_w - perim_over_area * tau_0_init_pa) * z
    else:
        z_star = (v_m_s / a_thix_pa_s) * ((gamma_w / perim_over_area) - tau_0_init_pa)
        z_eff = np.minimum(z, z_star)
        shear_relief = perim_over_area * (tau_0_init_pa * z_eff + 0.5 * (a_thix_pa_s / v_m_s) * (z_eff**2))
        p_lat = np.maximum(gamma_w * z_eff - shear_relief, 0.0)

    return {"z_m": z, "p_hydrostatic_pa": p_hydro, "p_lateral_pa": p_lat}
