"""Chapter 07: Slump-flow spreading, capillary surface tension, and transient T500 lubrication PDE.

Implements:
    - Exact Roussel & Coussot (2005, J. Rheol. 49, 705-718) shallow-layer arrest
      free-surface profile h_inf(r) and yield-stress spread equation, plus Roussel,
      Stefani & Leroy (2005) / Peng et al. (2021 Eq. 24) capillary surface-tension
      correction.
    - Conservative 1D axisymmetric viscoplastic lubrication PDE solver for transient
      slump-flow spreading R(t) and T500 (T50) spread time of Herschel-Bulkley and
      Bingham fluids:
          dh/dt + (1/r) d/dr [r * q_r(h, -dh/dr)] = 0,
      verified against Huppert (1982) t^(1/8) viscous self-similarity at tau_0 = 0
      and against the exact Roussel-Coussot arrest profile h_inf(r) as t -> inf.
"""

from __future__ import annotations

import numpy as np

from ._validation import as_float_array, as_real_float


def roussel_coussot_spread_yield_stress(
    spread_diameter_m: float,
    volume_m3: float,
    rho_kg_m3: float,
    g_m_s2: float = 9.81,
    surface_tension_coeff: float = 0.0,
) -> float:
    """Roussel & Coussot (2005) / Roussel, Stefani & Leroy (2005) shallow spread yield stress [Pa]."""
    as_real_float(spread_diameter_m, "spread_diameter_m", positive=True)
    as_real_float(volume_m3, "volume_m3", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    as_real_float(surface_tension_coeff, "surface_tension_coeff", non_negative=True)
    r_f = 0.5 * spread_diameter_m
    tau_grav = (225.0 * rho_kg_m3 * g_m_s2 * (volume_m3**2)) / (128.0 * (np.pi**2) * (r_f**5))
    tau_cap = surface_tension_coeff * (r_f**2) / volume_m3
    return float(tau_grav - tau_cap)


def roussel_coussot_arrest_radius(
    tau_0_pa: float,
    volume_m3: float,
    rho_kg_m3: float,
    g_m_s2: float = 9.81,
) -> float:
    """Exact asymptotic final spread radius R_inf [m] in the pure-gravity shallow regime."""
    as_real_float(tau_0_pa, "tau_0_pa", positive=True)
    as_real_float(volume_m3, "volume_m3", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    return float(((225.0 * rho_kg_m3 * g_m_s2 * (volume_m3**2)) / (128.0 * (np.pi**2) * tau_0_pa)) ** 0.2)


def roussel_coussot_arrest_profile(
    r_m: np.ndarray,
    tau_0_pa: float,
    volume_m3: float,
    rho_kg_m3: float,
    g_m_s2: float = 9.81,
) -> np.ndarray:
    """Exact static arrest thickness profile h_inf(r) = sqrt(2 * tau_0 * max(R_inf - r, 0) / (rho * g))."""
    r_inf = roussel_coussot_arrest_radius(tau_0_pa, volume_m3, rho_kg_m3, g_m_s2)
    r_arr = as_float_array(r_m, "r_m", non_negative=True)
    return np.sqrt(2.0 * tau_0_pa * np.maximum(r_inf - r_arr, 0.0) / (rho_kg_m3 * g_m_s2))


def huppert_1982_newtonian_radius(
    t_s: np.ndarray | float,
    volume_m3: float,
    rho_kg_m3: float,
    mu_pa_s: float,
    g_m_s2: float = 9.81,
) -> np.ndarray | float:
    """Exact Huppert (1982, J. Fluid Mech. 121, 43-58) similarity front radius R(t) for tau_0 = 0, n = 1.

    For axisymmetric viscous gravity spreading dh/dt = (rho*g / (3*mu)) (1/r) d/dr [r h^3 (-dh/dr)]
    of fixed sample volume V, the self-similar profile h(r, t) = (4 V / (3 pi R(t)^2)) (1 - (r/R(t))^2)^(1/3)
    propagates with exact front radius:
        R_N(t) = ((1024 / (243 * pi^3)) * (rho * g * V^3 * t / mu))^(1/8).
    """
    t_arr = as_float_array(t_s, "t_s", non_negative=True)
    as_real_float(volume_m3, "volume_m3", positive=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(mu_pa_s, "mu_pa_s", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    pref = (1024.0 / (243.0 * (np.pi**3))) ** 0.125
    val = pref * np.power(rho_kg_m3 * g_m_s2 * (volume_m3**3) * np.maximum(t_arr, 0.0) / mu_pa_s, 0.125)
    return float(val) if np.ndim(t_s) == 0 else val


def viscoplastic_lubrication_flux(
    h: np.ndarray,
    slope_neg_dh_dr: np.ndarray,
    tau_0_pa: float,
    k_cons: float,
    n_idx: float,
    rho_kg_m3: float,
    g_m_s2: float = 9.81,
) -> np.ndarray:
    """Exact Balmforth-Craster / Liu-Mei shallow viscoplastic lubrication flux q_r(h, -dh/dr)."""
    s_abs = np.abs(slope_neg_dh_dr)
    tau_base = rho_kg_m3 * g_m_s2 * h * s_abs
    active = (h > 1e-12) & (s_abs > 1e-14) & (tau_base > tau_0_pa)
    q = np.zeros_like(h, dtype=float)
    if not np.any(active):
        return q

    ha = h[active]
    sa = s_abs[active]
    zy = np.maximum(ha - tau_0_pa / (rho_kg_m3 * g_m_s2 * sa), 0.0)
    pref = (n_idx / (n_idx + 1.0)) * np.power(rho_kg_m3 * g_m_s2 * sa / k_cons, 1.0 / n_idx)
    q_mag = pref * np.power(zy, (n_idx + 1.0) / n_idx) * (ha - (n_idx / (2.0 * n_idx + 1.0)) * zy)
    q[active] = np.sign(slope_neg_dh_dr[active]) * q_mag
    return q


def simulate_axisymmetric_slump_flow_pde(
    volume_m3: float,
    r_init_m: float,
    tau_0_pa: float,
    k_cons: float,
    n_idx: float = 1.0,
    rho_kg_m3: float = 2350.0,
    g_m_s2: float = 9.81,
    r_domain_m: float = 0.48,
    nr: int = 120,
    t_end_s: float = 12.0,
    target_spread_diameter_m: float = 0.50,
    max_steps: int = 250_000,
) -> dict[str, object]:
    """Conservative finite-volume solver for 1D axisymmetric viscoplastic slump-flow spreading.

    Evolves cell-centered thicknesses ``h_i(t)`` on uniform radial rings ``[r_{i-1/2}, r_{i+1/2}]``
    so total sample volume ``sum_i pi * (r_{i+1/2}^2 - r_{i-1/2}^2) * h_i == volume_m3`` is
    conserved to machine precision at every time step.
    """
    if nr < 20 or r_domain_m <= r_init_m or volume_m3 <= 0.0:
        raise ValueError("Require nr >= 20, r_domain_m > r_init_m, and positive volume.")

    r_edges = np.linspace(0.0, r_domain_m, nr + 1)
    dr = float(r_edges[1] - r_edges[0])
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    ring_areas = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)

    # Smooth paraboloid initial mound inside r <= r_init_m matching exact volume_m3
    h = np.maximum(1.0 - (r_centers / r_init_m) ** 2, 0.0)
    h *= volume_m3 / float(np.sum(ring_areas * h))

    r_faces = r_edges[1:-1]  # interior faces 1..nr-1
    t_cur = 0.0
    t_hist = [0.0]

    def continuous_front(h_arr: np.ndarray) -> float:
        thresh = 2e-4
        wet_idx = np.nonzero(h_arr > thresh)[0]
        if len(wet_idx) == 0:
            return 0.0
        i_last = int(wet_idx[-1])
        if i_last >= nr - 1:
            return float(r_centers[-1])
        h_hi, h_lo = float(h_arr[i_last]), float(h_arr[i_last + 1])
        frac = (h_hi - thresh) / max(h_hi - h_lo, 1e-15)
        return float(r_centers[i_last] + np.clip(frac, 0.0, 1.0) * dr)

    rf_prev = continuous_front(h)
    r_front_hist = [rf_prev]
    t_target: float | None = None
    r_target = 0.5 * target_spread_diameter_m

    for _ in range(max_steps):
        if t_cur >= t_end_s:
            break
        slope_face = -(h[1:] - h[:-1]) / dr
        h_upw = np.where(slope_face >= 0.0, h[:-1], h[1:])
        q_face = viscoplastic_lubrication_flux(h_upw, slope_face, tau_0_pa, k_cons, n_idx, rho_kg_m3, g_m_s2)

        h_peak = max(float(np.max(h)), 1e-12)
        s_abs_face = np.abs(slope_face)
        zy_face = np.where(
            (h_upw > 1e-12) & (s_abs_face > 1e-14),
            np.maximum(h_upw - tau_0_pa / (rho_kg_m3 * g_m_s2 * np.maximum(s_abs_face, 1e-14)), 0.0),
            0.0,
        )
        zy_max = float(np.max(zy_face))
        if (tau_0_pa > 0.0 and zy_max <= 1e-6 * h_peak) or zy_max <= 0.0:
            t_cur = t_end_s
            t_hist.append(t_cur)
            r_front_hist.append(rf_prev)
            break

        s_max = max(float(np.max(s_abs_face)), 1e-4)
        s_eff = s_max if n_idx <= 1.0 else max(tau_0_pa / (rho_kg_m3 * g_m_s2 * h_peak), 1e-3)
        d_scale = (
            ((rho_kg_m3 * g_m_s2 / k_cons) ** (1.0 / n_idx))
            * (zy_max ** (1.0 / n_idx))
            * (h_peak**2)
            * (s_eff ** ((1.0 - n_idx) / n_idx))
        )
        dt = min(0.22 * (dr**2) / max(d_scale, 1e-300), t_end_s - t_cur)

        flux_r = np.zeros(nr + 1, dtype=float)
        flux_r[1:-1] = 2.0 * np.pi * r_faces * q_face
        h = np.maximum(h - (dt / ring_areas) * (flux_r[1:] - flux_r[:-1]), 0.0)
        t_prev = t_cur
        t_cur += dt

        rf = continuous_front(h)
        if t_target is None and rf >= r_target:
            frac = (r_target - rf_prev) / max(rf - rf_prev, 1e-15)
            t_target = float(t_prev + np.clip(frac, 0.0, 1.0) * dt)
        rf_prev = rf

        if len(t_hist) < 2 or (t_cur - t_hist[-1]) >= max(t_end_s / 200.0, 1e-4) or t_cur >= t_end_s:
            t_hist.append(t_cur)
            r_front_hist.append(rf)

    if t_cur < t_end_s - 1e-9:
        raise RuntimeError(f"Axisymmetric lubrication PDE reached max_steps={max_steps} at t={t_cur:.4f}s < {t_end_s}s.")

    vol_final = float(np.sum(ring_areas * h))
    return {
        "r_m": r_centers,
        "h_m": h,
        "t_s": np.array(t_hist),
        "r_front_m": np.array(r_front_hist),
        "r_final_m": float(r_front_hist[-1]),
        "t_target_s": t_target,
        "volume_rel_error": abs(vol_final - volume_m3) / volume_m3,
    }


# Peng et al. (2021, J. Am. Ceram. Soc. 104, 5557-5570) Table 2 & Fig. 11 mini-cone paste dataset
PENG_2021_PASTE_SPREAD_DATA: list[dict[str, float | str]] = [
    {"id": "PC", "rho": 2085.0, "spread_mm": 198.0},
    {"id": "FA10", "rho": 2055.0, "spread_mm": 205.0},
    {"id": "FA20", "rho": 2025.0, "spread_mm": 212.0},
    {"id": "FA30", "rho": 1995.0, "spread_mm": 223.0},
    {"id": "FA40", "rho": 1965.0, "spread_mm": 234.0},
    {"id": "GGBS10", "rho": 2075.0, "spread_mm": 201.0},
    {"id": "GGBS20", "rho": 2065.0, "spread_mm": 207.0},
    {"id": "GGBS30", "rho": 2055.0, "spread_mm": 214.0},
    {"id": "GGBS40", "rho": 2045.0, "spread_mm": 222.0},
    {"id": "LP05", "rho": 2070.0, "spread_mm": 196.0},
    {"id": "LP10", "rho": 2055.0, "spread_mm": 197.0},
    {"id": "VMA05", "rho": 2065.0, "spread_mm": 177.0},
    {"id": "VMA10", "rho": 2045.0, "spread_mm": 157.0},
]
