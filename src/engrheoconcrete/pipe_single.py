"""Chapter 11: Single-fluid viscoplastic pipe flow and the unified Tozzi-Hartt integral operator.

Implements:
    - Modified pressure gradient G = ((p_in - p_out) - rho * g * delta_h) / L
      (Zhaidarbek, Tleubek, Berdibek & Wang, 2023 Eq. 8) unifying horizontal,
      inclined, and vertical concrete pipelines.
    - Closed-form Hagen-Poiseuille flow-rate catalog Q_HP(eta, R, G) for Newtonian
      (Eq. 13), Bingham / Buckingham-Reiner (Eq. 14), Herschel-Bulkley (Eqs. 15-16),
      and Modified Bingham (Eqs. 17-18) fluids.
    - 32-point Gauss-Legendre Tozzi-Hartt shear-rate quadrature (Eqs. 19-20) for the
      complete 4-parameter UnifiedYieldStressFluid constitutive law.
    - Exact radial stress, shear-rate, and axial-velocity profiles u_z(r) together with
      Weissenberg-Rabinowitsch wall-shear-rate reconstruction from pipe-flow data.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq

from ._validation import as_real_float
from .constitutive import UnifiedYieldStressFluid

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL01_X = 0.5 * (_GL_X + 1.0)
_GL01_W = 0.5 * _GL_W


def modified_pressure_gradient(
    p_in_pa: float,
    p_out_pa: float,
    length_m: float,
    delta_elevation_m: float = 0.0,
    rho_kg_m3: float = 2400.0,
    g_m_s2: float = 9.81,
) -> float:
    """Modified pressure drop per unit length G = -dP_mod/dz [Pa/m] (Zhaidarbek & Wang, 2023 Eq. 8).

    With modified pressure P_mod = p + rho * g * h, gravitational head rho * g * delta_elevation_m
    is absorbed identically into G = ((p_in - p_out) - rho * g * delta_elevation_m) / length_m.
    """
    as_real_float(p_in_pa, "p_in_pa")
    as_real_float(p_out_pa, "p_out_pa")
    as_real_float(length_m, "length_m", positive=True)
    as_real_float(delta_elevation_m, "delta_elevation_m")
    as_real_float(rho_kg_m3, "rho_kg_m3", non_negative=True)
    as_real_float(g_m_s2, "g_m_s2", non_negative=True)
    return float(((p_in_pa - p_out_pa) - rho_kg_m3 * g_m_s2 * delta_elevation_m) / length_m)


def q_hp_tozzi_hartt(
    fluid: UnifiedYieldStressFluid,
    radius_m: float,
    grad_p_pa_m: float,
) -> float:
    """Tozzi-Hartt shear-rate integral flow rate Q_HP [m^3/s] (Zhaidarbek & Wang, 2023 Eqs. 19-20).

    Applies the polynomial smoothing map u = s^4 (du = 4 * s^3 ds) on [0, 1] so fractional
    powers u^n (e.g., shear-thinning HB n < 1 and Casson n = 0.5) are smooth at s = 0,
    achieving machine-precision (< 1e-13) Gauss-Legendre convergence across all n > 0.
    """
    as_real_float(radius_m, "radius_m", positive=True)
    as_real_float(grad_p_pa_m, "grad_p_pa_m")
    if grad_p_pa_m <= 0.0:
        return 0.0
    tau_w = 0.5 * grad_p_pa_m * radius_m
    if tau_w <= fluid.tau_0:
        return 0.0
    gdot_w = float(fluid.shear_rate(tau_w))
    if gdot_w <= 0.0:
        return 0.0
    u_mapped = _GL01_X**4
    jac_mapped = 4.0 * (_GL01_X**3)
    gd_pts = gdot_w * u_mapped
    tau_pts = np.abs(np.asarray(fluid.shear_stress(gd_pts), dtype=float))
    integral_norm = float(np.sum(_GL01_W * jac_mapped * ((tau_pts / tau_w) ** 3)))
    return float((np.pi * gdot_w * (radius_m**3) / 3.0) * (1.0 - integral_norm))


def q_hp_single_fluid(
    fluid: UnifiedYieldStressFluid,
    radius_m: float,
    grad_p_pa_m: float,
) -> float:
    """Exact closed-form Hagen-Poiseuille flow rate Q_HP(eta, R, G) [m^3/s] (Eqs. 13-19)."""
    as_real_float(radius_m, "radius_m", positive=True)
    as_real_float(grad_p_pa_m, "grad_p_pa_m")
    if grad_p_pa_m <= 0.0:
        return 0.0
    tau_w = 0.5 * grad_p_pa_m * radius_m
    if tau_w <= fluid.tau_0:
        return 0.0

    t0 = fluid.tau_0
    ratio = t0 / tau_w
    stress_scale = max(tau_w, abs(t0), abs(fluid.mu_p), abs(fluid.k_cons), 1e-300)

    # Newtonian and Bingham (Buckingham-Reiner Eq. 14)
    if abs(fluid.k_cons) <= 1e-15 * stress_scale:
        if fluid.mu_p <= 0.0:
            raise ValueError("Zero-viscosity fluid has undefined Poiseuille discharge.")
        return float(
            (np.pi * grad_p_pa_m * (radius_m**4) / (8.0 * fluid.mu_p))
            * (1.0 - (4.0 / 3.0) * ratio + (1.0 / 3.0) * (ratio**4))
        )

    # Herschel-Bulkley closed-form (Eqs. 15-16)
    if fluid.mu_p <= 1e-15 * stress_scale and fluid.k_cons > 0.0:
        n = fluid.n_idx
        k = fluid.k_cons
        u_plug = (
            (n * radius_m / (n + 1.0))
            * ((grad_p_pa_m * radius_m / (2.0 * k)) ** (1.0 / n))
            * ((1.0 - ratio) ** ((n + 1.0) / n))
        )
        bracket = 1.0 - (2.0 * n / (3.0 * n + 1.0)) * (1.0 + (n / (2.0 * n + 1.0)) * ratio) * (1.0 - ratio)
        return float(np.pi * (radius_m**2) * u_plug * bracket)

    # Modified Bingham closed-form (n = 2, Eqs. 17-18)
    if abs(fluid.n_idx - 2.0) <= 1e-14:
        a2 = fluid.k_cons
        mu = fluid.mu_p
        disc = mu**2 + 4.0 * a2 * (tau_w - t0)
        if disc < 0.0:
            raise ValueError(
                "Shear-thinning Modified Bingham (c < 0) exceeded monotonicity ceiling mu_p^2 + 4*c*(tau_w - tau_0) >= 0."
            )
        # Avoid subtractive floating-point cancellation when |c|*(tau_w - tau_0) << mu_p^2
        if abs(a2) * (tau_w - t0) < 1e-3 * (mu**2):
            return q_hp_tozzi_hartt(fluid, radius_m, grad_p_pa_m)
        w = np.sqrt(disc)
        num = (
            -(mu**7)
            + w * (mu**6)
            + 140.0 * mu * (a2**3) * (t0**3 - tau_w**3)
            - 2.0 * w * (mu**4) * a2 * (tau_w + 6.0 * t0)
            + 14.0 * (mu**5) * a2 * t0
            - 70.0 * (t0**2) * (a2**2) * (mu**3)
            - 8.0 * w * (a2**3) * tau_w * t0 * (3.0 * tau_w + 4.0 * t0)
            + 2.0 * w * (mu**2) * (a2**2) * (3.0 * (tau_w**2) + 24.0 * (t0**2) + 8.0 * tau_w * t0)
            + 120.0 * w * (a2**3) * (tau_w**3)
            - 64.0 * w * (a2**3) * (t0**3)
        )
        return float((np.pi * (radius_m**3) / (840.0 * (a2**4) * (tau_w**3))) * num)

    return q_hp_tozzi_hartt(fluid, radius_m, grad_p_pa_m)


def solve_single_fluid_pressure_gradient(
    fluid: UnifiedYieldStressFluid,
    radius_m: float,
    target_q_m3_s: float,
) -> float:
    """Invert single-fluid Hagen-Poiseuille law for pressure gradient G(Q) [Pa/m]."""
    if radius_m <= 0.0:
        raise ValueError("Pipe radius must be positive.")
    if target_q_m3_s <= 0.0:
        return 0.0
    g_min = 2.0 * fluid.tau_0 / radius_m
    gdot_app = 4.0 * target_q_m3_s / (np.pi * (radius_m**3))
    tau_est = abs(float(fluid.shear_stress(max(gdot_app, 1e-30))))
    g_hi = max(2.0 * g_min, 2.0 * tau_est / radius_m, 1e-300)
    while q_hp_single_fluid(fluid, radius_m, g_hi) < target_q_m3_s:
        g_hi *= 2.5

    def _residual(gv: float) -> float:
        return q_hp_single_fluid(fluid, radius_m, gv) - target_q_m3_s

    return float(brentq(_residual, g_min, g_hi, xtol=1e-13 * max(g_hi, 1e-300), rtol=1e-13))


def single_fluid_radial_profile(
    fluid: UnifiedYieldStressFluid,
    radius_m: float,
    grad_p_pa_m: float,
    n_pts: int = 200,
) -> dict[str, np.ndarray | float]:
    """Exact single-fluid radial shear-stress, shear-rate, and axial velocity profiles on [0, R]."""
    if radius_m <= 0.0 or n_pts < 5:
        raise ValueError("Require radius_m > 0 and n_pts >= 5.")
    r = np.linspace(0.0, radius_m, n_pts)
    if grad_p_pa_m <= 0.0:
        z = np.zeros_like(r)
        return {
            "r_m": r,
            "tau_pa": z,
            "gdot_s": z,
            "uz_m_s": z,
            "r_plug_m": float(radius_m),
            "u_plug_m_s": 0.0,
            "q_m3_s": 0.0,
        }

    tau = 0.5 * grad_p_pa_m * r
    gdot = np.asarray(fluid.shear_rate(tau), dtype=float)
    r_plug = min(radius_m, 2.0 * fluid.tau_0 / grad_p_pa_m)

    def uz_at(rv: float) -> float:
        lo = max(rv, r_plug)
        if radius_m <= lo:
            return 0.0
        pts = lo + (radius_m - lo) * _GL01_X
        gd_loc = np.asarray(fluid.shear_rate(0.5 * grad_p_pa_m * pts), dtype=float)
        return float((radius_m - lo) * np.sum(_GL01_W * gd_loc))

    uz = np.array([uz_at(float(rv)) for rv in r])
    return {
        "r_m": r,
        "tau_pa": tau,
        "gdot_s": gdot,
        "uz_m_s": uz,
        "r_plug_m": float(r_plug),
        "u_plug_m_s": float(uz[0]),
        "q_m3_s": q_hp_single_fluid(fluid, radius_m, grad_p_pa_m),
    }


def weissenberg_rabinowitsch_wall_shear_rate(
    grad_p_pa_m: np.ndarray,
    q_m3_s: np.ndarray,
    radius_m: float,
) -> dict[str, np.ndarray]:
    """Reconstruct true non-Newtonian wall shear rate from pipe-viscometer (G, Q) measurements.

    Applies the exact Weissenberg-Rabinowitsch-Mooney identity:
        tau_w = 0.5 * G * R,   gdot_app = 4 * Q / (pi * R^3),
        gdot_true(tau_w) = (gdot_app / 4) * (3 + d(ln Q) / d(ln tau_w)).
    """
    g_arr = np.asarray(grad_p_pa_m, dtype=float)
    q_arr = np.asarray(q_m3_s, dtype=float)
    if g_arr.ndim != 1 or len(g_arr) < 4 or len(g_arr) != len(q_arr):
        raise ValueError("Require 1D arrays (G, Q) of matching length >= 4.")
    if np.any(g_arr <= 0.0) or np.any(q_arr <= 0.0) or radius_m <= 0.0:
        raise ValueError("All (G, Q) points and pipe radius must be strictly positive.")

    order = np.argsort(g_arr)
    g_sorted = g_arr[order]
    if np.any(np.diff(g_sorted) <= 1e-14 * np.maximum(g_sorted[:-1], 1e-300)):
        raise ValueError("grad_p_pa_m values must be strictly distinct for spline differentiation.")
    tau_w = 0.5 * g_sorted * radius_m
    gdot_app = 4.0 * q_arr[order] / (np.pi * (radius_m**3))

    sp = CubicSpline(np.log(tau_w), np.log(gdot_app), bc_type="not-a-knot")
    d_ln_q_d_ln_tw = sp(np.log(tau_w), 1)
    gdot_true = 0.25 * gdot_app * (3.0 + d_ln_q_d_ln_tw)
    return {
        "tau_w_pa": tau_w,
        "gdot_apparent_s": gdot_app,
        "gdot_true_s": gdot_true,
        "rabinowitsch_slope": d_ln_q_d_ln_tw,
    }
