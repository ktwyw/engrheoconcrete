"""Chapter 10: Squeeze-flow plastometry and torsional parallel-plate (BTRHEOM) rheometry.

Implements:
    - Exact closed-form torsional parallel-plate torque relation T_BTRHEOM(Omega) for
      the unified 4-parameter yield-stress fluid (Hu, de Larrard et al., 1996), cross-checked
      against radial Gauss-Legendre quadrature, plus nonlinear least-squares inversion.
    - Axisymmetric viscoplastic squeeze-flow normal force F_N(h, V) under perfect-slip
      biaxial extension and no-slip radial lubrication (Roussel, Lanos & Toutlemonde, 2006;
      Stefan, 1874; Scott, 1931), linking paste plastometry directly to 3DCP nozzle-to-layer
      squeeze pressure.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, least_squares

from ._validation import as_real_float
from .constitutive import UnifiedYieldStressFluid

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL01_X = 0.5 * (_GL_X + 1.0)
_GL01_W = 0.5 * _GL_W


@dataclass(frozen=True)
class ParallelPlateGeometry:
    """Torsional parallel-plate rheometer geometry (e.g., BTRHEOM hollow/solid disk)."""

    r_outer_m: float = 0.120
    r_inner_m: float = 0.020
    gap_h_m: float = 0.100
    name: str = "BTRHEOM"

    def __post_init__(self) -> None:
        r_out = as_real_float(self.r_outer_m, "r_outer_m", positive=True)
        r_in = as_real_float(self.r_inner_m, "r_inner_m", non_negative=True)
        if r_in >= r_out:
            raise ValueError("Require 0 <= r_inner_m < r_outer_m.")
        as_real_float(self.gap_h_m, "gap_h_m", positive=True)


def btrheom_torque_closed_form(
    fluid: UnifiedYieldStressFluid,
    geom: ParallelPlateGeometry,
    speed_rps: float,
) -> float:
    """Exact closed-form torsional parallel-plate torque T(N) [N m] for the 4-parameter model."""
    if speed_rps == 0.0:
        return 0.0
    sgn = 1.0 if speed_rps > 0.0 else -1.0
    omega = 2.0 * np.pi * abs(speed_rps)
    r1, r2, h = geom.r_inner_m, geom.r_outer_m, geom.gap_h_m
    n_idx = fluid.n_idx

    term_y = (fluid.tau_0 / 3.0) * (r2**3 - r1**3)
    term_lin = (fluid.mu_p * omega / (4.0 * h)) * (r2**4 - r1**4)
    term_pl = (fluid.k_cons / (n_idx + 3.0)) * ((omega / h) ** n_idx) * (r2 ** (n_idx + 3.0) - r1 ** (n_idx + 3.0))
    return float(sgn * 2.0 * np.pi * (term_y + term_lin + term_pl))


def btrheom_torque_quadrature(
    fluid: UnifiedYieldStressFluid,
    geom: ParallelPlateGeometry,
    speed_rps: float,
) -> float:
    """Independent 32-point radial Gauss-Legendre quadrature of 2*pi * int r^2 * tau(Omega*r/H) dr."""
    if speed_rps == 0.0:
        return 0.0
    omega = 2.0 * np.pi * speed_rps
    r1, r2, h = geom.r_inner_m, geom.r_outer_m, geom.gap_h_m
    r_nodes = r1 + (r2 - r1) * _GL01_X
    gdot_nodes = (omega / h) * r_nodes
    tau_nodes = np.asarray(fluid.shear_stress(gdot_nodes), dtype=float)
    return float(2.0 * np.pi * (r2 - r1) * np.sum(_GL01_W * (r_nodes**2) * tau_nodes))


def fit_btrheom_rheology(
    geom: ParallelPlateGeometry,
    speed_rps: np.ndarray,
    torque_nm: np.ndarray,
    model: str = "hb",
) -> dict[str, object]:
    """Scale-invariant inversion of torsional parallel-plate (N, T) measurements for (tau_0, mu_p/K, n)."""
    n_obs = np.asarray(speed_rps, dtype=float)
    t_obs = np.asarray(torque_nm, dtype=float)
    if len(n_obs) != len(t_obs) or len(n_obs) < 2:
        raise ValueError("Require matching speed_rps and torque_nm arrays of length >= 2.")

    geom_y = (2.0 * np.pi / 3.0) * (geom.r_outer_m**3 - geom.r_inner_m**3)
    t_scale = max(float(np.max(np.abs(t_obs))), 1e-300)
    tau_scale = t_scale / geom_y
    n_scale = max(float(np.max(np.abs(n_obs))), 1e-12)
    gdot_scale = 2.0 * np.pi * n_scale * geom.r_outer_m / geom.gap_h_m
    visc_scale = tau_scale / gdot_scale

    if model == "bingham":
        u0, lb, ub = [0.5, 0.5], [0.0, 0.0], [1e4, 1e5]

        def make_fl(u: np.ndarray) -> UnifiedYieldStressFluid:
            return UnifiedYieldStressFluid.bingham(u[0] * tau_scale, u[1] * visc_scale)

    elif model == "hb":
        u0, lb, ub = [0.5, 0.5, 1.0], [0.0, 1e-10, 0.15], [1e4, 1e6, 3.0]

        def make_fl(u: np.ndarray) -> UnifiedYieldStressFluid:
            return UnifiedYieldStressFluid.herschel_bulkley(u[0] * tau_scale, u[1] * visc_scale, u[2])

    else:
        raise ValueError(f"Unsupported model {model!r}.")

    def _resid(u: np.ndarray) -> np.ndarray:
        fl_cur = make_fl(u)
        t_pred = np.array([btrheom_torque_closed_form(fl_cur, geom, float(s)) for s in n_obs])
        return (t_pred - t_obs) / t_scale

    res = least_squares(
        _resid,
        x0=u0,
        bounds=(lb, ub),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    fl = make_fl(res.x)
    t_fit = np.array([btrheom_torque_closed_form(fl, geom, float(s)) for s in n_obs])
    return {
        "fluid": fl,
        "rmse_torque_nm": float(np.sqrt(np.mean((t_fit - t_obs) ** 2))),
        "converged": bool(res.success),
    }


def squeeze_force_perfect_slip(
    fluid: UnifiedYieldStressFluid,
    radius_m: float,
    gap_h_m: float,
    approach_speed_m_s: float,
) -> float:
    """Exact von Mises pure-elongational squeeze force F_slip [N] between frictionless disks (Roussel et al., 2006)."""
    as_real_float(radius_m, "radius_m", positive=True)
    as_real_float(gap_h_m, "gap_h_m", positive=True)
    as_real_float(approach_speed_m_s, "approach_speed_m_s", non_negative=True)
    if approach_speed_m_s == 0.0:
        return float(np.pi * (radius_m**2) * np.sqrt(3.0) * fluid.tau_0)
    gdot_eq = np.sqrt(3.0) * approach_speed_m_s / gap_h_m
    tau_eq = float(fluid.shear_stress(gdot_eq))
    return float(np.pi * (radius_m**2) * np.sqrt(3.0) * tau_eq)


def stefan_newtonian_squeeze_force(
    mu_pa_s: float,
    radius_m: float,
    gap_h_m: float,
    approach_speed_m_s: float,
) -> float:
    """Exact Stefan (1874) no-slip Newtonian lubrication squeeze force F = 3*pi*mu*R^4*V / (2*h^3)."""
    as_real_float(mu_pa_s, "mu_pa_s", non_negative=True)
    as_real_float(radius_m, "radius_m", positive=True)
    as_real_float(gap_h_m, "gap_h_m", positive=True)
    as_real_float(approach_speed_m_s, "approach_speed_m_s", non_negative=True)
    return float(1.5 * np.pi * mu_pa_s * (radius_m**4) * approach_speed_m_s / (gap_h_m**3))


def scott_powerlaw_squeeze_force(
    k_cons: float,
    n_idx: float,
    radius_m: float,
    gap_h_m: float,
    approach_speed_m_s: float,
) -> float:
    """Exact Scott (1931) no-slip power-law lubrication squeeze force (tau_0 = 0)."""
    as_real_float(k_cons, "k_cons", non_negative=True)
    as_real_float(n_idx, "n_idx", positive=True)
    as_real_float(radius_m, "radius_m", positive=True)
    as_real_float(gap_h_m, "gap_h_m", positive=True)
    as_real_float(approach_speed_m_s, "approach_speed_m_s", non_negative=True)
    pref = (2.0 * np.pi * k_cons / (n_idx + 3.0)) * (((2.0 * n_idx + 1.0) / n_idx) ** n_idx)
    return float(pref * (approach_speed_m_s**n_idx) * (radius_m ** (n_idx + 3.0)) / (gap_h_m ** (2.0 * n_idx + 1.0)))


def squeeze_force_noslip_lubrication(
    fluid: UnifiedYieldStressFluid,
    radius_m: float,
    gap_h_m: float,
    approach_speed_m_s: float,
) -> float:
    """General 4-parameter no-slip lubrication squeeze force F_N [N] (Covey & Stanmore, 1981; Roussel et al., 2006).

    At radial station ``r in [0, R]``, incompressibility requires radial volume flux per unit
    circumference ``q_r(r) = 0.5 * V * r``. Across the symmetric half-gap ``z in [0, h/2]``
    with pressure gradient ``G(r) = -dp/dr > 0``, shear stress is ``tau(z) = G(r) * z``.
    Integration by parts gives exact planar-slit Tozzi-Hartt flux:
        q_r(G) = (1 / G^2) * [tau_w^2 * gdot_w - int_0^{gdot_w} f(gdot)^2 d(gdot)],  tau_w = 0.5 * G * h.
    Inverting ``q_r(G(r)) = 0.5 * V * r`` and integrating ``F_N = pi * int_0^R r^2 * G(r) dr``
    recovers Stefan (1874), Scott (1931), and Covey-Stanmore plastic limits to machine precision.
    """
    as_real_float(radius_m, "radius_m", positive=True)
    as_real_float(gap_h_m, "gap_h_m", positive=True)
    as_real_float(approach_speed_m_s, "approach_speed_m_s", non_negative=True)
    half_h = 0.5 * gap_h_m
    if approach_speed_m_s == 0.0:
        # Static Covey-Stanmore / Prandtl plastic lubrication squeeze limit: G = tau_0 / half_h => F = (2*pi/3) * tau_0 * R^3 / h
        return float((2.0 * np.pi / 3.0) * fluid.tau_0 * (radius_m**3) / gap_h_m)

    m_pow = 1.0 if abs(fluid.k_cons) == 0.0 else max(2.0, float(np.ceil(3.0 / max(fluid.n_idx, 0.05))))

    def slit_flux(g_pa_m: float) -> float:
        tau_w = g_pa_m * half_h
        if tau_w <= fluid.tau_0:
            return 0.0
        gd_w = float(fluid.shear_rate(tau_w))
        u = _GL01_X
        if m_pow == 1.0:
            gd_nodes = gd_w * u
            jac = np.full_like(u, gd_w)
        else:
            gd_nodes = gd_w * np.power(u, m_pow)
            jac = gd_w * m_pow * np.power(u, m_pow - 1.0)
        f_nodes = np.asarray(fluid.shear_stress(gd_nodes), dtype=float)
        int_f2 = float(np.sum(_GL01_W * (f_nodes**2) * jac))
        return float((1.0 / (g_pa_m**2)) * ((tau_w**2) * gd_w - int_f2))

    ceil_gd = fluid.monotonicity_ceiling_gdot
    g_max = float("inf")
    q_max = float("inf")
    if np.isfinite(ceil_gd):
        if ceil_gd <= 0.0:
            raise ValueError("Constitutive law has zero monotonicity ceiling.")
        tau_ceil = float(fluid.shear_stress(ceil_gd))
        g_max = tau_ceil / half_h
        q_max = slit_flux(g_max)
        if 0.5 * approach_speed_m_s * radius_m > q_max:
            raise ValueError("Requested squeeze approach speed exceeds constitutive monotonicity ceiling.")

    r_nodes = radius_m * _GL01_X
    g_nodes = np.empty_like(r_nodes)
    g_min = fluid.tau_0 / half_h
    for idx, rv in enumerate(r_nodes):
        q_req = 0.5 * approach_speed_m_s * float(rv)
        if q_req <= 0.0:
            g_nodes[idx] = g_min
            continue
        gdot_est = 6.0 * q_req / (gap_h_m**2)
        if np.isfinite(ceil_gd):
            if q_req >= q_max:
                g_nodes[idx] = g_max
                continue
            tau_est = float(fluid.shear_stress(min(gdot_est, 0.95 * ceil_gd)))
            g_hi = min(max((tau_est / half_h) * 1.5, g_min + 0.1 * (g_max - g_min)), g_max)
            while slit_flux(g_hi) < q_req:
                g_hi = min(g_hi + 0.5 * (g_max - g_hi), g_max)
                if g_max - g_hi <= 1e-15 * g_max:
                    g_hi = g_max
                    break
        else:
            tau_est = float(fluid.shear_stress(gdot_est))
            if tau_est <= fluid.tau_0:
                raise ValueError("Degenerate zero-viscosity fluid cannot sustain squeeze flow.")
            g_hi = max((tau_est / half_h) * 1.5, g_min * 2.0)
            while slit_flux(g_hi) < q_req:
                g_hi *= 2.4
        g_nodes[idx] = float(
            brentq(lambda gv: slit_flux(gv) - q_req, g_min, g_hi, xtol=1e-14 * g_hi, rtol=1e-14)
        )

    # Integration by parts of 2*pi * int_0^R p(r) r dr with p(R) = 0 gives pi * int_0^R r^2 * (-dp/dr) dr
    return float(np.pi * radius_m * np.sum(_GL01_W * (r_nodes**2) * g_nodes))
