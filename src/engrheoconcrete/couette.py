"""Chapter 03: Coaxial-cylinder Couette inverse problem and asymptotic perturbation theory.

Implements:
    - Exact Krieger-Elrod (1953) / Li, Han, Liu & Yan (2019 Eq. 10) shear-rate
      integral operator for the unified 4-parameter yield-stress fluid, with
      Skadsem & Saasen (2019) automatic partial-plug clipping and scale-invariant
      root finding.
    - Closed-form analytical Couette catalog: Reiner-Riwlin, Casson, Robertson-Stiff,
      Parabolic, and branch-complete Modified Bingham (resolving the A > 0 domain bug
      in Li et al., 2019 Eq. 44).
    - Exact high-speed asymptotic torque intercept G_inf(n, kappa) reconciling the
      disagreement between Heirman et al. (2008, 2009) and Li et al. (2019).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from ._validation import as_real_float
from .constitutive import UnifiedYieldStressFluid

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL01_X = 0.5 * (_GL_X + 1.0)
_GL01_W = 0.5 * _GL_W


@dataclass(frozen=True)
class CouetteGeometry:
    """Coaxial-cylinder rotational rheometer or tribometer geometry."""

    r_inner_m: float
    r_outer_m: float
    height_m: float
    effective_height_factor: float = 1.0
    name: str = "CoaxialCylinder"

    def __post_init__(self) -> None:
        r_in = as_real_float(self.r_inner_m, "r_inner_m", positive=True)
        r_out = as_real_float(self.r_outer_m, "r_outer_m", positive=True)
        if r_in >= r_out:
            raise ValueError("Require 0 < r_inner_m < r_outer_m.")
        as_real_float(self.height_m, "height_m", positive=True)
        as_real_float(self.effective_height_factor, "effective_height_factor", positive=True)

    @property
    def h_eff_m(self) -> float:
        return self.height_m * self.effective_height_factor

    @property
    def kappa(self) -> float:
        return self.r_inner_m / self.r_outer_m

    @property
    def gap_m(self) -> float:
        return self.r_outer_m - self.r_inner_m

    @classmethod
    def contec_visco5(cls, height_m: float = 0.125, effective_height_factor: float = 1.0) -> "CouetteGeometry":
        return cls(0.100, 0.145, height_m, effective_height_factor, "ConTec Visco5")

    @classmethod
    def icar_vane(cls, height_m: float = 0.127) -> "CouetteGeometry":
        return cls(0.0635, 0.1430, height_m, 1.0, "ICAR Vane")

    @classmethod
    def fann35_r1b1(cls, height_m: float = 0.038) -> "CouetteGeometry":
        return cls(0.017245, 0.018415, height_m, 1.0, "Fann 35 R1-B1")

    @classmethod
    def anton_paar_cc27(cls, height_m: float = 0.040) -> "CouetteGeometry":
        return cls(0.5 * 0.026661, 0.5 * 0.028913, height_m, 1.0, "Anton Paar CC27")


def couette_angular_velocity_single(
    fluid: UnifiedYieldStressFluid,
    r_in_m: float,
    r_out_m: float,
    height_eff_m: float,
    torque_nm: float,
    allow_plug: bool = True,
) -> float:
    """Signed exact relative angular velocity Omega(M) [rad/s] across [r_in_m, r_out_m]."""
    as_real_float(r_in_m, "r_in_m", positive=True)
    as_real_float(r_out_m, "r_out_m", positive=True)
    as_real_float(height_eff_m, "height_eff_m", positive=True)
    as_real_float(torque_nm, "torque_nm")
    if torque_nm == 0.0 or r_out_m <= r_in_m:
        return 0.0
    sgn = 1.0 if torque_nm > 0.0 else -1.0
    m_abs = abs(torque_nm)

    tau_1 = m_abs / (2.0 * np.pi * height_eff_m * r_in_m**2)
    tau_2_raw = m_abs / (2.0 * np.pi * height_eff_m * r_out_m**2)
    if tau_1 <= fluid.tau_0:
        return 0.0
    if not allow_plug and tau_2_raw < fluid.tau_0:
        raise ValueError("Outer plug present while allow_plug=False.")

    tau_2 = max(fluid.tau_0, tau_2_raw)
    gd_1 = float(fluid.shear_rate(tau_1))
    gd_2 = 0.0 if tau_2 <= fluid.tau_0 else float(fluid.shear_rate(tau_2))
    if gd_1 <= gd_2:
        return 0.0

    m_pow = 1.0
    if abs(fluid.k_cons) > 0.0:
        m_pow = max(2.0, float(np.ceil(3.0 / max(fluid.n_idx, 0.05))))

    u = _GL01_X
    if m_pow == 1.0:
        dgd = gd_1 - gd_2
        gd_nodes = gd_2 + dgd * u
        jac = np.full_like(u, dgd)
    else:
        inv_m = 1.0 / m_pow
        w_1 = gd_1**inv_m
        w_2 = gd_2**inv_m if gd_2 > 0.0 else 0.0
        dw = w_1 - w_2
        w_nodes = w_2 + dw * u
        gd_nodes = np.power(w_nodes, m_pow)
        jac = dw * m_pow * np.power(w_nodes, m_pow - 1.0)

    f_val = np.asarray(fluid.shear_stress(gd_nodes), dtype=float)
    fp_val = np.asarray(fluid.shear_stress_derivative_pos(gd_nodes), dtype=float)
    omega = 0.5 * float(np.sum(_GL01_W * (gd_nodes * fp_val / f_val) * jac))
    return sgn * omega


def couette_speed_rps(
    fluid: UnifiedYieldStressFluid,
    geom: CouetteGeometry,
    torque_nm: float,
    allow_plug: bool = True,
) -> float:
    """Signed exact rotational speed N(T) [rps]."""
    return couette_angular_velocity_single(
        fluid, geom.r_inner_m, geom.r_outer_m, geom.h_eff_m, torque_nm, allow_plug=allow_plug
    ) / (2.0 * np.pi)


def couette_torque_for_speed(
    fluid: UnifiedYieldStressFluid,
    geom: CouetteGeometry,
    speed_rps: float,
) -> float:
    """Scale-invariant signed inverse T(N) [N m] handling partial-plug flow automatically."""
    if speed_rps == 0.0:
        return 0.0
    sgn = 1.0 if speed_rps > 0.0 else -1.0
    n_abs = abs(speed_rps)

    area_in = 2.0 * np.pi * geom.h_eff_m * (geom.r_inner_m**2)
    t_low = area_in * fluid.tau_0
    ceil_gd = fluid.monotonicity_ceiling_gdot

    if np.isfinite(ceil_gd):
        if ceil_gd <= 0.0:
            raise ValueError("Constitutive law has zero monotonicity ceiling.")
        tau_ceil = float(fluid.shear_stress(ceil_gd))
        t_max = area_in * tau_ceil
        n_max = abs(couette_speed_rps(fluid, geom, t_max, allow_plug=True))
        if n_abs > n_max:
            raise ValueError(
                f"Requested speed {n_abs:.6g} rps exceeds monotonicity-ceiling speed {n_max:.6g} rps."
            )
        if n_abs == n_max:
            return sgn * t_max
        gdot_scale = min(
            2.0 * (2.0 * np.pi * n_abs) / max(1.0 - geom.kappa**2, 1e-4),
            0.95 * ceil_gd,
        )
        tau_est = float(fluid.shear_stress(gdot_scale))
        t_high = min(max(area_in * tau_est * 1.5, t_low + 0.1 * (t_max - t_low)), t_max)
        while abs(couette_speed_rps(fluid, geom, t_high, allow_plug=True)) < n_abs:
            t_high = min(t_high + 0.5 * (t_max - t_high), t_max)
            if t_max - t_high <= 1e-15 * t_max:
                t_high = t_max
                break
    else:
        gdot_scale = 2.0 * (2.0 * np.pi * n_abs) / max(1.0 - geom.kappa**2, 1e-4)
        tau_est = float(fluid.shear_stress(gdot_scale))
        if tau_est <= fluid.tau_0:
            raise ValueError("Degenerate zero-viscosity fluid cannot sustain nonzero Couette speed.")
        t_high = max(area_in * tau_est * 1.5, t_low * 1.5)
        while abs(couette_speed_rps(fluid, geom, t_high, allow_plug=True)) < n_abs:
            t_high *= 2.2

    t_sol = float(
        brentq(
            lambda t_try: abs(couette_speed_rps(fluid, geom, t_try, allow_plug=True)) - n_abs,
            t_low,
            t_high,
            xtol=1e-14 * t_high,
            rtol=1e-14,
        )
    )
    return sgn * t_sol


def critical_plug_speed_rps(fluid: UnifiedYieldStressFluid, geom: CouetteGeometry) -> float:
    """Rotational speed N_p [rps] below which an outer unyielded plug exists."""
    if fluid.tau_0 <= 0.0:
        return 0.0
    t_crit = 2.0 * np.pi * geom.h_eff_m * (geom.r_outer_m**2) * fluid.tau_0
    return couette_speed_rps(fluid, geom, t_crit, allow_plug=True)


def couette_speed_reiner_riwlin(
    tau_0: float,
    mu_p: float,
    geom: CouetteGeometry,
    torque_nm: float,
    allow_plug: bool = True,
) -> float:
    """Exact Bingham Reiner-Riwlin rotational speed N(T) [rps]."""
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m
    sgn = 1.0 if torque_nm >= 0.0 else -1.0
    t_abs = abs(torque_nm)
    if t_abs <= 2.0 * np.pi * h * (r1**2) * tau_0:
        return 0.0
    r_eff = r2
    if tau_0 > 0.0:
        rp = np.sqrt(t_abs / (2.0 * np.pi * h * tau_0))
        if rp < r2:
            if not allow_plug:
                raise ValueError("Plug flow present in Reiner-Riwlin.")
            r_eff = rp
    omega = (t_abs / (4.0 * np.pi * h * mu_p)) * (1.0 / r1**2 - 1.0 / r_eff**2) - (tau_0 / mu_p) * np.log(r_eff / r1)
    return float(sgn * omega / (2.0 * np.pi))


def couette_speed_casson(
    tau_0: float,
    eta_inf: float,
    geom: CouetteGeometry,
    torque_nm: float,
    allow_plug: bool = True,
) -> float:
    """Exact Casson rotational speed N(T) [rps] (Li et al., 2019 Eq. 27)."""
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m
    sgn = 1.0 if torque_nm >= 0.0 else -1.0
    t_abs = abs(torque_nm)
    if t_abs <= 2.0 * np.pi * h * (r1**2) * tau_0:
        return 0.0
    r_eff = r2
    if tau_0 > 0.0:
        rp = np.sqrt(t_abs / (2.0 * np.pi * h * tau_0))
        if rp < r2:
            if not allow_plug:
                raise ValueError("Plug flow present in Casson model.")
            r_eff = rp
    omega = (
        (t_abs / (4.0 * np.pi * h * eta_inf)) * (1.0 / r1**2 - 1.0 / r_eff**2)
        - np.sqrt(2.0 * tau_0 / (np.pi * h)) * (1.0 / eta_inf) * (1.0 / r1 - 1.0 / r_eff) * np.sqrt(t_abs)
        + (tau_0 / eta_inf) * np.log(r_eff / r1)
    )
    return float(sgn * omega / (2.0 * np.pi))


def couette_speed_robertson_stiff(
    a_rs: float,
    c_rs: float,
    n_idx: float,
    geom: CouetteGeometry,
    torque_nm: float,
    allow_plug: bool = True,
) -> float:
    """Exact Robertson-Stiff model tau = A*(gdot + C)^n rotational speed N(T) [rps] (Li et al., 2019 Eq. 34)."""
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m
    tau_0 = a_rs * (c_rs**n_idx)
    sgn = 1.0 if torque_nm >= 0.0 else -1.0
    t_abs = abs(torque_nm)
    if t_abs <= 2.0 * np.pi * h * (r1**2) * tau_0:
        return 0.0
    r_eff = r2
    if tau_0 > 0.0:
        rp = np.sqrt(t_abs / (2.0 * np.pi * h * tau_0))
        if rp < r2:
            if not allow_plug:
                raise ValueError("Plug flow present in Robertson-Stiff model.")
            r_eff = rp
    omega = 0.5 * n_idx * ((t_abs / (2.0 * np.pi * h * a_rs)) ** (1.0 / n_idx)) * (
        r1 ** (-2.0 / n_idx) - r_eff ** (-2.0 / n_idx)
    ) - c_rs * np.log(r_eff / r1)
    return float(sgn * omega / (2.0 * np.pi))


def couette_speed_parabolic(
    a_p: float,
    b_p: float,
    c_p: float,
    geom: CouetteGeometry,
    torque_nm: float,
    allow_plug: bool = True,
) -> float:
    """Exact Parabolic model gdot = a + b*tau + c*tau^2 speed N(T) [rps] (Li 2019 Eq. 30; Peng 2021 Eq. 22)."""
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m
    disc = max(b_p**2 - 4.0 * a_p * c_p, 0.0)
    if b_p >= 0.0 and (b_p + np.sqrt(disc)) > 0.0:
        tau_0 = (-2.0 * a_p) / (b_p + np.sqrt(disc))
    elif c_p != 0.0:
        tau_0 = (-b_p + np.sqrt(disc)) / (2.0 * c_p)
    else:
        tau_0 = 0.0
    sgn = 1.0 if torque_nm >= 0.0 else -1.0
    t_abs = abs(torque_nm)
    if t_abs <= 2.0 * np.pi * h * (r1**2) * max(tau_0, 0.0):
        return 0.0
    r_eff = r2
    if tau_0 > 0.0:
        rp = np.sqrt(t_abs / (2.0 * np.pi * h * tau_0))
        if rp < r2:
            if not allow_plug:
                raise ValueError("Plug flow present in Parabolic model.")
            r_eff = rp
    omega = (
        a_p * np.log(r_eff / r1)
        + (b_p / (4.0 * np.pi * h)) * (1.0 / r1**2 - 1.0 / r_eff**2) * t_abs
        + (c_p / (16.0 * np.pi**2 * h**2)) * (1.0 / r1**4 - 1.0 / r_eff**4) * (t_abs**2)
    )
    return float(sgn * omega / (2.0 * np.pi))


def couette_speed_modified_bingham_closed_form(
    tau_0: float,
    mu_p: float,
    c_quad: float,
    geom: CouetteGeometry,
    torque_nm: float,
    allow_plug: bool = True,
) -> float:
    """Branch-complete exact Modified Bingham Couette speed N(T) [rps] across A > 0, A = 0, and A < 0."""
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m
    t_abs = abs(torque_nm)
    tau_1_abs = t_abs / (2.0 * np.pi * h * r1**2)
    stress_ref = max(mu_p, tau_0, tau_1_abs)
    if c_quad == 0.0 or abs(c_quad) <= 1e-15 * stress_ref:
        return couette_speed_reiner_riwlin(tau_0, mu_p, geom, torque_nm, allow_plug=allow_plug)

    scale_ref = max(mu_p**2, abs(4.0 * c_quad * tau_0), abs(4.0 * c_quad * tau_1_abs))
    sgn = 1.0 if torque_nm >= 0.0 else -1.0
    if t_abs <= 2.0 * np.pi * h * (r1**2) * tau_0:
        return 0.0

    r_eff = r2
    if tau_0 > 0.0:
        rp = np.sqrt(t_abs / (2.0 * np.pi * h * tau_0))
        if rp < r2:
            if not allow_plug:
                raise ValueError("Plug flow present in Modified Bingham model.")
            r_eff = rp

    tau_1 = t_abs / (2.0 * np.pi * h * r1**2)
    tau_2 = t_abs / (2.0 * np.pi * h * r_eff**2)
    a_disc = mu_p**2 - 4.0 * c_quad * tau_0
    if a_disc + 4.0 * c_quad * tau_1 < 0.0:
        raise ValueError("Shear stress exceeds shear-thinning Modified Bingham monotonicity ceiling.")

    def prim(tv: float) -> float:
        s = np.sqrt(max(a_disc + 4.0 * c_quad * tv, 0.0))
        if a_disc > 1e-14 * scale_ref:
            rt_a = np.sqrt(a_disc)
            return float(2.0 * s + rt_a * np.log(abs(s - rt_a) / (s + rt_a)))
        if a_disc < -1e-14 * scale_ref:
            rt_ma = np.sqrt(-a_disc)
            return float(2.0 * s - 2.0 * rt_ma * np.arctan(s / rt_ma))
        return float(2.0 * s)

    omega = (-mu_p / (4.0 * c_quad)) * np.log(tau_1 / tau_2) + (1.0 / (4.0 * c_quad)) * (prim(tau_1) - prim(tau_2))
    return float(sgn * omega / (2.0 * np.pi))


def couette_torque_heirman_approx(
    tau_0: float,
    k_cons: float,
    n_idx: float,
    geom: CouetteGeometry,
    speed_rps: np.ndarray | float,
) -> np.ndarray | float:
    """Heirman et al. (2008 Eq. 25) additive decoupling T = G_HB + H_HB * N^n."""
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m
    g_hb = 4.0 * np.pi * h * tau_0 * np.log(r2 / r1) / (1.0 / r1**2 - 1.0 / r2**2)
    h_hb = (
        (2.0 ** (2.0 * n_idx + 1.0))
        * (np.pi ** (n_idx + 1.0))
        * h
        * k_cons
        / ((n_idx**n_idx) * ((r1 ** (-2.0 / n_idx) - r2 ** (-2.0 / n_idx)) ** n_idx))
    )
    n_arr = np.asarray(speed_rps, dtype=float)
    val = np.where(n_arr >= 0.0, 1.0, -1.0) * (g_hb + h_hb * np.power(np.abs(n_arr), n_idx))
    return float(val) if np.ndim(speed_rps) == 0 else val


def couette_high_speed_intercept_g_inf(
    tau_0: float,
    n_idx: float,
    geom: CouetteGeometry,
) -> float:
    """Exact high-speed asymptotic torque offset G_inf(n, kappa) = lim_{N->inf} [T_exact(N) - H_HB * N^n]."""
    kap = geom.kappa
    area_in = 2.0 * np.pi * geom.h_eff_m * (geom.r_inner_m**2)
    if abs(n_idx - 1.0) <= 1e-10:
        return float(area_in * tau_0 * 2.0 * np.log(1.0 / kap) / (1.0 - kap**2))
    return float(area_in * tau_0 * (1.0 / (n_idx - 1.0)) * (kap ** (2.0 / n_idx - 2.0) - 1.0) / (1.0 - kap ** (2.0 / n_idx)))
