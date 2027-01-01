"""Chapter 02: Thixotropy, structural kinetics, and elasto-visco-plasticity of cement pastes.

Implements:
    - Roussel (2006) reversible flocculation kinetics coupled with Perrot et al. (2016)
      early-age hydration structuration, plus analytical constant-shear-rate reference
      solutions for fourth-order Runge-Kutta convergence verification.
    - Common-abscissa cubic-spline thixotropic hysteresis loop integration and
      comparison of continuous shear-rate ramps against Peng et al. (2021) multi-step
      steady protocols.
    - Exact Bingham-Maxwell / Perzyna elasto-visco-plastic (EVP) step-shear response
      (Spangenberg et al., 2021).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable
import numpy as np
from scipy.interpolate import CubicSpline

from ._validation import as_float_array, as_int_param, as_real_float, trapezoid_compat


@dataclass(frozen=True)
class RousselThixotropyParams:
    """Parameters of the Roussel (2006) thixotropic structural-parameter model.

    Governing equations for gdot >= 0:
        d(lambda)/dt = 1 / t_floc - alpha_break * |gdot| * lambda + k_hyd * lambda,
        tau(|gdot|, lambda) = (1 + lambda) * tau_0_dyn + mu_p * |gdot|,
    where 1 / t_floc = a_thix_pa_s / tau_0_dyn ensures static rest build-up
    d(tau_0)/dt = a_thix_pa_s when k_hyd = 0.
    """

    tau_0_dyn: float
    a_thix_pa_s: float
    alpha_break: float
    mu_p: float
    lambda_0: float = 1.0
    k_hyd_1_s: float = 0.0

    def __post_init__(self) -> None:
        as_real_float(self.tau_0_dyn, "tau_0_dyn", positive=True)
        as_real_float(self.a_thix_pa_s, "a_thix_pa_s", non_negative=True)
        as_real_float(self.alpha_break, "alpha_break", non_negative=True)
        as_real_float(self.mu_p, "mu_p", non_negative=True)
        as_real_float(self.lambda_0, "lambda_0", non_negative=True)
        as_real_float(self.k_hyd_1_s, "k_hyd_1_s", non_negative=True)

    @property
    def floc_rate_1_s(self) -> float:
        return self.a_thix_pa_s / self.tau_0_dyn

    def exact_constant_rate_lambda(self, gdot_const: float, t_s: np.ndarray | float) -> np.ndarray | float:
        """Exact analytical solution lambda(t) under constant shear rate |gdot_const|."""
        t_arr = np.asarray(t_s, dtype=float)
        k_decay = self.alpha_break * abs(gdot_const) - self.k_hyd_1_s
        k_build = self.floc_rate_1_s
        if abs(k_decay) <= 1e-14:
            lam = self.lambda_0 + k_build * t_arr
        else:
            lam_eq = k_build / k_decay
            lam = lam_eq + (self.lambda_0 - lam_eq) * np.exp(-k_decay * t_arr)
        return float(lam) if np.ndim(t_s) == 0 else lam


def simulate_roussel_thixotropy(
    params: RousselThixotropyParams,
    t_grid_s: np.ndarray,
    gdot_schedule: Callable[[float], float],
) -> dict[str, np.ndarray]:
    """Integrate d(lambda)/dt via classical fourth-order Runge-Kutta (RK4)."""
    t = np.asarray(t_grid_s, dtype=float)
    n_pts = len(t)
    lam = np.empty(n_pts, dtype=float)
    gdot_out = np.empty(n_pts, dtype=float)
    tau_out = np.empty(n_pts, dtype=float)

    lam[0] = params.lambda_0
    k_build = params.floc_rate_1_s

    def rhs(ti: float, lami: float) -> float:
        gd = abs(float(gdot_schedule(ti)))
        return k_build - (params.alpha_break * gd - params.k_hyd_1_s) * lami

    for i in range(n_pts - 1):
        dt = float(t[i + 1] - t[i])
        ti = float(t[i])
        yi = float(lam[i])
        k1 = rhs(ti, yi)
        k2 = rhs(ti + 0.5 * dt, yi + 0.5 * dt * k1)
        k3 = rhs(ti + 0.5 * dt, yi + 0.5 * dt * k2)
        k4 = rhs(ti + dt, yi + dt * k3)
        lam[i + 1] = max(yi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4), 0.0)

    for i in range(n_pts):
        gd_signed = float(gdot_schedule(float(t[i])))
        gdot_out[i] = gd_signed
        if abs(gd_signed) == 0.0:
            tau_out[i] = 0.0
        else:
            tau_out[i] = np.sign(gd_signed) * ((1.0 + lam[i]) * params.tau_0_dyn + params.mu_p * abs(gd_signed))

    return {
        "t_s": t,
        "lambda": lam,
        "gdot_1_s": gdot_out,
        "tau_pa": tau_out,
        "tau_0_inst_pa": (1.0 + lam) * params.tau_0_dyn,
    }


def _deduplicate_sorted_xy(
    x_sorted: np.ndarray,
    y_sorted: np.ndarray,
    tol: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Collapse duplicate or nearly identical sorted abscissae by averaging their ordinates."""
    if len(x_sorted) == 0:
        raise ValueError("Shear-rate branch cannot be empty.")
    x_uniq: list[float] = []
    y_uniq: list[float] = []
    start = 0
    n_pts = len(x_sorted)
    while start < n_pts:
        end = start + 1
        while end < n_pts and (x_sorted[end] - x_sorted[end - 1]) <= tol:
            end += 1
        x_uniq.append(float(np.mean(x_sorted[start:end])))
        y_uniq.append(float(np.mean(y_sorted[start:end])))
        start = end
    return np.asarray(x_uniq, dtype=float), np.asarray(y_uniq, dtype=float)


def common_abscissa_hysteresis_area(
    gdot_up: np.ndarray,
    tau_up: np.ndarray,
    gdot_down: np.ndarray,
    tau_down: np.ndarray,
    n_eval: int = 400,
) -> float:
    """Compute hysteresis loop area int (tau_up - tau_down) d(gdot) on a common cubic-spline abscissa."""
    n_ev = as_int_param(n_eval, "n_eval", min_value=4)
    gu = as_float_array(gdot_up, "gdot_up")
    tu = as_float_array(tau_up, "tau_up")
    gd = as_float_array(gdot_down, "gdot_down")
    td = as_float_array(tau_down, "tau_down")
    if len(gu) != len(tu) or len(gd) != len(td) or len(gu) < 2 or len(gd) < 2:
        raise ValueError("Upward and downward branches require matching lengths >= 2.")

    iu = np.argsort(gu, kind="mergesort")
    idn = np.argsort(gd, kind="mergesort")
    span = max(float(np.ptp(gu)), float(np.ptp(gd)), 1.0)
    tol_g = 1e-14 * span
    gu_s, tu_s = _deduplicate_sorted_xy(gu[iu], tu[iu], tol_g)
    gd_s, td_s = _deduplicate_sorted_xy(gd[idn], td[idn], tol_g)
    if len(gu_s) < 2 or len(gd_s) < 2:
        raise ValueError("Upward and downward shear-rate branches require at least two distinct abscissae.")

    g_min = max(float(gu_s[0]), float(gd_s[0]))
    g_max = min(float(gu_s[-1]), float(gd_s[-1]))
    if g_max <= g_min:
        raise ValueError("Upward and downward shear-rate branches have empty overlap.")

    cs_up = CubicSpline(gu_s, tu_s)
    cs_down = CubicSpline(gd_s, td_s)
    g_common = np.linspace(g_min, g_max, n_ev)
    diff = cs_up(g_common) - cs_down(g_common)
    return float(trapezoid_compat(diff, g_common))


def simulate_stepped_vs_ramp_protocol(
    params: RousselThixotropyParams,
    gdot_levels: np.ndarray,
    step_hold_s: float = 20.0,
    pre_shear_s: float = 30.0,
    ramp_half_time_s: float = 30.0,
) -> dict[str, object]:
    """Compare Peng et al. (2021) descending multi-step steady protocol against a triangular ramp."""
    levels = np.sort(np.asarray(gdot_levels, dtype=float))[::-1]
    g_max = float(levels[0])
    g_min = float(levels[-1])

    # 1. Continuous triangular ramp (g_min -> g_max -> g_min) without pre-shear
    t_up = np.linspace(1e-3, ramp_half_time_s, 180)
    t_dn = np.linspace(ramp_half_time_s, 2.0 * ramp_half_time_s - 1e-3, 180)
    t_ramp = np.concatenate([t_up, t_dn[1:]])

    def ramp_fn(ti: float) -> float:
        if ti <= ramp_half_time_s:
            return g_min + (g_max - g_min) * (ti / ramp_half_time_s)
        return g_max - (g_max - g_min) * ((ti - ramp_half_time_s) / ramp_half_time_s)

    sim_ramp = simulate_roussel_thixotropy(params, t_ramp, ramp_fn)
    mid = len(t_up)
    loop_area = common_abscissa_hysteresis_area(
        sim_ramp["gdot_1_s"][:mid],
        sim_ramp["tau_pa"][:mid],
        sim_ramp["gdot_1_s"][mid - 1 :],
        sim_ramp["tau_pa"][mid - 1 :],
    )

    # 2. Pre-sheared multi-step descending equilibrium protocol
    total_step_time = pre_shear_s + len(levels) * step_hold_s
    t_step = np.linspace(0.0, total_step_time, int((len(levels) + 2) * 80))

    def step_fn(ti: float) -> float:
        if ti < pre_shear_s:
            return g_max
        idx = min(int((ti - pre_shear_s) / step_hold_s), len(levels) - 1)
        return float(levels[idx])

    sim_step = simulate_roussel_thixotropy(params, t_step, step_fn)
    tau_step_eq = np.empty_like(levels)
    tau_true_ss = np.empty_like(levels)
    for idx, gd_val in enumerate(levels):
        t_end = pre_shear_s + (idx + 1) * step_hold_s
        mask = (t_step >= t_end - 0.35 * step_hold_s) & (t_step <= t_end)
        tau_step_eq[idx] = float(np.mean(sim_step["tau_pa"][mask]))
        if params.k_hyd_1_s >= params.alpha_break * gd_val:
            tau_true_ss[idx] = np.inf
        else:
            lam_ss = params.floc_rate_1_s / (params.alpha_break * gd_val - params.k_hyd_1_s)
            tau_true_ss[idx] = (1.0 + lam_ss) * params.tau_0_dyn + params.mu_p * gd_val

    return {
        "ramp": sim_ramp,
        "loop_area_pa_s": loop_area,
        "step_gdot_1_s": levels,
        "step_tau_measured_pa": tau_step_eq,
        "true_steady_tau_pa": tau_true_ss,
    }


def perzyna_evp_step_response(
    tau_0: float,
    mu_p: float,
    shear_modulus_g: float,
    gdot_const: float,
    t_grid_s: np.ndarray,
) -> np.ndarray:
    """Exact analytical Bingham-Maxwell / Perzyna EVP shear stress tau(t) under constant gdot (Spangenberg 2021)."""
    as_real_float(tau_0, "tau_0", non_negative=True)
    as_real_float(mu_p, "mu_p", positive=True)
    as_real_float(shear_modulus_g, "shear_modulus_g", positive=True)
    as_real_float(gdot_const, "gdot_const")
    t = as_float_array(t_grid_s, "t_grid_s", non_negative=True)
    if abs(gdot_const) == 0.0:
        return np.zeros_like(t)
    agd = abs(gdot_const)
    sgn = np.sign(gdot_const)
    t_yield = tau_0 / (shear_modulus_g * agd)
    t_rel = mu_p / shear_modulus_g
    tau_elastic = shear_modulus_g * agd * t
    tau_vp = tau_0 + mu_p * agd * (1.0 - np.exp(-np.maximum(t - t_yield, 0.0) / t_rel))
    return sgn * np.where(t <= t_yield, tau_elastic, tau_vp)
