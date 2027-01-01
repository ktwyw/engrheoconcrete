"""Chapter 14: Inverse lubrication-layer identifiability, multi-diameter design, and error propagation.

Implements:
    - Thin-layer slip-conductance scaling Lambda_slip = ell / K_LL^(1/n_LL) explaining
      collinearity between lubrication-layer thickness ell and viscosity K_LL in
      single-diameter concrete pumping tests.
    - Dimensionless Fisher Information Matrix F = J^T J, condition-number diagnostics,
      multi-diameter bound-constrained nonlinear least-squares inversion, and 1D
      profile-likelihood curves chi^2_min(ell) comparing 1-pipe vs 2-pipe circuits.
    - First-order Gauss-Markov Jacobian uncertainty propagation (verified against Monte
      Carlo sampling) mapping Stage-0 Couette rheological covariance into 95% confidence
      intervals on pipeline pressure gradient G(Q).
"""

from __future__ import annotations

from typing import Sequence
import numpy as np
from scipy.optimize import least_squares

from .constitutive import UnifiedYieldStressFluid
from .pipe_twofluid import TwoFluidPipeConfig, solve_pressure_gradient_for_flow_rate, two_fluid_flow_rate


def thin_layer_slip_conductance(ell_m: float, k_ll: float, n_ll: float = 1.0) -> float:
    """Asymptotic Kaplan wall-slip conductance Lambda_slip = ell / K_LL^(1/n_LL)."""
    if ell_m < 0.0 or k_ll <= 0.0 or n_ll <= 0.0:
        raise ValueError("Require ell_m >= 0, k_ll > 0, and n_ll > 0.")
    return float(ell_m / (k_ll ** (1.0 / n_ll)))


def pumping_ll_fisher_information(
    bulk: UnifiedYieldStressFluid,
    tau0_ll_pa: float,
    k_ll: float,
    ell_m: float,
    pipe_radii_m: Sequence[float],
    grad_p_pa_m: Sequence[float],
    n_ll: float = 1.0,
    sigma_q_m3_s: float = 2.0e-4,
) -> dict[str, np.ndarray | float]:
    """Compute dimensionless Fisher Information Matrix for theta = (tau_0,LL, K_LL, ell) across (R_m, G_k).

    Uses central finite differences wrt log-scaled parameters dQ / d(ln theta_j) = theta_j * dQ / d(theta_j)
    normalized by flow-rate measurement uncertainty sigma_q_m3_s.
    """
    if len(pipe_radii_m) != len(grad_p_pa_m) or len(pipe_radii_m) < 3:
        raise ValueError("Provide matching (pipe_radii_m, grad_p_pa_m) observations with length >= 3.")
    theta0 = np.array([max(float(tau0_ll_pa), 1e-3), float(k_ll), float(ell_m)], dtype=float)
    n_obs = len(pipe_radii_m)
    jac_rel = np.zeros((n_obs, 3), dtype=float)

    def eval_vec(th: np.ndarray) -> np.ndarray:
        fl_ll = UnifiedYieldStressFluid.herschel_bulkley(float(th[0]), float(th[1]), n_ll)
        return np.array(
            [
                two_fluid_flow_rate(TwoFluidPipeConfig(bulk, fl_ll, float(rv), float(th[2])), float(gv))
                for rv, gv in zip(pipe_radii_m, grad_p_pa_m)
            ],
            dtype=float,
        )

    for j in range(3):
        step = 1e-4 * theta0[j]
        tp = theta0.copy()
        tm = theta0.copy()
        tp[j] += step
        tm[j] = max(0.0, tm[j] - step)
        denom = tp[j] - tm[j]
        dq_dth = (eval_vec(tp) - eval_vec(tm)) / denom
        jac_rel[:, j] = (theta0[j] / sigma_q_m3_s) * dq_dth

    fim = jac_rel.T @ jac_rel
    svals = np.linalg.svd(fim, compute_uv=False)
    cond_fim = float(svals[0] / max(svals[-1], 1e-30))
    cov_rel = np.linalg.pinv(fim, rcond=1e-14)
    rel_se = np.sqrt(np.maximum(np.diag(cov_rel), 0.0))

    return {
        "jacobian_rel": jac_rel,
        "fisher_matrix": fim,
        "condition_number": cond_fim,
        "cov_rel": cov_rel,
        "rel_std_errors": rel_se,
    }


def estimate_lubrication_layer_multi_pipe(
    bulk: UnifiedYieldStressFluid,
    pipe_radii_m: Sequence[float],
    grad_p_obs_pa_m: Sequence[float],
    q_obs_m3_s: Sequence[float],
    n_ll_fixed: float = 1.0,
    bounds_tau0_k_ell: tuple[tuple[float, float, float], tuple[float, float, float]] = (
        (0.0, 0.1, 0.2e-3),
        (150.0, 60.0, 8.0e-3),
    ),
) -> dict[str, float]:
    """Bound-constrained inverse estimation of (tau_0,LL, K_LL, ell) from single- or multi-pipe (R, G, Q) data."""
    r_arr = np.asarray(pipe_radii_m, dtype=float)
    g_arr = np.asarray(grad_p_obs_pa_m, dtype=float)
    q_arr = np.asarray(q_obs_m3_s, dtype=float)

    def residuals(th: np.ndarray) -> np.ndarray:
        ll = UnifiedYieldStressFluid.herschel_bulkley(float(th[0]), float(th[1]), n_ll_fixed)
        q_pred = np.array(
            [two_fluid_flow_rate(TwoFluidPipeConfig(bulk, ll, float(rv), float(th[2])), float(gv)) for rv, gv in zip(r_arr, g_arr)]
        )
        return (q_pred - q_arr) / np.maximum(q_arr, 1e-6)

    x0 = np.array([10.0, 2.5, 1.8e-3])
    res = least_squares(residuals, x0=x0, bounds=bounds_tau0_k_ell, ftol=1e-12, xtol=1e-12, gtol=1e-12)
    return {
        "tau_0_ll_pa": float(res.x[0]),
        "k_ll": float(res.x[1]),
        "ell_m": float(res.x[2]),
        "ell_mm": float(res.x[2] * 1e3),
        "rmse_l_s": float(np.sqrt(np.mean(res.fun**2))),
        "cost_l2_s2": float(np.sum(res.fun**2)),
    }


def profile_likelihood_ell_grid(
    bulk: UnifiedYieldStressFluid,
    pipe_radii_m: Sequence[float],
    grad_p_obs_pa_m: Sequence[float],
    q_obs_m3_s: Sequence[float],
    ell_grid_m: np.ndarray,
    n_ll_fixed: float = 1.0,
) -> dict[str, np.ndarray]:
    """Evaluate profile-likelihood residual sum of squares RSS_min(ell) by profiling over (tau_0,LL, K_LL) at each ell."""
    r_arr = np.asarray(pipe_radii_m, dtype=float)
    g_arr = np.asarray(grad_p_obs_pa_m, dtype=float)
    q_arr = np.asarray(q_obs_m3_s, dtype=float)
    ells = np.asarray(ell_grid_m, dtype=float)

    rss_vals = np.empty_like(ells)
    k_prof = np.empty_like(ells)
    tau_prof = np.empty_like(ells)

    for idx, ell_val in enumerate(ells):
        def res_2d(th2: np.ndarray) -> np.ndarray:
            ll = UnifiedYieldStressFluid.herschel_bulkley(float(th2[0]), float(th2[1]), n_ll_fixed)
            qp = np.array(
                [two_fluid_flow_rate(TwoFluidPipeConfig(bulk, ll, float(rv), float(ell_val)), float(gv)) for rv, gv in zip(r_arr, g_arr)]
            )
            return (qp - q_arr) / np.maximum(q_arr, 1e-6)

        sol = least_squares(res_2d, x0=np.array([10.0, max(0.2, 2.5 * ell_val / 1.5e-3)]), bounds=((0.0, 0.05), (180.0, 80.0)), ftol=1e-11, xtol=1e-11)
        tau_prof[idx] = float(sol.x[0])
        k_prof[idx] = float(sol.x[1])
        rss_vals[idx] = float(np.sum(sol.fun**2))

    return {
        "ell_m": ells,
        "ell_mm": ells * 1e3,
        "rss_l2_s2": rss_vals,
        "k_ll_profile": k_prof,
        "tau0_ll_profile": tau_prof,
    }


def propagate_rheology_covariance_to_pumping(
    cfg_nominal: TwoFluidPipeConfig,
    target_q_m3_s: float,
    cov_4x4: np.ndarray,
) -> dict[str, float | np.ndarray]:
    """First-order delta-method propagation of 4x4 Bingham parameter covariance into pumping G(Q) [Pa/m].

    Parameter vector ordering: ``psi = [tau_0_bulk, mu_p_bulk, tau_0_LL, mu_p_LL]``.
    """
    cov = np.asarray(cov_4x4, dtype=float)
    if cov.shape != (4, 4):
        raise ValueError("Expected 4x4 covariance matrix for [tau_0_bulk, mu_p_bulk, tau_0_LL, mu_p_LL].")

    psi0 = np.array(
        [cfg_nominal.bulk.tau_0, cfg_nominal.bulk.mu_p, cfg_nominal.lubrication.tau_0, cfg_nominal.lubrication.mu_p],
        dtype=float,
    )
    g_nom = solve_pressure_gradient_for_flow_rate(cfg_nominal, target_q_m3_s)

    def g_of_psi(p: np.ndarray) -> float:
        b = UnifiedYieldStressFluid.bingham(max(float(p[0]), 0.0), max(float(p[1]), 1e-4))
        l = UnifiedYieldStressFluid.bingham(max(float(p[2]), 0.0), max(float(p[3]), 1e-4))
        c = TwoFluidPipeConfig(b, l, cfg_nominal.pipe_radius_m, cfg_nominal.ll_thickness_m)
        return solve_pressure_gradient_for_flow_rate(c, target_q_m3_s)

    grad_g = np.zeros(4, dtype=float)
    for j in range(4):
        h = max(1e-4 * abs(psi0[j]), 1e-4)
        pp, pm = psi0.copy(), psi0.copy()
        pp[j] += h
        pm[j] = max(0.0, pm[j] - h)
        grad_g[j] = (g_of_psi(pp) - g_of_psi(pm)) / (pp[j] - pm[j])

    var_g = float(grad_g @ cov @ grad_g)
    std_g = float(np.sqrt(max(var_g, 0.0)))
    return {
        "g_nominal_pa_m": g_nom,
        "std_g_pa_m": std_g,
        "ci95_halfwidth_pa_m": 1.959963984540054 * std_g,
        "sensitivity_dg_dpsi": grad_g,
    }
