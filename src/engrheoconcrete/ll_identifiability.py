"""Chapter 14: Inverse lubrication-layer identifiability, multi-diameter design, and error propagation.

Implements:
    - Thin-layer slip-conductance scaling Lambda_slip = ell / K_LL^(1/n_LL) explaining
      collinearity between lubrication-layer thickness ell and viscosity K_LL in
      single-diameter concrete pumping tests.
    - Dimensionless Fisher Information Matrix F = J^T J, eigenvalue/condition-number
      diagnostics, multi-diameter bound-constrained nonlinear least-squares inversion,
      and 1D profile-likelihood curves chi^2_min(ell) comparing 1-pipe vs 2-pipe circuits.
    - First-order Gauss-Markov Jacobian uncertainty propagation (verified against Monte
      Carlo sampling) mapping Stage-0 Couette rheological covariance into 95% confidence
      intervals on pipeline pressure gradient G(Q).
"""

from __future__ import annotations

from typing import Sequence
import numpy as np
from scipy.optimize import least_squares

from ._validation import as_real_float
from .constitutive import UnifiedYieldStressFluid
from .pipe_twofluid import TwoFluidPipeConfig, solve_pressure_gradient_for_flow_rate, two_fluid_flow_rate


def thin_layer_slip_conductance(ell_m: float, k_ll: float, n_ll: float = 1.0) -> float:
    """Asymptotic Kaplan wall-slip conductance Lambda_slip = ell / K_LL^(1/n_LL)."""
    as_real_float(ell_m, "ell_m", non_negative=True)
    as_real_float(k_ll, "k_ll", positive=True)
    as_real_float(n_ll, "n_ll", positive=True)
    return float(ell_m / (k_ll ** (1.0 / n_ll)))


def pumping_ll_fisher_information(
    bulk: UnifiedYieldStressFluid,
    tau0_ll_pa: float,
    k_ll: float,
    ell_m: float,
    pipe_radii_m: Sequence[float],
    grad_p_pa_m: Sequence[float],
    n_ll: float = 1.0,
    sigma_q_m3_s: float | np.ndarray | None = None,
    sigma_q_rel: float | None = 0.01,
) -> dict[str, np.ndarray | float]:
    """Compute dimensionless Fisher Information Matrix for theta = (tau_0,LL, K_LL, ell) across (R_m, G_k).

    Uses central finite differences with respect to log-scaled parameters
    dQ / d(ln theta_j) = theta_scale_j * dQ / d(theta_j), normalized by flow-rate
    measurement uncertainty ``sigma_i = sigma_q_rel * Q_i`` (when ``sigma_q_m3_s`` is
    ``None``) or explicit scalar/vector ``sigma_q_m3_s``.
    """
    if len(pipe_radii_m) != len(grad_p_pa_m) or len(pipe_radii_m) < 3:
        raise ValueError("Provide matching (pipe_radii_m, grad_p_pa_m) observations with length >= 3.")
    if tau0_ll_pa < 0.0 or k_ll <= 0.0 or ell_m <= 0.0 or n_ll <= 0.0:
        raise ValueError("Require tau0_ll_pa >= 0, k_ll > 0, ell_m > 0, and n_ll > 0.")

    r_arr = np.asarray(pipe_radii_m, dtype=float)
    g_arr = np.asarray(grad_p_pa_m, dtype=float)
    n_obs = len(r_arr)

    theta0 = np.array([float(tau0_ll_pa), float(k_ll), float(ell_m)], dtype=float)
    stress_floor = 1e-3 * max(
        bulk.tau_0,
        0.5 * float(np.max(g_arr * r_arr)),
        1e-30,
    )
    theta_scale = np.array(
        [
            theta0[0] if theta0[0] > 0.0 else stress_floor,
            theta0[1],
            theta0[2],
        ],
        dtype=float,
    )

    def eval_vec(th: np.ndarray) -> np.ndarray:
        fl_ll = UnifiedYieldStressFluid.herschel_bulkley(float(th[0]), float(th[1]), n_ll)
        return np.array(
            [
                two_fluid_flow_rate(TwoFluidPipeConfig(bulk, fl_ll, float(rv), float(th[2])), float(gv))
                for rv, gv in zip(r_arr, g_arr)
            ],
            dtype=float,
        )

    q0 = eval_vec(theta0)
    if sigma_q_m3_s is None:
        rel_err = 0.01 if sigma_q_rel is None else float(sigma_q_rel)
        if rel_err <= 0.0:
            raise ValueError("sigma_q_rel must be strictly positive.")
        sigma_vec = rel_err * np.maximum(q0, 1e-30)
    else:
        sig_arr = np.asarray(sigma_q_m3_s, dtype=float)
        if np.any(sig_arr <= 0.0):
            raise ValueError("sigma_q_m3_s must be strictly positive.")
        sigma_vec = np.broadcast_to(sig_arr, (n_obs,)).astype(float)

    jac_rel = np.zeros((n_obs, 3), dtype=float)
    for j in range(3):
        step = 1e-4 * theta_scale[j]
        tp = theta0.copy()
        tm = theta0.copy()
        tp[j] += step
        tm[j] = max(0.0, tm[j] - step)
        if j == 2:
            r_min = float(np.min(r_arr))
            tp[2] = min(tp[2], 0.999 * r_min)
        denom = tp[j] - tm[j]
        dq_dth = (eval_vec(tp) - eval_vec(tm)) / denom
        jac_rel[:, j] = (theta_scale[j] / sigma_vec) * dq_dth

    fim = jac_rel.T @ jac_rel
    svals = np.linalg.svd(fim, compute_uv=False)
    s_max = max(float(svals[0]), 1e-30)
    cond_fim = float(s_max / max(float(svals[-1]), 1e-30 * s_max))

    eigvals, eigvecs = np.linalg.eigh(fim)
    lam_max = max(float(eigvals[-1]), 1e-30)
    eigvals_safe = np.where(eigvals <= 1e-14 * lam_max, 1e-30 * lam_max, eigvals)
    cov_rel = (eigvecs / eigvals_safe) @ eigvecs.T
    rel_se = np.sqrt(np.maximum(np.diag(cov_rel), 0.0))

    return {
        "jacobian_rel": jac_rel,
        "fisher_matrix": fim,
        "condition_number": cond_fim,
        "cov_rel": cov_rel,
        "rel_std_errors": rel_se,
    }


def _infer_ll_parameter_scales(
    bulk: UnifiedYieldStressFluid,
    r_arr: np.ndarray,
    g_arr: np.ndarray,
    q_arr: np.ndarray,
    n_ll_fixed: float,
) -> tuple[float, float, float, float]:
    """Return scale-covariant characteristic (tau_w_typ, tau_w_max, k_scale, r_min)."""
    tau_w_obs = 0.5 * g_arr * r_arr
    tau_w_typ = max(float(np.median(tau_w_obs)), bulk.tau_0, 1e-30)
    tau_w_max = max(float(np.max(tau_w_obs)), bulk.tau_0, 1e-30)
    gdot_app_typ = max(float(np.median(4.0 * np.maximum(q_arr, 1e-30) / (np.pi * (r_arr**3)))), 1e-30)
    k_scale = max(tau_w_typ / (gdot_app_typ**n_ll_fixed), 1e-30)
    r_min = float(np.min(r_arr))
    return tau_w_typ, tau_w_max, k_scale, r_min


def estimate_lubrication_layer_multi_pipe(
    bulk: UnifiedYieldStressFluid,
    pipe_radii_m: Sequence[float],
    grad_p_obs_pa_m: Sequence[float],
    q_obs_m3_s: Sequence[float],
    n_ll_fixed: float = 1.0,
    bounds_tau0_k_ell: tuple[tuple[float, float, float], tuple[float, float, float]] | None = None,
) -> dict[str, float]:
    """Bound-constrained inverse estimation of (tau_0,LL, K_LL, ell) from single- or multi-pipe (R, G, Q) data."""
    r_arr = np.asarray(pipe_radii_m, dtype=float)
    g_arr = np.asarray(grad_p_obs_pa_m, dtype=float)
    q_arr = np.asarray(q_obs_m3_s, dtype=float)
    if len(r_arr) != len(g_arr) or len(r_arr) != len(q_arr) or len(r_arr) < 3:
        raise ValueError("Require matching (pipe_radii_m, grad_p_obs_pa_m, q_obs_m3_s) arrays of length >= 3.")

    tau_w_typ, tau_w_max, k_scale, r_min = _infer_ll_parameter_scales(bulk, r_arr, g_arr, q_arr, n_ll_fixed)
    if bounds_tau0_k_ell is None:
        lo_arr = np.array([0.0, 1e-4 * k_scale, min(0.2e-3, 1e-2 * r_min)], dtype=float)
        hi_arr = np.array([1.5 * tau_w_max, 50.0 * k_scale, min(8.0e-3, 0.48 * r_min)], dtype=float)
    else:
        lo_arr = np.asarray(bounds_tau0_k_ell[0], dtype=float)
        hi_arr = np.asarray(bounds_tau0_k_ell[1], dtype=float)
        hi_arr = hi_arr.copy()
        hi_arr[2] = min(hi_arr[2], 0.99 * r_min)

    if np.any(hi_arr <= lo_arr):
        raise ValueError("Upper bounds must strictly exceed lower bounds.")

    q_denom = np.maximum(q_arr, 1e-30)

    def residuals(th: np.ndarray) -> np.ndarray:
        ll_fl = UnifiedYieldStressFluid.herschel_bulkley(float(th[0]), float(th[1]), n_ll_fixed)
        q_pred = np.array(
            [two_fluid_flow_rate(TwoFluidPipeConfig(bulk, ll_fl, float(rv), float(th[2])), float(gv)) for rv, gv in zip(r_arr, g_arr)]
        )
        return (q_pred - q_arr) / q_denom

    x0_raw = np.array([0.02 * tau_w_typ, 0.25 * k_scale, min(1.8e-3, 0.10 * r_min)], dtype=float)
    margin = 1e-6 * np.maximum(hi_arr - lo_arr, 1e-30)
    x0 = np.clip(x0_raw, lo_arr + margin, hi_arr - margin)
    x_scale = np.array([max(0.05 * tau_w_typ, 1e-30), max(0.25 * k_scale, 1e-30), max(x0[2], 1e-30)], dtype=float)

    res = least_squares(
        residuals,
        x0=x0,
        bounds=(lo_arr, hi_arr),
        x_scale=x_scale,
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    rmse_rel = float(np.sqrt(np.mean(res.fun**2)))
    rss_rel = float(np.sum(res.fun**2))
    return {
        "tau_0_ll_pa": float(res.x[0]),
        "k_ll": float(res.x[1]),
        "ell_m": float(res.x[2]),
        "ell_mm": float(res.x[2] * 1e3),
        "rmse_rel": rmse_rel,
        "rss_rel": rss_rel,
        "rmse_l_s": rmse_rel,
        "cost_l2_s2": rss_rel,
    }


def profile_likelihood_ell_grid(
    bulk: UnifiedYieldStressFluid,
    pipe_radii_m: Sequence[float],
    grad_p_obs_pa_m: Sequence[float],
    q_obs_m3_s: Sequence[float],
    ell_grid_m: np.ndarray,
    n_ll_fixed: float = 1.0,
    bounds_tau0_k: tuple[tuple[float, float], tuple[float, float]] | None = None,
) -> dict[str, np.ndarray]:
    """Evaluate profile-likelihood residual sum of squares RSS_min(ell) by profiling over (tau_0,LL, K_LL) at each ell."""
    r_arr = np.asarray(pipe_radii_m, dtype=float)
    g_arr = np.asarray(grad_p_obs_pa_m, dtype=float)
    q_arr = np.asarray(q_obs_m3_s, dtype=float)
    ells = np.asarray(ell_grid_m, dtype=float)

    tau_w_typ, tau_w_max, k_scale, _r_min = _infer_ll_parameter_scales(bulk, r_arr, g_arr, q_arr, n_ll_fixed)
    if bounds_tau0_k is None:
        lo_2d = np.array([0.0, 1e-4 * k_scale], dtype=float)
        hi_2d = np.array([1.5 * tau_w_max, 80.0 * k_scale], dtype=float)
    else:
        lo_2d = np.asarray(bounds_tau0_k[0], dtype=float)
        hi_2d = np.asarray(bounds_tau0_k[1], dtype=float)

    margin = 1e-6 * np.maximum(hi_2d - lo_2d, 1e-30)
    q_denom = np.maximum(q_arr, 1e-30)
    ell_ref = max(float(np.median(ells)), 1e-30)

    rss_vals = np.empty_like(ells)
    k_prof = np.empty_like(ells)
    tau_prof = np.empty_like(ells)

    for idx, ell_val in enumerate(ells):
        def res_2d(th2: np.ndarray) -> np.ndarray:
            ll_fl = UnifiedYieldStressFluid.herschel_bulkley(float(th2[0]), float(th2[1]), n_ll_fixed)
            qp = np.array(
                [two_fluid_flow_rate(TwoFluidPipeConfig(bulk, ll_fl, float(rv), float(ell_val)), float(gv)) for rv, gv in zip(r_arr, g_arr)]
            )
            return (qp - q_arr) / q_denom

        x0_raw = np.array([0.02 * tau_w_typ, 0.25 * k_scale * (float(ell_val) / ell_ref)], dtype=float)
        x0 = np.clip(x0_raw, lo_2d + margin, hi_2d - margin)
        x_scale = np.array([max(0.05 * tau_w_typ, 1e-30), max(x0[1], 1e-30)], dtype=float)
        sol = least_squares(
            res_2d,
            x0=x0,
            bounds=(lo_2d, hi_2d),
            x_scale=x_scale,
            ftol=1e-11,
            xtol=1e-11,
        )
        tau_prof[idx] = float(sol.x[0])
        k_prof[idx] = float(sol.x[1])
        rss_vals[idx] = float(np.sum(sol.fun**2))

    return {
        "ell_m": ells,
        "ell_mm": ells * 1e3,
        "rss_rel": rss_vals,
        "rmse_rel": np.sqrt(rss_vals / max(len(q_arr), 1)),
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

    visc_ref = max(cfg_nominal.bulk.mu_p, cfg_nominal.lubrication.mu_p, 1e-300)
    stress_ref = max(cfg_nominal.bulk.tau_0, cfg_nominal.lubrication.tau_0, visc_ref, 1e-300)
    scale_refs = (stress_ref, visc_ref, stress_ref, visc_ref)
    mu_floor = 1e-30 * visc_ref

    def g_of_psi(p: np.ndarray) -> float:
        bulk_fl = UnifiedYieldStressFluid.bingham(max(float(p[0]), 0.0), max(float(p[1]), mu_floor))
        ll_fl = UnifiedYieldStressFluid.bingham(max(float(p[2]), 0.0), max(float(p[3]), mu_floor))
        cfg_p = TwoFluidPipeConfig(bulk_fl, ll_fl, cfg_nominal.pipe_radius_m, cfg_nominal.ll_thickness_m)
        return solve_pressure_gradient_for_flow_rate(cfg_p, target_q_m3_s)

    grad_g = np.zeros(4, dtype=float)
    for j in range(4):
        h = 1e-4 * abs(psi0[j]) if psi0[j] != 0.0 else 1e-6 * scale_refs[j]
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
