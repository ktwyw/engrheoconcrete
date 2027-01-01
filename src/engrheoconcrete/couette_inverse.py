"""Chapter 04: Partial-plug viscometry, Tikhonov nonparametric inversion, and uncertainty.

Implements:
    - Exact parametric Krieger-Elrod Couette inversion retaining partially plugged
      low-speed measurements (Skadsem & Saasen, 2019).
    - Yeow, Ko & Tang (2000) model-free Tikhonov regularization reconstructing the
      viscometric curve gdot(tau) on a log-stress mesh without assuming a parametric
      constitutive law in advance.
    - Heirman et al. (2009) first-order Student-t 95% confidence interval propagation
      and Peng et al. (2021) plug-pruned Parabolic regression.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares, lsq_linear
from scipy.stats import t as student_t

from .constitutive import UnifiedYieldStressFluid
from .couette import CouetteGeometry, couette_torque_for_speed


def convert_heirman_2009_with_ci(
    geom: CouetteGeometry,
    g_hb: float,
    h_hb: float,
    j_idx: float,
    delta_g: float = 0.0,
    delta_h: float = 0.0,
    delta_j: float = 0.0,
    cov_hj: float = 0.0,
    n_obs: int = 540,
) -> dict[str, float]:
    """Convert (G_HB, H_HB, J) into (tau_0, K, n) and 95% CIs (Heirman et al., 2009 Eqs. 7-9, 17-22)."""
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m
    inv_r2 = 1.0 / r1**2 - 1.0 / r2**2
    n_val = float(j_idx)
    tau_0 = (g_hb / (4.0 * np.pi * h)) * inv_r2 / np.log(r2 / r1)

    r1_p, r2_p = r1 ** (2.0 / n_val), r2 ** (2.0 / n_val)
    inv_rn = 1.0 / r1_p - 1.0 / r2_p
    k_val = (h_hb / ((2.0 ** (2.0 * n_val + 1.0)) * (np.pi ** (n_val + 1.0)) * h)) * (n_val**n_val) * (inv_rn**n_val)

    d_tau0 = (tau_0 / g_hb) * delta_g if g_hb > 0.0 else 0.0
    t_crit = float(student_t.ppf(0.975, max(n_obs - 3, 1)))
    sig_h = delta_h / t_crit if delta_h > 0.0 else 0.0
    sig_n = delta_j / t_crit if delta_j > 0.0 else 0.0

    dk_dh = k_val / h_hb
    dk_dn = k_val * (
        1.0
        + np.log((n_val / (4.0 * np.pi)) * inv_rn)
        + (2.0 / n_val) * (r2_p * np.log(r1) - r1_p * np.log(r2)) / (r2_p - r1_p)
    )
    var_k = (dk_dh**2) * (sig_h**2) + 2.0 * dk_dh * dk_dn * cov_hj + (dk_dn**2) * (sig_n**2)
    return {
        "tau_0_pa": float(tau_0),
        "k_pa_sn": float(k_val),
        "n_idx": float(n_val),
        "ci95_tau_0_pa": float(d_tau0),
        "ci95_k_pa_sn": float(t_crit * np.sqrt(max(var_k, 0.0))),
        "ci95_n_idx": float(delta_j),
    }


def fit_couette_parametric_exact(
    geom: CouetteGeometry,
    speed_rps: np.ndarray,
    torque_nm: np.ndarray,
    model: str = "hb",
) -> dict[str, object]:
    """Exact Krieger-Elrod nonlinear least-squares Couette inversion (retains partial-plug points)."""
    n_obs = np.asarray(speed_rps, dtype=float)
    t_obs = np.asarray(torque_nm, dtype=float)
    if len(n_obs) != len(t_obs) or len(n_obs) < 2:
        raise ValueError("Require matching speed_rps and torque_nm arrays of length >= 2.")

    area_in = 2.0 * np.pi * geom.h_eff_m * (geom.r_inner_m**2)
    t_scale = max(float(np.max(np.abs(t_obs))), 1e-300)
    tau_scale = t_scale / area_in
    n_scale = max(float(np.max(np.abs(n_obs))), 1e-12)
    gdot_scale = 4.0 * np.pi * n_scale / max(1.0 - geom.kappa**2, 1e-4)
    visc_scale = tau_scale / gdot_scale
    c_scale = visc_scale / gdot_scale

    g_init, h_init = np.linalg.lstsq(np.column_stack([np.ones_like(n_obs), n_obs]), t_obs, rcond=None)[0]
    inv_r2 = 1.0 / geom.r_inner_m**2 - 1.0 / geom.r_outer_m**2
    tau0_raw = (g_init / (4.0 * np.pi * geom.h_eff_m)) * inv_r2 / np.log(geom.r_outer_m / geom.r_inner_m)
    mu_raw = (h_init / (8.0 * np.pi**2 * geom.h_eff_m)) * inv_r2
    u_tau0 = float(np.clip(tau0_raw / tau_scale, 1e-3, 5.0))
    u_mu = float(np.clip(mu_raw / visc_scale, 1e-3, 5.0))

    if model == "bingham":
        u0 = np.array([u_tau0, u_mu], dtype=float)
        lb, ub = [0.0, 1e-10], [1e4, 1e5]

        def build_fl(u: np.ndarray) -> UnifiedYieldStressFluid:
            return UnifiedYieldStressFluid.bingham(u[0] * tau_scale, u[1] * visc_scale)

    elif model == "hb":
        u0 = np.array([u_tau0, u_mu, 1.0], dtype=float)
        lb, ub = [0.0, 1e-10, 0.15], [1e4, 1e6, 3.0]

        def build_fl(u: np.ndarray) -> UnifiedYieldStressFluid:
            return UnifiedYieldStressFluid.herschel_bulkley(u[0] * tau_scale, u[1] * visc_scale, u[2])

    elif model == "mod_bingham":
        u0 = np.array([u_tau0, u_mu, 0.05], dtype=float)
        lb, ub = [0.0, 1e-10, 0.0], [1e4, 1e5, 1e5]

        def build_fl(u: np.ndarray) -> UnifiedYieldStressFluid:
            return UnifiedYieldStressFluid.modified_bingham(
                u[0] * tau_scale, u[1] * visc_scale, u[2] * c_scale
            )

    else:
        raise ValueError(f"Unsupported parametric model {model!r}.")

    def _resid(u: np.ndarray) -> np.ndarray:
        fl_cur = build_fl(u)
        t_pred_cur = np.array([couette_torque_for_speed(fl_cur, geom, float(nv)) for nv in n_obs])
        return (t_pred_cur - t_obs) / t_scale

    res = least_squares(
        _resid,
        x0=u0,
        bounds=(lb, ub),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    fl_best = build_fl(res.x)
    t_pred = np.array([couette_torque_for_speed(fl_best, geom, float(nv)) for nv in n_obs])
    n_plug = int(np.sum((np.abs(t_obs) / (2.0 * np.pi * geom.h_eff_m * geom.r_outer_m**2)) < fl_best.tau_0))
    return {
        "fluid": fl_best,
        "rmse_torque_nm": float(np.sqrt(np.mean((t_pred - t_obs) ** 2))),
        "n_plugged_points_retained": n_plug,
        "converged": bool(res.success),
    }


def fit_heirman_decoupled_hb(
    geom: CouetteGeometry,
    speed_rps: np.ndarray,
    torque_nm: np.ndarray,
) -> dict[str, object]:
    """Fit T = G_HB + H_HB * N^J and convert via Heirman et al. (2008 Eqs. 19, 23, 24)."""
    n_obs = np.asarray(speed_rps, dtype=float)
    t_obs = np.asarray(torque_nm, dtype=float)
    if np.any(n_obs < 0.0) or np.any(t_obs < 0.0):
        raise ValueError("fit_heirman_decoupled_hb requires non-negative speed_rps and torque_nm.")
    t_scale = max(float(np.max(t_obs)), 1e-300)
    n_scale = max(float(np.max(n_obs)), 1e-12)
    n_norm = n_obs / n_scale
    t_norm = t_obs / t_scale

    u0 = [
        max(float(np.min(t_norm)) * 0.7, 0.0),
        max(float(np.ptp(t_norm)), 0.05),
        1.0,
    ]
    res = least_squares(
        lambda u: (u[0] + u[1] * np.power(n_norm, u[2])) - t_norm,
        x0=u0,
        bounds=([0.0, 1e-12, 0.15], [1e3, 1e5, 3.0]),
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    g_hb = float(res.x[0] * t_scale)
    j_idx = float(res.x[2])
    h_hb = float(res.x[1] * t_scale / (n_scale**j_idx))
    conv = convert_heirman_2009_with_ci(geom, g_hb, h_hb, j_idx)
    return {
        "fluid": UnifiedYieldStressFluid.herschel_bulkley(conv["tau_0_pa"], conv["k_pa_sn"], conv["n_idx"]),
        "g_hb": g_hb,
        "h_hb": h_hb,
        "j_idx": j_idx,
    }


def fit_parabolic_plug_pruned(
    geom: CouetteGeometry,
    speed_rps: np.ndarray,
    torque_nm: np.ndarray,
    prune_plug: bool = True,
) -> dict[str, float | int]:
    """Peng et al. (2021) iterative plug-pruned Parabolic Couette dynamic yield stress estimator."""
    order = np.argsort(torque_nm)
    n_cur = np.asarray(speed_rps, dtype=float)[order]
    t_cur = np.asarray(torque_nm, dtype=float)[order]
    h, r1, r2 = geom.h_eff_m, geom.r_inner_m, geom.r_outer_m

    c0 = np.log(r2 / r1)
    c1 = (1.0 / (4.0 * np.pi * h)) * (1.0 / r1**2 - 1.0 / r2**2)
    c2 = (1.0 / (16.0 * np.pi**2 * h**2)) * (1.0 / r1**4 - 1.0 / r2**4)

    removed = 0
    tau_0_p = a_p = b_p = c_p = 0.0
    while len(t_cur) >= 4:
        t_scale = max(float(np.max(np.abs(t_cur))), 1e-300)
        t_norm = t_cur / t_scale
        design_norm = np.column_stack([np.full_like(t_norm, c0), t_norm, t_norm**2])
        alpha_0, alpha_1, alpha_2 = np.linalg.lstsq(design_norm, 2.0 * np.pi * n_cur, rcond=None)[0]
        a_p = float(alpha_0)
        b_p = float(alpha_1 / (c1 * t_scale))
        c_p = float(alpha_2 / (c2 * (t_scale**2)))
        tau_ref = t_scale / (2.0 * np.pi * h * r1**2)
        b_nd = b_p * tau_ref
        c_nd = c_p * (tau_ref**2)
        disc_nd = max(b_nd**2 - 4.0 * a_p * c_nd, 0.0)
        if b_nd >= 0.0 and (b_nd + np.sqrt(disc_nd)) > 0.0:
            tau_0_nd = (-2.0 * a_p) / (b_nd + np.sqrt(disc_nd))
        elif abs(c_nd) > 1e-14 * max(abs(b_nd), abs(a_p), 1e-300):
            tau_0_nd = (-b_nd + np.sqrt(disc_nd)) / (2.0 * c_nd)
        else:
            tau_0_nd = -a_p / b_nd if b_nd != 0.0 else 0.0
        tau_0_p = float(tau_0_nd * tau_ref)
        if prune_plug and (t_cur[0] / (2.0 * np.pi * h * r2**2)) < tau_0_p and len(t_cur) > 4:
            t_cur, n_cur = t_cur[1:], n_cur[1:]
            removed += 1
        else:
            break
    return {
        "tau_0_parabolic_pa": tau_0_p,
        "a_param": float(a_p),
        "b_param": float(b_p),
        "c_param": float(c_p),
        "n_points_removed": removed,
    }


def tikhonov_couette_nonparametric(
    geom: CouetteGeometry,
    speed_rps: np.ndarray,
    torque_nm: np.ndarray,
    reg_lambda: float = 1e-2,
    n_tau_nodes: int = 70,
) -> dict[str, np.ndarray | float]:
    """Model-free Tikhonov regularization for the Couette Volterra integral equation (Yeow et al., 2000).

    Discretizes Omega_k = (1/2) * int_{ln(tau_{2,k})}^{ln(tau_{1,k})} gdot(s) ds
    on a uniform log-stress grid s_j = ln(tau_j) with non-negativity and exact
    monotonicity gdot_0 <= gdot_1 <= ... <= gdot_{M-1} via gdot = L * delta (delta >= 0):
        min_{delta >= 0} || A * L * delta - Omega ||_2^2 + w^2 * || D_2 * L * delta ||_2^2.
    """
    if reg_lambda <= 0.0 or n_tau_nodes < 10:
        raise ValueError("Require reg_lambda > 0 and n_tau_nodes >= 10.")

    n_obs = np.asarray(speed_rps, dtype=float)
    t_obs = np.asarray(torque_nm, dtype=float)
    if n_obs.ndim != 1 or t_obs.ndim != 1 or len(n_obs) != len(t_obs) or len(n_obs) < 2:
        raise ValueError("Require 1D speed_rps and torque_nm arrays of equal length >= 2.")
    if not (np.all(t_obs > 0.0) and np.all(n_obs >= 0.0)):
        raise ValueError("Require torque_nm > 0 and speed_rps >= 0 for log-stress Tikhonov inversion.")
    omega_obs = 2.0 * np.pi * n_obs

    tau_1_arr = t_obs / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
    tau_2_arr = t_obs / (2.0 * np.pi * geom.h_eff_m * geom.r_outer_m**2)

    s_min = float(np.log(np.min(tau_2_arr) * 0.98))
    s_max = float(np.log(np.max(tau_1_arr) * 1.02))
    s_grid = np.linspace(s_min, s_max, n_tau_nodes)
    ds = float(s_grid[1] - s_grid[0])

    # Assemble piecewise-linear trapezoidal quadrature operator A (m_data x n_tau_nodes)
    m_data = len(omega_obs)
    a_op = np.zeros((m_data, n_tau_nodes), dtype=float)
    for k in range(m_data):
        sa, sb = float(np.log(tau_2_arr[k])), float(np.log(tau_1_arr[k]))
        # Sub-sample [sa, sb] cleanly and project linear hat weights onto s_grid
        sub_s = np.linspace(sa, sb, 64)
        w_trap = np.full(64, (sb - sa) / 63.0)
        w_trap[0] *= 0.5
        w_trap[-1] *= 0.5
        pos = (sub_s - s_min) / ds
        idx_lo = np.clip(np.floor(pos).astype(int), 0, n_tau_nodes - 2)
        frac = pos - idx_lo
        for q in range(64):
            j = int(idx_lo[q])
            a_op[k, j] += 0.5 * w_trap[q] * (1.0 - frac[q])
            a_op[k, j + 1] += 0.5 * w_trap[q] * frac[q]

    # Second-difference smoothness operator D_2 in log-stress coordinates
    d2 = np.zeros((n_tau_nodes - 2, n_tau_nodes), dtype=float)
    for j in range(n_tau_nodes - 2):
        d2[j, j] = 1.0
        d2[j, j + 1] = -2.0
        d2[j, j + 2] = 1.0

    # Lower-triangular cumulative operator L enforcing 0 <= g_0 <= g_1 <= ... <= g_{M-1}
    l_tril = np.tril(np.ones((n_tau_nodes, n_tau_nodes), dtype=float))
    scale_w = np.sqrt(reg_lambda) * float(np.linalg.norm(a_op, ord=2))
    mat_aug = np.vstack([a_op @ l_tril, (scale_w * d2) @ l_tril])
    rhs_aug = np.concatenate([omega_obs, np.zeros(n_tau_nodes - 2)])

    sol = lsq_linear(mat_aug, rhs_aug, bounds=(0.0, np.inf))
    gdot_rec = l_tril @ sol.x
    tau_grid = np.exp(s_grid)
    omega_fit = a_op @ gdot_rec
    return {
        "tau_pa": tau_grid,
        "gdot_1_s": gdot_rec,
        "rmse_speed_rps": float(np.sqrt(np.mean(((omega_fit - omega_obs) / (2.0 * np.pi)) ** 2))),
    }


def skadsem_bob_wall_shear_rates(
    fluid: UnifiedYieldStressFluid,
    geom: CouetteGeometry,
    speed_rpm: np.ndarray | float,
) -> dict[str, np.ndarray | float]:
    """Compare Newtonian, Power-law, and exact Herschel-Bulkley bob wall shear rates (Skadsem & Saasen, 2019)."""
    rpm_arr = np.atleast_1d(np.asarray(speed_rpm, dtype=float))
    rps_arr = rpm_arr / 60.0
    omega_arr = 2.0 * np.pi * rps_arr
    kap, n_idx = geom.kappa, fluid.n_idx

    gd_newt = 2.0 * omega_arr / (1.0 - kap**2)
    gd_pl = (2.0 * omega_arr / n_idx) / (1.0 - kap ** (2.0 / n_idx))
    gd_exact = np.array(
        [
            float(
                fluid.shear_rate(
                    couette_torque_for_speed(fluid, geom, float(nv))
                    / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
                )
            )
            for nv in rps_arr
        ]
    )
    if np.ndim(speed_rpm) == 0:
        return {
            "gdot_newtonian_1_s": float(gd_newt[0]),
            "gdot_power_law_1_s": float(gd_pl[0]),
            "gdot_exact_hb_1_s": float(gd_exact[0]),
        }
    return {"gdot_newtonian_1_s": gd_newt, "gdot_power_law_1_s": gd_pl, "gdot_exact_hb_1_s": gd_exact}


# Third-party benchmark data tables (quoted for Tier 3 verification; excluded from CC BY 4.0 per DATA_LICENSE.md)
SKADSEM_2019_FANN35_TABLE1: dict[str, dict[str, object]] = {
    "WBM": {
        "rpm": np.array([3.0, 6.0, 100.0, 200.0, 300.0, 600.0]),
        "dial_deg": np.array([12.0, 14.0, 29.0, 37.5, 45.5, 60.0]),
        "paper_hb": (4.29, 0.70, 0.52),
    },
    "Spacer": {
        "rpm": np.array([3.0, 6.0, 30.0, 60.0, 100.0, 200.0, 300.0, 600.0]),
        "dial_deg": np.array([16.0, 18.0, 24.5, 31.0, 37.0, 49.0, 58.5, 78.0]),
        "paper_hb": (5.79, 0.78, 0.54),
    },
    "CementSlurry": {
        "rpm": np.array([3.0, 6.0, 30.0, 60.0, 100.0, 200.0, 300.0]),
        "dial_deg": np.array([9.0, 12.0, 36.0, 54.0, 75.0, 123.0, 160.0]),
        "paper_hb": (1.00, 1.08, 0.69),
    },
}

HEIRMAN_2009_SCC_TABLE3: list[tuple[str, str, float, float, float, float, float, float, float, float, float, float, float]] = [
    ("SCC202", "Limestone 1 (PCE1)", 0.97, 700.0, 1.91, 23.09, 1.28, 0.09, 0.30, 0.03, 171.16, 54.75, 1.28),
    ("SCC204", "Limestone 1 (PCE1)", 1.25, 740.0, 0.68, 13.12, 1.39, 0.05, 0.15, 0.03, 60.92, 23.29, 1.39),
    ("SCC206", "Limestone 1 (PCE1)", 1.39, 800.0, 0.41, 10.59, 1.29, 0.04, 0.10, 0.02, 36.88, 24.94, 1.29),
    ("SCC207", "Limestone 1 (PCE1)", 1.67, 850.0, 0.32, 9.13, 1.57, 0.03, 0.11, 0.03, 28.38, 9.67, 1.57),
    ("SCC211", "Fine Limestone 2", 0.97, 500.0, 2.90, 34.79, 1.25, 0.13, 0.28, 0.02, 260.94, 89.66, 1.25),
    ("SCC212", "Fine Limestone 2", 1.25, 710.0, 0.91, 15.92, 1.60, 0.05, 0.22, 0.03, 81.36, 15.47, 1.60),
    ("SCC214", "Fine Limestone 2", 1.53, 780.0, 0.41, 13.25, 1.73, 0.04, 0.19, 0.03, 37.23, 8.77, 1.73),
    ("SCC217", "Fine Limestone 2", 1.94, 860.0, 0.37, 10.87, 1.81, 0.03, 0.19, 0.04, 32.95, 5.72, 1.81),
    ("SCC221", "Quartzite", 1.25, 600.0, 2.19, 24.88, 1.04, 0.16, 0.21, 0.03, 196.96, 116.81, 1.04),
    ("SCC222", "Quartzite", 1.53, 700.0, 0.74, 22.51, 1.42, 0.06, 0.27, 0.02, 66.42, 36.37, 1.42),
    ("SCC223", "Quartzite", 1.67, 740.0, 0.53, 21.49, 1.47, 0.05, 0.25, 0.02, 47.54, 30.17, 1.47),
    ("SCC225", "Quartzite", 1.94, 810.0, 0.38, 20.78, 1.54, 0.05, 0.26, 0.02, 34.49, 23.68, 1.54),
    ("SCC232", "Fly Ash", 1.81, 720.0, 0.87, 26.31, 1.32, 0.08, 0.28, 0.02, 78.22, 55.55, 1.32),
    ("SCC233", "Fly Ash", 2.08, 750.0, 0.55, 24.08, 1.35, 0.08, 0.28, 0.02, 49.82, 47.79, 1.35),
    ("SCC235", "Fly Ash", 2.64, 800.0, 0.34, 17.66, 1.39, 0.05, 0.21, 0.02, 30.13, 31.01, 1.39),
    ("SCC242", "Limestone 1 (PCE2)", 1.25, 510.0, 2.19, 14.75, 1.00, 0.04, 0.11, 0.00, 196.44, 78.37, 1.00),
    ("SCC244", "Limestone 1 (PCE2)", 1.67, 690.0, 1.07, 12.38, 1.30, 0.06, 0.14, 0.03, 95.72, 28.24, 1.30),
    ("SCC246", "Limestone 1 (PCE2)", 2.08, 830.0, 0.43, 10.70, 1.65, 0.04, 0.17, 0.03, 38.96, 8.89, 1.65),
    ("SCC247", "Limestone 1 (PCE2)", 2.36, 850.0, 0.32, 9.72, 1.63, 0.03, 0.13, 0.03, 28.42, 8.65, 1.63),
    ("SCC252", "Slag CEM III/A", 1.25, 610.0, 1.20, 25.77, 1.12, 0.12, 0.20, 0.02, 107.69, 98.07, 1.12),
    ("SCC255", "Slag CEM III/A", 1.53, 730.0, 0.46, 21.54, 1.22, 0.08, 0.17, 0.02, 41.78, 60.75, 1.22),
    ("SCC256", "Slag CEM III/A", 1.81, 810.0, 0.37, 18.34, 1.43, 0.05, 0.21, 0.02, 33.28, 28.35, 1.43),
    ("SCC258", "Slag CEM III/A", 2.08, 850.0, 0.36, 17.26, 1.50, 0.04, 0.21, 0.02, 32.49, 22.01, 1.50),
    ("SCC261", "Limestone C/P=0.5", 1.17, 560.0, 2.94, 16.28, 1.00, 0.05, 0.13, 0.00, 264.08, 86.52, 1.00),
    ("SCC262", "Limestone C/P=0.5", 1.50, 710.0, 0.52, 14.38, 1.35, 0.05, 0.18, 0.03, 46.82, 28.43, 1.35),
    ("SCC264", "Limestone C/P=0.5", 2.00, 830.0, 0.29, 13.22, 1.49, 0.03, 0.16, 0.02, 25.93, 17.36, 1.49),
    ("SCC265", "Limestone C/P=0.5", 2.17, 850.0, 0.26, 12.10, 1.49, 0.03, 0.15, 0.02, 23.78, 16.15, 1.49),
    ("SCC271", "Limestone W/P=0.33", 0.56, 490.0, 2.22, 8.61, 1.12, 0.06, 0.13, 0.04, 199.65, 32.04, 1.12),
    ("SCC272", "Limestone W/P=0.33", 0.69, 620.0, 0.77, 5.53, 1.22, 0.03, 0.06, 0.03, 68.90, 15.84, 1.22),
    ("SCC273", "Limestone W/P=0.33", 0.83, 750.0, 0.45, 4.12, 1.45, 0.02, 0.07, 0.04, 40.38, 6.01, 1.45),
    ("SCC274", "Limestone W/P=0.33", 0.97, 850.0, 0.30, 3.61, 1.67, 0.02, 0.08, 0.05, 27.27, 2.84, 1.67),
]
