"""Chapter 05: Vanes, anti-slip ribs, end effects, and two-fluid Couette tribometry.

Implements:
    - 2D polar finite-volume angular-momentum PDE solver on a periodic angular sector
      (r, theta) resolving protruding inner ribs / vane blades:
          (1/r^2) d/dr [r^3 * eta(|gdot|) * dw/dr] + (1/r^2) d/dtheta [r * eta(|gdot|) * dw/dtheta] = 0,
      quantifying inter-rib stagnant zones and rib-tip shear localization from first
      principles (Yan & James, 1997; Wang, Yan & An, 2023) and converging at O(h^2)
      to the exact 1D Couette profile when rib_height_m = 0.
    - Exact Two-Fluid Coaxial Couette Tribometer Superposition Theorem for smooth-wall
      lubrication-layer characterization (rotational dual of Zhaidarbek & Wang, 2023 Eq. 12).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

from ._validation import as_real_float
from .constitutive import UnifiedYieldStressFluid
from .couette import CouetteGeometry, couette_angular_velocity_single


@dataclass(frozen=True)
class TwoFluidCouetteConfig:
    """Smooth-inner-cylinder interface tribometer with wall lubrication layer [R_1, R_1 + ell]."""

    bulk: UnifiedYieldStressFluid
    ll: UnifiedYieldStressFluid
    geom: CouetteGeometry
    ll_thickness_m: float

    def __post_init__(self) -> None:
        as_real_float(self.ll_thickness_m, "ll_thickness_m", non_negative=True, exclusive_max=self.geom.gap_m)

    @property
    def r_interface_m(self) -> float:
        return self.geom.r_inner_m + self.ll_thickness_m


def two_fluid_couette_speed_rps(cfg: TwoFluidCouetteConfig, torque_nm: float) -> float:
    """Exact two-fluid coaxial-cylinder tribometer speed N(T) [rps]."""
    om_ll = couette_angular_velocity_single(
        cfg.ll, cfg.geom.r_inner_m, cfg.r_interface_m, cfg.geom.h_eff_m, torque_nm, allow_plug=True
    )
    om_bulk = couette_angular_velocity_single(
        cfg.bulk, cfg.r_interface_m, cfg.geom.r_outer_m, cfg.geom.h_eff_m, torque_nm, allow_plug=True
    )
    return (om_ll + om_bulk) / (2.0 * np.pi)


def two_fluid_couette_torque_for_speed(cfg: TwoFluidCouetteConfig, speed_rps: float) -> float:
    """Exact scale-invariant inverse torque T(N) [N m] for a two-fluid coaxial-cylinder tribometer."""
    if speed_rps == 0.0:
        return 0.0
    sgn = 1.0 if speed_rps > 0.0 else -1.0
    n_abs = abs(speed_rps)

    h_eff = cfg.geom.h_eff_m
    r_in = cfg.geom.r_inner_m
    r_if = cfg.r_interface_m
    area_in = 2.0 * np.pi * h_eff * (r_in**2)
    area_if = 2.0 * np.pi * h_eff * (r_if**2)

    if cfg.ll_thickness_m > 0.0:
        t_low = min(area_in * cfg.ll.tau_0, area_if * cfg.bulk.tau_0)
    else:
        t_low = area_in * cfg.bulk.tau_0

    t_max = float("inf")
    if cfg.ll_thickness_m > 0.0 and np.isfinite(cfg.ll.monotonicity_ceiling_gdot):
        if cfg.ll.monotonicity_ceiling_gdot <= 0.0:
            raise ValueError("Lubrication-layer constitutive law has zero monotonicity ceiling.")
        t_max = min(t_max, area_in * float(cfg.ll.shear_stress(cfg.ll.monotonicity_ceiling_gdot)))
    if np.isfinite(cfg.bulk.monotonicity_ceiling_gdot):
        if cfg.bulk.monotonicity_ceiling_gdot <= 0.0:
            raise ValueError("Bulk constitutive law has zero monotonicity ceiling.")
        t_max = min(t_max, area_if * float(cfg.bulk.shear_stress(cfg.bulk.monotonicity_ceiling_gdot)))

    gdot_scale = 2.0 * (2.0 * np.pi * n_abs) / max(1.0 - cfg.geom.kappa**2, 1e-4)
    gd_ll_probe = (
        min(gdot_scale, 0.95 * cfg.ll.monotonicity_ceiling_gdot)
        if np.isfinite(cfg.ll.monotonicity_ceiling_gdot)
        else gdot_scale
    )
    gd_bulk_probe = (
        min(gdot_scale, 0.95 * cfg.bulk.monotonicity_ceiling_gdot)
        if np.isfinite(cfg.bulk.monotonicity_ceiling_gdot)
        else gdot_scale
    )
    tau_est = max(
        float(cfg.ll.shear_stress(gd_ll_probe)) if cfg.ll_thickness_m > 0.0 else 0.0,
        float(cfg.bulk.shear_stress(gd_bulk_probe)),
    )

    if np.isfinite(t_max):
        n_max = abs(two_fluid_couette_speed_rps(cfg, t_max))
        if n_abs > n_max:
            raise ValueError(
                f"Requested two-fluid Couette speed {n_abs:.6g} rps exceeds monotonicity-ceiling speed {n_max:.6g} rps."
            )
        if n_abs == n_max:
            return sgn * t_max
        t_high = min(max(area_in * tau_est * 1.5, t_low + 0.1 * (t_max - t_low)), t_max)
        while abs(two_fluid_couette_speed_rps(cfg, t_high)) < n_abs:
            t_high = min(t_high + 0.5 * (t_max - t_high), t_max)
            if t_max - t_high <= 1e-15 * t_max:
                t_high = t_max
                break
    else:
        if tau_est <= 0.0:
            raise ValueError("Degenerate zero-viscosity two-fluid system cannot sustain nonzero Couette speed.")
        t_high = max(area_in * tau_est * 1.5, t_low * 1.5)
        while abs(two_fluid_couette_speed_rps(cfg, t_high)) < n_abs:
            t_high *= 2.2

    t_sol = float(
        brentq(
            lambda tv: abs(two_fluid_couette_speed_rps(cfg, tv)) - n_abs,
            t_low,
            t_high,
            xtol=1e-14 * t_high,
            rtol=1e-14,
        )
    )
    return sgn * t_sol


def estimate_twofluid_couette_ll(
    bulk_fluid: UnifiedYieldStressFluid,
    geom: CouetteGeometry,
    ll_thickness_m: float,
    speed_rps: np.ndarray,
    torque_nm: np.ndarray,
    n_ll_fixed: float | None = None,
) -> dict[str, object]:
    """Identify nonlinear lubrication-layer (tau_0,LL, K_LL, n_LL) from smooth-cylinder Couette data."""
    n_obs = np.asarray(speed_rps, dtype=float)
    t_obs = np.asarray(torque_nm, dtype=float)
    if len(n_obs) != len(t_obs) or len(n_obs) < 2:
        raise ValueError("Require matching speed_rps and torque_nm arrays of length >= 2.")

    area_in = 2.0 * np.pi * geom.h_eff_m * (geom.r_inner_m**2)
    t_scale = max(float(np.max(np.abs(t_obs))), 1e-300)
    tau_obs_scale = t_scale / area_in
    tau_scale = max(tau_obs_scale, bulk_fluid.tau_0, 1e-300)
    n_scale = max(float(np.max(np.abs(n_obs))), 1e-12)
    gdot_scale = 4.0 * np.pi * n_scale / max(1.0 - geom.kappa**2, 1e-4)
    visc_scale = tau_scale / gdot_scale
    u_tau_ub = max(2.0, (bulk_fluid.tau_0 / tau_scale) + 1.0)

    if n_ll_fixed is None:
        u0 = np.array([0.15, 0.10, 1.0], dtype=float)
        lb, ub = [0.0, 1e-10, 0.25], [u_tau_ub, 1e4, 2.5]

        def make_ll(u: np.ndarray) -> UnifiedYieldStressFluid:
            return UnifiedYieldStressFluid.herschel_bulkley(u[0] * tau_scale, u[1] * visc_scale, u[2])

    else:
        u0 = np.array([0.15, 0.10], dtype=float)
        lb, ub = [0.0, 1e-10], [u_tau_ub, 1e4]

        def make_ll(u: np.ndarray) -> UnifiedYieldStressFluid:
            return UnifiedYieldStressFluid.herschel_bulkley(
                u[0] * tau_scale, u[1] * visc_scale, float(n_ll_fixed)
            )

    def resid(u: np.ndarray) -> np.ndarray:
        cfg = TwoFluidCouetteConfig(bulk=bulk_fluid, ll=make_ll(u), geom=geom, ll_thickness_m=ll_thickness_m)
        t_pred_cur = np.array([two_fluid_couette_torque_for_speed(cfg, float(nv)) for nv in n_obs])
        return (t_pred_cur - t_obs) / t_scale

    res = least_squares(resid, x0=u0, bounds=(lb, ub), ftol=1e-12, xtol=1e-12, gtol=1e-12)
    ll_fit = make_ll(res.x)
    cfg_fit = TwoFluidCouetteConfig(bulk=bulk_fluid, ll=ll_fit, geom=geom, ll_thickness_m=ll_thickness_m)
    t_pred = np.array([two_fluid_couette_torque_for_speed(cfg_fit, float(nv)) for nv in n_obs])
    return {
        "ll_fluid": ll_fit,
        "rmse_torque_nm": float(np.sqrt(np.mean((t_pred - t_obs) ** 2))),
        "converged": bool(res.success),
    }


def solve_2d_polar_ribbed_couette(
    geom: CouetteGeometry,
    fluid: UnifiedYieldStressFluid,
    speed_rps: float = 0.50,
    n_ribs_inner: int = 10,
    rib_height_m: float = 0.0,
    rib_arc_fraction: float = 0.16,
    nr: int = 33,
    ntheta: int = 24,
    m_reg: float = 80.0,
    max_picard_iters: int = 45,
    tol: float = 1e-9,
) -> dict[str, object]:
    """Solve 2D steady angular-momentum conservation in a periodic ribbed Couette sector.

    Discretizes d/dr [r^3 * eta(|gdot|) * dw/dr] + d/dtheta [r * eta(|gdot|) * dw/dtheta] = 0
    on r in [R_core, R_outer], theta in [0, 2*pi / n_ribs_inner) with periodic azimuthal BCs,
    where R_core = R_inner - rib_height_m and the protruding rib occupies
    r in [R_core, R_inner], |theta - pi/n_ribs_inner| <= 0.5 * rib_arc_fraction * (2*pi/n_ribs_inner).
    When rib_height_m = 0, the domain is the smooth annulus [R_inner, R_outer].
    """
    if nr < 5 or ntheta < 4 or n_ribs_inner < 1 or rib_height_m < 0.0 or not (0.0 <= rib_arc_fraction <= 1.0):
        raise ValueError("Invalid grid or rib geometry parameters.")

    r_core = geom.r_inner_m - rib_height_m
    if r_core <= 0.0:
        raise ValueError("rib_height_m must be smaller than r_inner_m.")
    r_out = geom.r_outer_m
    omega_out = 2.0 * np.pi * speed_rps

    sector_angle = 2.0 * np.pi / n_ribs_inner
    r_grid = np.linspace(r_core, r_out, nr)
    dr = float(r_grid[1] - r_grid[0])
    theta_grid = np.linspace(0.0, sector_angle, ntheta, endpoint=False)
    dtheta = float(sector_angle / ntheta)

    # Boolean mask of solid stationary inner-rib nodes (strictly empty when height or arc fraction is zero)
    th_mid = 0.5 * sector_angle
    half_rib_th = 0.5 * rib_arc_fraction * sector_angle
    rr, tt = np.meshgrid(r_grid, theta_grid, indexing="ij")
    if rib_height_m <= 0.0 or rib_arc_fraction <= 0.0:
        is_rib = np.zeros_like(rr, dtype=bool)
    else:
        is_rib = (rr <= geom.r_inner_m + 1e-12) & (np.abs(tt - th_mid) <= half_rib_th + 1e-12)

    # Initial linear guess
    w_field = omega_out * (rr - r_core) / (r_out - r_core)
    w_field[0, :] = 0.0
    w_field[-1, :] = omega_out
    w_field[is_rib] = 0.0

    n_dof = nr * ntheta
    has_ribs = bool(np.any(is_rib))

    def compute_eta_and_gdot(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if not has_ribs:
            dw_dr = np.gradient(w, dr, axis=0, edge_order=2)
            w_plus = np.roll(w, -1, axis=1)
            w_minus = np.roll(w, 1, axis=1)
            dw_dth = (w_plus - w_minus) / (2.0 * dtheta)
        else:
            dw_dr = np.zeros_like(w)
            dw_dth = np.zeros_like(w)
            for i in range(nr):
                for j in range(ntheta):
                    jp = (j + 1) % ntheta
                    jm = (j - 1) % ntheta
                    if is_rib[i, j] or i == 0:
                        # Solid node (core wall or rib): use one-sided fluid stencil only if adjacent to fluid
                        if i + 1 < nr and not is_rib[i + 1, j]:
                            if i + 2 < nr and not is_rib[i + 2, j]:
                                dw_dr[i, j] = (-3.0 * w[i, j] + 4.0 * w[i + 1, j] - w[i + 2, j]) / (2.0 * dr)
                            else:
                                dw_dr[i, j] = (w[i + 1, j] - w[i, j]) / dr
                        if is_rib[i, j]:
                            f_p = not is_rib[i, jp]
                            f_m = not is_rib[i, jm]
                            if f_p and not f_m:
                                jpp = (j + 2) % ntheta
                                if not is_rib[i, jpp]:
                                    dw_dth[i, j] = (-3.0 * w[i, j] + 4.0 * w[i, jp] - w[i, jpp]) / (2.0 * dtheta)
                                else:
                                    dw_dth[i, j] = (w[i, jp] - w[i, j]) / dtheta
                            elif f_m and not f_p:
                                jmm = (j - 2) % ntheta
                                if not is_rib[i, jmm]:
                                    dw_dth[i, j] = (3.0 * w[i, j] - 4.0 * w[i, jm] + w[i, jmm]) / (2.0 * dtheta)
                                else:
                                    dw_dth[i, j] = (w[i, j] - w[i, jm]) / dtheta
                            elif f_p and f_m:
                                gp = (w[i, jp] - w[i, j]) / dtheta
                                gm = (w[i, j] - w[i, jm]) / dtheta
                                dw_dth[i, j] = gp if abs(gp) >= abs(gm) else gm
                    else:
                        # Fluid node: never differentiate across a solid rib boundary into solid interior
                        if i == nr - 1:
                            dw_dr[i, j] = (3.0 * w[i, j] - 4.0 * w[i - 1, j] + w[i - 2, j]) / (2.0 * dr)
                        else:
                            dw_dr[i, j] = (w[i + 1, j] - w[i - 1, j]) / (2.0 * dr)
                        dw_dth[i, j] = (w[i, jp] - w[i, jm]) / (2.0 * dtheta)

        gdot_mag = np.hypot(rr * dw_dr, dw_dth)
        eta_val = np.asarray(fluid.apparent_viscosity_papanastasiou(gdot_mag, m_reg=m_reg), dtype=float)
        return eta_val, gdot_mag

    eta_field, gdot_field = compute_eta_and_gdot(w_field)
    iters_used = 0
    rel_diff = float("inf")
    for it in range(1, max_picard_iters + 1):
        iters_used = it
        mat = lil_matrix((n_dof, n_dof), dtype=float)
        rhs = np.zeros(n_dof, dtype=float)

        for i in range(nr):
            for j in range(ntheta):
                row = i * ntheta + j
                if i == 0 or is_rib[i, j]:
                    mat[row, row] = 1.0
                    rhs[row] = 0.0
                elif i == nr - 1:
                    mat[row, row] = 1.0
                    rhs[row] = omega_out
                else:
                    ri = r_grid[i]
                    r_p = 0.5 * (r_grid[i] + r_grid[i + 1])
                    r_m = 0.5 * (r_grid[i] + r_grid[i - 1])
                    eta_rp = 0.5 * (eta_field[i, j] + eta_field[i + 1, j])
                    eta_rm = 0.5 * (eta_field[i, j] + eta_field[i - 1, j])

                    jp = (j + 1) % ntheta
                    jm = (j - 1) % ntheta
                    eta_tp = 0.5 * (eta_field[i, j] + eta_field[i, jp])
                    eta_tm = 0.5 * (eta_field[i, j] + eta_field[i, jm])

                    c_rp = (r_p**3) * eta_rp / (dr**2)
                    c_rm = (r_m**3) * eta_rm / (dr**2)
                    c_tp = ri * eta_tp / (dtheta**2)
                    c_tm = ri * eta_tm / (dtheta**2)

                    mat[row, (i + 1) * ntheta + j] = c_rp
                    mat[row, (i - 1) * ntheta + j] = c_rm
                    mat[row, i * ntheta + jp] = c_tp
                    mat[row, i * ntheta + jm] = c_tm
                    mat[row, row] = -(c_rp + c_rm + c_tp + c_tm)

        w_new = spsolve(mat.tocsc(), rhs).reshape((nr, ntheta))
        rel_diff = float(np.linalg.norm(w_new - w_field) / max(np.linalg.norm(w_new), 1e-30))
        w_field = 0.75 * w_new + 0.25 * w_field if it > 1 and fluid.tau_0 > 0.0 else w_new
        eta_field, gdot_field = compute_eta_and_gdot(w_field)
        if rel_diff < tol:
            break

    # Evaluate total shaft torque cleanly on the smooth outer cylinder r = R_outer (one-sided 2nd-order stencil)
    dw_dr_out = (3.0 * w_field[-1, :] - 4.0 * w_field[-2, :] + w_field[-3, :]) / (2.0 * dr)
    tau_rth_out = eta_field[-1, :] * r_out * dw_dr_out
    torque_sector = float(geom.h_eff_m * (r_out**2) * np.mean(tau_rth_out) * sector_angle)
    torque_total_nm = n_ribs_inner * torque_sector

    return {
        "r_m": r_grid,
        "theta_rad": theta_grid,
        "omega_rad_s": w_field,
        "v_theta_m_s": rr * w_field,
        "gdot_1_s": gdot_field,
        "is_rib": is_rib,
        "torque_nm": float(torque_total_nm),
        "picard_iters": iters_used,
        "converged": bool(rel_diff < tol),
    }


WANG_2023_CONTEC_TABLE2_3: list[dict[str, float | str]] = [
    {"id": "B-1", "tau_0": 148.181, "k_cons": 79.747, "n_idx": 1.0, "g_nm": 1.979, "h_nms": 18.012},
    {"id": "B-2", "tau_0": 132.527, "k_cons": 86.579, "n_idx": 1.0, "g_nm": 1.770, "h_nms": 19.555},
    {"id": "B-3", "tau_0": 103.753, "k_cons": 107.831, "n_idx": 1.0, "g_nm": 1.386, "h_nms": 24.354},
    {"id": "B-4", "tau_0": 22.403, "k_cons": 98.659, "n_idx": 1.0, "g_nm": 0.299, "h_nms": 22.283},
    {"id": "B-5", "tau_0": 11.809, "k_cons": 181.028, "n_idx": 1.0, "g_nm": 0.158, "h_nms": 40.887},
    {"id": "HB-1", "tau_0": 54.655, "k_cons": 64.688, "n_idx": 1.193, "g_nm": 0.730, "h_nms": 25.310},
    {"id": "HB-2", "tau_0": 40.355, "k_cons": 87.873, "n_idx": 1.104, "g_nm": 0.539, "h_nms": 26.690},
    {"id": "HB-3", "tau_0": 9.239, "k_cons": 158.031, "n_idx": 0.856, "g_nm": 0.123, "h_nms": 23.670},
    {"id": "HB-4", "tau_0": 8.805, "k_cons": 178.564, "n_idx": 0.889, "g_nm": 0.118, "h_nms": 29.340},
]
