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
        if not (0.0 <= self.ll_thickness_m < self.geom.gap_m):
            raise ValueError("Require 0 <= ll_thickness_m < (R_2 - R_1).")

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
    """Exact inverse torque T(N) [N m] for a two-fluid coaxial-cylinder tribometer."""
    if speed_rps == 0.0:
        return 0.0
    sgn = 1.0 if speed_rps > 0.0 else -1.0
    n_abs = abs(speed_rps)
    tau_min = min(cfg.ll.tau_0, cfg.bulk.tau_0)
    t_low = 2.0 * np.pi * cfg.geom.h_eff_m * (cfg.geom.r_inner_m**2) * tau_min
    t_high = max(t_low * 1.5, 1e-6)
    while two_fluid_couette_speed_rps(cfg, t_high) < n_abs:
        t_high *= 2.2
    t_sol = float(
        brentq(
            lambda tv: two_fluid_couette_speed_rps(cfg, tv) - n_abs,
            t_low,
            t_high,
            xtol=1e-14 * max(t_high, 1e-30),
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

    if n_ll_fixed is None:
        x0, lb, ub = np.array([15.0, 2.5, 1.0]), [0.0, 1e-5, 0.25], [bulk_fluid.tau_0 + 50.0, 300.0, 2.5]
        make_ll = lambda x: UnifiedYieldStressFluid.herschel_bulkley(x[0], x[1], x[2])  # noqa: E731
    else:
        x0, lb, ub = np.array([15.0, 2.5]), [0.0, 1e-5], [bulk_fluid.tau_0 + 50.0, 300.0]
        make_ll = lambda x: UnifiedYieldStressFluid.herschel_bulkley(x[0], x[1], n_ll_fixed)  # noqa: E731

    def resid(x: np.ndarray) -> np.ndarray:
        cfg = TwoFluidCouetteConfig(bulk=bulk_fluid, ll=make_ll(x), geom=geom, ll_thickness_m=ll_thickness_m)
        return np.array([two_fluid_couette_torque_for_speed(cfg, float(nv)) for nv in n_obs]) - t_obs

    res = least_squares(resid, x0=x0, bounds=(lb, ub), ftol=1e-11, xtol=1e-11, gtol=1e-11)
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
    if nr < 5 or ntheta < 4 or n_ribs_inner < 1 or rib_height_m < 0.0:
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

    # Boolean mask of solid stationary inner-rib nodes
    th_mid = 0.5 * sector_angle
    half_rib_th = 0.5 * rib_arc_fraction * sector_angle
    rr, tt = np.meshgrid(r_grid, theta_grid, indexing="ij")
    is_rib = (rib_height_m > 0.0) & (rr <= geom.r_inner_m + 1e-12) & (np.abs(tt - th_mid) <= half_rib_th + 1e-12)

    # Initial linear guess
    w_field = omega_out * (rr - r_core) / (r_out - r_core)
    w_field[0, :] = 0.0
    w_field[-1, :] = omega_out
    w_field[is_rib] = 0.0

    n_dof = nr * ntheta

    def compute_eta_and_gdot(w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        dw_dr = np.gradient(w, dr, axis=0, edge_order=2)
        w_plus = np.roll(w, -1, axis=1)
        w_minus = np.roll(w, 1, axis=1)
        dw_dth = (w_plus - w_minus) / (2.0 * dtheta)
        gdot_mag = np.hypot(rr * dw_dr, dw_dth)
        eta_val = np.asarray(fluid.apparent_viscosity_papanastasiou(gdot_mag, m_reg=m_reg), dtype=float)
        return eta_val, gdot_mag

    eta_field, gdot_field = compute_eta_and_gdot(w_field)
    iters_used = 0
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
