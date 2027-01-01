"""Chapter 13: Shear-induced particle migration (SIPM) and lubrication-layer formation.

Implements:
    - Phillips, Armstrong, Brown, Graham & Abbott (1992, Phys. Fluids A 4, 30-40)
      collision-plus-viscosity-gradient diffusive particle-flux balance in circular
      pipe flow (Spangenberg, Roussel, Hattel et al., 2012, CCR 42, 633-641),
      regularized at the pipe axis with finite-particle nonlocal shear floor
      gdot_eff(r) = hypot(gdot(r), (a_part / R) * gdot_w).
    - Independent exact steady-state BVP solver solving the separable Phillips
      radial invariant gdot_eff(r) * phi(r) * eta_r(phi(r))^(K_eta / K_c) = C_mig
      subject to total particle-volume conservation 2 * pi * int_0^R phi(r) r dr = pi * R^2 * phi_bar.
    - Conservative transient 1D cylindrical finite-volume PDE solver evolving
      d(phi)/dt + (1/r) d/dr [r * (J_c + J_eta)] = 0 with zero-flux boundaries,
      verified directly against the exact steady-state BVP profile.
    - Continuous radially stratified Chateau-Ovarlez / Krieger-Dougherty Poiseuille
      discharge integration and self-consistent effective lubrication-layer thickness
      ell_eff extraction matching Zhaidarbek & Wang (2023) Appendix A.
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solve_banded
from scipy.optimize import brentq

from ._validation import as_int_param, as_real_float
from .constitutive import UnifiedYieldStressFluid, chateau_ovarlez_yield_stress, krieger_dougherty_viscosity
from .pipe_twofluid import TwoFluidPipeConfig, two_fluid_flow_rate


def _eta_rel_kd(phi: np.ndarray | float, phi_max: float, intrinsic_visc: float) -> np.ndarray | float:
    p = np.asarray(phi, dtype=float)
    val = np.power(1.0 - p / phi_max, -intrinsic_visc * phi_max)
    return float(val) if np.ndim(phi) == 0 else val


def solve_phillips_sipm_steady_bvp(
    phi_bar: float = 0.42,
    phi_max: float = 0.64,
    k_c: float = 0.41,
    k_eta: float = 0.62,
    a_over_r: float = 0.06,
    intrinsic_visc: float = 2.5,
    nr: int = 160,
    pipe_radius_m: float = 0.0625,
) -> dict[str, np.ndarray | float]:
    """Solve the exact steady-state nonlocal Phillips (1992) pipe-migration BVP.

    In steady pressure-driven pipe flow with tau(r) = (G*R/2)*(r/R) and Krieger-Dougherty
    relative viscosity eta_r(phi) = (1 - phi/phi_max)^(-[eta]*phi_max), the nonlocal shear
    rate scales as gdot_eff(xi) ~ hypot(xi, a_over_r) / eta_r(phi(xi)) with xi = r / R.
    Zero net radial flux J_c + J_eta = 0 enforces the exact radial invariant:
        hypot(xi, a_over_r) * phi(xi) * eta_r(phi(xi))^(k_eta / k_c - 1) = const = I_0.
    The constant I_0 is determined uniquely by cross-sectional particle conservation
    2 * int_0^1 phi(xi) * xi dxi = phi_bar.
    """
    as_real_float(phi_bar, "phi_bar", positive=True)
    as_real_float(phi_max, "phi_max", positive=True, max_value=1.0)
    if phi_bar >= phi_max:
        raise ValueError("Require 0 < phi_bar < phi_max <= 1.")
    as_real_float(k_c, "k_c", positive=True)
    as_real_float(k_eta, "k_eta", positive=True)
    if k_eta <= k_c:
        raise ValueError("Require 0 < k_c < k_eta.")
    as_real_float(a_over_r, "a_over_r", positive=True)
    as_real_float(intrinsic_visc, "intrinsic_visc", positive=True)
    as_real_float(pipe_radius_m, "pipe_radius_m", positive=True)
    as_int_param(nr, "nr", min_value=16)

    alpha = (k_eta / k_c) - 1.0
    r_edges = np.linspace(0.0, pipe_radius_m, nr + 1)
    r_centers = 0.5 * (r_edges[:-1] + r_edges[1:])
    xi = r_centers / pipe_radius_m
    ring_weights = (r_edges[1:] ** 2 - r_edges[:-1] ** 2) / (pipe_radius_m**2)  # sums to 1.0
    g_geom = np.hypot(xi, a_over_r)

    def psi_monotone(p: float) -> float:
        if p <= 0.0:
            return 0.0
        return float(p * (_eta_rel_kd(p, phi_max, intrinsic_visc) ** alpha))

    # Pre-tabulate monotone psi(phi) on [0, (1 - 1e-9)*phi_max] for fast bracket + brentq polish
    p_tab = np.concatenate([np.linspace(0.0, 0.96 * phi_max, 200), phi_max * (1.0 - np.geomspace(4e-2, 1e-9, 120))])
    p_tab = np.unique(p_tab)
    psi_tab = p_tab * np.power(1.0 - p_tab / phi_max, -alpha * intrinsic_visc * phi_max)

    def phi_profile_for_i0(i0_val: float) -> np.ndarray:
        targets = i0_val / g_geom
        guesses = np.interp(targets, psi_tab, p_tab)
        out = np.empty_like(guesses)
        for j, (t_val, g_val) in enumerate(zip(targets, guesses)):
            if t_val <= 0.0:
                out[j] = 0.0
                continue
            lo = max(0.0, g_val * 0.85)
            hi = min(phi_max * (1.0 - 1e-11), max(g_val * 1.15, 1e-6))
            while psi_monotone(lo) > t_val and lo > 0.0:
                lo *= 0.5
            while psi_monotone(hi) < t_val and hi < phi_max * (1.0 - 1e-12):
                hi = 0.5 * (hi + phi_max)
            out[j] = float(brentq(lambda pv: psi_monotone(pv) - t_val, lo, hi, xtol=1e-13, rtol=1e-13))
        return out

    i0_lo = 1e-5 * psi_monotone(phi_bar) * a_over_r
    i0_hi = 5.0 * psi_monotone(phi_bar) * np.hypot(1.0, a_over_r)
    while float(np.sum(ring_weights * phi_profile_for_i0(i0_hi))) < phi_bar:
        i0_hi *= 3.0

    i0_star = float(
        brentq(lambda iv: float(np.sum(ring_weights * phi_profile_for_i0(iv))) - phi_bar, i0_lo, i0_hi, xtol=1e-12, rtol=1e-12)
    )
    phi_st = phi_profile_for_i0(i0_star)
    phi_mean_check = float(np.sum(ring_weights * phi_st))

    return {
        "r_m": r_centers,
        "r_edges_m": r_edges,
        "r_norm": xi,
        "phi": phi_st,
        "phi_center": float(phi_st[0]),
        "phi_wall": float(phi_st[-1]),
        "invariant_i0": i0_star,
        "phi_bar_rel_error": abs(phi_mean_check - phi_bar) / phi_bar,
    }


def simulate_phillips_sipm_transient_pde(
    phi_bar: float = 0.42,
    phi_max: float = 0.64,
    k_c: float = 0.41,
    k_eta: float = 0.62,
    a_over_r: float = 0.06,
    intrinsic_visc: float = 2.5,
    nr: int = 64,
    pipe_radius_m: float = 0.0625,
    strain_end: float = 250.0,
    n_steps: int = 240,
) -> dict[str, np.ndarray | float]:
    """Conservative semi-implicit 1D cylindrical finite-volume solver for transient Phillips SIPM.

    Rewrites the exact Phillips flux -J = k_c * phi * d(gdot_d * phi)/dxi + k_eta * gdot_d * phi^2 * d(ln eta_r)/dxi
    in invariant-gradient conservation form:
        -J = M(phi) * d(g_geom(xi) * sigma(phi)) / dxi,
        sigma(phi) = phi * eta_r(phi)^(k_eta / k_c - 1),   M(phi) = k_c * phi / eta_r(phi)^(k_eta / k_c),
    and advances cell-averaged ring concentrations via a conservative semi-implicit tridiagonal
    Backward-Euler linearization conserving 2 * int_0^1 phi * xi dxi == phi_bar to machine precision.
    """
    if not (0.0 < phi_bar < phi_max <= 1.0):
        raise ValueError("Require 0 < phi_bar < phi_max <= 1.")
    if k_c <= 0.0 or k_eta <= k_c or a_over_r <= 0.0 or intrinsic_visc <= 0.0 or pipe_radius_m <= 0.0:
        raise ValueError("Require 0 < k_c < k_eta, a_over_r > 0, intrinsic_visc > 0, and pipe_radius_m > 0.")
    if nr < 16 or strain_end <= 0.0 or n_steps < 10:
        raise ValueError("Require nr >= 16, strain_end > 0, and n_steps >= 10.")

    alpha = (k_eta / k_c) - 1.0
    beta_exp = intrinsic_visc * phi_max
    xi_edges = np.linspace(0.0, 1.0, nr + 1)
    dxi = float(xi_edges[1] - xi_edges[0])
    xi_centers = 0.5 * (xi_edges[:-1] + xi_edges[1:])
    xi_faces = xi_edges[1:-1]
    ring_w = xi_edges[1:] ** 2 - xi_edges[:-1] ** 2  # sums to 1.0

    phi = np.full(nr, phi_bar, dtype=float)
    g_geom_c = np.hypot(xi_centers, a_over_r)

    t_grid = strain_end * (np.linspace(0.0, 1.0, n_steps + 1) ** 1.6)
    dts = np.diff(t_grid)

    for dt in dts:
        one_m = np.maximum(1.0 - phi / phi_max, 1e-7)
        eta_r = np.power(one_m, -beta_exp)
        sigma = phi * np.power(eta_r, alpha)
        dsigma_dphi = np.power(eta_r, alpha) * (1.0 + alpha * intrinsic_visc * phi / one_m)
        mob_c = k_c * phi * np.power(eta_r, -(k_eta / k_c))
        mob_f = 2.0 * mob_c[:-1] * mob_c[1:] / np.maximum(mob_c[:-1] + mob_c[1:], 1e-30)

        cf = 2.0 * xi_faces * mob_f / dxi
        psi_c = g_geom_c * sigma
        g_dsigma = g_geom_c * dsigma_dphi

        rhs = dt * np.concatenate(
            [
                [cf[0] * (psi_c[1] - psi_c[0])],
                cf[1:] * (psi_c[2:] - psi_c[1:-1]) - cf[:-1] * (psi_c[1:-1] - psi_c[:-2]),
                [-cf[-1] * (psi_c[-1] - psi_c[-2])],
            ]
        )
        ab = np.zeros((3, nr), dtype=float)
        diag = ring_w.copy()
        diag[:-1] += dt * cf * g_dsigma[:-1]
        diag[1:] += dt * cf * g_dsigma[1:]
        ab[1, :] = diag
        ab[0, 1:] = -dt * cf * g_dsigma[1:]
        ab[2, :-1] = -dt * cf * g_dsigma[:-1]

        dphi = solve_banded((1, 1), ab, rhs)
        omega = 1.0
        while np.any(phi + omega * dphi <= 1e-8) or np.any(phi + omega * dphi >= phi_max * (1.0 - 1e-7)):
            omega *= 0.5
        phi = phi + omega * dphi

    phi_mean = float(np.sum(ring_w * phi))
    return {
        "r_m": xi_centers * pipe_radius_m,
        "r_norm": xi_centers,
        "phi": phi,
        "phi_bar_rel_error": abs(phi_mean - phi_bar) / phi_bar,
    }


def stratified_sipm_flow_and_effective_ll(
    phi_r: np.ndarray,
    r_edges_m: np.ndarray,
    tau0_mortar_pa: float,
    mu_mortar_pa_s: float,
    grad_p_pa_m: float,
    phi_max: float = 0.64,
    intrinsic_visc: float = 2.5,
) -> dict[str, np.ndarray | float]:
    """Integrate continuous SIPM-stratified pipe velocity and solve equivalent sharp two-fluid ell_eff [m].

    Uses Zhaidarbek & Wang (2023 Appendix A) N-shell telescope / radial quadrature with local
    Chateau-Ovarlez yield stress tau_0(phi(r)) and Krieger-Dougherty viscosity mu_p(phi(r)), then
    inverts the sharp two-fluid model (bulk at phi_bar vs mortar LL at wall phi_wall) for the unique
    effective lubrication-layer thickness ell_eff reproducing the exact stratified flow rate Q_SIPM.
    """
    r_centers = 0.5 * (r_edges_m[:-1] + r_edges_m[1:])
    dr = r_edges_m[1:] - r_edges_m[:-1]
    r_pipe = float(r_edges_m[-1])
    ring_areas = np.pi * (r_edges_m[1:] ** 2 - r_edges_m[:-1] ** 2)
    phi_bar = float(np.sum(ring_areas * phi_r) / (np.pi * (r_pipe**2)))

    tau0_loc = np.asarray(chateau_ovarlez_yield_stress(tau0_mortar_pa, phi_r, phi_max, intrinsic_visc), dtype=float)
    mu_loc = np.asarray(krieger_dougherty_viscosity(mu_mortar_pa_s, phi_r, phi_max, intrinsic_visc), dtype=float)

    tau_r = 0.5 * grad_p_pa_m * r_centers
    gdot_r = np.maximum(tau_r - tau0_loc, 0.0) / mu_loc

    # Integrate u_z(r_i) = int_{r_i}^R gdot(r') dr' from wall inward
    du_shell = gdot_r * dr
    uz_edges = np.zeros(len(r_edges_m), dtype=float)
    uz_edges[:-1] = np.cumsum(du_shell[::-1])[::-1]
    uz_centers = 0.5 * (uz_edges[:-1] + uz_edges[1:])
    q_sipm = float(np.sum(ring_areas * uz_centers))

    # Homogeneous bulk rheology at mean phi_bar vs wall-depleted LL rheology at phi_wall = phi_r[-1]
    fl_bulk = UnifiedYieldStressFluid.bingham(
        float(chateau_ovarlez_yield_stress(tau0_mortar_pa, phi_bar, phi_max, intrinsic_visc)),
        float(krieger_dougherty_viscosity(mu_mortar_pa_s, phi_bar, phi_max, intrinsic_visc)),
    )
    fl_ll = UnifiedYieldStressFluid.bingham(
        float(chateau_ovarlez_yield_stress(tau0_mortar_pa, float(phi_r[-1]), phi_max, intrinsic_visc)),
        float(krieger_dougherty_viscosity(mu_mortar_pa_s, float(phi_r[-1]), phi_max, intrinsic_visc)),
    )

    q_homog = two_fluid_flow_rate(TwoFluidPipeConfig(fl_bulk, fl_ll, r_pipe, 0.0), grad_p_pa_m)
    q_full_ll = two_fluid_flow_rate(TwoFluidPipeConfig(fl_bulk, fl_ll, r_pipe, 0.999 * r_pipe), grad_p_pa_m)
    if q_sipm <= q_homog:
        ell_eff = 0.0
    elif q_sipm >= q_full_ll:
        ell_eff = 0.999 * r_pipe
    else:
        ell_eff = float(
            brentq(
                lambda ell: two_fluid_flow_rate(TwoFluidPipeConfig(fl_bulk, fl_ll, r_pipe, ell), grad_p_pa_m) - q_sipm,
                0.0,
                0.999 * r_pipe,
                xtol=1e-12 * r_pipe,
            )
        )

    return {
        "r_m": r_centers,
        "tau0_pa": tau0_loc,
        "mu_p_pa_s": mu_loc,
        "gdot_s": gdot_r,
        "uz_m_s": uz_centers,
        "q_sipm_m3_s": q_sipm,
        "q_homogeneous_m3_s": q_homog,
        "ell_eff_m": ell_eff,
        "ell_eff_mm": ell_eff * 1e3,
    }
