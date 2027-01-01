"""Chapter 21: Discrete coarse-aggregate jamming, steric rebar blocking, and 2D soft-sphere DEM.

Implements:
    - Roussel, Nguyen, Yazoghli & Coussot (2009, Cem. Concr. Res. 39, 227-232) probabilistic
      granular filtration and multi-particle steric arch-blocking framework mapping coarse-
      aggregate size grading (D_k, phi_k), clear rebar gap b = d_clear, number of openings,
      and poured concrete volume V_tot to cumulative blocking probability P_block in [0, 1].
    - Fuller-Thompson power-law aggregate grading discretizer.
    - Pure-NumPy 2D Cundall & Strack (1979, Geotechnique 29, 47-65) soft-sphere Discrete
      Element Method (DEM) kernel with linear normal/tangential spring-dashpot contacts,
      Coulomb friction cone projection, particle spin inertia, viscous mortar matrix drag,
      and rigid circular steel rebar obstacles integrated via symplectic Velocity Verlet.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from ._validation import as_float_array, as_int_param, as_real_float


@dataclass(frozen=True)
class AggregateSizeClass:
    """Single coarse-aggregate sieve class of mean sphere diameter D_k [m] and solid fraction phi_k [-]."""

    diameter_m: float
    volume_fraction: float

    def __post_init__(self) -> None:
        as_real_float(self.diameter_m, "diameter_m", positive=True)
        as_real_float(self.volume_fraction, "volume_fraction", non_negative=True, exclusive_max=1.0)


def fuller_thompson_grading(
    d_min_m: float,
    d_max_m: float,
    phi_coarse_total: float,
    n_classes: int = 6,
    exponent: float = 0.5,
) -> tuple[AggregateSizeClass, ...]:
    """Discretize a Fuller-Thompson cumulative sieve curve P(d) = (d / d_max)^q on [d_min, d_max]."""
    d_lo = as_real_float(d_min_m, "d_min_m", positive=True)
    d_hi = as_real_float(d_max_m, "d_max_m", positive=True)
    if d_hi <= d_lo:
        raise ValueError("Require 0 < d_min_m < d_max_m.")
    phi_tot = as_real_float(phi_coarse_total, "phi_coarse_total", non_negative=True, exclusive_max=1.0)
    n_cls = as_int_param(n_classes, "n_classes", min_value=1)
    q_exp = as_real_float(exponent, "exponent", positive=True)

    edges = np.geomspace(d_lo, d_hi, n_cls + 1)
    cdf = (edges**q_exp - d_lo**q_exp) / (d_hi**q_exp - d_lo**q_exp)
    weights = np.diff(cdf)
    d_means = np.sqrt(edges[:-1] * edges[1:])
    return tuple(
        AggregateSizeClass(float(dm), float(phi_tot * w))
        for dm, w in zip(d_means, weights)
    )


def single_arch_bridging_probability(
    diameter_m: float,
    clear_gap_m: float,
    phi_class: float,
    phi_total_coarse: float,
    phi_max: float = 0.64,
    arch_coordination_alpha: float = 2.1,
) -> float:
    """Elementary single-passage arch-bridging probability p_arch in [0, 1] (Roussel et al., 2009).

    Physical properties:
      - If phi_class == 0: p_arch = 0.
      - If diameter_m >= clear_gap_m (oversize grain): p_arch = 1 (deterministic single-grain steric plug).
      - If diameter_m < clear_gap_m: forming a compressive arch spanning clear_gap_m requires
        approximately b / D simultaneous steric contacts in the congested coarse skeleton, yielding
        exponential decay p_arch = (phi_eff / phi_max)^(alpha * (b / D - 1)) as b / D -> inf.
    """
    as_real_float(diameter_m, "diameter_m", positive=True)
    as_real_float(clear_gap_m, "clear_gap_m", positive=True)
    as_real_float(phi_max, "phi_max", positive=True, max_value=1.0)
    as_real_float(arch_coordination_alpha, "arch_coordination_alpha", positive=True)
    as_real_float(phi_class, "phi_class", non_negative=True)
    as_real_float(phi_total_coarse, "phi_total_coarse", non_negative=True)
    if not (0.0 <= phi_class <= phi_total_coarse < phi_max):
        raise ValueError("Require 0 <= phi_class <= phi_total_coarse < phi_max.")
    if phi_class == 0.0:
        return 0.0
    if diameter_m >= clear_gap_m:
        return 1.0

    # Crowding of surrounding coarse skeleton weighted by the class participation
    phi_eff = np.sqrt(phi_class * phi_total_coarse)
    ratio_b_d = clear_gap_m / diameter_m
    exponent = arch_coordination_alpha * (ratio_b_d - 1.0)
    return float(np.clip((phi_eff / phi_max) ** exponent, 0.0, 1.0))


def roussel_2009_blocking_probability(
    classes: tuple[AggregateSizeClass, ...] | list[AggregateSizeClass],
    clear_gap_m: float,
    poured_volume_m3: float,
    n_gaps: int = 3,
    phi_max: float = 0.64,
    arch_coordination_alpha: float = 2.1,
) -> dict[str, object]:
    """Probabilistic rebar filtration & blocking prediction across poured volume V (Roussel et al., 2009).

    For each sieve class k of volume fraction phi_k and sphere volume v_k = pi * D_k^3 / 6,
    passing concrete volume V across n_gaps openings generates N_pass,k = (phi_k * V / v_k) / n_gaps
    grain-passage events per opening. Assuming Poisson-independent arch nucleation events across
    all n_gaps openings, cumulative blocking probability across the gate is:
        P_block(V) = 1 - prod_k (1 - p_arch,k)^(N_total_grains,k)
                   = 1 - exp(-sum_k N_total_grains,k * [-ln(1 - p_arch,k)]).
    """
    as_real_float(clear_gap_m, "clear_gap_m", positive=True)
    as_real_float(poured_volume_m3, "poured_volume_m3", non_negative=True)
    ng = as_int_param(n_gaps, "n_gaps", min_value=1)
    as_real_float(phi_max, "phi_max", positive=True, max_value=1.0)
    as_real_float(arch_coordination_alpha, "arch_coordination_alpha", positive=True)

    cls_tuple = tuple(classes)
    phi_tot = float(sum(c.volume_fraction for c in cls_tuple))
    if phi_tot >= phi_max:
        raise ValueError(f"Total coarse volume fraction ({phi_tot:.3f}) must be below phi_max ({phi_max:.3f}).")

    if poured_volume_m3 == 0.0 or phi_tot == 0.0 or len(cls_tuple) == 0:
        return {
            "p_block": 0.0,
            "p_single_gap": 0.0,
            "p_all_gaps_blocked": 0.0,
            "n_gaps": ng,
            "hazard_per_m3": 0.0,
            "v50_m3": float("inf"),
            "d_max_m": max((c.diameter_m for c in cls_tuple), default=0.0),
            "gap_to_dmax": float("inf"),
            "class_p_arch": np.zeros(len(cls_tuple), dtype=float),
        }

    p_archs = np.empty(len(cls_tuple), dtype=float)
    hazard_per_m3 = 0.0
    deterministic_block = False

    for idx, c in enumerate(cls_tuple):
        pa = single_arch_bridging_probability(
            c.diameter_m,
            clear_gap_m,
            c.volume_fraction,
            phi_tot,
            phi_max=phi_max,
            arch_coordination_alpha=arch_coordination_alpha,
        )
        p_archs[idx] = pa
        if c.volume_fraction == 0.0 or pa == 0.0:
            continue
        v_grain = (np.pi / 6.0) * (c.diameter_m**3)
        grains_per_m3 = c.volume_fraction / v_grain
        if pa >= 1.0 - 1e-15:
            if grains_per_m3 * poured_volume_m3 >= 1.0:
                deterministic_block = True
            hazard_per_m3 = float("inf")
        elif not np.isinf(hazard_per_m3):
            # Divide independent arch-forming attempts by mean arch multiplicity m_k = clear_gap / D_k
            m_arch = max(clear_gap_m / c.diameter_m, 1.0)
            hazard_per_m3 += (grains_per_m3 / m_arch) * (-float(np.log1p(-pa)))

    if deterministic_block or np.isinf(hazard_per_m3):
        p_block = 1.0 if poured_volume_m3 > 0.0 else 0.0
        p_single = p_block
        p_all = p_block
        v50 = 0.0
    else:
        total_hazard = hazard_per_m3 * poured_volume_m3
        p_block = float(-np.expm1(-total_hazard))
        p_single = float(-np.expm1(-total_hazard / ng))
        p_all = float(p_single**ng)
        v50 = float(np.log(2.0) / hazard_per_m3) if hazard_per_m3 > 0.0 else float("inf")

    d_max = max(c.diameter_m for c in cls_tuple)
    return {
        "p_block": p_block,
        "p_single_gap": p_single,
        "p_all_gaps_blocked": p_all,
        "n_gaps": ng,
        "hazard_per_m3": hazard_per_m3,
        "v50_m3": v50,
        "d_max_m": d_max,
        "gap_to_dmax": clear_gap_m / d_max,
        "class_p_arch": p_archs,
    }


@dataclass(frozen=True)
class DEMContactParams:
    """2D Cundall & Strack (1979) linear spring-dashpot + Coulomb friction parameters."""

    k_normal_n_m: float = 2.5e4
    gamma_normal_kg_s: float = 18.0
    k_tangent_n_m: float = 1.0e4
    friction_mu: float = 0.45
    rho_solid_kg_m3: float = 2650.0
    slice_thickness_m: float = 0.015

    def __post_init__(self) -> None:
        as_real_float(self.k_normal_n_m, "k_normal_n_m", positive=True)
        as_real_float(self.gamma_normal_kg_s, "gamma_normal_kg_s", non_negative=True)
        as_real_float(self.k_tangent_n_m, "k_tangent_n_m", non_negative=True)
        as_real_float(self.friction_mu, "friction_mu", non_negative=True)
        as_real_float(self.rho_solid_kg_m3, "rho_solid_kg_m3", positive=True)
        as_real_float(self.slice_thickness_m, "slice_thickness_m", positive=True)


def analytical_spring_dashpot_restitution(
    k_normal_n_m: float,
    gamma_normal_kg_s: float,
    effective_mass_kg: float,
) -> float:
    """Exact normal restitution coefficient e_n for a clamped linear spring-dashpot collision.

    For reduced mass m_eff, undamped frequency omega_0 = sqrt(k_n / m_eff), and damping ratio
    zeta = gamma_n / (2 * sqrt(k_n * m_eff)):
      - zeta == 0: e_n = 1.0 (perfectly elastic).
      - 0 < zeta < 1: exact clamped separation occurs slightly before half-period pi / omega_d,
        with standard analytical restitution e_n = exp(-pi * zeta / sqrt(1 - zeta^2)) accurate
        to O(zeta^3) and exact in the light-to-moderate damping regime.
      - zeta >= 1: overdamped inelastic capture e_n = 0.0.
    """
    kn_f = as_real_float(k_normal_n_m, "k_normal_n_m", positive=True)
    gn_f = as_real_float(gamma_normal_kg_s, "gamma_normal_kg_s", non_negative=True)
    me_f = as_real_float(effective_mass_kg, "effective_mass_kg", positive=True)
    zeta = gn_f / (2.0 * np.sqrt(kn_f * me_f))
    if zeta >= 1.0:
        return 0.0
    if zeta == 0.0:
        return 1.0
    return float(np.exp(-np.pi * zeta / np.sqrt(1.0 - zeta**2)))


def simulate_2d_dem_particles(
    positions_m: np.ndarray,
    velocities_m_s: np.ndarray,
    radii_m: np.ndarray,
    contact: DEMContactParams,
    dt_s: float,
    n_steps: int,
    obstacle_positions_m: np.ndarray | None = None,
    obstacle_radii_m: np.ndarray | None = None,
    channel_half_width_m: float | None = None,
    driving_accel_x_m_s2: float = 0.0,
    mortar_viscosity_pa_s: float = 0.0,
    mortar_flow_vel_x_m_s: float = 0.0,
) -> dict[str, object]:
    """Pure-NumPy symplectic Velocity-Verlet 2D soft-sphere DEM kernel (Cundall & Strack, 1979).

    Supports:
      - Isolated particle-particle collisions (obstacle_positions_m=None, channel_half_width_m=None)
        for exact momentum, angular-momentum, energy, and restitution verification.
      - Confined channel flow past fixed circular steel rebars with Stokes-scaled background mortar
        drag F_drag,i = 6 * pi * eta_mortar * R_i * (u_mortar - v_i) * (slice_thickness / (2*R_i)).
    """
    pos = np.array(as_float_array(positions_m, "positions_m"), copy=True)
    vel = np.array(as_float_array(velocities_m_s, "velocities_m_s"), copy=True)
    rad = as_float_array(radii_m, "radii_m", positive=True)
    n_p = len(rad)
    if pos.shape != (n_p, 2) or vel.shape != (n_p, 2):
        raise ValueError("positions_m and velocities_m_s must be (N, 2) with positive radii_m (N,).")
    as_real_float(dt_s, "dt_s", positive=True)
    as_int_param(n_steps, "n_steps", min_value=1)
    as_real_float(mortar_viscosity_pa_s, "mortar_viscosity_pa_s", non_negative=True)
    as_real_float(driving_accel_x_m_s2, "driving_accel_x_m_s2")
    as_real_float(mortar_flow_vel_x_m_s, "mortar_flow_vel_x_m_s")
    if channel_half_width_m is not None:
        as_real_float(channel_half_width_m, "channel_half_width_m", positive=True)

    obs_pos = np.zeros((0, 2), dtype=float) if obstacle_positions_m is None else np.asarray(obstacle_positions_m, dtype=float)
    obs_rad = np.zeros(0, dtype=float) if obstacle_radii_m is None else np.asarray(obstacle_radii_m, dtype=float)
    n_obs = len(obs_rad)
    if obs_pos.shape != (n_obs, 2):
        raise ValueError("obstacle_positions_m must have shape (M, 2) matching obstacle_radii_m (M,).")

    masses = contact.rho_solid_kg_m3 * np.pi * (rad**2) * contact.slice_thickness_m
    inertias = 0.5 * masses * (rad**2)
    omega = np.zeros(n_p, dtype=float)

    # Tangential spring memory matrices: particle-particle (n_p, n_p), particle-obstacle (n_p, n_obs), particle-wall (n_p, 2)
    xi_pp = np.zeros((n_p, n_p), dtype=float)
    xi_po = np.zeros((n_p, n_obs), dtype=float)
    xi_pw = np.zeros((n_p, 2), dtype=float)  # col 0: y = -W/2, col 1: y = +W/2

    kn = contact.k_normal_n_m
    gn = contact.gamma_normal_kg_s
    kt = contact.k_tangent_n_m
    mu_f = contact.friction_mu

    def compute_forces_and_potential(
        p_cur: np.ndarray,
        v_cur: np.ndarray,
        w_cur: np.ndarray,
        update_tangential: bool,
    ) -> tuple[np.ndarray, np.ndarray, float, float, int]:
        forces = np.zeros((n_p, 2), dtype=float)
        torques = np.zeros(n_p, dtype=float)
        u_pot = 0.0
        f_max = 0.0
        n_contacts = 0

        if driving_accel_x_m_s2 != 0.0:
            forces[:, 0] += masses * driving_accel_x_m_s2

        if mortar_viscosity_pa_s > 0.0:
            # 2D slice drag scaling consistent with unit stress scale: F_drag ~ eta * h_slice * (u_f - v)
            c_drag = 3.0 * np.pi * mortar_viscosity_pa_s * contact.slice_thickness_m
            forces[:, 0] += c_drag * (mortar_flow_vel_x_m_s - v_cur[:, 0])
            forces[:, 1] += c_drag * (-v_cur[:, 1])
            torques -= c_drag * (rad**2) * w_cur

        # 1. Particle-particle contacts (vectorized pair discovery)
        if n_p > 1:
            diff = p_cur[:, None, :] - p_cur[None, :, :]
            dist2 = diff[:, :, 0] ** 2 + diff[:, :, 1] ** 2
            r_sum = rad[:, None] + rad[None, :]
            ii, jj = np.where(np.triu(dist2 < r_sum**2, k=1))
            if len(ii) < (n_p * (n_p - 1)) // 2 and update_tangential:
                # Reset broken contacts
                active_mask = np.zeros((n_p, n_p), dtype=bool)
                active_mask[ii, jj] = True
                xi_pp[~active_mask] = 0.0

            for a, b in zip(ii.tolist(), jj.tolist()):
                dx, dy = p_cur[a, 0] - p_cur[b, 0], p_cur[a, 1] - p_cur[b, 1]
                dist = float(np.hypot(dx, dy))
                if dist < 1e-15:
                    nx, ny, dist = 1.0, 0.0, 1e-15
                else:
                    nx, ny = dx / dist, dy / dist
                delta = (rad[a] + rad[b]) - dist
                if delta <= 0.0:
                    continue
                n_contacts += 1
                tx, ty = -ny, nx
                rvx, rvy = v_cur[a, 0] - v_cur[b, 0], v_cur[a, 1] - v_cur[b, 1]
                vn = rvx * nx + rvy * ny  # < 0 when approaching
                fn = max(0.0, kn * delta - gn * vn)
                u_pot += 0.5 * kn * (delta**2)

                # Surface relative tangential velocity at contact point
                vt = (rvx * tx + rvy * ty) - (rad[a] * w_cur[a] + rad[b] * w_cur[b])
                xi_val = xi_pp[a, b] + (vt * dt_s if update_tangential else 0.0)
                ft_trial = -kt * xi_val
                ft_lim = mu_f * fn
                if abs(ft_trial) > ft_lim:
                    ft = np.copysign(ft_lim, ft_trial)
                    if kt > 0.0 and update_tangential:
                        xi_val = -ft / kt
                else:
                    ft = ft_trial
                    u_pot += 0.5 * kt * (xi_val**2)
                if update_tangential:
                    xi_pp[a, b] = xi_val

                fx = fn * nx + ft * tx
                fy = fn * ny + ft * ty
                forces[a, 0] += fx
                forces[a, 1] += fy
                forces[b, 0] -= fx
                forces[b, 1] -= fy
                torques[a] -= rad[a] * ft
                torques[b] -= rad[b] * ft
                if fn > f_max:
                    f_max = fn

        # 2. Particle-rebar fixed circular obstacle contacts
        if n_obs > 0:
            diff_o = p_cur[:, None, :] - obs_pos[None, :, :]
            dist2_o = diff_o[:, :, 0] ** 2 + diff_o[:, :, 1] ** 2
            ro_sum = rad[:, None] + obs_rad[None, :]
            pi_idx, oi_idx = np.where(dist2_o < ro_sum**2)
            if update_tangential:
                act_o = np.zeros((n_p, n_obs), dtype=bool)
                act_o[pi_idx, oi_idx] = True
                xi_po[~act_o] = 0.0

            for a, o in zip(pi_idx.tolist(), oi_idx.tolist()):
                dx, dy = p_cur[a, 0] - obs_pos[o, 0], p_cur[a, 1] - obs_pos[o, 1]
                dist = max(float(np.hypot(dx, dy)), 1e-15)
                nx, ny = dx / dist, dy / dist
                delta = (rad[a] + obs_rad[o]) - dist
                if delta <= 0.0:
                    continue
                n_contacts += 1
                tx, ty = -ny, nx
                vn = v_cur[a, 0] * nx + v_cur[a, 1] * ny
                fn = max(0.0, kn * delta - gn * vn)
                u_pot += 0.5 * kn * (delta**2)

                vt = (v_cur[a, 0] * tx + v_cur[a, 1] * ty) - rad[a] * w_cur[a]
                xi_val = xi_po[a, o] + (vt * dt_s if update_tangential else 0.0)
                ft_trial = -kt * xi_val
                ft_lim = mu_f * fn
                if abs(ft_trial) > ft_lim:
                    ft = np.copysign(ft_lim, ft_trial)
                    if kt > 0.0 and update_tangential:
                        xi_val = -ft / kt
                else:
                    ft = ft_trial
                    u_pot += 0.5 * kt * (xi_val**2)
                if update_tangential:
                    xi_po[a, o] = xi_val

                forces[a, 0] += fn * nx + ft * tx
                forces[a, 1] += fn * ny + ft * ty
                torques[a] -= rad[a] * ft
                if fn > f_max:
                    f_max = fn

        # 3. Confining channel sidewalls y = +/- channel_half_width_m
        if channel_half_width_m is not None:
            hw = channel_half_width_m
            for a in range(n_p):
                # Bottom wall y = -hw (normal n = (0, +1), tangent t = (-1, 0))
                d_bot = (-hw + rad[a]) - p_cur[a, 1]
                if d_bot > 0.0:
                    n_contacts += 1
                    fn = max(0.0, kn * d_bot - gn * v_cur[a, 1])
                    u_pot += 0.5 * kn * (d_bot**2)
                    vt = -v_cur[a, 0] - rad[a] * w_cur[a]
                    xi_val = xi_pw[a, 0] + (vt * dt_s if update_tangential else 0.0)
                    ft_trial = -kt * xi_val
                    ft_lim = mu_f * fn
                    if abs(ft_trial) > ft_lim:
                        ft = float(np.copysign(ft_lim, ft_trial))
                        if kt > 0.0 and update_tangential:
                            xi_val = -ft / kt
                    else:
                        ft = float(ft_trial)
                        u_pot += 0.5 * kt * (xi_val**2)
                    if update_tangential:
                        xi_pw[a, 0] = xi_val
                    forces[a, 0] += -ft
                    forces[a, 1] += fn
                    torques[a] -= rad[a] * ft
                    f_max = max(f_max, fn)
                elif update_tangential:
                    xi_pw[a, 0] = 0.0

                # Top wall y = +hw (normal n = (0, -1), tangent t = (+1, 0))
                d_top = (p_cur[a, 1] + rad[a]) - hw
                if d_top > 0.0:
                    n_contacts += 1
                    fn = max(0.0, kn * d_top - gn * (-v_cur[a, 1]))
                    u_pot += 0.5 * kn * (d_top**2)
                    vt = v_cur[a, 0] - rad[a] * w_cur[a]
                    xi_val = xi_pw[a, 1] + (vt * dt_s if update_tangential else 0.0)
                    ft_trial = -kt * xi_val
                    ft_lim = mu_f * fn
                    if abs(ft_trial) > ft_lim:
                        ft = float(np.copysign(ft_lim, ft_trial))
                        if kt > 0.0 and update_tangential:
                            xi_val = -ft / kt
                    else:
                        ft = float(ft_trial)
                        u_pot += 0.5 * kt * (xi_val**2)
                    if update_tangential:
                        xi_pw[a, 1] = xi_val
                    forces[a, 0] += ft
                    forces[a, 1] += -fn
                    torques[a] -= rad[a] * ft
                    f_max = max(f_max, fn)
                elif update_tangential:
                    xi_pw[a, 1] = 0.0

        return forces, torques, u_pot, f_max, n_contacts

    f_cur, tau_cur, u0, f_max_peak, n_c = compute_forces_and_potential(pos, vel, omega, update_tangential=False)
    ke0 = 0.5 * float(np.sum(masses * np.sum(vel**2, axis=1)) + np.sum(inertias * (omega**2)))

    n_rec = min(n_steps, 120)
    rec_stride = max(1, n_steps // n_rec)
    t_hist = [0.0]
    energy_hist = [ke0 + u0]
    ke_hist = [ke0]
    mean_vx_hist = [float(np.mean(vel[:, 0]))]

    for step in range(1, n_steps + 1):
        # Half-step velocity update
        vel_half = vel + 0.5 * dt_s * (f_cur / masses[:, None])
        w_half = omega + 0.5 * dt_s * (tau_cur / inertias)
        # Full-step position update
        pos = pos + dt_s * vel_half
        # New forces using half-step velocities for damping & tangential slip increment
        f_new, tau_new, u_pot, f_m, n_c = compute_forces_and_potential(pos, vel_half, w_half, update_tangential=True)
        # Complete second half-step velocity update
        vel = vel_half + 0.5 * dt_s * (f_new / masses[:, None])
        omega = w_half + 0.5 * dt_s * (tau_new / inertias)
        f_cur, tau_cur = f_new, tau_new
        if f_m > f_max_peak:
            f_max_peak = f_m

        if step % rec_stride == 0 or step == n_steps:
            ke = 0.5 * float(np.sum(masses * np.sum(vel**2, axis=1)) + np.sum(inertias * (omega**2)))
            t_hist.append(step * dt_s)
            ke_hist.append(ke)
            energy_hist.append(ke + u_pot)
            mean_vx_hist.append(float(np.mean(vel[:, 0])))

    return {
        "positions_m": pos,
        "velocities_m_s": vel,
        "omega_rad_s": omega,
        "masses_kg": masses,
        "t_s": np.asarray(t_hist, dtype=float),
        "kinetic_energy_j": np.asarray(ke_hist, dtype=float),
        "total_energy_j": np.asarray(energy_hist, dtype=float),
        "mean_vx_m_s": np.asarray(mean_vx_hist, dtype=float),
        "max_normal_force_n": float(f_max_peak),
        "final_active_contacts": int(n_c),
    }


def simulate_rebar_gate_dem(
    clear_gap_m: float,
    particle_diameter_m: float = 0.016,
    n_particles: int = 36,
    n_rebars: int = 3,
    rebar_diameter_m: float = 0.012,
    gate_x_m: float = 0.12,
    t_end_s: float = 1.10,
    dt_s: float = 2.0e-4,
    contact: DEMContactParams | None = None,
    mortar_viscosity_pa_s: float = 12.0,
    mortar_flow_vel_x_m_s: float = 0.32,
    driving_accel_x_m_s2: float = 4.5,
    seed: int = 2027,
) -> dict[str, object]:
    """Simulate a 2D coarse-aggregate suspension approaching an L-box steel rebar screen via DEM.

    Places ``n_rebars`` fixed circular bars at ``x = gate_x_m`` separated by ``clear_gap_m`` (with
    half-gap clearance to the confining sidewalls ``y = +/- W/2`` so every opening has uniform
    clear width ``clear_gap_m``), initializes ``n_particles`` non-overlapping coarse grains
    upstream (`x < gate_x_m`), and measures passed fraction, force-chain arch formation, and
    jamming arrest.
    """
    as_real_float(clear_gap_m, "clear_gap_m", positive=True)
    as_real_float(particle_diameter_m, "particle_diameter_m", positive=True)
    as_int_param(n_particles, "n_particles", min_value=1)
    as_int_param(n_rebars, "n_rebars", min_value=1)
    as_real_float(rebar_diameter_m, "rebar_diameter_m", positive=True)
    as_real_float(gate_x_m, "gate_x_m")
    as_real_float(t_end_s, "t_end_s", positive=True)
    as_real_float(dt_s, "dt_s", positive=True)

    prm = DEMContactParams() if contact is None else contact
    pitch = clear_gap_m + rebar_diameter_m
    # n_rebars interior bars + 2 wall half-bars forming (n_rebars + 1) identical circular-throat gaps of width clear_gap_m
    channel_w = (n_rebars + 1) * clear_gap_m + (n_rebars + 1) * rebar_diameter_m
    half_w = 0.5 * channel_w
    y_interior = -half_w + 0.5 * rebar_diameter_m + clear_gap_m + 0.5 * rebar_diameter_m + np.arange(n_rebars, dtype=float) * pitch
    y_all_bars = np.concatenate([[-half_w], y_interior, [half_w]])
    obs_pos = np.column_stack([np.full(len(y_all_bars), gate_x_m, dtype=float), y_all_bars])
    obs_rad = np.full(len(y_all_bars), 0.5 * rebar_diameter_m, dtype=float)

    rng = np.random.default_rng(seed)
    r_mean = 0.5 * particle_diameter_m
    radii = r_mean * rng.uniform(0.94, 1.06, size=n_particles)

    # Dense close-packed hexagonal reservoir immediately behind the L-box gate (x < gate_x_m)
    r_max = float(np.max(radii))
    margin_y = r_max * 1.03
    span_y = max(channel_w - 2.0 * margin_y, 0.0)
    ny_even = max(2, int(np.floor(span_y / (2.03 * r_max))) + 1)
    ys_even = np.linspace(-half_w + margin_y, half_w - margin_y, ny_even)
    dy_even = float(ys_even[1] - ys_even[0]) if ny_even > 1 else 2.05 * r_max
    ys_odd = 0.5 * (ys_even[:-1] + ys_even[1:]) if ny_even > 1 else ys_even
    dx_lat = max(1.76 * r_max, float(np.sqrt(max((2.04 * r_max) ** 2 - (0.5 * dy_even) ** 2, (1.76 * r_max) ** 2))))

    pts: list[list[float]] = []
    ix = 0
    x_front = gate_x_m - 0.5 * rebar_diameter_m - 1.05 * r_max
    while len(pts) < n_particles:
        x_row = x_front - ix * dx_lat
        y_row = ys_even if (ix % 2 == 0) else ys_odd
        for y_base in y_row:
            if len(pts) >= n_particles:
                break
            yv = float(np.clip(y_base + rng.uniform(-0.02, 0.02) * r_mean, -half_w + margin_y, half_w - margin_y))
            pts.append([x_row, yv])
        ix += 1

    pos0 = np.asarray(pts[:n_particles], dtype=float)
    vel0 = np.zeros((n_particles, 2), dtype=float)
    n_steps = max(10, int(round(t_end_s / dt_s)))

    res = simulate_2d_dem_particles(
        pos0,
        vel0,
        radii,
        contact=prm,
        dt_s=dt_s,
        n_steps=n_steps,
        obstacle_positions_m=obs_pos,
        obstacle_radii_m=obs_rad,
        channel_half_width_m=half_w,
        driving_accel_x_m_s2=driving_accel_x_m_s2,
        mortar_viscosity_pa_s=mortar_viscosity_pa_s,
        mortar_flow_vel_x_m_s=mortar_flow_vel_x_m_s,
    )

    pos_f = np.asarray(res["positions_m"], dtype=float)
    vel_f = np.asarray(res["velocities_m_s"], dtype=float)
    passed_mask = pos_f[:, 0] > (gate_x_m + 0.5 * rebar_diameter_m + radii)
    passed_frac = float(np.mean(passed_mask))
    upstream_mask = ~passed_mask
    upstream_speed = float(np.mean(np.hypot(vel_f[upstream_mask, 0], vel_f[upstream_mask, 1]))) if np.any(upstream_mask) else 0.0
    jammed = (passed_frac < 0.55) and (upstream_speed < 0.06 * max(mortar_flow_vel_x_m_s, 0.1))

    return {
        **res,
        "initial_positions_m": pos0,
        "radii_m": radii,
        "rebar_positions_m": obs_pos,
        "rebar_radii_m": obs_rad,
        "channel_half_width_m": half_w,
        "gate_x_m": gate_x_m,
        "clear_gap_m": clear_gap_m,
        "gap_to_diam_ratio": clear_gap_m / particle_diameter_m,
        "passed_fraction": passed_frac,
        "n_passed": int(np.sum(passed_mask)),
        "jammed": bool(jammed),
    }
