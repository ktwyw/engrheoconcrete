"""Chapter 12: Two-fluid concrete pumping with a lubrication layer — unification and field pipelines.

Implements:
    - Zhaidarbek, Tleubek, Berdibek & Wang (2023, Cement and Concrete Research 163,
      107035) Exact Two-Fluid Coaxial Superposition Theorem (Eqs. 11-12 & Appendix A)
      covering Case I (CVC unyielded core, r_plug >= R - ell), Case II (SCC sheared
      bulk zone, r_plug < R - ell), and mixed constitutive pairs.
    - Exact algebraic unification checks against Kwon et al. (2013 Part II, Eq. 9)
      and Khatib & Khayat (2021, Eq. 29).
    - Two-step asymptotic reduction to Kaplan, de Larrard & Sedran (2001, 2005) and
      Mechtcherine et al. (2014) SLIPER piecewise-linear formulas, including the
      convexity overprediction bound of the first-order thin-layer tangent (Eqs. 21-23).
    - Full-scale pipeline benchmark tables: Kwon et al. (2013) 23 horizontal 350 m &
      548 m tests, the 576 m vertical Burj Khalifa record test, and Khatib & Khayat
      (2021) Mix 12.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from ._validation import as_real_float
from .constitutive import UnifiedYieldStressFluid
from .pipe_single import q_hp_single_fluid

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)
_GL01_X = 0.5 * (_GL_X + 1.0)
_GL01_W = 0.5 * _GL_W


@dataclass(frozen=True)
class TwoFluidPipeConfig:
    """Geometric and rheological parameters of coaxial concrete + lubrication-layer pipe flow."""

    bulk: UnifiedYieldStressFluid
    lubrication: UnifiedYieldStressFluid
    pipe_radius_m: float = 0.0625
    ll_thickness_m: float = 0.0015

    def __post_init__(self) -> None:
        rp = as_real_float(self.pipe_radius_m, "pipe_radius_m", positive=True)
        as_real_float(self.ll_thickness_m, "ll_thickness_m", non_negative=True, exclusive_max=rp)


@dataclass(frozen=True)
class PumpingRadialProfile:
    """Radial distributions of shear stress, shear rate, and axial velocity across [0, R]."""

    r_m: np.ndarray
    r_norm: np.ndarray
    tau_pa: np.ndarray
    gdot_s: np.ndarray
    uz_m_s: np.ndarray
    r_plug_m: float
    r_interface_m: float
    v_interface_m_s: float
    u_plug_m_s: float
    flow_rate_m3_s: float
    flow_rate_l_s: float
    regime: str


def two_fluid_flow_rate(cfg: TwoFluidPipeConfig, grad_p_pa_m: float) -> float:
    """Exact volumetric flow rate Q [m^3/s] via Zhaidarbek & Wang Superposition Theorem (Eqs. 11-12).

    Q = Q_HP(eta_LL, R, G) - Q_HP(eta_LL, R - ell, G) + Q_HP(eta_bulk, R - ell, G).
    """
    as_real_float(grad_p_pa_m, "grad_p_pa_m")
    if grad_p_pa_m <= 0.0:
        return 0.0
    r_pipe = cfg.pipe_radius_m
    r_core = r_pipe - cfg.ll_thickness_m
    q_ll_outer = q_hp_single_fluid(cfg.lubrication, r_pipe, grad_p_pa_m)
    q_ll_inner = q_hp_single_fluid(cfg.lubrication, r_core, grad_p_pa_m)
    q_core = q_hp_single_fluid(cfg.bulk, r_core, grad_p_pa_m)
    return float(max(0.0, q_ll_outer - q_ll_inner + q_core))


def kaplan_approx_flow_rate(cfg: TwoFluidPipeConfig, grad_p_pa_m: float) -> float:
    """Extended Kaplan first-order thin-layer tangent approximation Q_Kaplan [m^3/s] (Eqs. 21-23)."""
    as_real_float(grad_p_pa_m, "grad_p_pa_m")
    if grad_p_pa_m <= 0.0:
        return 0.0
    r_pipe = cfg.pipe_radius_m
    tau_w = 0.5 * grad_p_pa_m * r_pipe
    if tau_w <= cfg.lubrication.tau_0:
        return 0.0
    gdot_w = float(cfg.lubrication.shear_rate(tau_w))
    u_slip = cfg.ll_thickness_m * gdot_w
    q_bulk_full = q_hp_single_fluid(cfg.bulk, r_pipe, grad_p_pa_m)
    return float(np.pi * (r_pipe**2) * u_slip + q_bulk_full)


def solve_pressure_gradient_for_flow_rate(
    cfg: TwoFluidPipeConfig,
    target_q_m3_s: float,
) -> float:
    """Solve modified pressure gradient G = Delta_P_mod / L [Pa/m] for a target discharge Q [m^3/s]."""
    as_real_float(target_q_m3_s, "target_q_m3_s")
    if target_q_m3_s <= 0.0:
        return 0.0
    r_pipe = cfg.pipe_radius_m
    r_int = r_pipe - cfg.ll_thickness_m
    g_min = (
        (2.0 * cfg.bulk.tau_0 / r_pipe)
        if cfg.ll_thickness_m == 0.0
        else min(2.0 * cfg.lubrication.tau_0 / r_pipe, 2.0 * cfg.bulk.tau_0 / r_int)
    )
    gdot_app = 4.0 * target_q_m3_s / (np.pi * (r_pipe**3))
    tau_est = max(
        abs(float(cfg.lubrication.shear_stress(max(gdot_app, 1e-30)))),
        abs(float(cfg.bulk.shear_stress(max(gdot_app, 1e-30)))),
    )
    g_hi = max(2.0 * g_min, 2.0 * tau_est / r_pipe, 1e-30)
    while two_fluid_flow_rate(cfg, g_hi) < target_q_m3_s:
        g_hi *= 2.5

    def _residual(gv: float) -> float:
        return two_fluid_flow_rate(cfg, gv) - target_q_m3_s

    return float(brentq(_residual, g_min, g_hi, xtol=1e-12 * max(g_hi, 1e-30), rtol=1e-12))


def _integrate_gdot_interval(
    fluid: UnifiedYieldStressFluid,
    r_a: float,
    r_b: float,
    grad_p_pa_m: float,
) -> float:
    if r_b <= r_a or grad_p_pa_m <= 0.0:
        return 0.0
    r_yield = (2.0 * fluid.tau_0) / grad_p_pa_m
    lo = max(r_a, r_yield)
    if r_b <= lo:
        return 0.0
    pts = lo + (r_b - lo) * _GL01_X
    gd = np.asarray(fluid.shear_rate(0.5 * grad_p_pa_m * pts), dtype=float)
    return float((r_b - lo) * np.sum(_GL01_W * gd))


def compute_twofluid_radial_profiles(
    cfg: TwoFluidPipeConfig,
    grad_p_pa_m: float,
    n_bulk_pts: int = 200,
    n_ll_pts: int = 80,
) -> PumpingRadialProfile:
    """Compute radial stress, discontinuous shear-rate jump, and continuous axial velocity across [0, R]."""
    r_pipe = cfg.pipe_radius_m
    r_int = r_pipe - cfg.ll_thickness_m
    r_plug = min(r_pipe, 2.0 * cfg.bulk.tau_0 / grad_p_pa_m) if grad_p_pa_m > 0.0 else r_pipe

    r_bulk = np.linspace(0.0, r_int, n_bulk_pts)
    if cfg.ll_thickness_m <= 0.0 or n_ll_pts <= 0:
        r_ll = np.empty(0, dtype=float)
    else:
        eps_r = min(1e-9 * r_pipe, 0.01 * cfg.ll_thickness_m)
        r_ll = np.linspace(r_int + eps_r, r_pipe, n_ll_pts)
    r_all = np.concatenate([r_bulk, r_ll])

    tau_all = 0.5 * max(grad_p_pa_m, 0.0) * r_all
    gdot_bulk = np.asarray(cfg.bulk.shear_rate(0.5 * max(grad_p_pa_m, 0.0) * r_bulk), dtype=float)
    gdot_ll = (
        np.asarray(cfg.lubrication.shear_rate(0.5 * max(grad_p_pa_m, 0.0) * r_ll), dtype=float)
        if len(r_ll) > 0
        else np.empty(0, dtype=float)
    )
    gdot_all = np.concatenate([gdot_bulk, gdot_ll])

    v_int = _integrate_gdot_interval(cfg.lubrication, r_int, r_pipe, grad_p_pa_m)
    uz_ll = (
        np.array([_integrate_gdot_interval(cfg.lubrication, float(rv), r_pipe, grad_p_pa_m) for rv in r_ll])
        if len(r_ll) > 0
        else np.empty(0, dtype=float)
    )
    uz_bulk = np.array([v_int + _integrate_gdot_interval(cfg.bulk, float(rv), r_int, grad_p_pa_m) for rv in r_bulk])
    uz_all = np.concatenate([uz_bulk, uz_ll])

    q_m3_s = two_fluid_flow_rate(cfg, grad_p_pa_m)
    r_y_ll = (2.0 * cfg.lubrication.tau_0 / grad_p_pa_m) if grad_p_pa_m > 0.0 else r_pipe
    if q_m3_s <= 0.0:
        regime = "no_flow"
    elif cfg.ll_thickness_m > 0.0 and r_plug >= r_int and (r_int < r_y_ll < r_pipe):
        regime = "Case I (plug core + partial LL plug)"
    elif r_plug >= r_int:
        regime = "Case I (CVC plug core)"
    else:
        regime = "Case II (SCC plug + sheared bulk)"

    return PumpingRadialProfile(
        r_m=r_all,
        r_norm=r_all / r_pipe,
        tau_pa=tau_all,
        gdot_s=gdot_all,
        uz_m_s=uz_all,
        r_plug_m=float(r_plug),
        r_interface_m=float(r_int),
        v_interface_m_s=float(v_int),
        u_plug_m_s=float(uz_bulk[0]),
        flow_rate_m3_s=q_m3_s,
        flow_rate_l_s=q_m3_s * 1000.0,
        regime=regime,
    )


def kaplan_2005_piecewise_linear_pressure_gradient(
    tau_0_bulk_pa: float,
    mu_p_bulk_pa_s: float,
    tau_0i_pa: float,
    eta_interface_pa_s_m: float,
    pipe_radius_m: float,
    flow_rate_m3_s: float,
    filling_coeff_kr: float = 1.0,
) -> float:
    """Kaplan, de Larrard & Sedran (2001 Eqs. 2-3; 2005 Eqs. 23-24) two-branch pressure gradient G [Pa/m]."""
    if (
        pipe_radius_m <= 0.0
        or filling_coeff_kr <= 0.0
        or mu_p_bulk_pa_s <= 0.0
        or tau_0_bulk_pa < 0.0
        or tau_0i_pa < 0.0
        or eta_interface_pa_s_m < 0.0
    ):
        raise ValueError(
            "Require positive pipe_radius_m, filling_coeff_kr, mu_p_bulk_pa_s and non-negative yield/interface terms."
        )
    if flow_rate_m3_s <= 0.0:
        return 0.0
    r = pipe_radius_m
    q_eff = flow_rate_m3_s / filling_coeff_kr
    vg_1 = q_eff / (np.pi * (r**2))
    tau_w_1 = tau_0i_pa + eta_interface_pa_s_m * vg_1
    g_branch1 = (2.0 / r) * tau_w_1

    if tau_w_1 <= (4.0 / 3.0) * tau_0_bulk_pa:
        return float(g_branch1)

    num = (
        (q_eff / (np.pi * (r**2)))
        - (r / (4.0 * mu_p_bulk_pa_s)) * tau_0i_pa
        + (r / (3.0 * mu_p_bulk_pa_s)) * tau_0_bulk_pa
    )
    den = 1.0 + (r / (4.0 * mu_p_bulk_pa_s)) * eta_interface_pa_s_m
    vg_2 = num / den
    g_branch2 = (2.0 / r) * (tau_0i_pa + eta_interface_pa_s_m * vg_2)
    return float(min(g_branch1, g_branch2))


def kwon_2013_bingham_flow_rate(
    tau_p0_pa: float,
    mu_p_pa_s: float,
    tau_s0_pa: float,
    mu_s_pa_s: float,
    pipe_radius_m: float,
    ll_thickness_m: float,
    grad_p_pa_m: float,
) -> float:
    """Literal Eq. (9) of Kwon et al. (2013 Part II, ACI Mater. J. 110, p. 659) in [m^3/s]."""
    as_real_float(grad_p_pa_m, "grad_p_pa_m")
    if grad_p_pa_m <= 0.0:
        return 0.0
    r_p = pipe_radius_m
    r_l = max(0.0, r_p - ll_thickness_m)
    if 0.5 * grad_p_pa_m * r_p <= tau_s0_pa:
        return 0.0
    r_g = min(r_l, (2.0 * tau_p0_pa) / grad_p_pa_m)
    pref = np.pi / (24.0 * mu_s_pa_s * mu_p_pa_s)
    term_ll = 3.0 * mu_p_pa_s * grad_p_pa_m * (r_p**4 - r_l**4) - 8.0 * tau_s0_pa * mu_p_pa_s * (r_p**3 - r_l**3)
    term_bulk = 3.0 * mu_s_pa_s * grad_p_pa_m * (r_l**4 - r_g**4) - 8.0 * tau_p0_pa * mu_s_pa_s * (r_l**3 - r_g**3)
    return float(max(0.0, pref * (term_ll + term_bulk)))


def khatib_khayat_2021_eq29_flow_rate(
    tau_0c_pa: float,
    mu_pc_pa_s: float,
    tau_0l_pa: float,
    mu_pl_pa_s: float,
    pipe_radius_m: float,
    ll_thickness_m: float,
    grad_p_pa_m: float,
) -> float:
    """Literal 17-term Eq. (29) of Khatib & Khayat (2021, ACI Mater. J. 118, p. 7) in [m^3/s] (Case II domain)."""
    as_real_float(grad_p_pa_m, "grad_p_pa_m")
    if grad_p_pa_m <= 0.0:
        return 0.0
    r = pipe_radius_m
    th = ll_thickness_m
    dp = grad_p_pa_m
    num = (
        -12.0 * mu_pl_pa_s * (dp**4) * (r**7) * th
        + 18.0 * mu_pl_pa_s * (dp**4) * (r**6) * (th**2)
        - 12.0 * mu_pl_pa_s * (dp**4) * (r**5) * (th**3)
        - 8.0 * tau_0c_pa * (r**7) * mu_pl_pa_s * (dp**3)
        + 12.0 * mu_pc_pa_s * (r**7) * (dp**4) * th
        - 18.0 * mu_pc_pa_s * (r**6) * (dp**4) * (th**2)
        + 12.0 * mu_pc_pa_s * (r**5) * (dp**4) * (th**3)
        + 24.0 * tau_0c_pa * (r**6) * mu_pl_pa_s * (dp**3) * th
        - 24.0 * tau_0c_pa * (r**5) * mu_pl_pa_s * (dp**3) * (th**2)
        + 8.0 * tau_0c_pa * (r**4) * mu_pl_pa_s * (dp**3) * (th**3)
        - 24.0 * mu_pc_pa_s * th * tau_0l_pa * (r**6) * (dp**3)
        + 24.0 * mu_pc_pa_s * (th**2) * tau_0l_pa * (r**5) * (dp**3)
        - 8.0 * mu_pc_pa_s * (th**3) * tau_0l_pa * (r**4) * (dp**3)
        + 16.0 * (tau_0c_pa**4) * (r**4) * mu_pl_pa_s
        + 3.0 * mu_pl_pa_s * (dp**4) * (r**8)
        + 3.0 * mu_pl_pa_s * (r**4) * (dp**4) * (th**4)
        - 3.0 * mu_pc_pa_s * (r**4) * (dp**4) * (th**4)
    )
    den = 24.0 * (r**4) * (dp**3) * mu_pc_pa_s * mu_pl_pa_s
    return float((np.pi / den) * num)


# Kwon et al. (2013 Part II, Tables 2 & 3): DN125 (D = 125 mm, R = 62.5 mm), ell = 2.0 mm, L = 350 m & 548 m
# Columns: (mix_label, L_m, tau_p0i, mu_pi, tau_s0i, mu_si, tau_p0a, mu_pa, G_kPa_m, Q_meas_m3_h, Q_paper_c1, Q_paper_c4)
KWON_2013_FIELD_TESTS: tuple[tuple, ...] = (
    ("Mix1-30MPa", 350, 255.0, 36.0, 43.0, 1.44, 378.0, 23.0, 27.6, 61.5, 56.5, 57.2),
    ("Mix1-30MPa", 350, 255.0, 36.0, 43.0, 1.44, 378.0, 23.0, 18.2, 32.5, 34.5, 33.0),
    ("Mix2-50MPa", 350, 89.0, 54.9, 46.6, 1.56, 120.0, 45.1, 31.7, 61.3, 60.6, 62.2),
    ("Mix2-50MPa", 350, 89.0, 54.9, 46.6, 1.56, 120.0, 45.1, 20.5, 34.8, 37.8, 38.5),
    ("Mix2-50MPa", 548, 60.6, 55.4, 35.2, 1.86, 65.7, 47.1, 25.2, 45.2, 41.7, 43.0),
    ("Mix2-50MPa", 548, 60.6, 55.4, 35.2, 1.86, 65.7, 47.1, 19.8, 33.5, 32.1, 33.1),
    ("Mix2-50MPa", 548, 60.6, 55.4, 35.2, 1.86, 65.7, 47.1, 15.1, 21.9, 23.9, 24.5),
    ("Mix3-80MPa", 350, 0.10, 231.0, 24.9, 6.52, 0.10, 152.0, 43.7, 22.7, 20.9, 22.8),
    ("Mix3-80MPa", 350, 0.10, 231.0, 24.9, 6.52, 0.10, 152.0, 25.1, 13.3, 11.8, 12.9),
    ("Mix3-80MPa", 548, 0.10, 219.0, 6.30, 6.14, 0.10, 144.0, 29.3, 17.3, 15.0, 16.3),
    ("Mix3-80MPa", 548, 0.10, 219.0, 6.30, 6.14, 0.10, 144.0, 21.1, 12.4, 10.8, 11.8),
    ("Mix3-80MPa", 548, 0.10, 219.0, 6.30, 6.14, 0.10, 144.0, 14.9, 8.9, 7.6, 8.3),
    ("Mix4-80MPa", 350, 79.5, 72.7, 60.3, 3.61, 58.2, 58.1, 42.2, 53.4, 39.5, 42.3),
    ("Mix4-80MPa", 350, 79.5, 72.7, 60.3, 3.61, 58.2, 58.1, 26.8, 29.1, 24.1, 26.0),
    ("Mix4-80MPa", 548, 70.7, 72.1, 56.9, 2.04, 50.0, 60.0, 25.7, 40.6, 36.8, 38.3),
    ("Mix4-80MPa", 548, 70.7, 72.1, 56.9, 2.04, 50.0, 60.0, 18.2, 30.0, 25.1, 26.2),
    ("Mix4-80MPa", 548, 70.7, 72.1, 56.9, 2.04, 50.0, 60.0, 13.6, 21.2, 17.9, 18.8),
    ("Mix5-200MPa", 548, 0.10, 114.7, 0.10, 6.31, 0.10, 75.8, 29.4, 19.7, 17.1, 19.6),
    ("Mix5-200MPa", 548, 0.10, 114.7, 0.10, 6.31, 0.10, 75.8, 20.9, 14.0, 12.2, 13.9),
    ("Mix6-200MPa-Fibre", 548, 0.10, 157.0, 0.10, 6.37, 0.10, 119.0, 27.9, 14.7, 14.9, 15.9),
    ("Mix6-200MPa-Fibre", 548, 0.10, 157.0, 0.10, 6.37, 0.10, 119.0, 21.5, 11.0, 11.4, 12.3),
    ("Mix7-200MPa", 548, 0.10, 139.0, 63.7, 7.16, 0.10, 96.1, 31.0, 17.3, 14.9, 16.7),
    ("Mix7-200MPa", 548, 0.10, 139.0, 63.7, 7.16, 0.10, 96.1, 24.3, 12.6, 11.5, 13.0),
)

BURJ_KHALIFA_VERTICAL_TEST: dict[str, float] = {
    "pipe_radius_m": 0.0762,
    "ll_thickness_m": 0.0020,
    "l_horiz_m": 83.0,
    "h_vert_m": 576.0,
    "rho_kg_m3": 2400.0,
    "p_total_pa": 17.1e6,
    "p_net_pa": 3.55e6,
    "tau_p0_pa": 0.10,
    "mu_p_pa_s": 44.1,
    "tau_s0_pa": 0.07,
    "mu_s_pa_s": 1.68,
    "q_measured_m3_h": 21.3,
    "q_paper_m3_h": 20.6,
}

# Zhaidarbek & Wang (2023 Table 1) rheological test cases used in Figs. 3-10
ZHAIDARBEK_2023_TABLE1: dict[str, dict[str, float]] = {
    "CVC_Bingham": {"tau_0": 350.0, "mu_p": 35.0, "k_cons": 0.0, "n_idx": 1.0},
    "SCC_HB_thin": {"tau_0": 50.0, "mu_p": 0.0, "k_cons": 45.0, "n_idx": 0.80},
    "SCC_HB_thick": {"tau_0": 50.0, "mu_p": 0.0, "k_cons": 20.0, "n_idx": 1.30},
    "SCC_ModBingham_pos": {"tau_0": 45.0, "mu_p": 30.0, "k_cons": 0.6667, "n_idx": 2.0},
    "LL_Mortar_Bingham": {"tau_0": 15.0, "mu_p": 2.5, "k_cons": 0.0, "n_idx": 1.0},
    "LL_Mortar_HB": {"tau_0": 12.0, "mu_p": 0.0, "k_cons": 3.2, "n_idx": 1.15},
}
