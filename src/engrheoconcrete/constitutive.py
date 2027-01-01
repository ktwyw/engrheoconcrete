"""Chapter 01: Multiscale suspension packing and unified 4-parameter yield-stress rheology.

Implements:
    - Krieger-Dougherty (1959) suspension viscosity scaling and Chateau-Ovarlez-Trung
      (2008) yield-stress homogenization across cement paste, mortar, and concrete.
    - Signed odd-parity 4-parameter unified yield-stress constitutive equation
      (Zhaidarbek, Tleubek, Berdibek & Wang, 2023 Eq. 5):
          tau(gdot) = sign(gdot) * (tau_0 + mu_p * |gdot| + K * |gdot|^n)
      covering Bingham, Herschel-Bulkley, Modified Bingham, and Casson /
      Caggioni-Trappe-Spicer models, together with smooth Papanastasiou (1987)
      regularization free of zero-rate 0/0 singularities.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from ._validation import as_float_array, as_real_float


def krieger_dougherty_viscosity(
    eta_matrix: float,
    phi: np.ndarray | float,
    phi_max: float = 0.65,
    intrinsic_viscosity: float = 2.5,
) -> np.ndarray | float:
    """Krieger-Dougherty (1959) suspension viscosity eta(phi) (Heirman et al., 2009 Eq. 23)."""
    eta_m = as_real_float(eta_matrix, "eta_matrix", positive=True)
    p_max = as_real_float(phi_max, "phi_max", positive=True)
    iv = as_real_float(intrinsic_viscosity, "intrinsic_viscosity", positive=True)
    phi_arr = as_float_array(phi, "phi", non_negative=True)
    if np.any(phi_arr >= p_max):
        raise ValueError(f"Solid volume fraction phi must lie in [0, {p_max}).")
    val = eta_m * np.power(1.0 - phi_arr / p_max, -iv * p_max)
    return float(val) if np.ndim(phi) == 0 else val


def chateau_ovarlez_yield_stress(
    tau0_matrix: float,
    phi: np.ndarray | float,
    phi_max: float = 0.65,
    intrinsic_viscosity: float = 2.5,
) -> np.ndarray | float:
    """Chateau, Ovarlez & Trung (2008, J. Rheol. 52, 489-506) suspension yield-stress scaling."""
    t0_m = as_real_float(tau0_matrix, "tau0_matrix", non_negative=True)
    p_max = as_real_float(phi_max, "phi_max", positive=True)
    iv = as_real_float(intrinsic_viscosity, "intrinsic_viscosity", positive=True)
    phi_arr = as_float_array(phi, "phi", non_negative=True)
    if np.any(phi_arr >= p_max):
        raise ValueError(f"Solid volume fraction phi must lie in [0, {p_max}).")
    val = t0_m * np.sqrt(
        (1.0 - phi_arr) * np.power(1.0 - phi_arr / p_max, -iv * p_max)
    )
    return float(val) if np.ndim(phi) == 0 else val


@dataclass(frozen=True)
class UnifiedYieldStressFluid:
    """Signed 4-parameter yield-stress fluid (Zhaidarbek & Wang, 2023 Eq. 5):

        tau(gdot) = sign(gdot) * (tau_0 + mu_p * |gdot| + K * |gdot|^n)   for gdot != 0,
        tau(0)    = 0.0.
    """

    tau_0: float = 0.0
    mu_p: float = 0.0
    k_cons: float = 0.0
    n_idx: float = 1.0
    model_tag: str = "general4"

    def __post_init__(self) -> None:
        as_real_float(self.tau_0, "tau_0", non_negative=True)
        as_real_float(self.mu_p, "mu_p", non_negative=True)
        as_real_float(self.k_cons, "k_cons")
        as_real_float(self.n_idx, "n_idx", positive=True)
        if self.k_cons < 0.0 and (
            self.mu_p <= 0.0
            or self.n_idx < 1.0
            or (abs(self.n_idx - 1.0) <= 1e-15 and self.mu_p + self.k_cons <= 0.0)
        ):
            raise ValueError(
                "Constitutive law with k_cons < 0 must remain strictly increasing near zero shear rate."
            )

    @classmethod
    def newtonian(cls, mu: float) -> "UnifiedYieldStressFluid":
        mu_f = as_real_float(mu, "mu", non_negative=True)
        return cls(tau_0=0.0, mu_p=mu_f, k_cons=0.0, n_idx=1.0, model_tag="newtonian")

    @classmethod
    def bingham(cls, tau_0: float, mu_p: float) -> "UnifiedYieldStressFluid":
        t0_f = as_real_float(tau_0, "tau_0", non_negative=True)
        mu_f = as_real_float(mu_p, "mu_p", non_negative=True)
        return cls(tau_0=t0_f, mu_p=mu_f, k_cons=0.0, n_idx=1.0, model_tag="bingham")

    @classmethod
    def herschel_bulkley(cls, tau_0: float, k_cons: float, n_idx: float) -> "UnifiedYieldStressFluid":
        t0_f = as_real_float(tau_0, "tau_0", non_negative=True)
        k_f = as_real_float(k_cons, "k_cons", non_negative=True)
        n_f = as_real_float(n_idx, "n_idx", positive=True)
        return cls(tau_0=t0_f, mu_p=0.0, k_cons=k_f, n_idx=n_f, model_tag="hb")

    @classmethod
    def modified_bingham(cls, tau_0: float, mu_p: float, c_quad: float) -> "UnifiedYieldStressFluid":
        t0_f = as_real_float(tau_0, "tau_0", non_negative=True)
        mu_f = as_real_float(mu_p, "mu_p", non_negative=True)
        cq_f = as_real_float(c_quad, "c_quad")
        if cq_f == 0.0:
            return cls.bingham(tau_0=t0_f, mu_p=mu_f)
        return cls(tau_0=t0_f, mu_p=mu_f, k_cons=cq_f, n_idx=2.0, model_tag="mod_bingham")

    @classmethod
    def casson(cls, tau_0: float, eta_inf: float) -> "UnifiedYieldStressFluid":
        """Exact expansion (sqrt(tau_0) + sqrt(eta_inf * |gdot|))^2 = tau_0 + eta_inf*|gdot| + 2*sqrt(tau_0*eta_inf)*|gdot|^0.5."""
        t0_f = as_real_float(tau_0, "tau_0", non_negative=True)
        e_f = as_real_float(eta_inf, "eta_inf", non_negative=True)
        return cls(
            tau_0=t0_f,
            mu_p=e_f,
            k_cons=float(2.0 * np.sqrt(t0_f * e_f)),
            n_idx=0.5,
            model_tag="casson",
        )

    @property
    def discriminant_a(self) -> float:
        """Modified-Bingham quadratic discriminant A = mu_p^2 - 4 * c * tau_0 (n = 2)."""
        if abs(self.n_idx - 2.0) > 1e-12:
            return float("nan")
        return float(self.mu_p**2 - 4.0 * self.k_cons * self.tau_0)

    @property
    def monotonicity_ceiling_gdot(self) -> float:
        """Maximum admissible |gdot| where d|tau|/d|gdot| > 0 (finite when k_cons < 0 and n_idx > 1)."""
        if self.k_cons >= 0.0:
            return float("inf")
        if self.mu_p <= 0.0 or self.n_idx < 1.0:
            return 0.0
        if abs(self.n_idx - 1.0) <= 1e-15:
            return float("inf") if (self.mu_p + self.k_cons > 0.0) else 0.0
        return float((self.mu_p / (-self.n_idx * self.k_cons)) ** (1.0 / (self.n_idx - 1.0)))

    def shear_stress(self, gdot: np.ndarray | float) -> np.ndarray | float:
        """Exact signed odd viscoplastic shear stress tau(gdot)."""
        gd = np.asarray(gdot, dtype=float)
        agd = np.abs(gd)
        mag = self.tau_0 + self.mu_p * agd + self.k_cons * np.power(agd, self.n_idx)
        val = np.where(agd > 0.0, np.sign(gd) * mag, 0.0)
        return float(val) if np.ndim(gdot) == 0 else val

    def shear_stress_derivative_pos(self, gdot_pos: np.ndarray | float) -> np.ndarray | float:
        """Derivative f'(|gdot|) = mu_p + n * K * |gdot|^(n - 1) on |gdot| > 0."""
        gd = np.asarray(gdot_pos, dtype=float)
        out = np.full_like(gd, self.mu_p, dtype=float)
        if abs(self.k_cons) > 0.0:
            out = out + self.n_idx * self.k_cons * np.power(np.maximum(gd, 1e-300), self.n_idx - 1.0)
        return float(out) if np.ndim(gdot_pos) == 0 else out

    def apparent_viscosity_papanastasiou(
        self,
        gdot: np.ndarray | float,
        m_reg: float = 100.0,
    ) -> np.ndarray | float:
        """Smooth even apparent viscosity eta_reg(gdot) with exact finite limit at gdot = 0."""
        if m_reg <= 0.0:
            raise ValueError("Regularization parameter m_reg must be positive.")
        gd = np.asarray(gdot, dtype=float)
        agd = np.abs(gd)
        x = m_reg * agd
        safe_agd = np.where(agd > 0.0, agd, 1.0)
        papa_factor = np.where(agd > 0.0, -np.expm1(-x) / safe_agd, m_reg)
        visc_pl = np.zeros_like(agd)
        if abs(self.k_cons) > 0.0:
            if abs(self.n_idx - 1.0) <= 1e-14:
                visc_pl = np.full_like(agd, self.k_cons)
            elif self.n_idx > 1.0:
                visc_pl = self.k_cons * np.power(agd, self.n_idx - 1.0)
            else:
                # Regularize singular power-law n < 1 consistently at scale 1/m_reg
                visc_pl = self.k_cons * np.power(np.hypot(agd, 1.0 / m_reg), self.n_idx - 1.0)
        eta = self.tau_0 * papa_factor + self.mu_p + visc_pl
        return float(eta) if np.ndim(gdot) == 0 else eta

    def shear_stress_papanastasiou(
        self,
        gdot: np.ndarray | float,
        m_reg: float = 100.0,
    ) -> np.ndarray | float:
        """Smooth signed odd Papanastasiou-regularized shear stress tau_reg(gdot)."""
        gd = np.asarray(gdot, dtype=float)
        val = gd * np.asarray(self.apparent_viscosity_papanastasiou(gd, m_reg=m_reg), dtype=float)
        return float(val) if np.ndim(gdot) == 0 else val

    def shear_rate(self, tau: np.ndarray | float) -> np.ndarray | float:
        """Exact signed odd inverse constitutive relation gdot = f^{-1}(tau)."""
        t_arr = np.asarray(tau, dtype=float)
        scalar = np.ndim(tau) == 0
        t_1d = np.atleast_1d(t_arr).astype(float)
        out = np.zeros_like(t_1d)
        at = np.abs(t_1d)
        sgn = np.sign(t_1d)
        active = at > self.tau_0
        if not np.any(active):
            return 0.0 if scalar else out.reshape(t_arr.shape)

        ceil_gd = self.monotonicity_ceiling_gdot
        tau_ceil = float("inf")
        if np.isfinite(ceil_gd):
            if ceil_gd <= 0.0:
                raise ValueError("Constitutive law is non-monotonic at zero shear rate.")
            tau_ceil = float(self.shear_stress(ceil_gd))
            if np.any(at[active] > tau_ceil):
                raise ValueError("Applied shear stress exceeds monotonicity ceiling.")

        dtau = at[active] - self.tau_0
        dtau_max = float(np.max(np.abs(dtau)))
        k_scale = max(self.tau_0, self.mu_p, dtau_max)
        mu_scale = max(self.tau_0, abs(self.k_cons), dtau_max)
        if abs(self.k_cons) <= 1e-15 * k_scale:
            if self.mu_p <= 0.0:
                raise ValueError("Degenerate zero-viscosity fluid cannot invert tau > tau_0.")
            gd_pos = dtau / self.mu_p
        elif abs(self.n_idx - 1.0) <= 1e-15:
            eff_mu = self.mu_p + self.k_cons
            if eff_mu <= 0.0:
                raise ValueError("Non-positive effective viscosity cannot invert tau > tau_0.")
            gd_pos = dtau / eff_mu
        elif self.mu_p <= 1e-15 * mu_scale:
            gd_pos = np.power(dtau / self.k_cons, 1.0 / self.n_idx)
        elif abs(self.n_idx - 2.0) <= 1e-12:
            disc = self.mu_p**2 + 4.0 * self.k_cons * dtau
            if np.any(disc < -1e-14 * (self.mu_p**2)):
                raise ValueError("Applied shear stress exceeds shear-thinning Modified Bingham ceiling.")
            gd_pos = (2.0 * dtau) / (self.mu_p + np.sqrt(np.maximum(disc, 0.0)))
        elif abs(self.n_idx - 0.5) <= 1e-12 and self.k_cons > 0.0:
            u_root = (2.0 * dtau) / (self.k_cons + np.sqrt(self.k_cons**2 + 4.0 * self.mu_p * dtau))
            gd_pos = u_root**2
        else:
            gd_pos = np.empty_like(dtau)
            for idx, dt_val in enumerate(dtau):
                dt_i = float(dt_val)
                if np.isfinite(ceil_gd):
                    if dt_i >= tau_ceil - self.tau_0:
                        gd_pos[idx] = ceil_gd
                        continue
                    hi = ceil_gd
                else:
                    hi = min(dt_i / self.mu_p, (dt_i / self.k_cons) ** (1.0 / self.n_idx))
                    while (self.mu_p * hi + self.k_cons * (hi**self.n_idx)) < dt_i:
                        hi *= 2.0

                def _res(gv: float, target: float = dt_i) -> float:
                    return float(self.mu_p * gv + self.k_cons * (gv**self.n_idx) - target)

                gd_pos[idx] = float(
                    brentq(_res, 0.0, hi, xtol=1e-14 * max(hi, 1e-300), rtol=1e-14)
                )

        out[active] = sgn[active] * gd_pos
        return float(out[0]) if scalar else out.reshape(t_arr.shape)
