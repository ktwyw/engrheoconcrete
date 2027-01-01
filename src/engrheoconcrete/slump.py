"""Chapter 06: Tall-cone gravitational slump mechanics and empirical slump correlations.

Implements:
    - Exact Pashias, Boger, Summers & Glenister (1996) / Roussel & Coussot (2005 Eq. 11)
      closed-form dimensionless cylindrical slump law s/H_0 = 1 - 2*tau_0* [1 - ln(2*tau_0*)].
    - General 1D hydrostatic frustum/cone slump quadrature (Murata, 1984; Christensen, 1991;
      Schowalter & Christensen, 1998) for arbitrary top/bottom radii (R_t, R_b), reducing
      identically to the Pashias closed form when R_t = R_b.
    - Bounded empirical concrete slump correlations explicitly suffixed ``*_fit`` per the
      Learning-by-Computing Tier 3 rule (Ferraris & de Larrard, 1998; Wallevik, 2006).
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import brentq

from ._validation import as_float_array, as_real_float

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)
_GL01_X = 0.5 * (_GL_X + 1.0)
_GL01_W = 0.5 * _GL_W


@dataclass(frozen=True)
class SlumpConeGeometry:
    """Standard or custom cylindrical / frustum slump mold geometry."""

    r_top_m: float
    r_bot_m: float
    height_m: float
    name: str = "SlumpCone"

    def __post_init__(self) -> None:
        as_real_float(self.r_top_m, "r_top_m", positive=True)
        as_real_float(self.r_bot_m, "r_bot_m", positive=True)
        as_real_float(self.height_m, "height_m", positive=True)

    @property
    def volume_m3(self) -> float:
        return float((np.pi * self.height_m / 3.0) * (self.r_top_m**2 + self.r_top_m * self.r_bot_m + self.r_bot_m**2))

    @classmethod
    def abrams_cone(cls) -> "SlumpConeGeometry":
        """EN 12350-2 / ASTM C143 standard Abrams cone (100/200 mm diameters, 300 mm height)."""
        return cls(r_top_m=0.050, r_bot_m=0.100, height_m=0.300, name="Abrams Cone")

    @classmethod
    def paste_minicone(cls) -> "SlumpConeGeometry":
        """GB/T 8077 paste mini-cone used by Peng et al. (2021) (36/60 mm diameters, 60 mm height)."""
        return cls(r_top_m=0.018, r_bot_m=0.030, height_m=0.060, name="Paste Mini-Cone")

    @classmethod
    def cylinder_mold(cls, radius_m: float = 0.0375, height_m: float = 0.075) -> "SlumpConeGeometry":
        """ASTMC143/Pashias cylindrical slump mold (R_t = R_b)."""
        return cls(r_top_m=radius_m, r_bot_m=radius_m, height_m=height_m, name="Cylindrical Slump Mold")


def cylindrical_slump_pashias_exact(tau0_star: np.ndarray | float) -> np.ndarray | float:
    """Exact dimensionless cylindrical slump s/H_0 (Pashias et al., 1996; Roussel & Coussot, 2005 Eq. 11).

    Here ``tau0_star = tau_0 / (rho * g * H_0)`` under Tresca yield criterion
    ``tau_max = 0.5 * sigma_zz``.
    """
    ts = as_float_array(tau0_star, "tau0_star", non_negative=True)
    safe_ts = np.clip(ts, 1e-300, 0.5)
    val = np.where(
        ts <= 0.0,
        1.0,
        np.where(ts >= 0.5, 0.0, 1.0 - 2.0 * safe_ts * (1.0 - np.log(2.0 * safe_ts))),
    )
    return float(val) if np.ndim(tau0_star) == 0 else val


def conical_slump_1d_exact(
    geom: SlumpConeGeometry,
    tau_0_pa: float,
    rho_kg_m3: float,
    g_m_s2: float = 9.81,
    yield_factor: float = 0.5,
) -> dict[str, float]:
    """Exact 1D hydrostatic unyielded-cap + yielded-base slump integral (Christensen, 1991).

    At depth ``z in [0, H_0]`` from the top surface, overburden weight ``W(z)`` acts over
    initial cross-section ``pi * r_0(z)^2``, giving shear invariant
    ``tau(z) = yield_factor * W(z) / (pi * r_0(z)^2)`` (``yield_factor = 0.5`` for Tresca,
    ``1/sqrt(3)`` for von Mises). Where ``tau(z) > tau_0``, incompressible radial spreading
    compresses element thickness by ``dz'/dz = tau_0 / tau(z)``.
    """
    as_real_float(tau_0_pa, "tau_0_pa", non_negative=True)
    as_real_float(rho_kg_m3, "rho_kg_m3", positive=True)
    as_real_float(g_m_s2, "g_m_s2", positive=True)
    as_real_float(yield_factor, "yield_factor", positive=True)

    h0 = geom.height_m
    if tau_0_pa == 0.0:
        return {"slump_m": h0, "slump_dimless": 1.0, "unyielded_height_m": 0.0, "final_height_m": 0.0}

    rt, rb = geom.r_top_m, geom.r_bot_m

    def tau_at_depth(z: np.ndarray | float) -> np.ndarray | float:
        za = np.asarray(z, dtype=float)
        rz = rt + (rb - rt) * (za / h0)
        if abs(rb - rt) <= 1e-15:
            vol_above = np.pi * (rt**2) * za
        else:
            vol_above = (np.pi * za / 3.0) * (rt**2 + rt * rz + rz**2)
        sigma_zz = rho_kg_m3 * g_m_s2 * vol_above / (np.pi * rz**2)
        val = yield_factor * sigma_zz
        return float(val) if np.ndim(z) == 0 else val

    tau_base = float(tau_at_depth(h0))
    if tau_0_pa >= tau_base:
        return {"slump_m": 0.0, "slump_dimless": 0.0, "unyielded_height_m": h0, "final_height_m": h0}

    z_yield = float(brentq(lambda zv: float(tau_at_depth(zv)) - tau_0_pa, 0.0, h0, xtol=1e-14 * h0, rtol=1e-14))
    z_nodes = z_yield + (h0 - z_yield) * _GL01_X
    tau_nodes = np.asarray(tau_at_depth(z_nodes), dtype=float)
    yielded_final_h = float((h0 - z_yield) * np.sum(_GL01_W * (tau_0_pa / tau_nodes)))
    h_final = z_yield + yielded_final_h
    slump_m = h0 - h_final
    return {
        "slump_m": float(slump_m),
        "slump_dimless": float(slump_m / h0),
        "unyielded_height_m": float(z_yield),
        "final_height_m": float(h_final),
    }


def invert_yield_stress_from_slump_1d(
    geom: SlumpConeGeometry,
    slump_m: float,
    rho_kg_m3: float,
    g_m_s2: float = 9.81,
    yield_factor: float = 0.5,
) -> float:
    """Invert the 1D conical/cylindrical hydrostatic slump law for tau_0 [Pa]."""
    if not (0.0 <= slump_m < geom.height_m):
        raise ValueError("Require 0 <= slump_m < geom.height_m for unique yield-stress inversion.")
    rb = geom.r_bot_m
    tau_base = float(yield_factor * rho_kg_m3 * g_m_s2 * geom.volume_m3 / (np.pi * rb**2))
    if slump_m == 0.0:
        # Return incipient yield threshold at cone base
        return tau_base

    tau_hi = max(tau_base, float(yield_factor * rho_kg_m3 * g_m_s2 * geom.height_m * 2.0))
    return float(
        brentq(
            lambda t0: conical_slump_1d_exact(geom, t0, rho_kg_m3, g_m_s2, yield_factor)["slump_m"] - slump_m,
            0.0,
            tau_hi,
            xtol=1e-13 * max(tau_hi, 1e-300),
            rtol=1e-13,
        )
    )


def ferraris_delarrard_abrams_yield_stress_fit(slump_mm: float, rho_kg_m3: float) -> float:
    """Empirical BTRHEOM-calibrated Abrams slump correlation (Ferraris & de Larrard, 1998) [Tier 3 _fit]."""
    if not (20.0 <= slump_mm <= 260.0):
        raise ValueError("Ferraris-de Larrard empirical Abrams slump fit is restricted to [20, 260] mm.")
    if rho_kg_m3 <= 0.0:
        raise ValueError("Density rho_kg_m3 must be positive.")
    return float((rho_kg_m3 / 347.0) * (300.0 - slump_mm) + 212.0)


def roussel_2006_abrams_yield_stress_fit(slump_mm: float, rho_kg_m3: float) -> float:
    """3D numerical-simulation linear Abrams slump fit (Roussel, 2006, Mater. Struct. 39, 501-509) [Tier 3 _fit].

    Inverts Roussel (2006, Eq. 8), ``S_mm = 255 - 176 * (tau_0 / rho)`` with ``rho`` in ``kg/m^3``,
    yielding ``tau_0 = rho * (255 - S_mm) / 176`` [Pa] over the intermediate Abrams slump
    domain ``50 <= S_mm <= 250 mm``.
    """
    if not (50.0 <= slump_mm <= 250.0):
        raise ValueError("Roussel (2006) linear Abrams slump fit is restricted to [50, 250] mm.")
    if rho_kg_m3 <= 0.0:
        raise ValueError("Density rho_kg_m3 must be positive.")
    return float(rho_kg_m3 * (255.0 - slump_mm) / 176.0)
