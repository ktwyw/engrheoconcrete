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
        if self.r_top_m <= 0.0 or self.r_bot_m <= 0.0 or self.height_m <= 0.0:
            raise ValueError("Cone radii and height must be positive.")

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
    ts = np.asarray(tau0_star, dtype=float)
    if np.any(ts < 0.0):
        raise ValueError("Dimensionless yield stress tau0_star must be non-negative.")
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
    if tau_0_pa < 0.0 or rho_kg_m3 <= 0.0 or g_m_s2 <= 0.0 or yield_factor <= 0.0:
        raise ValueError("Require tau_0_pa >= 0 and positive density, gravity, and yield_factor.")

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
    if slump_m == 0.0:
        # Return incipient yield threshold at cone base
        rt, rb, h0 = geom.r_top_m, geom.r_bot_m, geom.height_m
        vol_tot = geom.volume_m3
        return float(yield_factor * rho_kg_m3 * g_m_s2 * vol_tot / (np.pi * rb**2))

    tau_hi = yield_factor * rho_kg_m3 * g_m_s2 * geom.height_m * 2.0
    return float(
        brentq(
            lambda t0: conical_slump_1d_exact(geom, t0, rho_kg_m3, g_m_s2, yield_factor)["slump_m"] - slump_m,
            0.0,
            tau_hi,
            xtol=1e-12,
            rtol=1e-12,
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
    """3D numerical-simulation linear Abrams slump fit (Roussel, 2006 Mater. Struct. 39, 501-509) [Tier 3 _fit].

    Valid in the intermediate Abrams slump regime ``50 <= S <= 250 mm``:
        s/H_0 = 1.0 - 0.39 * (tau_0 / (rho * g * H_0) * ...)  =>  tau_0 = rho * (300 - S_mm) / 270 * g ...
        Specifically Roussel (2006 Eq. 7): tau_0 [Pa] = (rho / 270.0) * ... -> dimensionless tau_0* = (25.5 - 0.083*S_mm) ...
        Exact Roussel (2006 Eq. 8): S [mm] = 255 - 176 * (tau_0 / rho_SG), where rho_SG = rho / 1000.
    """
    if not (50.0 <= slump_mm <= 250.0):
        raise ValueError("Roussel (2006) linear Abrams slump fit is restricted to [50, 250] mm.")
    if rho_kg_m3 <= 0.0:
        raise ValueError("Density rho_kg_m3 must be positive.")
    rho_sg = rho_kg_m3 / 1000.0
    return float(rho_sg * (255.0 - slump_mm) / 0.176)
