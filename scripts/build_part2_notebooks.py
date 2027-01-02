"""Deterministic builder and executor for Part II (Chapters 06-10) notebooks and solutions.

Generates standalone Google-Colab-compatible Jupyter notebooks (.ipynb, nbformat 4.5)
for Part II (Physics & Simulation of Flowability Tests) in ``notebooks/`` and
``solutions/``, executes every code cell cleanly, exports chapter figures to
``docs/images/``, and enforces zero prose exclamation marks.
"""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _nb_common import (  # noqa: E402
    BOOTSTRAP_HEADER,
    NOTEBOOKS_DIR,
    SOL_BOOTSTRAP_HEADER,
    code_cell,
    decorate_chapter_and_solution,
    solution_path_for_stem,
    execute_and_write_notebook,
    md_cell,
)


# ============================================================================
# Chapter 06 + Solution 06
# ============================================================================

def build_ch06() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 06 · Tall-Cone Gravitational Slump Mechanics

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part II, §6.1–6.4)<br>
**Prerequisites:** Chapters 00–01, hydrostatic stress equilibrium<br>
**Estimated Study Time:** 65 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Think of unmolding a tall bucket sandcastle on the beach: if the wet sand is firm, the whole $300\,\text{mm}$ tower stands intact; if the sand is wetter and softer, the top half of the castle rides straight down **undisturbed like an elevator** while the bottom half — crushed under the weight of everything above it — bulges outward like a barrel until its footprint grows wide enough to hold up that weight again. That simple battle between **self-weight pressure** ($\rho g H_0 \approx 2350 \times 9.81 \times 0.30 \approx 6900\,\text{Pa}$) and **yield stress** $\tau_0$ is why a \$20 steel Abrams slump cone acts as an on-site yield-stress meter on virtually every construction site in the world: zero slump means $\tau_0 \gtrsim 2000\,\text{Pa}$, a $100\,\text{mm}$ structural slump corresponds to $\tau_0 \approx 1000\text{–}1400\,\text{Pa}$, and a $250\,\text{mm}$ collapse signals $\tau_0 \lesssim 250\,\text{Pa}$.

### Engineering & Theoretical Context
The Abrams slump cone ($H_0 = 300\,\text{mm}, R_t = 50\,\text{mm}, R_b = 100\,\text{mm}$) and paste mini-cone ($H_0 = 60\,\text{mm}, R_t = 18\,\text{mm}, R_b = 30\,\text{mm}$) are the most widely performed quality-control tests in concrete engineering. Lifting the mold removes lateral confinement so self-weight $\rho g$ competes directly against the material's yield stress $\tau_0$: an upper plug zone where shear stress remains below $\tau_0$ descends intact without internal deformation, while the over-stressed lower zone yields and spreads radially until widening cross-sectional area reduces local shear stress back to $\tau_0$.

In this chapter we derive the closed-form cylindrical slump relation of Pashias et al. (1996) and Roussel and Coussot (2005), generalize the hydrostatic overburden integral to tapered frustum cones (Murata, 1984; Christensen, 1991), and compare one-dimensional elastoplastic slump asymptotics against empirical three-dimensional slump correlations (`*_fit`).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate the unyielded-cap / yielded-base decomposition of tall gravitational slump and distinguish Tresca ($\sigma_{zz}/2$) from von Mises ($\sigma_{zz}/\sqrt{3}$) uniaxial yield thresholds.
- **Algorithmic:** Implement domain-split Gauss–Legendre frustum slump quadrature and monotonic Brent yield-stress inversion in NumPy/SciPy.
- **Verification:** Verify exact machine-precision agreement (`< 1e-12`) between frustum quadrature at $R_t = R_b$ and the closed-form Pashias cylindrical equation (Tier 1), and compare 1D predictions against bounded empirical correlations from Ferraris and de Larrard (1998) and Roussel (2006) (Tier 3).
"""),
        code_cell(BOOTSTRAP_HEADER),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 One-Dimensional Unyielded-Cap and Yielded-Base Balance
Consider a frustum of height $H_0$, top radius $R_t$, and base radius $R_b$, with undeformed radius $r_0(z) = R_t + (R_b - R_t)(z / H_0)$ at depth $z \in [0, H_0]$ below the top face. The volume of concrete above depth $z$ is $V_{\text{above}}(z) = \frac{\pi z}{3}(R_t^2 + R_t r_0(z) + r_0(z)^2)$, generating mean axial stress $\sigma_{zz}(z) = \rho g V_{\text{above}}(z) / A(z)$ over cross-sectional area $A(z) = \pi r_0(z)^2$ and maximum shear invariant $\tau(z) = \gamma_Y \sigma_{zz}(z)$ ($\gamma_Y = 1/2$ for Tresca; $\gamma_Y = 1/\sqrt{3}$ for von Mises).

Let $z_y \in [0, H_0]$ satisfy $\tau(z_y) = \tau_0$. Material in $[0, z_y]$ translates rigidly downward with thickness unchanged, while each slice $dz$ in $(z_y, H_0]$ widens radially at constant volume ($\pi r^2 dz' = \pi r_0^2 dz$) until $\gamma_Y \rho g V_{\text{above}}(z)/(\pi r^2) = \tau_0$, giving $dz'/dz = \tau_0 / \tau(z)$ and total vertical slump

$$s = H_0 - z_y - \int_{z_y}^{H_0} \frac{\tau_0}{\tau(z)}\,dz, \qquad \frac{s}{H_0} = 1 - \frac{z_y}{H_0} - \frac{1}{H_0}\int_{z_y}^{H_0} \frac{\tau_0}{\tau(z)}\,dz.$$

### 2.2 Exact Closed-Form Cylindrical Limit ($R_t = R_b$)
For a cylinder ($r_0(z) \equiv R_0$), $\tau(z) = \gamma_Y \rho g z$ and $z_y / H_0 = \tau_0 / (\gamma_Y \rho g H_0)$. With Tresca $\gamma_Y = 1/2$ and dimensionless yield stress $\tau_0^* = \tau_0 / (\rho g H_0)$, integration yields the Pashias et al. (1996) / Roussel and Coussot (2005, Eq. 11) law:

$$\frac{s}{H_0} = 1 - 2\tau_0^*\left[1 - \ln(2\tau_0^*)\right], \qquad 0 < \tau_0^* < \frac{1}{2}.$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $R_t, R_b, H_0$ | Cone top radius, base radius, and initial mold height | $\text{m}$ |
| $s = H_0 - H_f$ | Vertical gravitational slump | $\text{m}$ |
| $\tau_0^* = \tau_0 / (\rho g H_0)$ | Dimensionless yield stress | $-$ |
| $\gamma_Y$ | Uniaxial-to-shear yield factor ($1/2$ Tresca, $1/\sqrt{3}$ von Mises) | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

#### Advanced Deep Dive — Domain-Split Gauss–Legendre Quadrature Across the Yield Interface $z_y$
*(Note for Track A beginners: you may skim the quadrature splitting details on first reading; remember from Chapter 00 that splitting an integral right at the plug boundary $z_y$ avoids integrating blindly across a slope kink.)*

When $R_t < R_b$, the Tresca overburden shear stress $\tau(z) = \frac{\rho g}{2 A(z)} V_{\text{above}}(z)$ is nonlinear in $z$ because cross-sectional area $A(z) = \pi r_0(z)^2$ grows quadratically with depth. Below we implement the core domain-split slump operator from scratch in pure NumPy/SciPy: we locate the yield interface $z_y \in [0, H_0]$ via `scipy.optimize.brentq` and apply 32-point Gauss–Legendre quadrature (`np.polynomial.legendre.leggauss(32)`) exclusively over the yielded interval $[z_y, H_0]$.

> **Numerical Watch-Outs:** Integrating $\min(1, \tau_0 / \tau(z))$ across the entire interval $[0, H_0]$ with a single polynomial quadrature rule degrades spectral accuracy to $O(N_q^{-2})$ because of the $C^0$ derivative discontinuity at $z = z_y$; splitting the domain at $z_y$ restores machine-precision spectral convergence.
"""),
        code_cell(r"""from scipy.optimize import brentq

abrams = erc.SlumpConeGeometry.abrams_cone()
rho, g = 2350.0, 9.81
xi_gl, wi_gl = np.polynomial.legendre.leggauss(32)


def frustum_slump_scratch(tau0_pa: float) -> float:
    rt, rb, h0 = abrams.r_top_m, abrams.r_bot_m, abrams.height_m

    def tau_overburden(z_val: np.ndarray | float) -> np.ndarray | float:
        z_arr = np.asarray(z_val, dtype=float)
        rz = rt + (rb - rt) * (z_arr / h0)
        area_z = np.pi * (rz**2)
        v_above = (np.pi * z_arr / 3.0) * (rt**2 + rt * rz + rz**2)
        return 0.5 * rho * g * v_above / area_z

    if tau0_pa >= float(tau_overburden(h0)):
        return 0.0
    z_y = float(brentq(lambda zv: float(tau_overburden(zv)) - tau0_pa, 0.0, h0, xtol=1e-14))
    z_nodes = 0.5 * (h0 - z_y) * (xi_gl + 1.0) + z_y
    w_nodes = 0.5 * (h0 - z_y) * wi_gl
    return float(h0 - z_y - np.sum(w_nodes * (tau0_pa / tau_overburden(z_nodes))))


tau_probes = np.array([150.0, 400.0, 800.0, 1400.0, 2100.0])
s_scratch = np.array([frustum_slump_scratch(float(tv)) for tv in tau_probes])
s_pkg = np.array([erc.conical_slump_1d_exact(abrams, float(tv), rho, g, yield_factor=0.5)["slump_m"] for tv in tau_probes])
print(f"32-pt scratch vs erc.conical_slump_1d_exact max |ds| = {np.max(np.abs(s_scratch - s_pkg)):.2e} m")
assert np.allclose(s_scratch, s_pkg, rtol=1e-12, atol=1e-14)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify the cylindrical limit $R_t = R_b$ against Pashias et al. (1996)'s closed-form analytical law, compare dimensionless slump curves across cylindrical, Abrams frustum ($R_b/R_t = 2$), and steep-taper ($R_b/R_t = 3$) molds, check inverse yield-stress recovery $\tau_0(s)$, and compare 1D Tresca and von Mises Abrams predictions against the bounded 3D-simulation and experimental correlations (`*_fit`) of Roussel (2006) and Ferraris and de Larrard (1998).
"""),
        code_cell(r"""cyl = erc.SlumpConeGeometry.cylinder_mold(radius_m=0.050, height_m=0.200)
ts_probe = np.linspace(0.01, 0.49, 25)
s_pashias = erc.cylindrical_slump_pashias_exact(ts_probe)
s_quad = np.array(
    [erc.conical_slump_1d_exact(cyl, float(ts * rho * g * cyl.height_m), rho, g, yield_factor=0.5)["slump_dimless"] for ts in ts_probe]
)
max_err = float(np.max(np.abs(s_pashias - s_quad)))
print(f"Tier 1 cylindrical identity max |s_quad - s_Pashias| = {max_err:.2e}")
assert max_err < 1e-13

steep = erc.SlumpConeGeometry(r_top_m=0.035, r_bot_m=0.105, height_m=0.300, name="Steep Cone (Rb/Rt=3)")
ts_grid = np.linspace(0.002, 0.48, 120)
s_cyl = erc.cylindrical_slump_pashias_exact(ts_grid)
s_abr_tr = np.array([erc.conical_slump_1d_exact(abrams, float(ts * rho * g * abrams.height_m), rho, g, 0.5)["slump_dimless"] for ts in ts_grid])
s_abr_vm = np.array(
    [erc.conical_slump_1d_exact(abrams, float(ts * rho * g * abrams.height_m), rho, g, 1.0 / np.sqrt(3.0))["slump_dimless"] for ts in ts_grid]
)
s_steep = np.array([erc.conical_slump_1d_exact(steep, float(ts * rho * g * steep.height_m), rho, g, 0.5)["slump_dimless"] for ts in ts_grid])

# Verify inverse round-trip across Abrams slump range [20, 260] mm
slump_test_m = np.linspace(0.02, 0.26, 15)
tau_inv = np.array([erc.invert_yield_stress_from_slump_1d(abrams, float(sv), rho, g) for sv in slump_test_m])
slump_roundtrip = np.array([erc.conical_slump_1d_exact(abrams, float(tv), rho, g)["slump_m"] for tv in tau_inv])
rt_err = float(np.linalg.norm(slump_roundtrip - slump_test_m) / np.linalg.norm(slump_test_m))
print(f"Abrams 1D slump inverse round-trip relative L2 error = {rt_err:.2e}")
assert rt_err < 1e-11

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Dimensionless slump curves across cone taper ratios (Tier 1)
ax = axes[0]
ax.plot(ts_grid, s_cyl, color=erc.PALETTE["navy"], label="Cylinder ($R_b/R_t = 1$, Pashias exact)")
ax.plot(ts_grid, s_abr_tr, color=erc.PALETTE["blue"], label="Abrams frustum ($R_b/R_t = 2$, Tresca)")
ax.plot(ts_grid, s_abr_vm, "--", color=erc.PALETTE["sky"], label="Abrams frustum ($R_b/R_t = 2$, von Mises)")
ax.plot(ts_grid, s_steep, color=erc.PALETTE["vermilion"], label="Steep frustum ($R_b/R_t = 3$, Tresca)")
ax.set_xlabel("Dimensionless yield stress $\\tau_0 / (\\rho g H_0)$ [-]")
ax.set_ylabel("Dimensionless slump $s / H_0$ [-]")
ax.set_title("Tier 1: Cone Taper & Yield Criterion")
ax.legend(loc="upper right", fontsize=7.5)
erc.panel_label(ax, "(a)")

# Panel (b): Unyielded cap vs yielded base partitioning in Abrams cone
ax = axes[1]
tau_pa_grid = np.linspace(50.0, 2200.0, 90)
res_list = [erc.conical_slump_1d_exact(abrams, float(tv), rho, g, 1.0 / np.sqrt(3.0)) for tv in tau_pa_grid]
ax.plot(tau_pa_grid, [r["slump_m"] * 1e3 for r in res_list], color=erc.PALETTE["vermilion"], label="Slump $s$ [mm]")
ax.plot(tau_pa_grid, [r["unyielded_height_m"] * 1e3 for r in res_list], "--", color=erc.PALETTE["navy"], label="Unyielded top plug $z_y$ [mm]")
ax.plot(tau_pa_grid, [r["final_height_m"] * 1e3 for r in res_list], "-.", color=erc.PALETTE["green"], label="Final height $H_f$ [mm]")
ax.set_ylim(-10.0, 425.0)
ax.set_xlabel("Yield stress $\\tau_0$ [Pa]")
ax.set_ylabel("Vertical dimension [mm]")
ax.set_title("Abrams Cone Plug-Yield Partition")
ax.legend(loc="upper center", fontsize=7.6)
erc.panel_label(ax, "(b)")

# Panel (c): 1D hydrostatic theory vs Tier 3 literature correlations (*_fit)
ax = axes[2]
s_mm_valid = np.linspace(50.0, 250.0, 60)
tau_1d_vm = [erc.invert_yield_stress_from_slump_1d(abrams, float(sm) * 1e-3, rho, g, 1.0 / np.sqrt(3.0)) for sm in s_mm_valid]
tau_roussel_fit = [erc.roussel_2006_abrams_yield_stress_fit(float(sm), rho) for sm in s_mm_valid]
tau_fdl_fit = [erc.ferraris_delarrard_abrams_yield_stress_fit(float(sm), rho) for sm in s_mm_valid]
ax.plot(s_mm_valid, tau_1d_vm, color=erc.PALETTE["navy"], label="1D hydrostatic theory (von Mises)")
ax.plot(s_mm_valid, tau_roussel_fit, "--", color=erc.PALETTE["green"], label="Roussel 3D FEM fit")
ax.plot(s_mm_valid, tau_fdl_fit, ":", color=erc.PALETTE["vermilion"], lw=2.1, label="Ferraris-de Larrard empirical fit")
ax.set_xlabel("Abrams slump $S$ [mm]")
ax.set_ylabel("Yield stress $\\tau_0$ [Pa]")
ax.set_title("1D Slump Theory vs Tier 3 Fits")
ax.legend(loc="upper right", fontsize=7.5)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 6
- **Panel (a) (Tier 1 analytical & quadrature evaluation):** Increasing frustum flare $R_b / R_t$ lowers maximum base shear stress $\tau(H_0)$ for a given height $H_0$ because base area grows faster than cone volume, shifting incipient yielding to lower $\tau_0^*$.
- **Panel (b) (Tier 1 structural decomposition):** Tracks the partition $H_0 = s + z_y + (H_f - z_y) = 300\,\text{mm}$ across $\tau_0 \in [50, 2200]\,\text{Pa}$.
- **Panel (c) (Tier 1 1D model vs Tier 3 `*_fit` interpolants):** Compares 1D frictionless-slice hydrostatic theory against `roussel_2006_abrams_yield_stress_fit` (Roussel, 2006, 3D no-slip base FEM correlation, Tier 3 fit) and `ferraris_delarrard_abrams_yield_stress_fit` (Ferraris & de Larrard, 1998, empirical `BTRHEOM` regression, Tier 3 fit) over their strictly enforced validity domain $S \in [50, 250]\,\text{mm}$.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why does 1D frictionless-slice hydrostatic theory underestimate slump (or underestimate $\tau_0$ at small slump and cross 3D no-slip FEM at large slump) when $H_f \ll R_b$?
>
> *Answer:* In the tall-cone regime ($H_f \gtrsim R_b$), axial extensional stresses dominate and 1D slice equilibrium is accurate; once the sample pancakes into a thin layer ($H_f \ll R$), horizontal shear stress $\tau_{rz}$ along the no-slip base plate replaces uniaxial compression $\sigma_{zz}$ as the dominant resistance, transitioning into the shallow lubrication regime of Chapter 07 (Roussel & Coussot, 2005).

> **Self-Check Question 2:** Why is final static slump $s$ insensitive to plastic viscosity $\mu_p$?
>
> *Answer:* Static arrest occurs when velocity and shear rate vanish everywhere ($\dot{\gamma} \to 0$), at which point viscous stress $\mu_p\dot{\gamma} + K\dot{\gamma}^n \to 0$ drops out of Cauchy momentum balance, leaving $s/H_0$ governed solely by $\tau_0 / (\rho g H_0)$ (ignoring inertia and thixotropic build-up during the 2–5 second slumping motion).

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Incipient Yield Threshold of a Frustum):** Derive the exact critical yield stress $\tau_{0,\text{crit}} = \gamma_Y \rho g H_0 \frac{1 + R_t/R_b + (R_t/R_b)^2}{3}$ above which an Abrams cone exhibits zero slump ($s = 0$), and verify numerically against `invert_yield_stress_from_slump_1d(abrams, 0.0, rho, g)`.
2. **Exercise 2 `[Core]` (Planetary Gravity Scaling of Slump):** Verify that scaling gravity from Earth ($9.81\,\text{m/s}^2$) to the Moon ($1.62\,\text{m/s}^2$) and Mars ($3.72\,\text{m/s}^2$) while scaling $\tau_0$ proportionally leaves dimensionless slump $s/H_0$ invariant to $10^{-14}$.
3. **Exercise 3 `[Advanced]` (Domain-Split vs Unsplit Quadrature Convergence):** Compare the quadrature error of integrating $\min(1, \tau_0/\tau(z))$ across $[0, H_0]$ without splitting at $z_y$ versus splitting at $z_y$ for $N_q \in \{8, 16, 32, 64\}$ Gauss–Legendre points on a cylindrical mold, confirming spectral machine precision for the split integral versus $O(N_q^{-2})$ stagnation for the unsplit integral.
"""),
    ]

    sol_cells = [
        md_cell(
            r"""
# Chapter 06 · Worked Solutions — Tall-Cone Gravitational Slump Mechanics

Self-verifying worked derivations and computational solutions for Exercises 1–3 of Chapter 06.
"""
        ),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(
            r"""
### Exercise 1 — Mathematical Strategy & Derivation

Incipient yielding occurs at the base of the cone ($z = H_0$), where overburden weight $W(H_0) = \rho g V_{\text{cone}} = \rho g \frac{\pi H_0}{3}(R_t^2 + R_t R_b + R_b^2)$ acts across base area $A(H_0) = \pi R_b^2$. Dividing $W(H_0)$ by $\pi R_b^2$ and multiplying by the uniaxial-to-shear yield factor $\gamma_Y$ gives the exact incipient slump threshold $\tau_{0,\text{crit}} = \gamma_Y \rho g H_0 \frac{1 + \lambda_r + \lambda_r^2}{3}$ with taper ratio $\lambda_r = R_t / R_b$. For an Abrams cone ($\lambda_r = 1/2$), the frustum flare reduces base shear stress to $7/12$ of an equal-height cylinder, and any yield stress $\tau_0 \ge \tau_{0,\text{crit}}$ produces identically zero slump.
"""
        ),
        code_cell(
            r"""abrams = erc.SlumpConeGeometry.abrams_cone()
rho, g = 2350.0, 9.81
lam_r = abrams.r_top_m / abrams.r_bot_m
tau_crit_analytic = 0.5 * rho * g * abrams.height_m * (1.0 + lam_r + lam_r**2) / 3.0
tau_crit_pkg = erc.invert_yield_stress_from_slump_1d(abrams, 0.0, rho, g, yield_factor=0.5)
print(f"Ex 1 tau_0,crit: analytic = {tau_crit_analytic:.4f} Pa vs package = {tau_crit_pkg:.4f} Pa")
assert np.isclose(tau_crit_analytic, tau_crit_pkg, rtol=1e-14)
assert erc.conical_slump_1d_exact(abrams, tau_crit_analytic * 1.001, rho, g, 0.5)["slump_m"] == 0.0
"""
        ),
        md_cell(
            r"""
### Exercise 2 — Mathematical Strategy & Derivation

By Buckingham $\Pi$ dimensional analysis, the static 1D slump integral depends on $\tau_0, \rho, g$, and $H_0$ solely through the dimensionless yield group $\tau_0^* = \tau_0 / (\rho g H_0)$ alongside geometric aspect ratio $R_t / R_b$ and yield factor $\gamma_Y$. Rescaling gravitational acceleration $g \mapsto \alpha g$ (from Earth $9.81\,\text{m/s}^2$ to Mars $3.72\,\text{m/s}^2$ or Moon $1.62\,\text{m/s}^2$) while scaling $\tau_0 \mapsto \alpha \tau_0$ preserves $\tau_0^*$ identically at every depth $z / H_0$. Consequently, both dimensionless yield depth $z_y / H_0$ and dimensionless slump $s / H_0$ must remain invariant to machine precision.
"""
        ),
        code_cell(
            r"""s_earth = erc.conical_slump_1d_exact(abrams, 600.0, rho, 9.81)["slump_dimless"]
s_mars = erc.conical_slump_1d_exact(abrams, 600.0 * (3.72 / 9.81), rho, 3.72)["slump_dimless"]
s_moon = erc.conical_slump_1d_exact(abrams, 600.0 * (1.62 / 9.81), rho, 1.62)["slump_dimless"]
print(f"Ex 2 planetary Pi-invariance: Earth={s_earth:.12f}, Mars={s_mars:.12f}, Moon={s_moon:.12f}")
assert np.isclose(s_earth, s_mars, rtol=1e-14)
assert np.isclose(s_earth, s_moon, rtol=1e-14)
"""
        ),
        md_cell(
            r"""
### Exercise 3 — Mathematical Strategy & Derivation

For a cylindrical mold ($R_t = R_b$) under Tresca yielding, the dimensionless slice thickness ratio is $dz'/dz = \min(1, 2\tau_0^* / \hat{z})$ for $\hat{z} = z / H_0 \in [0, 1]$, which is continuous ($C^0$) but suffers a jump in first derivative at the yield interface $\hat{z}_y = 2\tau_0^*$. Global Gauss–Legendre polynomial quadrature across $[0, 1]$ loses exponential convergence on piecewise-smooth $C^0$ integrands and decays algebraically as $O(N_q^{-2})$. Mapping Gauss–Legendre nodes onto the smooth yielded sub-domain $[\hat{z}_y, 1]$ eliminates the interior kink and recovers machine-precision accuracy even at modest $N_q$.
"""
        ),
        code_cell(
            r"""ts = 0.18
s_exact = float(erc.cylindrical_slump_pashias_exact(ts))


def unsplit_cyl(nq: int) -> float:
    x_q, w_q = np.polynomial.legendre.leggauss(nq)
    zn, wn = 0.5 * (x_q + 1.0), 0.5 * w_q
    return float(1.0 - np.sum(wn * np.minimum(1.0, (2.0 * ts) / np.maximum(zn, 1e-300))))


def split_cyl(nq: int) -> float:
    zy = 2.0 * ts
    x_q, w_q = np.polynomial.legendre.leggauss(nq)
    zn = zy + (1.0 - zy) * 0.5 * (x_q + 1.0)
    wn = (1.0 - zy) * 0.5 * w_q
    return float(1.0 - zy - np.sum(wn * (2.0 * ts / zn)))


for nq_val in (8, 16, 32, 64):
    e_un = abs(unsplit_cyl(nq_val) - s_exact)
    e_sp = abs(split_cyl(nq_val) - s_exact)
    print(f"Nq={nq_val:2d}: unsplit err = {e_un:.3e} | domain-split err = {e_sp:.3e}")

assert abs(split_cyl(32) - s_exact) < 1e-10 * abs(unsplit_cyl(32) - s_exact)
"""
        ),
    ]
    return decorate_chapter_and_solution("ch06_tall_cone_slump_mechanics", "sol06-tall-cone-slump", ch_cells, sol_cells)


# ============================================================================
# Chapter 07 + Solution 07
# ============================================================================

def build_ch07() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 07 · Slump-Flow Spreading, Capillary Surface Tension and Transient T500 Lubrication Dynamics

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part II, §7.1–7.4)<br>
**Prerequisites:** Chapters 00 and 06, thin-film mass balance<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Pour a ladle of thick pancake batter onto a flat griddle: at first the mound spreads briskly outward, then slows as it thins, and finally freezes into a gentle circular dome a few millimeters thick. Notice **two separate clues** hidden in that single pour:
1. **How wide the final pancake stops ($SF = 2 R_\infty$, typically $600\text{–}750\,\text{mm}$ for SCC)** depends **only on yield stress** $\tau_0$ (`25–60 Pa`) — once motion stops, viscosity does zero work.
2. **How many seconds it takes to cross the $500\,\text{mm}$ circle ($T_{500}$, typically $2\text{–}7\,\text{s}$)** is directly proportional to **plastic viscosity** $\mu_p$: double the viscosity of the batter and it takes twice as long to get there, yet it still stops at the exact same final diameter.

### Shallow-Spreading Mechanics
For self-compacting concretes (slump-flow diameter $SF = 550\text{–}850\,\text{mm}$) and flowable cement pastes (mini-cone spread $150\text{–}240\,\text{mm}$), final thickness $h \sim 5\text{–}25\,\text{mm}$ is much smaller than final radius $R \sim 80\text{–}425\,\text{mm}$. In this shallow spreading regime, basal shear stress $\tau_{rz}$ dominates axial stress $\sigma_{zz}$, yielding Roussel and Coussot (2005)'s "fifty-cent rheometer" analytical law $\tau_0 \propto \rho g V^2 / R^5$ (augmented by capillary surface tension for paste mini-cones in Roussel, Stéfani & Leroy, 2005 and Peng et al., 2021). Furthermore, recording the transient time $T_{500}$ ($T_{50}$) required for the concrete front to reach $2R = 500\,\text{mm}$ probes viscous resistance $(\mu_p, K, n)$.

In this chapter we implement a conservative 1D axisymmetric viscoplastic lubrication finite-volume PDE solver and verify it against two independent analytical solutions: Huppert (1982)'s $t^{1/8}$ viscous gravity-current similarity law at $\tau_0 = 0$, and Roussel and Coussot (2005)'s static arrest profile $h_\infty(r)$ as $t \to \infty$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the Herschel–Bulkley shallow-layer radial flux $q_r(h, -\partial_r h)$, the Roussel–Coussot $R^{-5}$ yield-stress law, and capillary surface-tension corrections.
- **Algorithmic:** Construct a mass-conserving radial ring finite-volume scheme with upwind dry-front thickness reconstruction preventing artificial nose pinning.
- **Verification:** Verify exact mass conservation (`< 1e-12`), Huppert $t^{1/8}$ spreading at $\tau_0 = 0$, convergence to $h_\infty(r)$ at $\tau_0 > 0$, and exact linear proportionality $T_{500} \propto \mu_p$ (Tier 1), alongside Peng et al. (2021)'s 13-paste mini-cone dataset (Tier 3).
"""),
        code_cell(BOOTSTRAP_HEADER),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Axisymmetric Viscoplastic Lubrication Equation

#### Advanced Deep Dive — Balmforth–Craster Shallow Viscoplastic Lubrication Flux Derivation
*(Note for Track A beginners: you may skim the double vertical integration of $\partial_z u_r$ below on first reading and focus on Section 2.2's Roussel–Coussot arrest-dome law $\tau_0 \propto \rho g V^2 / R_\infty^5$.)*

Under shallow-layer hydrostatic pressure $p(r, z, t) = \rho g (h(r, t) - z)$ with radial free-surface slope $S = -\partial h/\partial r$, horizontal momentum balance gives $\tau_{rz}(z) = \rho g S (h - z)$. For a Herschel–Bulkley fluid ($\tau = \tau_0 + K\dot{\gamma}^n$), shearing occurs in the basal layer $0 \le z \le z_y = \max(0, h - \tau_0/(\rho g |S|))$ while an unyielded pseudo-plug rides above $z > z_y$. Integrating $\partial_z u_r$ twice over $[0, h]$ yields the Balmforth–Craster radial volume flux per unit circumference:

$$q_r(h, S) = \operatorname{sign}(S)\,\frac{n}{n + 1}\left(\frac{\rho g |S|}{K}\right)^{1/n} z_y^{\frac{n+1}{n}}\left(h - \frac{n}{2n + 1} z_y\right), \qquad \frac{\partial h}{\partial t} + \frac{1}{r}\frac{\partial(r q_r)}{\partial r} = 0.$$

In the Bingham special case ($n = 1, K = \mu_p$), this reduces to $q_r(h, S) = \operatorname{sign}(S)\frac{\rho g |S|}{6\mu_p} z_y^2 (3h - z_y)$.

### 2.2 Static Arrest Profile & Capillary Mini-Cone Correction
Setting $z_y \to 0^+$ ($-\rho g h\,dh/dr = \tau_0$) with $h(R_\infty) = 0$ gives $h_\infty(r) = \sqrt{2\tau_0(R_\infty - r)/(\rho g)}$ and volume $V = 2\pi\int_0^{R_\infty} h_\infty(r) r\,dr = \frac{8\pi}{15}\sqrt{\frac{2\tau_0}{\rho g}} R_\infty^{5/2}$, which inverts (with Roussel, Stéfani & Leroy 2005 capillary term $\lambda_{\text{cap}} \approx 0.005\,\text{Pa}\cdot\text{m}$ for cement pastes) to

$$\tau_0 = \frac{225\,\rho g V^2}{128\pi^2 R_\infty^5} - \frac{\lambda_{\text{cap}} R_\infty^2}{V}.$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $h(r, t), z_y(r, t)$ | Local layer thickness and basal yielded height | $\text{m}$ |
| $q_r$ | Radial volume flux per unit circumference | $\text{m}^2\cdot\text{s}^{-1}$ |
| $R_\infty, SF = 2 R_\infty$ | Final arrest radius and slump-flow spread diameter | $\text{m}$ |
| $T_{500}$ ($T_{50}$) | Elapsed time for spread diameter $2 R(t)$ to reach $0.50\,\text{m}$ | $\text{s}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Below we evaluate the Bingham axisymmetric viscoplastic lubrication flux operator $q_r(h, S) = \operatorname{sign}(S)\frac{\rho g |S|}{6\mu_p} z_y^2 (3h - z_y)$ with yield surface $z_y = \max(h - \tau_0/(\rho g |S|), 0)$ directly in NumPy on a smooth paraboloid dome and on the analytical Roussel–Coussot arrest profile $h_\infty(r)$, verifying identically zero flux wherever $\rho g h |\partial_r h| \le \tau_0$. Inside the finite-volume PDE solver, evaluating face thickness $h_{i+1/2}$ via upwind reconstruction (`np.where(slope >= 0, h[:-1], h[1:])`) prevents premature dry-front pinning while conserving total ring volume.

> **Numerical Watch-Outs:** Explicit time stepping of nonlinear degenerate diffusion equations requires $\Delta t \le 0.22\,\Delta r^2 / D_{\max}$ where $D_{\max} = (\rho g / K)^{1/n} z_{y,\max}^{1/n} h_{\max}^2 S_{\mathrm{eff}}^{(1-n)/n}$ tracks the maximum yielded thickness $z_{y,\max}$. Choosing $\Delta t$ purely from physical similarity scales ensures fast stepping near arrest and guarantees that for $n = 1$, doubling $\mu_p$ stretches every discrete time step by an exact factor of two.
"""),
        code_cell(r"""vol_abrams = erc.SlumpConeGeometry.abrams_cone().volume_m3
rho, g = 2380.0, 9.81
tau0_test, mu_test = 42.0, 25.0


def bingham_flux_scratch(h_arr: np.ndarray, slope_arr: np.ndarray) -> np.ndarray:
    s_abs = np.abs(slope_arr)
    zy = np.where(s_abs > 1e-14, np.maximum(h_arr - tau0_test / (rho * g * np.maximum(s_abs, 1e-14)), 0.0), 0.0)
    return np.sign(slope_arr) * (rho * g * s_abs / (6.0 * mu_test)) * (zy**2) * (3.0 * h_arr - zy)


r_dome = np.linspace(0.005, 0.24, 80)
h_dome = 0.065 * np.maximum(1.0 - (r_dome / 0.25) ** 2, 0.0)
s_dome = 0.065 * (2.0 * r_dome / (0.25**2))
q_scratch = bingham_flux_scratch(h_dome, s_dome)
q_pkg = erc.viscoplastic_lubrication_flux(h_dome, s_dome, tau0_test, mu_test, 1.0, rho, g)
unyielded = (rho * g * h_dome * np.abs(s_dome)) <= tau0_test

r_inf = erc.roussel_coussot_arrest_radius(tau0_test, vol_abrams, rho, g)
r_rc = np.linspace(0.01, 0.99 * r_inf, 60)
h_rc_scratch = np.sqrt(2.0 * tau0_test * (r_inf - r_rc) / (rho * g))
s_rc_scratch = tau0_test / (rho * g * h_rc_scratch)
q_rc_arrest = bingham_flux_scratch(h_rc_scratch, s_rc_scratch)

print(f"Flux max |dq| = {np.max(np.abs(q_scratch - q_pkg)):.2e} m^2/s | Arrest dome max |q| = {np.max(np.abs(q_rc_arrest)):.2e}")
assert np.all(q_scratch[unyielded] == 0.0)
assert np.allclose(q_scratch, q_pkg, rtol=1e-14, atol=1e-16)
assert np.allclose(h_rc_scratch, erc.roussel_coussot_arrest_profile(r_rc, tau0_test, vol_abrams, rho, g), rtol=1e-14)
assert np.allclose(q_rc_arrest, 0.0, atol=1e-16)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify the Newtonian limit ($\tau_0 = 0$) against Huppert (1982)'s exact $t^{1/8}$ similarity front, evolve the viscoplastic axisymmetric PDE over $t \in [0, 55]\,\text{s}$ across $\mu_p \in \{20, 40, 60\}\,\text{Pa}\cdot\text{s}$ so all three mixtures reach static arrest on Roussel and Coussot (2005)'s exact dome profile $h_\infty(r)$ while demonstrating exact linear scaling $T_{500} \propto \mu_p$, and evaluate capillary-corrected versus pure-gravity mini-cone yield stresses across Peng et al. (2021)'s 13 binary cement pastes.
"""),
        code_cell(r"""# 1. Tier 1 Newtonian Huppert (1982) similarity verification (tau_0 = 0, mu = 45 Pa.s)
sim_hup = erc.simulate_axisymmetric_slump_flow_pde(
    vol_abrams, 0.10, tau_0_pa=0.0, k_cons=45.0, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.58, nr=170, t_end_s=8.0
)
r_hup_ex = float(erc.huppert_1982_newtonian_radius(8.0, vol_abrams, rho, 45.0))
rel_hup = abs(sim_hup["r_final_m"] - r_hup_ex) / r_hup_ex
print(f"Huppert t^(1/8) front check: R_PDE = {sim_hup['r_final_m']*1e3:.1f} mm vs R_Huppert = {r_hup_ex*1e3:.1f} mm (rel err = {rel_hup:.3f})")
assert sim_hup["volume_rel_error"] < 1e-12
assert rel_hup < 0.03

# 2. Tier 1 Viscoplastic slump-flow spreading & arrest across mu_p = (20, 40, 60) Pa.s
tau0_scc = 42.0
mu_colors = {20.0: erc.PALETTE["green"], 40.0: erc.PALETTE["blue"], 60.0: erc.PALETTE["vermilion"]}
sims_mu = {}
for mu_val in (20.0, 40.0, 60.0):
    sims_mu[mu_val] = erc.simulate_axisymmetric_slump_flow_pde(
        vol_abrams, 0.10, tau_0_pa=tau0_scc, k_cons=mu_val, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.42, nr=120, t_end_s=55.0
    )

h_rc_ex = erc.roussel_coussot_arrest_profile(sims_mu[20.0]["r_m"], tau0_scc, vol_abrams, rho)
for mu_val in (20.0, 40.0, 60.0):
    rel_l2 = float(np.linalg.norm(sims_mu[mu_val]["h_m"] - h_rc_ex) / np.linalg.norm(h_rc_ex))
    assert rel_l2 < 0.055
rel_l2_arrest = float(np.linalg.norm(sims_mu[60.0]["h_m"] - h_rc_ex) / np.linalg.norm(h_rc_ex))
t50_ratio = float(sims_mu[40.0]["t_target_s"] / sims_mu[20.0]["t_target_s"])
print(f"Arrest profile (mu_p=60) rel L2 = {rel_l2_arrest:.3f} | T500(40 Pa.s)/T500(20 Pa.s) = {t50_ratio:.5f}")
assert np.isclose(t50_ratio, 2.0, rtol=1e-4)

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Transient front diameter D(t) = 2*R(t) over [0, 55] s converging to SF_inf
ax = axes[0]
for mu_val in (20.0, 40.0, 60.0):
    s = sims_mu[mu_val]
    ax.plot(
        s["t_s"],
        2.0 * s["r_front_m"] * 1e3,
        color=mu_colors[mu_val],
        label=f"$\\mu_p={int(mu_val)}$ Pa$\\cdot$s ($T_{{500}}={s['t_target_s']:.2f}$ s)",
    )
sf_inf_mm = 2.0 * erc.roussel_coussot_arrest_radius(tau0_scc, vol_abrams, rho) * 1e3
ax.axhline(sf_inf_mm, color=erc.PALETTE["navy"], ls="--", lw=1.3, label=f"Roussel-Coussot $SF_\\infty={sf_inf_mm:.0f}$ mm")
ax.axhline(500.0, color=erc.PALETTE["gray"], ls=":", label="$D = 500$ mm threshold")
ax.set_xlim(0.0, 55.0)
ax.set_xlabel("Time $t$ [s]")
ax.set_ylabel("Spread diameter $2 R(t)$ [mm]")
ax.set_title("Tier 1: Transient Slump-Flow & $T_{500}$")
ax.legend(loc="lower right", fontsize=7.3)
erc.panel_label(ax, "(a)")

# Panel (b): Final PDE arrest profile h(r, t_end) across all three viscosities vs analytical h_inf(r)
ax = axes[1]
r_dense = np.linspace(0.0, 0.38, 250)
ax.plot(
    r_dense * 1e3,
    erc.roussel_coussot_arrest_profile(r_dense, tau0_scc, vol_abrams, rho) * 1e3,
    "-",
    color=erc.PALETTE["navy"],
    lw=2.2,
    label="Analytical $h_\\infty(r)$ (Roussel-Coussot)",
)
for (mu_val, mk, offset) in ((20.0, "o", 0), (40.0, "s", 2), (60.0, "^", 4)):
    ax.plot(
        sims_mu[mu_val]["r_m"][offset::6] * 1e3,
        sims_mu[mu_val]["h_m"][offset::6] * 1e3,
        mk,
        color=mu_colors[mu_val],
        mfc="white",
        mew=1.35,
        ms=5.2,
        label=f"1D PDE arrest ($\\mu_p={int(mu_val)}$ Pa$\\cdot$s)",
    )
ax.set_xlabel("Radial coordinate $r$ [mm]")
ax.set_ylabel("Thickness $h(r)$ [mm]")
ax.set_title("Tier 1: Free-Surface Arrest Dome")
ax.legend(loc="upper right", fontsize=7.3)
erc.panel_label(ax, "(b)")

# Panel (c): Peng et al. (2021) 13 cement pastes mini-cone yield stress with vs without surface tension
ax = axes[2]
v_mini = erc.SlumpConeGeometry.paste_minicone().volume_m3
sp_mm = np.array([float(d["spread_mm"]) for d in erc.PENG_2021_PASTE_SPREAD_DATA])
rhos = np.array([float(d["rho"]) for d in erc.PENG_2021_PASTE_SPREAD_DATA])
t_grav = [erc.roussel_coussot_spread_yield_stress(s * 1e-3, v_mini, r, surface_tension_coeff=0.0) for s, r in zip(sp_mm, rhos)]
t_cap = [erc.roussel_coussot_spread_yield_stress(s * 1e-3, v_mini, r, surface_tension_coeff=0.005) for s, r in zip(sp_mm, rhos)]
order_idx = np.argsort(sp_mm)
ax.plot(sp_mm[order_idx], np.array(t_grav)[order_idx], "s--", color=erc.PALETTE["orange"], label="Gravity only ($\\lambda_{\\mathrm{cap}}=0$)")
ax.plot(sp_mm[order_idx], np.array(t_cap)[order_idx], "o-", color=erc.PALETTE["navy"], label="Gravity - surface tension (Peng 2021)")
ax.set_xlabel("Mini-cone spread diameter $L$ [mm]")
ax.set_ylabel("Dynamic yield stress $\\tau_0$ [Pa]")
ax.set_title("Tier 3: Peng (2021) Paste Mini-Cone")
ax.legend(loc="upper right", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 7
- **Panel (a) (Tier 1 PDE dynamics):** Across $t \in [0, 55]\,\text{s}$, all three plastic viscosities ($\mu_p = 20, 40, 60\,\text{Pa}\cdot\text{s}$) converge onto the horizontal final-spread asymptote $SF_\infty$ governed solely by $\tau_0 = 42\,\text{Pa}$, while $T_{500}$ scales strictly proportionally to $\mu_p$.
- **Panel (b) (Tier 1 profile verification):** Finite-volume PDE arrest profiles for $\mu_p = 20, 40$, and $60\,\text{Pa}\cdot\text{s}$ (plotted with matching colors from Panel a) collapse onto one another and onto the analytical square-root dome $h_\infty(r)$ within `5%` full-domain relative $L_2$ difference (reflecting axisymmetric rounding $\partial_r h(0) = 0$ of the outer-solution cusp at $r = 0$).
- **Panel (c) (Tier 3 mini-cone physics):** On small paste volumes ($V_{\text{mini}} = 111\,\text{cm}^3$, $50\times$ smaller than the Abrams cone), neglecting wetting surface tension overestimates $\tau_0$ by `20%–50%` at large spreads ($L > 210\,\text{mm}$).

---

## 5. Conceptual Exploration & Self-Check Questions

### Interactive Browser Explorer — Transient Slump-Flow & $T_{500}$ Lubrication PDE

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/slump_flow_t500_explorer.html
:width: 100%
:title: Interactive Axisymmetric Slump-Flow T500 and Yield-Arrest Explorer

Vary dynamic yield stress, plastic viscosity, density, and snapshot time to compare transient 1D PDE spreading against the exact Roussel–Coussot arrest dome ([open full-screen lab](https://ktwyw.github.io/engrheoconcrete/widgets/slump_flow_t500_explorer.html)).
:::

> **Self-Check Question 1:** Why is the Roussel–Coussot $R^{-5}$ formula unusually sensitive to diameter measurement error, yet forgiving of yield-stress variability when predicting spread?
>
> *Answer:* Differentiating $\tau_0 \propto R^{-5}$ gives $|\Delta\tau_0 / \tau_0| = 5|\Delta R / R|$: a `3%` error in measured spread diameter produces a `15%` error in inferred $\tau_0$ (which is why Peng et al., 2021 average four orthogonal diameters $L_1..L_4$). Conversely, $R_\infty \propto \tau_0^{-1/5}$ varies slowly with $\tau_0$.

> **Self-Check Question 2:** Why is capillary surface tension negligible in a concrete Abrams slump-flow test ($V \approx 5.5\,\text{L}$) yet substantial in a cement-paste mini-cone test ($V \approx 0.11\,\text{L}$)?
>
> *Answer:* The ratio of capillary term to gravitational yield term scales as $(\lambda_{\text{cap}} R^2 / V) / (\rho g V^2 / R^5) \propto R^7 / V^3$: shrinking cone linear dimensions by a factor of $3.5$ reduces $V^3$ by $3.5^9 \approx 7.9\times 10^4$, elevating relative capillary significance markedly at low yield stresses.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Huppert $t^{1/8}$ Power-Law Slope Extraction):** Extract $R(t)$ over $t \in [1.0, 8.0]\,\text{s}$ from `simulate_axisymmetric_slump_flow_pde` at $\tau_0 = 0, n = 1$, fit $\ln R = a + \beta\ln t$ via linear regression, and verify that the numerical similarity exponent $\beta$ matches $1/8 = 0.125$ within `0.006`.
2. **Exercise 2 `[Core]` (Shear-Thickening Impact & Characteristic Shear Rate of $T_{500}$):** At fixed $\tau_0 = 38\,\text{Pa}$, compare $T_{500}$ across $n \in \{0.80, 1.00, 1.45\}$ both at fixed $K = 30\,\text{Pa}\cdot\text{s}^n$ (matched at $\dot{\gamma} = 1\,\text{s}^{-1}$) and at matched $\dot{\gamma} = 5\,\text{s}^{-1}$ secant viscosity ($\tau(5) - \tau_0 = 150\,\text{Pa}$), identifying the characteristic shear rate $\dot{\gamma}_{\text{eff}} \approx 4.6\,\text{s}^{-1}$ governing $T_{500}$.
3. **Exercise 3 `[Advanced]` (Radial Grid Refinement of Final Arrest Spread Radius):** Run `simulate_axisymmetric_slump_flow_pde` ($\tau_0 = 50\,\text{Pa}, \mu_p = 12\,\text{Pa}\cdot\text{s}, t_{\text{end}} = 24\,\text{s}$) at `nr` $\in \{30, 60, 120\}$ and verify monotonic reduction of $|R_{\text{PDE}} - R_\infty| / R_\infty$ against `roussel_coussot_arrest_radius`.
"""),
    ]

    sol_cells = [
        md_cell(
            r"""
# Chapter 07 · Worked Solutions — Slump-Flow Spreading and Transient T500 Lubrication Dynamics

Self-verifying worked derivations and computational solutions for Exercises 1–3 of Chapter 07.
"""
        ),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(
            r"""
### Exercise 1 — Mathematical Strategy & Derivation

For a Newtonian gravity current ($\tau_0 = 0, n = 1$), the axisymmetric lubrication PDE $\partial_t h = \frac{\rho g}{3\mu}\frac{1}{r}\partial_r(r h^3 \partial_r h)$ subject to constant volume $2\pi\int_0^{R(t)} h(r, t) r\,dr = V$ admits Huppert (1982)'s exact similarity scaling: balancing $\partial_t h \sim H/t$ against radial diffusion $\frac{\rho g}{\mu} H^4 / R^2$ with $H R^2 \sim V$ gives $R^8 \propto (\rho g V^3 / \mu) t$, so $R(t) \propto t^{1/8}$. Once initial mound memory decays ($t \gtrsim 1.2\,\text{s}$), ordinary least-squares regression of $\ln R(t)$ on $\ln t$ recovers the theoretical exponent $\beta = 0.125$.
"""
        ),
        code_cell(
            r"""vol = erc.SlumpConeGeometry.abrams_cone().volume_m3
rho = 2380.0

sim_h = erc.simulate_axisymmetric_slump_flow_pde(
    vol, 0.09, tau_0_pa=0.0, k_cons=40.0, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.62, nr=130, t_end_s=8.0
)
mask = sim_h["t_s"] >= 1.2
beta_slope = float(np.polyfit(np.log(sim_h["t_s"][mask]), np.log(sim_h["r_front_m"][mask]), 1)[0])
print(f"Ex 1 Huppert similarity exponent beta = {beta_slope:.4f} vs exact 0.1250")
assert abs(beta_slope - 0.125) < 0.006
"""
        ),
        md_cell(
            r"""
### Exercise 2 — Mathematical Strategy & Derivation

For a Herschel–Bulkley fluid $\tau = \tau_0 + K\dot{\gamma}^n$, apparent viscous resistance scales as $\eta_{\text{visc}}(\dot{\gamma}) = K\dot{\gamma}^{n-1}$. When $K = 30\,\text{Pa}\cdot\text{s}^n$ is held constant (matching viscous stress at $\dot{\gamma}_{\text{ref}} = 1\,\text{s}^{-1}$), basal shear rates during collapse to $2R = 500\,\text{mm}$ exceed $1\,\text{s}^{-1}$, so shear thickening ($n = 1.45$) more than doubles $T_{500}$ relative to shear thinning ($n = 0.80$). Conversely, matching viscous excess stress $\tau(5) - \tau_0 = 150\,\text{Pa}$ at $\dot{\gamma}_{\text{ref}} = 5\,\text{s}^{-1}$ ($K = 150 / 5^n$) collapses $T_{500}$ across all three exponents to within `0.035 s`, demonstrating that $\dot{\gamma}_{\text{eff}} \approx 4.6\,\text{s}^{-1}$ is the characteristic shear rate probed by the $T_{500}$ transient.
"""
        ),
        code_cell(
            r"""t50_k30 = {}
t50_matched5 = {}
for nv in (0.80, 1.00, 1.45):
    s_k30 = erc.simulate_axisymmetric_slump_flow_pde(
        vol, 0.10, tau_0_pa=38.0, k_cons=30.0, n_idx=nv, rho_kg_m3=rho, r_domain_m=0.45, nr=100, t_end_s=15.0
    )
    s_m5 = erc.simulate_axisymmetric_slump_flow_pde(
        vol, 0.10, tau_0_pa=38.0, k_cons=150.0 / (5.0**nv), n_idx=nv, rho_kg_m3=rho, r_domain_m=0.45, nr=100, t_end_s=15.0
    )
    t50_k30[nv] = float(s_k30["t_target_s"])
    t50_matched5[nv] = float(s_m5["t_target_s"])
print("Ex 2 T500 [s] fixed K=30 (matched at 1 s^-1):", {k: round(v, 3) for k, v in t50_k30.items()})
print("Ex 2 T500 [s] matched at 5 s^-1:", {k: round(v, 3) for k, v in t50_matched5.items()})
assert t50_k30[0.80] < t50_k30[1.00] < t50_k30[1.45]
assert max(t50_matched5.values()) - min(t50_matched5.values()) < 0.04
"""
        ),
        md_cell(
            r"""
### Exercise 3 — Mathematical Strategy & Derivation

The analytical Roussel–Coussot arrest profile $h_\infty(r) = \sqrt{2\tau_0(R_\infty - r)/(\rho g)}$ exhibits a square-root singularity in slope ($\partial_r h_\infty \to -\infty$) at the dry contact line $r \to R_\infty^-$. On a uniform finite-volume ring grid of spacing $\Delta r = R_{\text{dom}} / N_r$, upwind face reconstruction resolves the wet/dry margin to $O(\Delta r)$. Doubling $N_r$ from $30$ to $60$ to $120$ refines the terminal ring width and produces strictly monotonic convergence of the simulated arrest radius toward $R_\infty$.
"""
        ),
        code_cell(
            r"""r_inf_ex = erc.roussel_coussot_arrest_radius(50.0, vol, rho)
errs_nr = []
for nr_i in (30, 60, 120):
    si = erc.simulate_axisymmetric_slump_flow_pde(
        vol, 0.10, tau_0_pa=50.0, k_cons=12.0, rho_kg_m3=rho, r_domain_m=0.42, nr=nr_i, t_end_s=24.0
    )
    errs_nr.append(abs(float(si["r_final_m"]) - r_inf_ex) / r_inf_ex)
print("Ex 3 arrest radius rel error across nr=(30, 60, 120):", [f"{e:.4f}" for e in errs_nr])
assert errs_nr[1] < errs_nr[0] and errs_nr[2] < errs_nr[1]
"""
        ),
    ]
    return decorate_chapter_and_solution("ch07_slump_flow_spreading_and_t500", "sol07-slump-flow-t500", ch_cells, sol_cells)


# ============================================================================
# Chapter 08 + Solution 08
# ============================================================================

def build_ch08() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 08 · Planar Dam-Break, the LCPC Channel Box and Thixotropic Formwork Pressure

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part II, §8.1–8.4)<br>
**Prerequisites:** Chapters 02 and 07, planar shallow-layer conservation, vertical Janssen stress transfer<br>
**Estimated Study Time:** 65 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Why does a rock climber wedged inside a narrow vertical chimney stay suspended without falling, and why don't tall timber concrete forms explode under $100\,\text{kPa}$ ($10\,\text{tonnes/m}^2$) of liquid-concrete weight during a $4.5\,\text{m}$ wall pour? **Wall shear friction carries part of the weight.** As fresh SCC rises slowly up a $250\,\text{mm}$-thick wall form at $V_{\text{cast}} = 1.5\,\text{m/h}$, concrete $3\,\text{m}$ below the surface has already rested for two hours, stiffening via thixotropy ($A_{\text{thix}} \approx 0.4\,\text{Pa/s}$) so strongly that it grips the two plywood faces and holds up its own weight — capping lateral formwork pressure near $34\,\text{kPa}$ (one-third of hydrostatic water-like pressure). The exact same side-wall grip acts horizontally when $6\,\text{L}$ of SCC spreads down a $200\,\text{mm}$-wide `LCPC-Box` channel.

### Two Wall-Bounded Yield-Stress Problems
Two complementary problems in self-compacting concrete casting share the mechanics of confined wall-bounded yield stress:
1. **The `LCPC-Box` channel flow test** (Roussel, 2007; RILEM multi-solver benchmark of Roussel et al., 2016, *CCR* 79, 265–271; highlighted in Fig. 1 of Roussel et al., 2020): pouring $6\,\text{L}$ of SCC at one end of a $200\,\text{mm}$-wide rectangular trough produces a long, gently sloping arrest tongue (`400–1000 mm`) that avoids the $R^{-5}$ diameter-amplification sensitivity of axisymmetric slump flow while requiring an exact side-wall shear correction.
2. **Lateral formwork pressure during vertical wall casting** (Ovarlez & Roussel, 2006): as fresh concrete rises at casting speed $V_{\text{cast}}$ inside narrow formwork of thickness $e$, thixotropic rest build-up $\tau_0(t) = \tau_{0,0} + A_{\text{thix}} t$ transfers vertical weight onto the formwork walls via Janssen shear, substantially reducing lateral pressure below hydrostatic $\rho g z$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive Roussel (2007)'s free-surface arrest ODE and implicit profile $x(h)$ with side-wall yield drag alongside Ovarlez and Roussel (2006)'s quadratic thixotropic pressure-relief plateau law.
- **Algorithmic:** Integrate `LCPC-Box` and Janssen formwork equilibrium ODEs directly in SciPy, implement analytical root-finding for $h_0$, and solve the conservative 1D planar viscoplastic dam-break finite-volume PDE.
- **Verification:** Verify convergence of the transient dam-break PDE to the analytical `LCPC-Box` profile (Tier 1) and verify reduction of Ovarlez–Roussel lateral pressure to hydrostatic $\rho g z$ as $A_{\text{thix}}, \tau_{0,0} \to 0$.
"""),
        code_cell(BOOTSTRAP_HEADER),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Exact Free-Surface Arrest Profile in the Rectangular `LCPC-Box`
In a horizontal channel of width $W$, a slice $dx$ of thickness $h(x)$ experiences driving pressure force $-\rho g W h\,(dh/dx)\,dx$ opposed by yield shear on the bottom ($W\,dx\,\tau_0$) and two vertical side walls ($2 h\,dx\,\tau_0$):

$$\frac{dh}{dx} = -\frac{\tau_0}{\rho g}\left(\frac{1}{h} + \frac{2}{W}\right) \implies L_\infty - x(h) = \frac{\rho g W}{\tau_0}\left[\frac{h}{2} - \frac{W}{4}\ln\!\left(1 + \frac{2 h}{W}\right)\right].$$

Integrating $W \int_0^{h_0} h\,(-dx/dh)\,dh = V$ determines back-wall thickness $h_0$ and spread length $L_\infty$.

### 2.2 Ovarlez–Roussel Thixotropic Lateral Formwork Pressure
At depth $z$ below the rising concrete surface (casting velocity $V_{\text{cast}}$), effective resting time is $t_{\text{rest}} = z / V_{\text{cast}}$ and mobilized wall yield stress is $\tau_0(z) = \tau_{0,0} + A_{\text{thix}} z / V_{\text{cast}}$. Because passive wall shear cannot exceed local unit weight $\rho g$, vertical slice equilibrium inside an elongated wall ($L_w \gg e$) satisfies $\frac{dP_{\text{lat}}}{dz} = \max\!\left(\rho g - \frac{2}{e}\tau_0(z),\, 0\right)$. Defining the self-supporting depth $z^* = \frac{V_{\text{cast}}}{A_{\text{thix}}}\left(\frac{\rho g e}{2} - \tau_{0,0}\right)$ and $z_{\text{eff}} = \min(z, z^*)$ yields (Ovarlez & Roussel, 2006):

$$P_{\text{lat}}(z) = \rho g z_{\text{eff}} - \frac{2\tau_{0,0}}{e} z_{\text{eff}} - \frac{A_{\text{thix}}}{e\,V_{\text{cast}}} z_{\text{eff}}^2, \qquad P_{\max} = P_{\text{lat}}(z^*) = \frac{(\rho g - 2\tau_{0,0}/e)^2 e\,V_{\text{cast}}}{4 A_{\text{thix}}}.$$

Whereas classical granular Janssen silos ($\tau_w = \mu_w K_J \sigma_z$) approach $\sigma_h(z) = K_J \rho g z_{\max}(1 - e^{-z/z_{\max}})$ exponentially, cohesive thixotropic build-up reaches its self-supporting plateau $P_{\max}$ quadratically at finite depth $z^*$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $W, V$ | `LCPC-Box` channel width ($0.20\,\text{m}$) and sample volume ($0.006\,\text{m}^3$) | $\text{m}, \text{m}^3$ |
| $L_\infty, h_0$ | Channel arrest spread length and back-wall thickness | $\text{m}$ |
| $e, V_{\text{cast}}$ | Formwork wall thickness and vertical casting rate | $\text{m}, \text{m}\cdot\text{s}^{-1}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

#### Advanced Deep Dive — Logarithmic Sidewall Antiderivative & Granular vs Cohesive Janssen ODEs
*(Note for Track A beginners: you may skim the $u = W + 2h$ integration substitution below on first reading and focus on why neglecting sidewalls biases inferred yield stress by `40%–70%`.)*

Below we integrate both static equilibrium ODEs directly using `scipy.integrate.solve_ivp`: (i) Roussel's `LCPC-Box` free-surface ODE $dh/dx = -(\tau_0/(\rho g))(1/h + 2/W)$ starting from $h(0) = h_0$, and (ii) Ovarlez and Roussel's vertical Janssen balance $dP_{\text{lat}}/dz = \max(\rho g - (2/e)(\tau_{0,0} + A_{\text{thix}} z / V_{\text{cast}}), 0)$, contrasting the latter against granular Janssen exponential decay $\sigma_h(z) = K_J \rho g z_{\max}(1 - e^{-z/z_{\max}})$ and hydrostatic pressure $\rho g z$. In `lcpc_box_analytical_profile`, substituting $u = W + 2 h$ reduces $\int_0^{h_0} \frac{h^2}{W + 2 h}\,dh$ to an exact closed-form logarithmic antiderivative for 15-digit `brentq` inversion of $h_0$.

> **Numerical Watch-Outs:** Neglecting side-wall drag (`include_sidewalls=False`) in a $200\,\text{mm}$-wide channel where $h_0 \approx 50\text{–}80\,\text{mm}$ ($2 h_0 / W \approx 0.5\text{–}0.8$) overpredicts spread length $L_\infty$ by `15%–25%`, biasing inferred yield stresses upward by `40%–70%`.
"""),
        code_cell(r"""from scipy.integrate import solve_ivp

tau0_ref, vol_box, w_box, rho, g = 55.0, 0.006, 0.20, 2350.0, 9.81
an_sw = erc.lcpc_box_analytical_profile(tau0_ref, volume_m3=vol_box, width_m=w_box, rho_kg_m3=rho, include_sidewalls=True)
x_int = an_sw["x_m"][:-4]
sol_lcpc = solve_ivp(
    lambda _x, h_st: [-(tau0_ref / (rho * g)) * (1.0 / max(h_st[0], 1e-12) + 2.0 / w_box)],
    (0.0, float(x_int[-1])),
    [float(an_sw["h_back_m"])],
    t_eval=x_int,
    method="DOP853",
    rtol=1e-11,
    atol=1e-13,
)

z_probe = np.linspace(0.0, 4.5, 120)
e_wall, v_cast_s, a_thix, tau0_i = 0.25, 1.5 / 3600.0, 0.40, 25.0
sol_fw = solve_ivp(
    lambda z_d, _p: [max(rho * g - (2.0 / e_wall) * (tau0_i + a_thix * z_d / v_cast_s), 0.0)],
    (0.0, float(z_probe[-1])),
    [0.0],
    t_eval=z_probe,
    max_step=0.01,
    rtol=1e-10,
    atol=1e-12,
)
fw_ref = erc.ovarlez_roussel_formwork_pressure(z_probe, e_wall, 1.5, a_thix, tau0_i, rho, g)
k_janssen, z_max_j = 0.85, 2.0
sigma_janssen = k_janssen * rho * g * z_max_j * (1.0 - np.exp(-z_probe / z_max_j))

print(
    f"LCPC ODE max |dh| = {np.max(np.abs(sol_lcpc.y[0] - an_sw['h_m'][:-4])):.2e} m | "
    f"Formwork plateau = {np.max(fw_ref['p_lateral_pa'])*1e-3:.2f} kPa"
)
assert np.allclose(sol_lcpc.y[0], an_sw["h_m"][:-4], rtol=1e-9, atol=1e-11)
assert np.allclose(sol_fw.y[0], fw_ref["p_lateral_pa"], rtol=1e-6, atol=1e-3)
assert np.all(fw_ref["p_lateral_pa"] <= fw_ref["p_hydrostatic_pa"] + 1e-9)
assert np.all(sigma_janssen <= fw_ref["p_hydrostatic_pa"] + 1e-9)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We compare the 1D dam-break PDE arrest free surface directly against Roussel (2007)'s analytical `LCPC-Box` curve (mirroring the RILEM benchmark of Fig. 1 in Roussel et al., 2020), plot the `LCPC-Box` calibration curve $L_\infty(\tau_0)$ with and without side-wall drag, and evaluate Ovarlez–Roussel lateral formwork pressure profiles across casting speeds $V_{\text{cast}} \in \{1.5, 3.0, 10.0\}\,\text{m/h}$.
"""),
        code_cell(r"""an_2d = erc.lcpc_box_analytical_profile(tau0_ref, volume_m3=vol_box, width_m=w_box, rho_kg_m3=rho, include_sidewalls=False)
pde_sw = erc.simulate_planar_channel_dambreak_pde(
    vol_box, w_box, x_gate_m=0.12, tau_0_pa=tau0_ref, k_cons=20.0, rho_kg_m3=rho, include_sidewalls=True, x_domain_m=1.05, nx=130, t_end_s=18.0
)

rel_l_err = abs(pde_sw["l_spread_m"] - an_sw["l_spread_m"]) / an_sw["l_spread_m"]
print(
    f"LCPC-Box L_inf: Analytical+Sidewalls = {an_sw['l_spread_m']*1e3:.1f} mm | "
    f"2D no-sidewall = {an_2d['l_spread_m']*1e3:.1f} mm | PDE = {pde_sw['l_spread_m']*1e3:.1f} mm (rel err = {rel_l_err:.3f})"
)
assert pde_sw["area_rel_error"] < 1e-12
assert rel_l_err < 0.035

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): RILEM LCPC-Box channel profile benchmark (Analytical vs 1D Lubrication PDE)
ax = axes[0]
ax.plot(an_sw["x_m"] * 1e3, an_sw["h_m"] * 1e3, "-", color=erc.PALETTE["navy"], lw=2.2, label="Roussel (2007) exact (with sidewalls)")
ax.plot(an_2d["x_m"] * 1e3, an_2d["h_m"] * 1e3, "--", color=erc.PALETTE["gray"], label="2D wide-channel limit (no sidewalls)")
mask_wet = pde_sw["h_m"] > 1e-4
ax.plot(
    pde_sw["x_m"][mask_wet][::3] * 1e3,
    pde_sw["h_m"][mask_wet][::3] * 1e3,
    "o",
    color=erc.PALETTE["vermilion"],
    mfc="white",
    mew=1.4,
    label="1D Dam-break PDE arrest",
)
ax.set_xlabel("Channel coordinate $x$ [mm]")
ax.set_ylabel("Free-surface height $h(x)$ [mm]")
ax.set_title("Tier 1: LCPC-Box Free-Surface Profile")
ax.legend(loc="upper right", fontsize=7.4)
erc.panel_label(ax, "(a)")

# Panel (b): LCPC-Box spread-length vs yield stress calibration (6 L, W = 200 mm)
ax = axes[1]
tau_sweep = np.linspace(20.0, 180.0, 45)
l_with = [erc.lcpc_box_analytical_profile(float(t), include_sidewalls=True)["l_spread_m"] * 1e3 for t in tau_sweep]
l_without = [erc.lcpc_box_analytical_profile(float(t), include_sidewalls=False)["l_spread_m"] * 1e3 for t in tau_sweep]
ax.plot(l_with, tau_sweep, color=erc.PALETTE["navy"], lw=2.1, label="Exact LCPC-Box ($W=200$ mm)")
ax.plot(l_without, tau_sweep, "--", color=erc.PALETTE["orange"], label="2D wide-channel approximation")
ax.set_xlabel("Final channel spread length $L_\\infty$ [mm]")
ax.set_ylabel("Yield stress $\\tau_0$ [Pa]")
ax.set_title("LCPC-Box $\\tau_0(L_\\infty)$ Calibration")
ax.legend(loc="upper right", fontsize=7.6)
erc.panel_label(ax, "(b)")

# Panel (c): Ovarlez & Roussel (2006) thixotropic lateral formwork pressure
ax = axes[2]
z_wall = np.linspace(0.0, 4.5, 120)
fw_h = erc.ovarlez_roussel_formwork_pressure(z_wall, 0.25, 10.0, a_thix_pa_s=0.0, tau_0_init_pa=0.0)
ax.plot(fw_h["p_hydrostatic_pa"] * 1e-3, z_wall, "k--", label="Hydrostatic $\\rho g z$")
for v_rate, col in zip((10.0, 3.0, 1.5), [erc.PALETTE["blue"], erc.PALETTE["green"], erc.PALETTE["vermilion"]]):
    fw = erc.ovarlez_roussel_formwork_pressure(
        z_wall, wall_thickness_m=0.25, casting_rate_m_h=v_rate, a_thix_pa_s=0.40, tau_0_init_pa=25.0
    )
    ax.plot(fw["p_lateral_pa"] * 1e-3, z_wall, color=col, label=f"$V_{{\\mathrm{{cast}}}}={v_rate:g}$ m/h ($A_{{\\mathrm{{thix}}}}=0.4$ Pa/s)")
ax.invert_yaxis()
ax.set_xlabel("Lateral formwork pressure $P_{\\mathrm{lat}}$ [kPa]")
ax.set_ylabel("Depth below concrete surface $z$ [m]")
ax.set_title("Thixotropic Formwork Pressure")
ax.legend(loc="upper right", fontsize=7.2)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 8
- **Panel (a) (Tier 1 PDE vs analytical benchmark):** Open red circles from the transient 1D dam-break finite-volume PDE arrest cleanly onto Roussel (2007)'s exact side-wall-corrected free-surface profile, visibly shorter and thicker than the dashed wide-channel curve.
- **Panel (b) (Tier 1 analytical calibration):** Shows why `LCPC-Box` spread scales more gently ($\tau_0 \propto L_\infty^{-3}$ in the wide limit) than axisymmetric slump flow ($\tau_0 \propto R_\infty^{-5}$), reducing measurement error amplification.
- **Panel (c) (Tier 1 Janssen equilibrium):** Illustrates how slowing casting rate from $10\,\text{m/h}$ to $1.5\,\text{m/h}$ allows thixotropic build-up ($A_{\text{thix}} = 0.4\,\text{Pa/s}$) to carry overburden weight via wall shear, capping peak formwork pressure at its self-supporting plateau of $34.0\,\text{kPa}$ (reached at $z^* \approx 2.98\,\text{m}$) instead of $104\,\text{kPa}$ hydrostatic.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** In Panel (c), why does the Ovarlez–Roussel lateral pressure curve reach a constant plateau beyond depth $z^* = (\rho g e / 2 - \tau_{0,0}) V_{\text{cast}} / A_{\text{thix}}$?
>
> *Answer:* At depth $z^*$, the rested yield stress $\tau_0(z^*) = \rho g e / 2$ becomes large enough that passive wall shear $2\tau_0(z^*)/e$ completely supports the local unit weight $\rho g$ of concrete ($\partial P_{\text{lat}}/\partial z = 0$). Because passive wall friction cannot push concrete upward, $\partial P_{\text{lat}}/\partial z$ remains zero for $z > z^*$ and lateral pressure plateaus at $P_{\max} = P_{\text{lat}}(z^*)$.

> **Self-Check Question 2:** As channel width $W \to \infty$ at fixed volume per unit width $A = V / W$, how does the side-wall `LCPC-Box` formula behave?
>
> *Answer:* Expanding $\ln(1 + 2h/W) = \frac{2h}{W} - \frac{1}{2}(\frac{2h}{W})^2 + \dots$ inside $L_\infty - x(h) = \frac{\rho g W}{\tau_0}[\frac{h}{2} - \frac{W}{4}\ln(1 + \frac{2h}{W})]$ gives $L_\infty - x(h) \to \frac{\rho g h^2}{2\tau_0}$, recovering the exact 2D wide-channel parabola $h(x) = \sqrt{2\tau_0(L_\infty - x)/(\rho g)}$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Core]` (Wide-Channel Asymptotic Convergence as $W \to \infty$):** Holding cross-sectional area $A = V / W = 0.030\,\text{m}^2$ constant, evaluate `lcpc_box_analytical_profile` for $W \in \{0.20, 1.0, 5.0, 25.0\}\,\text{m}$ and verify $O(1/W)$ convergence of $L_\infty(W)$ to the exact 2D formula $(9\rho g A^2 / (8\tau_0))^{1/3}$.
2. **Exercise 2 `[Warm-Up]` (Self-Supporting Formwork Plateau Analytical Formula):** Derive the exact self-supporting plateau lateral pressure $P_{\max} = \frac{(\rho g - 2\tau_{0,0}/e)^2 e V_{\text{cast}}}{4 A_{\text{thix}}}$ of the Ovarlez–Roussel model (reducing to $\rho g z^* / 2 = \frac{(\rho g)^2 e V_{\text{cast}}}{4 A_{\text{thix}}}$ when $\tau_{0,0} = 0$) and verify against `ovarlez_roussel_formwork_pressure` at $V_{\text{cast}} = 1.5\,\text{m/h}$ ($34.0\,\text{kPa}$) and $2.4\,\text{m/h}$.
3. **Exercise 3 `[Advanced]` (Planar Dam-Break Grid Refinement):** Run `simulate_planar_channel_dambreak_pde` (`include_sidewalls=False`, `k_cons=5.0`, `t_end_s=30.0`) at `nx` $\in \{30, 60, 120\}$ and verify monotonic reduction in relative error of $L_\infty$ against $(9\rho g A^2 / (8\tau_0))^{1/3}$.
"""),
    ]

    sol_cells = [
        md_cell(
            r"""
# Chapter 08 · Worked Solutions — LCPC Channel Box and Thixotropic Formwork Pressure

Self-verifying worked derivations and computational solutions for Exercises 1–3 of Chapter 08.
"""
        ),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(
            r"""
### Exercise 1 — Mathematical Strategy & Derivation

In a rectangular trough of width $W$ with fixed cross-sectional area $A = V / W$, side-wall yield shear enters the arrest balance through the dimensionless parameter $\epsilon = 2 h / W$ inside $\frac{dh}{dx} = -\frac{\tau_0}{\rho g h}(1 + \frac{2h}{W})$. Expanding the logarithmic profile $L_\infty(W) = \frac{\rho g W}{\tau_0}[\frac{h_0}{2} - \frac{W}{4}\ln(1 + \frac{2h_0}{W})]$ in powers of $h_0 / W$ gives the leading 2D wide-channel spread $L_{2\text{D}} = (9\rho g A^2 / (8\tau_0))^{1/3}$ plus an $O(1/W)$ negative side-wall drag correction. Increasing $W$ by factors of $5$ at fixed $A = 0.030\,\text{m}^2$ therefore reduces $|L_\infty(W) - L_{2\text{D}}|$ inversely with $W$.
"""
        ),
        code_cell(
            r"""area_c = 0.030
l_2d_exact = float(erc.lcpc_box_analytical_profile(55.0, volume_m3=area_c * 1.0, width_m=1.0, include_sidewalls=False)["l_spread_m"])
errs_w = [
    abs(float(erc.lcpc_box_analytical_profile(55.0, volume_m3=area_c * w, width_m=w, include_sidewalls=True)["l_spread_m"]) - l_2d_exact)
    for w in (0.2, 1.0, 5.0, 25.0)
]
print("Ex 1 |L_sw(W) - L_2D| [m]:", [f"{e:.4e}" for e in errs_w])
assert errs_w[2] < 0.25 * errs_w[1] and errs_w[3] < 0.22 * errs_w[2]
"""
        ),
        md_cell(
            r"""
### Exercise 2 — Mathematical Strategy & Derivation

Integrating $\frac{dP_{\text{lat}}}{dz} = \rho g - \frac{2}{e}(\tau_{0,0} + A_{\text{thix}} z / V_{\text{cast}})$ up to the self-supporting saturation depth $z^* = \frac{V_{\text{cast}}}{A_{\text{thix}}}(\frac{\rho g e}{2} - \tau_{0,0})$ where wall yield stress equals $\rho g e / 2$ yields $P_{\max} = (\rho g - \frac{2\tau_{0,0}}{e}) z^* - \frac{A_{\text{thix}}}{e V_{\text{cast}}}(z^*)^2$. Substituting $z^* = \frac{e V_{\text{cast}}}{2 A_{\text{thix}}}(\rho g - \frac{2\tau_{0,0}}{e})$ simplifies the difference of the linear overburden term and quadratic thixotropic relief term to $P_{\max} = \frac{(\rho g - 2\tau_{0,0}/e)^2 e V_{\text{cast}}}{4 A_{\text{thix}}}$. For the chapter benchmark ($e = 0.25\,\text{m}, \tau_{0,0} = 25\,\text{Pa}, A_{\text{thix}} = 0.40\,\text{Pa/s}, V_{\text{cast}} = 1.5\,\text{m/h}$), this gives $P_{\max} = 34.00\,\text{kPa}$.
"""
        ),
        code_cell(
            r"""rho, g, e_w, t0, athix = 2350.0, 9.81, 0.25, 25.0, 0.40
z_fine = np.linspace(0.0, 6.0, 4000)
for v_mh in (1.5, 2.4):
    v_ms = v_mh / 3600.0
    p_max_exact = ((rho * g - 2.0 * t0 / e_w) ** 2) * e_w * v_ms / (4.0 * athix)
    p_num = float(np.max(erc.ovarlez_roussel_formwork_pressure(z_fine, e_w, v_mh, athix, t0, rho, g)["p_lateral_pa"]))
    print(f"Ex 2 V_cast={v_mh} m/h -> P_max exact = {p_max_exact*1e-3:.3f} kPa vs solver plateau = {p_num*1e-3:.3f} kPa")
    assert np.isclose(p_num, p_max_exact, rtol=1e-5)
"""
        ),
        md_cell(
            r"""
### Exercise 3 — Mathematical Strategy & Derivation

In the 2D wide-channel dam-break PDE (`include_sidewalls=False`), mass per unit width $\int_0^{L(t)} h(x, t)\,dx = A$ is conserved at machine precision across uniform cells of width $\Delta x = L_{\text{dom}} / N_x$, while the parabolic arrest front $h_\infty(x) = \sqrt{2\tau_0(L_{2\text{D}} - x)/(\rho g)}$ terminates with infinite slope at $x = L_{2\text{D}}$. Refining $N_x \in \{30, 60, 120\}$ halves $\Delta x$ at each level and monotonically reduces the wet/dry front localization error $|L_{\text{PDE}} - L_{2\text{D}}| / L_{2\text{D}}$.
"""
        ),
        code_cell(
            r"""errs_nx = []
for nxi in (30, 60, 120):
    s = erc.simulate_planar_channel_dambreak_pde(
        0.006, 0.20, 0.12, tau_0_pa=55.0, k_cons=5.0, include_sidewalls=False, x_domain_m=1.10, nx=nxi, t_end_s=30.0
    )
    errs_nx.append(abs(float(s["l_spread_m"]) - l_2d_exact) / l_2d_exact)
print("Ex 3 planar dam-break rel errors across nx=(30, 60, 120):", [f"{e:.4f}" for e in errs_nx])
assert errs_nx[1] < errs_nx[0] and errs_nx[2] < errs_nx[1]
"""
        ),
    ]
    return decorate_chapter_and_solution("ch08_lcpc_channel_and_formwork_pressure", "sol08-lcpc-formwork", ch_cells, sol_cells)


# ============================================================================
# Chapter 09 + Solution 09
# ============================================================================

def build_ch09() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 09 · Confined Efflux and Passing Ability: V-Funnel and Rebar-Obstructed L-Box Flow

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part II, §9.1–9.4)<br>
**Prerequisites:** Chapters 01, 07, and 08, quasi-steady duct hydraulics, porous-medium drag<br>
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Two people can walk leisurely side by side down an open hallway, yet if you force a crowd to sprint through a single $65\,\text{mm}$ stadium turnstile or squeeze between closely spaced security bollards, bottlenecks appear immediately. The **V-funnel** ($515\,\text{mm}$ top narrowing into a $65 \times 75\,\text{mm}$ chute) is that stadium turnstile for fresh SCC: even if a mix spreads wide on a flat table (low $\tau_0$), high plastic viscosity or shear thickening makes it choke and drain sluggishly ($T_V = 15\text{–}27\,\text{s}$ instead of $6\text{–}10\,\text{s}$). Meanwhile, the **L-box** sends concrete rushing through 2 or 3 vertical steel rebars (`35–59 mm` clear gap) like security bollards: if yield drag across the bars steals too much head, the concrete piles up behind the cage and fails to level downstream ($H_2 / H_1 < 0.80$).

### Standard Confined SCC Qualification Tests
Unconfined slump-flow tests predominantly measure yield stress $\tau_0$, leaving two critical SCC performance criteria under-constrained (Heirman et al., 2008, 2009):
1. **Confined filling rate under high shear (`V-Funnel`, EN 12350-9):** Emptying a $600\,\text{mm}$-tall wedge funnel narrowing from $515\times 75\,\text{mm}$ down to a $65\times 75\,\text{mm}$ outlet chute subjects concrete to intense elongational and wall-shear stresses where plastic viscosity $\mu_p$ and shear thickening ($n > 1$) strongly govern efflux time $T_V$.
2. **Reinforcement passing ability (`L-Box`, EN 12350-10):** Releasing a $600\,\text{mm}$ vertical column of concrete through 2 or 3 steel reinforcing bars into a horizontal trough tests whether yield arching and localized rebar-screen resistance (Vasilic, Meng, Kühne & Roussel, 2011) reduce the downstream leveling ratio $PA = H_2 / H_1$ below the EFNARC threshold of `0.80`.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate quasi-steady Bernoulli + viscoplastic wall-shear funnel drainage and the 1D localized porous-obstruction yield-threshold drag proxy for reinforcing bars.
- **Algorithmic:** Integrate unsteady funnel free-surface descent $dH/dt = -A_{\text{out}} v_{\text{out}}(H) / A(H)$ via viscous + Bernoulli loss balance and solve the 1D rebar-obstructed L-box shallow-layer PDE.
- **Verification:** Verify convergence of the V-funnel solver to the exact analytical Torricelli drainage integral in the inviscid limit (Tier 1), demonstrate monotonic rebar blocking $H_2/H_1$ across $0\text{–}4$ rebars, and compare predicted V-funnel sensitivities against Heirman et al. (2009, Table 2) trends.
"""),
        code_cell(BOOTSTRAP_HEADER),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Quasi-Steady Viscoplastic V-Funnel Drainage
When the free surface sits at elevation $H(t) \in (0, H_{\text{tot}}]$ above the outlet of cross-section $A_{\text{out}}$, instantaneous outlet velocity $v_{\text{out}}(H) = Q(H) / A_{\text{out}}$ satisfies the integral mechanical energy balance

$$\rho g H = \frac{1}{2} K_{\text{exit}}\rho\,v_{\text{out}}(H)^2 + \int_0^H G_{\text{duct}}\!\left(A_{\text{out}} v_{\text{out}}(H); W(z), B\right)dz, \qquad \frac{dH}{dt} = -\frac{A_{\text{out}} v_{\text{out}}(H)}{A(H)},$$

where $A(H) = W(H) B$ and $G_{\text{duct}} = 2\tau_w / r_{\text{hyd}}(z)$ is the local equivalent hydraulic-radius ($r_{\text{hyd}}(z) = W(z)B / (W(z) + B)$) pressure gradient evaluated via Tozzi–Hartt shear-rate quadrature. If $\rho g H \le \int_0^H (2\tau_0 / r_{\text{hyd}}(z))\,dz$, yield arching blocks discharge.

### 2.2 1D Localized Porous-Obstruction Drag Proxy for Rebar Passing Ability

#### Advanced Deep Dive — Grid-Invariant Distributed Porous-Screen Regularization
*(Note for Track A beginners: you may skim the $\delta_s$ regularization bandwidth below on first reading; physically, the rebar gate simply acts like a localized yield pressure step $\Delta P_{y,\text{bar}} \propto N_b \tau_0 d_b / s_c$.)*

In three dimensions, flow around J-ring or L-box reinforcing bars generates localized stagnation zones and wake shear planes (Vasilic et al., 2011, 2016). In our one-dimensional shallow-layer L-box model, we explicitly represent this rebar-screen step drop via a **1D localized porous-obstruction yield-threshold drag proxy**: an array of $N_b$ vertical rebars of diameter $d_b$ and clear spacing $s_c = (W - N_b d_b)/(N_b + 1)$ imposes an effective yield pressure drop $\Delta P_{y,\text{bar}} \propto N_b \tau_0 (d_b / s_c)$ distributed over screen influence width $2\delta_s$, augmenting the shallow-layer yield threshold inside $|x - x_{\text{gate}}| \le \delta_s$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $T_V$ | EN 12350-9 V-funnel total efflux time | $\text{s}$ |
| $r_{\text{hyd}}(z) = W(z)B / (W(z)+B)$ | Equivalent circular hydraulic radius of V-funnel section | $\text{m}$ |
| $d_b, s_c$ | Rebar diameter and clear bar-to-bar gap | $\text{m}$ |
| $PA = H_2 / H_1$ | L-box downstream-to-gate leveling passing ratio | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Below we implement an explicit midpoint (RK2) time-stepping walkthrough tracking tapering V-funnel free-surface descent $dH/dt = -A_{\text{out}} v_{\text{out}}(H) / A(H)$ from $H_0 = 0.60\,\text{m}$ down to $0.02 H_0$ for a viscous Newtonian fluid ($\tau_0 = 0, \mu = 35\,\text{Pa}\cdot\text{s}$), where $\frac{1}{2} K_{\text{exit}}\rho v_{\text{out}}^2 + R_{\text{visc}}(H) v_{\text{out}} = \rho g H$ admits closed-form quadratic evaluation at each elevation $H$. In the L-box PDE, distributing the porous-obstruction body force $f_{y,\text{bar}} = \Delta P_{y,\text{bar}} / (2\delta_s)$ across physical thickness $2\delta_s = 4 d_b$ keeps integrated head loss $\int f_{y,\text{bar}}\,dx = \Delta P_{y,\text{bar}}$ invariant under spatial grid refinement $\Delta x \to 0$.

> **Numerical Watch-Outs:** In `simulate_vfunnel_efflux`, always retain the kinetic exit head $\frac{1}{2} K_{\text{exit}}\rho v_{\text{out}}^2$; omitting inertia predicts infinite discharge rate ($T_V \to 0$) as viscosity vanishes instead of recovering the finite inviscid Torricelli lower bound: ideal lossless $K_{\text{exit}} = 1$ gives $T_V \approx 0.84\,\text{s}$, increasing to $1.0\text{–}1.3\,\text{s}$ once finite exit contraction loss $K_{\text{exit}} > 1$ is included.
"""),
        code_cell(r"""vf = erc.VFunnelGeometry()
rho, g, mu_walk, k_exit = 2350.0, 9.81, 35.0, 1.25
xi_vf, wi_vf = np.polynomial.legendre.leggauss(24)
a_out = vf.area_at_z(0.0)


def v_out_viscous_bernoulli(h_fill: float) -> float:
    z_q = 0.5 * h_fill * (xi_vf + 1.0)
    w_q = 0.5 * h_fill * wi_vf
    width_z = vf.width_at_z(z_q)
    area_z = vf.thickness_m * width_z
    r_hyd = (width_z * vf.thickness_m) / (width_z + vf.thickness_m)
    r_visc = a_out * float(np.sum(w_q * (8.0 * mu_walk / (area_z * (r_hyd**2)))))
    return float((-r_visc + np.sqrt(r_visc**2 + 2.0 * k_exit * (rho**2) * g * h_fill)) / (k_exit * rho))


h_cur, t_rk2, dt_step = vf.total_height_m, 0.0, 0.005
h_stop = 0.02 * vf.total_height_m
while h_cur > h_stop:
    k1 = -a_out * v_out_viscous_bernoulli(h_cur) / vf.area_at_z(h_cur)
    dt_use = min(dt_step, (h_stop - h_cur) / k1)
    k2 = -a_out * v_out_viscous_bernoulli(h_cur + 0.5 * dt_use * k1) / vf.area_at_z(h_cur + 0.5 * dt_use * k1)
    dt_use = min(dt_step, (h_stop - h_cur) / k2)
    h_cur += dt_use * k2
    t_rk2 += dt_use

tv_pkg = float(
    erc.simulate_vfunnel_efflux(
        erc.UnifiedYieldStressFluid.newtonian(mu_walk), rho_kg_m3=rho, geom=vf, g_m_s2=g, discharge_loss_k=k_exit, n_z_steps=120
    )["efflux_time_s"]
)
print(f"RK2 V-funnel descent T_V = {t_rk2:.4f} s vs erc.simulate_vfunnel_efflux = {tv_pkg:.4f} s")
assert np.allclose(t_rk2, tv_pkg, rtol=5e-4)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify the ideal lossless inviscid limit ($K_{\text{exit}} = 1 \implies T_V \approx 0.84\,\text{s}$) against the exact analytical Torricelli drainage integral, map V-funnel efflux time $T_V$ across consistency $K$ and shear-thickening exponent $n$ (explaining why Heirman et al. 2009's high-powder mixes `SCC22` and `SCC23` reach $T_V = 26\text{–}27\,\text{s}$ while higher-water `SCC27` drops to $6.4\,\text{s}$), and simulate L-box free-surface arrest profiles and passing ratios $H_2 / H_1$ across rebar counts $N_b \in \{0, 2, 3, 4\}$ using the 1D localized porous-obstruction yield-threshold drag proxy.
"""),
        code_cell(r"""from scipy.integrate import trapezoid

fl_inviscid = erc.UnifiedYieldStressFluid(tau_0=0.0, mu_p=0.0, k_cons=0.0, n_idx=1.0)
sim_torr = erc.simulate_vfunnel_efflux(fl_inviscid, geom=vf, discharge_loss_k=1.0, n_z_steps=160)
z_fine = np.linspace(0.02 * vf.total_height_m, vf.total_height_m, 5000)
t_torr_exact = float(trapezoid(vf.area_at_z(z_fine) / (vf.area_at_z(0.0) * np.sqrt(2.0 * 9.81 * z_fine)), z_fine))
rel_err_torr = abs(sim_torr["efflux_time_s"] - t_torr_exact) / t_torr_exact
print(f"Tier 1 Torricelli V-funnel limit (K_exit=1): solver = {sim_torr['efflux_time_s']:.4f} s vs exact = {t_torr_exact:.4f} s (rel err = {rel_err_torr:.3e})")
assert rel_err_torr < 4e-3

mu_grid = np.linspace(10.0, 120.0, 14)
tv_n09 = [float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.herschel_bulkley(45.0, float(m), 0.90))["efflux_time_s"]) for m in mu_grid]
tv_n10 = [float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(45.0, float(m)))["efflux_time_s"]) for m in mu_grid]
tv_n125 = [float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.herschel_bulkley(45.0, float(m), 1.25))["efflux_time_s"]) for m in mu_grid]

lbox_runs = {nb: erc.simulate_lbox_rebar_passing_pde(tau_0_pa=95.0, mu_p_pa_s=35.0, n_rebars=nb, nx=96, t_end_s=9.0) for nb in (0, 2, 3, 4)}
pa_vals = [lbox_runs[nb]["passing_ratio_h2_h1"] for nb in (0, 2, 3, 4)]
print("L-Box passing ratios H2/H1 for N_rebars=(0, 2, 3, 4):", [round(v, 3) for v in pa_vals])
assert pa_vals[0] > pa_vals[1] > pa_vals[2] > pa_vals[3]

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): V-funnel efflux time sensitivity to consistency K and shear-thickening n
ax = axes[0]
ax.plot(mu_grid, tv_n09, "o-", color=erc.PALETTE["green"], ms=4.3, label="Shear-thinning ($n = 0.90$)")
ax.plot(mu_grid, tv_n10, "s-", color=erc.PALETTE["navy"], ms=4.3, label="Bingham ($n = 1.00$)")
ax.plot(mu_grid, tv_n125, "^-", color=erc.PALETTE["vermilion"], ms=4.3, label="Shear-thickening ($n = 1.25$)")
ax.axhspan(6.0, 27.5, color=erc.PALETTE["sky"], alpha=0.14, label="Heirman (2009) SCC20-27 $T_V$ range")
ax.set_xlabel("Consistency coefficient $K$ [Pa$\\cdot$s$^n$]")
ax.set_ylabel("V-funnel efflux time $T_V$ [s]")
ax.set_title("V-Funnel Viscosity & $n$ Sensitivity")
ax.legend(loc="upper left", fontsize=7.4)
erc.panel_label(ax, "(a)")

# Panel (b): L-box final free-surface profiles across rebar gate densities
ax = axes[1]
for nb, col in zip((0, 2, 3, 4), [erc.PALETTE["navy"], erc.PALETTE["green"], erc.PALETTE["orange"], erc.PALETTE["vermilion"]]):
    r = lbox_runs[nb]
    ax.plot(r["x_m"] * 1e3, r["h_m"] * 1e3, color=col, label=f"$N_b={nb}$ bars ($H_2/H_1={r['passing_ratio_h2_h1']:.2f}$)")
ax.axvline(150.0, color=erc.PALETTE["gray"], ls="--", lw=1.2, label="Rebar gate ($x = 150$ mm)")
ax.set_xlabel("L-box horizontal coordinate $x$ [mm]")
ax.set_ylabel("Concrete depth $h(x)$ [mm]")
ax.set_title("L-Box Rebar Gate Profiles")
ax.legend(loc="upper right", fontsize=7.4)
erc.panel_label(ax, "(b)")

# Panel (c): Passing ratio PA = H2/H1 map across yield stress tau_0
ax = axes[2]
tau_lbox = np.linspace(25.0, 180.0, 12)
for nb, col, mk in zip((0, 2, 3), [erc.PALETTE["navy"], erc.PALETTE["green"], erc.PALETTE["vermilion"]], ["o", "s", "^"]):
    pa_curve = [erc.simulate_lbox_rebar_passing_pde(float(tv), 35.0, n_rebars=nb, nx=84, t_end_s=8.0)["passing_ratio_h2_h1"] for tv in tau_lbox]
    ax.plot(tau_lbox, pa_curve, f"-{mk}", color=col, ms=4.5, label=f"$N_b = {nb}$ rebars")
ax.axhline(0.80, color="black", ls=":", lw=1.3, label="EFNARC passing limit ($0.80$)")
ax.set_xlabel("Yield stress $\\tau_0$ [Pa]")
ax.set_ylabel("L-box passing ratio $H_2 / H_1$ [-]")
ax.set_title("Passing Ability vs Yield Stress")
ax.legend(loc="lower left", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 9
- **Panel (a) (Quasi-steady V-funnel integration):** Shear thickening ($n = 1.25$) strongly inflates V-funnel emptying time relative to Bingham ($n = 1.00$) because narrow-neck shear rates ($\dot{\gamma} \sim 20\text{–}60\,\text{s}^{-1}$) amplify local apparent viscosity $K\dot{\gamma}^{n-1}$.
- **Panel (b) (1D porous-obstruction proxy L-box PDE):** Shows the standing head drop $\Delta h$ localized across the rebar gate at $x = 150\,\text{mm}$ as bar count rises from $0$ to $4$ under the 1D localized porous-obstruction yield-threshold drag proxy.
- **Panel (c) (Design envelope):** Maps the critical yield stress above which 2-bar and 3-bar L-box passing ratios fall below the EFNARC `0.80` specification.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why can two SCC mixtures have the exact same slump-flow diameter ($SF = 740\,\text{mm}$), yet V-funnel times differing by a factor of two (e.g., `SCC204` $T_V \approx 15\,\text{s}$ vs `SCC232` $T_V = 27.4\,\text{s}$ in Heirman et al., 2009)?
>
> *Answer:* Final slump-flow diameter depends only on low-rate yield stress $\tau_0$, whereas V-funnel discharge depends strongly on high-rate viscous dissipation ($K$ and $n$): `SCC232` (fly ash, high paste volume) has more than twice the consistency $K = 55.6\,\text{Pa}\cdot\text{s}^{1.32}$ of `SCC204` ($K = 23.3\,\text{Pa}\cdot\text{s}^{1.39}$).

> **Self-Check Question 2:** Beyond continuum yield drag, what discrete particulate mechanism causes sudden L-box blocking when $s_{\text{clear}} < 3 D_{\max}$?
>
> *Answer:* Granular arch jamming of coarse aggregates across adjacent bars, which continuum single-fluid porous drag does not capture unless paired with a discrete particle-bridging criterion or DEM/two-phase volume-fraction tracking.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Complete-Emptying Yield Arching Threshold in the V-Funnel Chute):** Because hydraulic radius $r_{\text{hyd}}(z)$ is smallest inside the lower rectangular chute ($z \le H_{\text{chute}}$, $r_{\text{hyd,neck}} = W_{\text{neck}} B / (W_{\text{neck}} + B)$), derive the exact complete-emptying threshold $\tau_{0,\text{neck}} = \frac{1}{2}\rho g r_{\text{hyd,neck}}$ and verify that `simulate_vfunnel_efflux` empties completely at $0.95\,\tau_{0,\text{neck}}$ and blocks by yield arching at $1.05\,\tau_{0,\text{neck}}$.
2. **Exercise 2 `[Core]` (Grid-Independence of Distributed Rebar-Screen Head Drop):** Run `simulate_lbox_rebar_passing_pde` (`n_rebars=3`, `rebar_diam_m=0.012`) at `nx` $\in \{70, 140\}$ and verify that final passing ratio $H_2 / H_1$ agrees within `4%`.
3. **Exercise 3 `[Advanced]` (Joint Two-Test Identification of $(\tau_0, \mu_p)$ from $(SF, T_V)$):** Given synthetic target observables $SF = 720\,\text{mm}$ and $T_V = 11.5\,\text{s}$ ($\rho = 2360\,\text{kg/m}^3$), recover $\tau_0$ analytically from Roussel–Coussot spread and invert $T_V(\mu_p)$ via `brentq` to recover $\mu_p$ to `< 1e-4`.
"""),
    ]

    sol_cells = [
        md_cell(
            r"""
# Chapter 09 · Worked Solutions — V-Funnel Efflux and Rebar-Obstructed L-Box Flow

Self-verifying worked derivations and computational solutions for Exercises 1–3 of Chapter 09.
"""
        ),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(
            r"""
### Exercise 1 — Mathematical Strategy & Derivation

Inside the uniform rectangular lower chute ($0 \le z \le H_{\text{chute}} = 0.15\,\text{m}$), cross-sectional width is constant at $W_{\text{neck}} = 0.065\,\text{m}$ with thickness $B = 0.075\,\text{m}$, giving minimum equivalent circular hydraulic radius $r_{\text{hyd,neck}} = W_{\text{neck}} B / (W_{\text{neck}} + B)$. Once the descending free surface enters the chute ($H \le H_{\text{chute}}$), driving hydrostatic head $\rho g H$ competes against minimum yield-wall resistance $\int_0^H (2\tau_0 / r_{\text{hyd,neck}})\,dz = (2\tau_0 / r_{\text{hyd,neck}}) H$. Canceling $H$ yields the exact complete-emptying arching threshold $\tau_{0,\text{neck}} = \frac{1}{2}\rho g r_{\text{hyd,neck}}$.
"""
        ),
        code_cell(
            r"""vf = erc.VFunnelGeometry()
rho, g = 2350.0, 9.81
rh_neck = (vf.neck_width_m * vf.thickness_m) / (vf.neck_width_m + vf.thickness_m)
tau_neck_exact = 0.5 * rho * g * rh_neck
assert not bool(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(0.95 * tau_neck_exact, 20.0), rho, vf)["blocked"])
assert bool(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(1.05 * tau_neck_exact, 20.0), rho, vf)["blocked"])
print(f"Ex 1 verified: V-funnel complete-emptying yield threshold tau_0,neck = {tau_neck_exact:.2f} Pa")
"""
        ),
        md_cell(
            r"""
### Exercise 2 — Mathematical Strategy & Derivation

If rebar-screen resistance were injected on a single cell face without scaling by $\Delta x$, doubling grid resolution $N_x$ would halve the physical width of the obstacle and alter the integrated pressure jump across the gate. Because `simulate_lbox_rebar_passing_pde` normalizes the localized porous yield body force $f_{y,\text{bar}} = \Delta P_{y,\text{bar}} / w_{\text{eff}}$ over the discrete active screen width $w_{\text{eff}} = \sum_{\text{gate}} \Delta x \approx 4 d_b$, the line integral $\int f_{y,\text{bar}}\,dx = \Delta P_{y,\text{bar}}$ is preserved independent of $\Delta x$, keeping $PA = H_2 / H_1$ consistent across `nx = 70` and `nx = 140`.
"""
        ),
        code_cell(
            r"""pa_70 = float(erc.simulate_lbox_rebar_passing_pde(85.0, 30.0, n_rebars=3, nx=70, t_end_s=8.0)["passing_ratio_h2_h1"])
pa_140 = float(erc.simulate_lbox_rebar_passing_pde(85.0, 30.0, n_rebars=3, nx=140, t_end_s=8.0)["passing_ratio_h2_h1"])
print(f"Ex 2 L-box PA: nx=70 -> {pa_70:.4f} vs nx=140 -> {pa_140:.4f}")
assert abs(pa_140 - pa_70) / pa_140 < 0.04
"""
        ),
        md_cell(
            r"""
### Exercise 3 — Mathematical Strategy & Derivation

Pairing an unconfined arrest measurement ($SF = 2 R_\infty$) with a high-shear confined efflux measurement ($T_V$) triangularizes the two-parameter Bingham inverse problem $(\tau_0, \mu_p)$: static spread $SF$ depends exclusively on $\tau_0$ through Roussel and Coussot's $R_\infty^{-5}$ law, decoupling $\tau_0$ completely from $\mu_p$. With $\tau_0$ identified analytically, V-funnel efflux time $T_V(\mu_p; \tau_0)$ is a strictly monotonically increasing function of $\mu_p$, guaranteeing unique 1D root recovery via Brent's method (`brentq`).
"""
        ),
        code_cell(
            r"""from scipy.optimize import brentq

vol_abr = erc.SlumpConeGeometry.abrams_cone().volume_m3
tau_true, mu_true = 34.0, 48.0
sf_obs = 2.0 * erc.roussel_coussot_arrest_radius(tau_true, vol_abr, 2360.0)
tv_obs = float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(tau_true, mu_true), 2360.0)["efflux_time_s"])

tau_rec = erc.roussel_coussot_spread_yield_stress(sf_obs, vol_abr, 2360.0)
mu_rec = float(
    brentq(
        lambda m: float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(tau_rec, m), 2360.0)["efflux_time_s"]) - tv_obs,
        5.0,
        150.0,
        rtol=1e-6,
    )
)
print(f"Ex 3 joint (SF, T_V) recovery: tau_0={tau_rec:.3f} Pa (true {tau_true}), mu_p={mu_rec:.3f} Pa.s (true {mu_true})")
assert np.isclose(tau_rec, tau_true, rtol=1e-10)
assert np.isclose(mu_rec, mu_true, rtol=1e-5)
"""
        ),
    ]
    return decorate_chapter_and_solution("ch09_vfunnel_marsh_cone_and_lbox", "sol09-vfunnel-lbox", ch_cells, sol_cells)


# ============================================================================
# Chapter 10 + Solution 10
# ============================================================================

def build_ch10() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 10 · Squeeze-Flow Plastometry and Torsional Parallel-Plate (BTRHEOM) Rheometry

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part II, §10.1–10.4)<br>
**Prerequisites:** Chapters 01, 03, and 07, lubrication slit integration by parts, biaxial extensional kinematics<br>
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Press down with a flat burger press on a ball of stiff modeling clay or pizza dough:
- If the press and counter are **oiled (`perfect slip`)**, the puck flattens uniformly like an accordion without sticking, requiring a modest pressure of only $\sqrt{3}\tau_0 \approx 1.73\,\tau_0$.
- If the press and counter are **sandpaper-rough (`no-slip`)**, the clay stuck to the top and bottom plates cannot slide easily; squeezing the gap $h$ thinner and thinner forces the interior clay to squirt radially through a narrowing slot, driving the required pressing force skyrocketing as $(R / h)$ (plastic regime) or $(R / h)^3$ (viscous Stefan regime). That rough-plate squeeze multiplication is why pressing a $25\,\text{mm}$-wide 3D-printed concrete bead onto a $10\,\text{mm}$ layer below can accidentally squash and buckle the wall beneath the nozzle.

### Plate-Based Rheometry & Plastometry
Stiff 3D-printable mortars ($\tau_0 = 500\text{–}2500\,\text{Pa}$) neither spread into shallow pancakes nor drain through V-funnels, and often fracture or cavitate around rotating vanes. Two plate-based characterization geometries bridge fluid concrete rheometry and stiff 3DCP paste plastometry:
1. **Torsional parallel-plate rheometry (`BTRHEOM`, Hu, de Larrard et al., 1996):** Shearing concrete between horizontal disks of gap $H$ creates a known linear radial shear-rate profile $\dot{\gamma}(r) = \Omega r / H$ that admits an exact closed-form torque formula for the entire 4-parameter yield-stress model.
2. **Compressive squeeze-flow plastometry** (Roussel, Lanos & Toutlemonde, 2006): Compressing a cylindrical disk of radius $R$ and thickness $h \ll R$ at speed $V = -\dot{h}$ probes pure biaxial extension under lubricated plates and intense radial shear lubrication under rough no-slip plates — directly replicating the vertical squeeze load exerted by a 3DCP printhead onto freshly deposited concrete layers (Chapter 17).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the closed-form 4-parameter `BTRHEOM` torque equation and the planar-slit Tozzi–Hartt radial pressure-gradient operator for no-slip squeeze flow.
- **Algorithmic:** Implement 32-point radial Gauss–Legendre `BTRHEOM` torque quadrature and invert local slit flux $q_r(G(r)) = \frac{1}{2} V r$ across radial stations to evaluate normal squeeze force $F_N = \pi\int_0^R r^2 G(r)\,dr$.
- **Verification:** Confirm machine-precision agreement (`< 1e-13`) and exact odd signed parity between closed-form and quadrature `BTRHEOM` torques, and verify exact reduction of the general no-slip squeeze solver to Stefan (1874) Newtonian, Scott (1931) power-law, and Covey–Stanmore static plastic limits (Tier 1).
"""),
        code_cell(BOOTSTRAP_HEADER),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Closed-Form Torsional Parallel-Plate (`BTRHEOM`) Torque
For coaxial disks ($R_1 \le r \le R_2$, gap $H$, relative angular speed $\Omega = 2\pi N$), $\dot{\gamma}(r) = \Omega r / H$ varies linearly with $r$. Integrating $T(\Omega) = 2\pi\int_{R_1}^{R_2} r^2 \tau(\Omega r / H)\,dr$ for $\tau(\dot{\gamma}) = \operatorname{sign}(\dot{\gamma})(\tau_0 + \mu_p|\dot{\gamma}| + K|\dot{\gamma}|^n)$ at $\Omega \ne 0$ (and $T(0) = 0$) yields

$$T(\Omega) = \operatorname{sign}(\Omega)\,2\pi\left[\frac{\tau_0}{3}\left(R_2^3 - R_1^3\right) + \frac{\mu_p|\Omega|}{4 H}\left(R_2^4 - R_1^4\right) + \frac{K}{n + 3}\left(\frac{|\Omega|}{H}\right)^n\left(R_2^{n+3} - R_1^{n+3}\right)\right].$$

### 2.2 No-Slip vs Perfect-Slip Axisymmetric Squeeze Flow

#### Advanced Deep Dive — Planar-Slit Integration by Parts for General No-Slip Squeeze Force
*(Note for Track A beginners: you may skim the slit integration-by-parts formula $q_r(G)$ below on first reading and compare the two physical bounds in Figure 10b: $\sqrt{3}\tau_0$ for oiled plates vs $\frac{2}{3}(R/h)\tau_0$ for rough plates.)*

Between frictionless plates (`perfect slip`), uniform biaxial extension ($\dot{\gamma}_{\text{eq}} = \sqrt{3} V / h$) produces $F_{\text{slip}} = \pi R^2 \sqrt{3}\,\tau(\sqrt{3} V / h)$. Between rough `no-slip` plates at $h \ll R$, incompressibility requires radial slit flux $q_r(r) = \frac{1}{2} V r$, while integration by parts across the symmetric half-gap $[0, h/2]$ with $G(r) = -dp/dr$ gives

$$q_r(G) = \frac{1}{G^2}\left[\tau_w^2\dot{\gamma}_w - \int_0^{\dot{\gamma}_w} f(\dot{\gamma})^2\,d\dot{\gamma}\right], \quad \tau_w = \frac{G h}{2}, \qquad F_N = 2\pi\int_0^R p(r) r\,dr = \pi\int_0^R r^2 G(r)\,dr.$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $R_1, R_2, H$ | `BTRHEOM` inner/outer radii and plate separation | $\text{m}$ |
| $R, h, V = -\dot{h}$ | Squeeze-disk radius, instantaneous gap, and compression speed | $\text{m}, \text{m}, \text{m}\cdot\text{s}^{-1}$ |
| $F_N, P_{\text{mean}} = F_N/(\pi R^2)$ | Normal squeeze force and mean platen stress | $\text{N}, \text{Pa}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Below we implement 32-point Gauss–Legendre radial integration of the `BTRHEOM` parallel-plate torque integral $T(\Omega) = 2\pi\int_{R_1}^{R_2} r^2 \tau(\Omega r / H)\,dr$ from scratch in pure NumPy across signed rotational speeds $N \in \{-1.2, -0.4, 0.0, +0.4, +1.2\}\,\text{rps}$, verifying machine-precision agreement and exact odd parity against `erc.btrheom_torque_closed_form`. For squeeze flow, applying the integration-by-parts identity $2\pi\int_0^R p(r) r\,dr = \pi\int_0^R r^2 (-dp/dr)\,dr$ (with $p(R) = 0$) evaluates $F_N$ directly from $G(r) = -dp/dr$ at 32 radial Gauss–Legendre nodes without nested pressure integration.

> **Numerical Watch-Outs:** In planar-slit Tozzi–Hartt integration across full thickness $h$ ($z \in [-h/2, +h/2]$), the prefactor is $1/G^2$ (not $2/G^2$): the factor of $2$ from integrating both upper and lower half-slits cancels the factor of $1/2$ from $\int \tau\,d\tau = \frac{1}{2}\tau^2$. Always verify slit operators against Stefan's exact Newtonian formula $F = \frac{3\pi\mu R^4 V}{2 h^3}$.
"""),
        code_cell(r"""geom_bt = erc.ParallelPlateGeometry(r_outer_m=0.120, r_inner_m=0.020, gap_h_m=0.100)
fl_4p = erc.UnifiedYieldStressFluid(tau_0=85.0, mu_p=22.0, k_cons=11.0, n_idx=1.38)
xi_bt, wi_bt = np.polynomial.legendre.leggauss(32)


def btrheom_torque_scratch(speed_rps: float) -> float:
    if speed_rps == 0.0:
        return 0.0
    omega = 2.0 * np.pi * speed_rps
    r1, r2, h_gap = geom_bt.r_inner_m, geom_bt.r_outer_m, geom_bt.gap_h_m
    r_q = 0.5 * (r2 - r1) * (xi_bt + 1.0) + r1
    w_q = 0.5 * (r2 - r1) * wi_bt
    gdot = omega * r_q / h_gap
    tau_r = np.sign(gdot) * (fl_4p.tau_0 + fl_4p.mu_p * np.abs(gdot) + fl_4p.k_cons * (np.abs(gdot) ** fl_4p.n_idx))
    return float(2.0 * np.pi * np.sum(w_q * (r_q**2) * tau_r))


speeds_probe = np.array([-1.2, -0.4, 0.0, 0.4, 1.2])
t_scratch = np.array([btrheom_torque_scratch(float(sv)) for sv in speeds_probe])
t_pkg = np.array([erc.btrheom_torque_closed_form(fl_4p, geom_bt, float(sv)) for sv in speeds_probe])
print(f"32-pt scratch vs erc.btrheom_torque_closed_form max |dT| = {np.max(np.abs(t_scratch - t_pkg)):.2e} N.m")
assert np.allclose(t_scratch, t_pkg, rtol=1e-13, atol=1e-15)
assert np.allclose(t_scratch + t_scratch[::-1], 0.0, atol=1e-15)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify our no-slip squeeze solver against Stefan (1874)'s Newtonian formula and Scott (1931)'s power-law analytical solution across $n \in \{0.55, 1.00, 1.45\}$, contrast no-slip lubrication ($P_{\text{mean}} \propto R / h$) against perfect-slip biaxial extension ($P_{\text{mean}} = \sqrt{3}\tau_0$ as $V \to 0$) on Spangenberg et al. (2021)'s 3DCP mortar ($\tau_0 = 630\,\text{Pa}, \mu_p = 7.5\,\text{Pa}\cdot\text{s}$), and perform Tier 2 synthetic `BTRHEOM` parameter inversion.
"""),
        code_cell(r"""r_d, h_g, v_s = 0.050, 0.008, 0.002
err_stefan = abs(
    erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.newtonian(40.0), r_d, h_g, v_s)
    - erc.stefan_newtonian_squeeze_force(40.0, r_d, h_g, v_s)
)
err_scott = abs(
    erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 25.0, 0.65), r_d, h_g, v_s)
    - erc.scott_powerlaw_squeeze_force(25.0, 0.65, r_d, h_g, v_s)
)
print(f"Squeeze Tier 1 checks: Stefan err = {err_stefan:.2e} N | Scott (n=0.65) err = {err_scott:.2e} N")
assert err_stefan < 1e-11 and err_scott < 1e-9

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Tier 1 Scott (1931) power-law squeeze verification across n & gap h
ax = axes[0]
h_sweep = np.linspace(0.004, 0.018, 28)
for n_pl, col, mk in zip((0.55, 1.00, 1.45), [erc.PALETTE["green"], erc.PALETTE["navy"], erc.PALETTE["vermilion"]], ["^", "o", "s"]):
    fl_p = erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 25.0, n_pl)
    f_an = [erc.scott_powerlaw_squeeze_force(25.0, n_pl, 0.050, float(hv), 0.002) for hv in h_sweep]
    f_nu = [erc.squeeze_force_noslip_lubrication(fl_p, 0.050, float(hv), 0.002) for hv in h_sweep[::4]]
    ax.semilogy(h_sweep * 1e3, f_an, color=col, label=f"Scott analytical ($n={n_pl:.2f}$)")
    ax.semilogy(h_sweep[::4] * 1e3, f_nu, mk, color=col, mfc="white", mew=1.4)
ax.plot([], [], "o", color=erc.PALETTE["gray"], mfc="white", mew=1.4, label="Slit quadrature samples")
ax.set_xlabel("Gap thickness $h$ [mm]")
ax.set_ylabel("Normal squeeze force $F_N$ [N]")
ax.set_title("Tier 1: Scott Power-Law Squeeze Check")
ax.legend(loc="upper right", fontsize=7.3)
erc.panel_label(ax, "(a)")

# Panel (b): 3DCP mortar squeeze stress P_mean / tau_0 vs aspect ratio R / h (No-slip vs Perfect-slip)
ax = axes[1]
fl_3dcp = erc.UnifiedYieldStressFluid.bingham(630.0, 7.5)
r_p = 0.050
h_3dcp = np.linspace(0.005, 0.040, 32)
aspect = r_p / h_3dcp
area_p = np.pi * (r_p**2)
p_noslip_slow = [erc.squeeze_force_noslip_lubrication(fl_3dcp, r_p, float(hv), 1e-4) / (area_p * 630.0) for hv in h_3dcp]
p_noslip_fast = [erc.squeeze_force_noslip_lubrication(fl_3dcp, r_p, float(hv), 0.015) / (area_p * 630.0) for hv in h_3dcp]
p_slip_fast = [erc.squeeze_force_perfect_slip(fl_3dcp, r_p, float(hv), 0.015) / (area_p * 630.0) for hv in h_3dcp]
ax.plot(aspect, (2.0 / 3.0) * aspect, "k:", label="Covey-Stanmore plastic asymptote $\\frac{2}{3}R/h$")
ax.plot(aspect, p_noslip_slow, color=erc.PALETTE["navy"], label="No-slip ($V = 0.1$ mm/s)")
ax.plot(aspect, p_noslip_fast, color=erc.PALETTE["vermilion"], label="No-slip ($V = 15$ mm/s)")
ax.plot(aspect, p_slip_fast, "--", color=erc.PALETTE["green"], label="Perfect-slip ($V = 15$ mm/s)")
ax.set_xlabel("Disk aspect ratio $R / h$ [-]")
ax.set_ylabel("Normalized squeeze stress $P_{\\mathrm{mean}} / \\tau_0$ [-]")
ax.set_title("No-Slip vs Slip 3DCP Squeeze Stress")
ax.legend(loc="upper left", fontsize=7.4)
erc.panel_label(ax, "(b)")

# Panel (c): BTRHEOM torque curves & Tier 2 synthetic HB parameter recovery
ax = axes[2]
n_bt = np.linspace(0.08, 1.10, 12)
fl_bt_true = erc.UnifiedYieldStressFluid.herschel_bulkley(110.0, 32.0, 1.32)
t_bt = np.array([erc.btrheom_torque_closed_form(fl_bt_true, geom_bt, float(s)) for s in n_bt])
fit_bt = erc.fit_btrheom_rheology(geom_bt, n_bt, t_bt, model="hb")
assert fit_bt["rmse_torque_nm"] < 1e-10
n_dense = np.concatenate([[0.0, 1e-4], np.linspace(0.02, 1.18, 200)])
ax.plot(
    n_dense,
    [erc.btrheom_torque_closed_form(fit_bt["fluid"], geom_bt, float(s)) for s in n_dense],
    color=erc.PALETTE["navy"],
    label="Inverted BTRHEOM curve",
)
ax.plot(n_bt, t_bt, "o", color=erc.PALETTE["vermilion"], mfc="white", mew=1.5, label="Synthetic BTRHEOM torque data")
ax.set_xlabel("Rotational speed $N$ [rps]")
ax.set_ylabel("Torsional torque $T$ [N$\\cdot$m]")
ax.set_title("Tier 2: BTRHEOM Synthetic Inversion")
ax.legend(loc="upper left", fontsize=7.5)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 10
- **Panel (a) (Tier 1 Scott power-law verification):** Open white markers from our general slit Tozzi–Hartt quadrature solver coincide with Scott (1931)'s exact analytical power-law lines across two orders of magnitude in force ($F_N \propto h^{-(2n+1)}$).
- **Panel (b) (3DCP plastometry physics):** Under frictionless slip, mean platen pressure stays near $\sqrt{3}\tau_0 \approx 1.73\tau_0$, whereas under rough no-slip confinement $P_{\text{mean}} / \tau_0$ climbs linearly with $\frac{2}{3} R / h$ — explaining why squeezing a $25\,\text{mm}$ 3DCP nozzle filament onto a rough underlying concrete layer generates vertical outlet stresses $P + E_{zz} \approx 1.6\text{–}1.9\,\tau_0$ capable of re-yielding the layer below (Spangenberg et al., 2021, Figs. 5–6).
- **Panel (c) (Tier 1 + Tier 2 `BTRHEOM` verification):** Shows the vertical static-to-dynamic yield-torque intercept at $N = 0^+$ followed by smooth Herschel–Bulkley torque growth without partial-plug kinks because $\tau(\dot{\gamma}) > \tau_0$ holds everywhere for $r > 0$ whenever $\Omega > 0$.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why is `BTRHEOM` completely free of the partial-plug radial yield boundary $R_{\text{plug}}$ that complicates wide-gap coaxial-cylinder Couette viscometry (Chapters 03–04)?
>
> *Answer:* In coaxial-cylinder Couette flow, torque equilibrium imposes $\tau(r) \propto r^{-2}$ first and lets the fluid choose $\dot{\gamma}(r) = 0$ where $\tau(r) \le \tau_0$; in torsional parallel-plate flow, rigid-plate kinematics imposes $\dot{\gamma}(r) = \Omega r / H > 0$ across every radius $r \in [R_1, R_2]$ whenever $\Omega > 0$, shearing the entire gap simultaneously.

> **Self-Check Question 2:** During a constant-volume squeeze test ($V_{\text{vol}} = \pi R(t)^2 h(t) = \text{const}$) as opposed to a constant-radius over-filled plate test ($R = \text{const}$), how does Newtonian Stefan force scale with $h$?
>
> *Answer:* Substituting $R(t)^4 = (V_{\text{vol}} / (\pi h))^2$ into $F = \frac{3\pi\mu R^4 V}{2 h^3}$ changes the gap scaling from $h^{-3}$ (constant radius) to $F = \frac{3\mu V_{\text{vol}}^2 V}{2\pi h^5} \propto h^{-5}$ (constant volume).

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Core]` (Constant-Volume vs Constant-Radius Squeeze Scaling):** For a Newtonian paste ($\mu = 30\,\text{Pa}\cdot\text{s}, V_{\text{vol}} = 20\,\text{cm}^3, V = 1\,\text{mm/s}$), verify numerically across $h \in \{10, 5\}\,\text{mm}$ ($R(h) = \sqrt{V_{\text{vol}}/(\pi h)}$) that `squeeze_force_noslip_lubrication` increases by an exact factor of $2^5 = 32$.
2. **Exercise 2 `[Warm-Up]` (Solid-Disk vs Hollow-Annulus `BTRHEOM` Yield Sensitivity):** Show that removing the central core $r \in [0, R_1]$ with $R_1 / R_2 = 0.20$ reduces `BTRHEOM` zero-speed yield torque by only $0.20^3 = 0.8\%$ while eliminating near-axis stagnant aggregate jamming.
3. **Exercise 3 `[Advanced]` (Joint Identification of $(\tau_0, \mu_p)$ from Dual-Speed Squeeze Plastometry):** From two no-slip squeeze force measurements at $h = 8\,\text{mm}, R = 50\,\text{mm}$ under $V_1 = 0.2\,\text{mm/s}$ and $V_2 = 5.0\,\text{mm/s}$, invert `squeeze_force_noslip_lubrication` via nonlinear least squares to recover $(\tau_0, \mu_p)$ of a Bingham mortar to `< 1e-6`.
"""),
    ]

    sol_cells = [
        md_cell(
            r"""
# Chapter 10 · Worked Solutions — Squeeze-Flow Plastometry and BTRHEOM Rheometry

Self-verifying worked derivations and computational solutions for Exercises 1–3 of Chapter 10.
"""
        ),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(
            r"""
### Exercise 1 — Mathematical Strategy & Derivation

In an over-filled constant-radius squeeze test ($R = \text{const}$), Stefan's Newtonian lubrication force $F_N = \frac{3\pi\mu R^4 V}{2 h^3}$ scales as $h^{-3}$. In a constant-volume sample squeeze test where the disk spreads freely without edge confinement, volume conservation $\pi R(h)^2 h = V_{\text{vol}}$ implies $R(h)^2 = V_{\text{vol}} / (\pi h)$, so $R(h)^4 = V_{\text{vol}}^2 / (\pi^2 h^2)$. Substituting $R(h)^4$ into Stefan's law gives $F_N(h) = \frac{3\mu V_{\text{vol}}^2 V}{2\pi h^5} \propto h^{-5}$; halving gap $h$ from $10\,\text{mm}$ to $5\,\text{mm}$ therefore amplifies normal force by $2^5 = 32$.
"""
        ),
        code_cell(
            r"""fl_n = erc.UnifiedYieldStressFluid.newtonian(30.0)
v_vol = 20e-6
f_10 = erc.squeeze_force_noslip_lubrication(fl_n, float(np.sqrt(v_vol / (np.pi * 0.010))), 0.010, 0.001)
f_05 = erc.squeeze_force_noslip_lubrication(fl_n, float(np.sqrt(v_vol / (np.pi * 0.005))), 0.005, 0.001)
print(f"Ex 1 constant-volume force ratio F(5mm)/F(10mm) = {f_05 / f_10:.8f} vs exact 32.0")
assert np.isclose(f_05 / f_10, 32.0, rtol=1e-11)
"""
        ),
        md_cell(
            r"""
### Exercise 2 — Mathematical Strategy & Derivation

In torsional parallel-plate rheometry, differential area $2\pi r\,dr$ multiplied by lever arm $r$ weights local shear stress by $r^2$, giving zero-speed yield torque $T_y = 2\pi\int_{R_1}^{R_2} r^2 \tau_0\,dr = \frac{2\pi}{3}\tau_0 (R_2^3 - R_1^3)$. Relative to a solid disk ($R_1 = 0$), excising a central hub of radius ratio $\kappa = R_1 / R_2 = 0.20$ removes only a fraction $\kappa^3 = 0.20^3 = 0.008$ ($0.8\%$) of the yield torque (and an even smaller fraction $\kappa^4 = 0.16\%$ of the linear viscous torque), while preventing coarse aggregates from jamming in the near-zero-strain-rate zone around $r = 0$.
"""
        ),
        code_cell(
            r"""fl_y = erc.UnifiedYieldStressFluid.bingham(100.0, 0.0)
t_solid = erc.btrheom_torque_closed_form(fl_y, erc.ParallelPlateGeometry(0.120, 0.0, 0.100), 1e-6)
t_hollow = erc.btrheom_torque_closed_form(fl_y, erc.ParallelPlateGeometry(0.120, 0.024, 0.100), 1e-6)
loss_pct = (1.0 - t_hollow / t_solid) * 100.0
print(f"Ex 2 central-core torque reduction = {loss_pct:.4f}% vs exact 0.8000%")
assert np.isclose(loss_pct, 0.8, rtol=1e-12)
"""
        ),
        md_cell(
            r"""
### Exercise 3 — Mathematical Strategy & Derivation

At fixed aspect ratio $R / h = 50 / 8 = 6.25$ under rough no-slip plates, slow compression ($V_1 = 0.2\,\text{mm/s}$, Bingham number $Bn_1 = \tau_0 h / (\mu_p V_1) \gg 1$) operates near the Covey–Stanmore plastic asymptote $F_N \approx \frac{2\pi}{3}\tau_0 R^3 / h$, whereas fast compression ($V_2 = 5.0\,\text{mm/s}$, $25\times$ higher shear rate) activates a large Stefan viscous contribution $\propto \mu_p R^4 V_2 / h^3$. Because the Jacobian $\partial(F_1, F_2)/\partial(\tau_0, \mu_p)$ is well-conditioned across a 25-fold speed ratio, bounded nonlinear least squares (`scipy.optimize.least_squares`) recovers $(\tau_0, \mu_p)$ to seven significant digits.
"""
        ),
        code_cell(
            r"""from scipy.optimize import least_squares

fl_true = erc.UnifiedYieldStressFluid.bingham(420.0, 14.0)
speeds_sq = (0.0002, 0.0050)
f_obs = np.array([erc.squeeze_force_noslip_lubrication(fl_true, 0.050, 0.008, v_i) for v_i in speeds_sq])
res = least_squares(
    lambda p: np.array(
        [erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.bingham(p[0], p[1]), 0.050, 0.008, v_i) for v_i in speeds_sq]
    )
    - f_obs,
    x0=[200.0, 5.0],
    bounds=([0.0, 1e-4], [1e5, 1e4]),
    ftol=1e-12,
    xtol=1e-12,
)
print(f"Ex 3 squeeze recovery: tau_0={res.x[0]:.4f} Pa (true 420.0), mu_p={res.x[1]:.4f} Pa.s (true 14.0)")
assert np.allclose(res.x, [420.0, 14.0], rtol=1e-7)
"""
        ),
    ]
    return decorate_chapter_and_solution("ch10_squeeze_plastometry_and_btrheom", "sol10-squeeze-btrheom", ch_cells, sol_cells)


PART2_SPECS = [
    ("ch06_tall_cone_slump_mechanics", build_ch06, "ch06_tall_cone_slump.png"),
    ("ch07_slump_flow_spreading_and_t500", build_ch07, "ch07_slump_flow_and_t500.png"),
    ("ch08_lcpc_channel_and_formwork_pressure", build_ch08, "ch08_lcpc_and_formwork.png"),
    ("ch09_vfunnel_marsh_cone_and_lbox", build_ch09, "ch09_vfunnel_and_lbox.png"),
    ("ch10_squeeze_plastometry_and_btrheom", build_ch10, "ch10_squeeze_and_btrheom.png"),
]


def main() -> None:
    for stem, builder, fig_name in PART2_SPECS:
        ch_cells, sol_cells = builder()
        execute_and_write_notebook(ch_cells, NOTEBOOKS_DIR / f"{stem}.ipynb", fig_export_name=fig_name)
        execute_and_write_notebook(sol_cells, solution_path_for_stem(stem), fig_export_name=None)


if __name__ == "__main__":
    main()
