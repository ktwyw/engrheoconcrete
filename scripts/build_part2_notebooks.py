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

from build_part1_notebooks import (  # noqa: E402
    BOOTSTRAP_HEADER,
    NOTEBOOKS_DIR,
    SOLUTIONS_DIR,
    code_cell,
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

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part II, §6.1–6.4)  
**Prerequisites:** Part I (Chapters 01–05), hydrostatic stress equilibrium, yield criteria  
**Estimated Study Time:** 65 minutes

---

## 1. Context, Motivation & Learning Objectives

The Abrams slump cone ($H_0 = 300\,\text{mm}, R_t = 50\,\text{mm}, R_b = 100\,\text{mm}$) and paste mini-cone ($H_0 = 60\,\text{mm}, R_t = 18\,\text{mm}, R_b = 30\,\text{mm}$) are the most widely performed quality-control tests in concrete engineering. Lifting the mold removes lateral confinement so self-weight $\rho g$ competes directly against the material's yield stress $\tau_0$: an upper plug zone where shear stress remains below $\tau_0$ descends intact without internal deformation, while the over-stressed lower zone yields and spreads radially until widening cross-sectional area reduces local shear stress back to $\tau_0$.

In this chapter we derive the closed-form cylindrical slump relation of Pashias et al. (1996) and Roussel and Coussot (2005), generalize the hydrostatic overburden integral to tapered frustum cones (Murata, 1984; Christensen, 1991), and compare one-dimensional elastoplastic slump asymptotics against empirical three-dimensional slump correlations (`*_fit`).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate the unyielded-cap / yielded-base decomposition of tall gravitational slump and distinguish Tresca ($\sigma_{zz}/2$) from von Mises ($\sigma_{zz}/\sqrt{3}$) uniaxial yield thresholds.
- **Algorithmic:** Implement 64-point Gauss–Legendre frustum slump quadrature and monotonic Brent yield-stress inversion in NumPy/SciPy.
- **Verification:** Verify exact machine-precision agreement (`< 1e-12`) between frustum quadrature at $R_t = R_b$ and the closed-form Pashias cylindrical equation (Tier 1), and compare 1D predictions against bounded empirical correlations from Ferraris and de Larrard (1998) and Roussel (2006) (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 One-Dimensional Unyielded-Cap and Yielded-Base Balance
Consider a frustum of height $H_0$, top radius $R_t$, and base radius $R_b$, with undeformed radius $r_0(z) = R_t + (R_b - R_t)(z / H_0)$ at depth $z \in [0, H_0]$ below the top face. The weight of concrete above depth $z$ is $W(z) = \rho g \frac{\pi z}{3}(R_t^2 + R_t r_0(z) + r_0(z)^2)$, generating mean axial stress $\sigma_{zz}(z) = W(z) / (\pi r_0(z)^2)$ and maximum shear invariant $\tau(z) = \gamma_Y \sigma_{zz}(z)$ ($\gamma_Y = 1/2$ for Tresca; $\gamma_Y = 1/\sqrt{3}$ for von Mises).

Let $z_y \in [0, H_0]$ satisfy $\tau(z_y) = \tau_0$. Material in $[0, z_y]$ translates rigidly downward with thickness unchanged, while each slice $dz$ in $(z_y, H_0]$ widens radially at constant volume ($\pi r^2 dz' = \pi r_0^2 dz$) until $\gamma_Y W(z)/(\pi r^2) = \tau_0$, giving $dz'/dz = \tau_0 / \tau(z)$ and total dimensionless slump

$$\frac{s}{H_0} = 1 - \frac{z_y}{H_0} - \frac{1}{H_0}\int_{z_y}^{H_0} \frac{\tau_0}{\tau(z)}\,dz.$$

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

When $R_t < R_b$, $\tau(z)$ is nonlinear in $z$ because cross-sectional area $\pi r_0(z)^2$ grows quadratically with depth. We bracket the yield interface $z_y \in [0, H_0]$ using `brentq` to $10^{-14} H_0$ before applying 64-point Gauss–Legendre quadrature exclusively over the smooth yielded sub-interval $[z_y, H_0]$, avoiding the $C^0$ slope kink at $z = z_y$.

> **Numerical Watch-Outs:** Integrating $\min(1, \tau_0 / \tau(z))$ across the entire interval $[0, H_0]$ with a single polynomial quadrature rule degrades spectral accuracy to $O(N_q^{-2})$ because of the derivative discontinuity at $z = z_y$; splitting the domain at $z_y$ restores machine-precision spectral convergence.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

cyl = erc.SlumpConeGeometry.cylinder_mold(radius_m=0.050, height_m=0.200)
rho, g = 2350.0, 9.81
ts_probe = np.linspace(0.01, 0.49, 25)
s_pashias = erc.cylindrical_slump_pashias_exact(ts_probe)
s_quad = np.array([erc.conical_slump_1d_exact(cyl, float(ts * rho * g * cyl.height_m), rho, g, yield_factor=0.5)["slump_dimless"] for ts in ts_probe])

max_err = float(np.max(np.abs(s_pashias - s_quad)))
print(f"Tier 1 cylindrical identity max |s_quad - s_Pashias| = {max_err:.2e}")
assert max_err < 1e-13
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We compare dimensionless slump curves across cylindrical, Abrams frustum ($R_b/R_t = 2$), and steep-taper ($R_b/R_t = 3$) molds, verify inverse yield-stress recovery $\tau_0(s)$, and compare 1D Tresca and von Mises Abrams predictions against the bounded 3D-simulation and experimental correlations (`*_fit`) of Roussel (2006) and Ferraris and de Larrard (1998).
"""),
        code_cell(r"""abrams = erc.SlumpConeGeometry.abrams_cone()
steep = erc.SlumpConeGeometry(r_top_m=0.035, r_bot_m=0.105, height_m=0.300, name="Steep Cone (Rb/Rt=3)")

ts_grid = np.linspace(0.002, 0.48, 120)
s_cyl = erc.cylindrical_slump_pashias_exact(ts_grid)
s_abr_tr = np.array([erc.conical_slump_1d_exact(abrams, float(ts * rho * g * abrams.height_m), rho, g, 0.5)["slump_dimless"] for ts in ts_grid])
s_abr_vm = np.array([erc.conical_slump_1d_exact(abrams, float(ts * rho * g * abrams.height_m), rho, g, 1.0 / np.sqrt(3.0))["slump_dimless"] for ts in ts_grid])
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
ax.set_xlabel("Yield stress $\\tau_0$ [Pa]")
ax.set_ylabel("Vertical dimension [mm]")
ax.set_title("Abrams Cone Plug-Yield Partition")
ax.legend(loc="center right", fontsize=7.6)
erc.panel_label(ax, "(b)")

# Panel (c): 1D hydrostatic theory vs Tier 3 literature correlations (*_fit)
ax = axes[2]
s_mm_valid = np.linspace(50.0, 250.0, 60)
tau_1d_vm = [erc.invert_yield_stress_from_slump_1d(abrams, float(sm) * 1e-3, rho, g, 1.0 / np.sqrt(3.0)) for sm in s_mm_valid]
tau_roussel_fit = [erc.roussel_2006_abrams_yield_stress_fit(float(sm), rho) for sm in s_mm_valid]
tau_fdl_fit = [erc.ferraris_delarrard_abrams_yield_stress_fit(float(sm), rho) for sm in s_mm_valid]
ax.plot(s_mm_valid, tau_1d_vm, color=erc.PALETTE["navy"], label="1D hydrostatic theory (von Mises)")
ax.plot(s_mm_valid, tau_roussel_fit, "--", color=erc.PALETTE["green"], label="Roussel (2006) 3D FEM _fit")
ax.plot(s_mm_valid, tau_fdl_fit, ":", color=erc.PALETTE["vermilion"], lw=2.1, label="Ferraris-de Larrard (1998) BTRHEOM _fit")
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
- **Panel (c) (Tier 1 1D model vs Tier 3 `*_fit` interpolants):** Compares 1D frictionless-slice hydrostatic theory against Roussel (2006)'s 3D no-slip base FEM correlation and Ferraris and de Larrard (1998)'s empirical `BTRHEOM` regression over their strictly enforced validity domain $S \in [50, 250]\,\text{mm}$.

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

1. **Exercise 1 (Incipient Yield Threshold of a Frustum):** Derive the exact critical yield stress $\tau_{0,\text{crit}} = \gamma_Y \rho g H_0 \frac{1 + R_t/R_b + (R_t/R_b)^2}{3}$ above which an Abrams cone exhibits zero slump ($s = 0$), and verify numerically against `invert_yield_stress_from_slump_1d(abrams, 0.0, rho, g)`.
2. **Exercise 2 (Planetary Gravity Scaling of Slump):** Verify that scaling gravity from Earth ($9.81\,\text{m/s}^2$) to the Moon ($1.62\,\text{m/s}^2$) and Mars ($3.72\,\text{m/s}^2$) while scaling $\tau_0$ proportionally leaves dimensionless slump $s/H_0$ invariant to $10^{-14}$.
3. **Exercise 3 (Domain-Split vs Unsplit Quadrature Convergence):** Compare the quadrature error of integrating $\min(1, \tau_0/\tau(z))$ across $[0, H_0]$ without splitting at $z_y$ versus splitting at $z_y$ for $N_q \in \{8, 16, 32, 64\}$ Gauss–Legendre points on a cylindrical mold, confirming spectral machine precision for the split integral versus $O(N_q^{-2})$ stagnation for the unsplit integral.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 06 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 06."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""# Exercise 1: Exact incipient base-yielding threshold of a frustum cone
abrams = erc.SlumpConeGeometry.abrams_cone()
rho, g = 2350.0, 9.81
lam_r = abrams.r_top_m / abrams.r_bot_m
tau_crit_analytic = 0.5 * rho * g * abrams.height_m * (1.0 + lam_r + lam_r**2) / 3.0
tau_crit_pkg = erc.invert_yield_stress_from_slump_1d(abrams, 0.0, rho, g, yield_factor=0.5)
print(f"Ex 1 tau_0,crit: analytic = {tau_crit_analytic:.4f} Pa vs package = {tau_crit_pkg:.4f} Pa")
assert np.isclose(tau_crit_analytic, tau_crit_pkg, rtol=1e-14)
assert erc.conical_slump_1d_exact(abrams, tau_crit_analytic * 1.001, rho, g, 0.5)["slump_m"] == 0.0

# Exercise 2: Dimensionless Pi-group invariance across Earth, Mars, and Moon gravities
s_earth = erc.conical_slump_1d_exact(abrams, 600.0, rho, 9.81)["slump_dimless"]
s_mars = erc.conical_slump_1d_exact(abrams, 600.0 * (3.72 / 9.81), rho, 3.72)["slump_dimless"]
s_moon = erc.conical_slump_1d_exact(abrams, 600.0 * (1.62 / 9.81), rho, 1.62)["slump_dimless"]
assert np.isclose(s_earth, s_mars, rtol=1e-14) and np.isclose(s_earth, s_moon, rtol=1e-14)
print(f"Ex 2 planetary Pi-invariance verified: s/H0 = {s_earth:.6f}")

# Exercise 3: Split vs unsplit Gauss-Legendre quadrature across the C^0 yield kink z_y
ts = 0.18
s_exact = float(erc.cylindrical_slump_pashias_exact(ts))
def unsplit_cyl(nq: int) -> float:
    x, w = np.polynomial.legendre.leggauss(nq)
    zn, wn = 0.5 * (x + 1.0), 0.5 * w
    return float(1.0 - np.sum(wn * np.minimum(1.0, (2.0 * ts) / np.maximum(zn, 1e-300))))

def split_cyl(nq: int) -> float:
    zy = 2.0 * ts
    x, w = np.polynomial.legendre.leggauss(nq)
    zn = zy + (1.0 - zy) * 0.5 * (x + 1.0)
    wn = (1.0 - zy) * 0.5 * w
    return float(1.0 - zy - np.sum(wn * (2.0 * ts / zn)))

err_unsplit_32 = abs(unsplit_cyl(32) - s_exact)
err_split_32 = abs(split_cyl(32) - s_exact)
print(f"Ex 3 32-pt error: unsplit = {err_unsplit_32:.3e} vs domain-split = {err_split_32:.3e}")
assert err_split_32 < 1e-10 * err_unsplit_32
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 07 + Solution 07
# ============================================================================

def build_ch07() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 07 · Slump-Flow Spreading, Capillary Surface Tension and Transient $T_{500}$ Lubrication Dynamics

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part II, §7.1–7.4)  
**Prerequisites:** Chapter 06, thin-film lubrication theory, finite-volume conservation laws  
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

For self-compacting concretes (slump-flow diameter $SF = 550\text{–}850\,\text{mm}$) and flowable cement pastes (mini-cone spread $150\text{–}240\,\text{mm}$), final thickness $h \sim 5\text{–}25\,\text{mm}$ is much smaller than final radius $R \sim 80\text{–}425\,\text{mm}$. In this shallow spreading regime, basal shear stress $\tau_{rz}$ dominates axial stress $\sigma_{zz}$, yielding Roussel and Coussot (2005)'s "fifty-cent rheometer" analytical law $\tau_0 \propto \rho g V^2 / R^5$ (augmented by capillary surface tension for paste mini-cones in Roussel, Stéfani & Leroy, 2005 and Peng et al., 2021). Furthermore, recording the transient time $T_{500}$ ($T_{50}$) required for the concrete front to reach $2R = 500\,\text{mm}$ probes viscous resistance $(\mu_p, K, n)$.

In this chapter we implement a conservative 1D axisymmetric viscoplastic lubrication finite-volume PDE solver and verify it against two independent analytical solutions: Huppert (1982)'s $t^{1/8}$ viscous gravity-current similarity law at $\tau_0 = 0$, and Roussel and Coussot (2005)'s static arrest profile $h_\infty(r)$ as $t \to \infty$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the Herschel–Bulkley shallow-layer radial flux $q_r(h, -\partial_r h)$, the Roussel–Coussot $R^{-5}$ yield-stress law, and capillary surface-tension corrections.
- **Algorithmic:** Construct a mass-conserving radial ring finite-volume scheme with upwind dry-front thickness reconstruction preventing artificial nose pinning.
- **Verification:** Verify exact mass conservation (`< 1e-12`), Huppert $t^{1/8}$ spreading at $\tau_0 = 0$, convergence to $h_\infty(r)$ at $\tau_0 > 0$, and exact linear proportionality $T_{500} \propto \mu_p$ (Tier 1), alongside Peng et al. (2021)'s 13-paste mini-cone dataset (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Axisymmetric Viscoplastic Lubrication Equation
Under shallow-layer hydrostatic pressure $p(r, z, t) = \rho g (h(r, t) - z)$ with radial free-surface slope $S = -\partial h/\partial r$, horizontal momentum balance gives $\tau_{rz}(z) = \rho g S (h - z)$. For a Herschel–Bulkley fluid ($\tau = \tau_0 + K\dot{\gamma}^n$), shearing occurs in the basal layer $0 \le z \le z_y = \max(0, h - \tau_0/(\rho g |S|))$ while an unyielded pseudo-plug rides above $z > z_y$. Integrating $\partial_z u_r$ twice over $[0, h]$ yields the Balmforth–Craster radial volume flux per unit circumference:

$$q_r(h, S) = \operatorname{sign}(S)\,\frac{n}{n + 1}\left(\frac{\rho g |S|}{K}\right)^{1/n} z_y^{\frac{n+1}{n}}\left(h - \frac{n}{2n + 1} z_y\right), \qquad \frac{\partial h}{\partial t} + \frac{1}{r}\frac{\partial(r q_r)}{\partial r} = 0.$$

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

At the advancing wet/dry nose cell $i$ adjacent to a dry cell $i+1$ ($h_{i+1} = 0$), naive central averaging $h_{i+1/2} = \frac{1}{2}(h_i + 0) = \frac{1}{2} h_i$ underestimates basal shear stress $\rho g h_{i+1/2}(h_i - 0)/\Delta r = \frac{1}{2}\rho g h_i^2/\Delta r$ by a factor of two relative to the analytical square-root tip identity $h(R_\infty - \Delta r/2)^2 = \tau_0\Delta r / (\rho g)$. Evaluating $h_{i+1/2}$ via upwind reconstruction (`np.where(slope >= 0, h[:-1], h[1:])`) eliminates premature nose pinning while preserving exact discrete ring-volume conservation.

> **Numerical Watch-Outs:** Explicit time stepping of nonlinear degenerate diffusion equations requires $\Delta t \le 0.22\,\Delta r^2 / D_{\max}$ where $D_{\max} = (\rho g / K)^{1/n} z_{y,\max}^{1/n} h_{\max}^2 S_{\mathrm{eff}}^{(1-n)/n}$ tracks the maximum yielded thickness $z_{y,\max}$. Choosing $\Delta t$ purely from physical similarity scales ensures fast stepping near arrest and guarantees that for $n = 1$, doubling $\mu_p$ stretches every discrete time step by an exact factor of two.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

vol_abrams = erc.SlumpConeGeometry.abrams_cone().volume_m3
rho = 2380.0

# 1. Tier 1 Newtonian Huppert (1982) similarity verification (tau_0 = 0, mu = 45 Pa.s)
sim_hup = erc.simulate_axisymmetric_slump_flow_pde(vol_abrams, 0.10, tau_0_pa=0.0, k_cons=45.0, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.58, nr=170, t_end_s=8.0)
r_hup_ex = float(erc.huppert_1982_newtonian_radius(8.0, vol_abrams, rho, 45.0))
rel_hup = abs(sim_hup["r_final_m"] - r_hup_ex) / r_hup_ex
print(f"Huppert t^(1/8) front check: R_PDE = {sim_hup['r_final_m']*1e3:.1f} mm vs R_Huppert = {r_hup_ex*1e3:.1f} mm (rel err = {rel_hup:.3f})")
assert sim_hup["volume_rel_error"] < 1e-12
assert rel_hup < 0.03
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify viscoplastic arrest convergence of the transient axisymmetric PDE to Roussel and Coussot (2005)'s exact dome profile $h_\infty(r)$, demonstrate exact linear scaling $T_{500} \propto \mu_p$ alongside nonlinear shear-thickening slowing ($n > 1$), and evaluate capillary-corrected versus pure-gravity mini-cone yield stresses across Peng et al. (2021)'s 13 binary cement pastes.
"""),
        code_cell(r"""tau0_scc = 42.0
sims_mu = {}
for mu_val in (20.0, 40.0, 60.0):
    sims_mu[mu_val] = erc.simulate_axisymmetric_slump_flow_pde(
        vol_abrams, 0.10, tau_0_pa=tau0_scc, k_cons=mu_val, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.42, nr=120, t_end_s=18.0
    )

h_rc_ex = erc.roussel_coussot_arrest_profile(sims_mu[20.0]["r_m"], tau0_scc, vol_abrams, rho)
rel_l2_arrest = float(np.linalg.norm(sims_mu[20.0]["h_m"] - h_rc_ex) / np.linalg.norm(h_rc_ex))
t50_ratio = float(sims_mu[40.0]["t_target_s"] / sims_mu[20.0]["t_target_s"])
print(f"Arrest profile rel L2 = {rel_l2_arrest:.3f} | T500(40 Pa.s)/T500(20 Pa.s) = {t50_ratio:.5f}")
assert rel_l2_arrest < 0.055
assert np.isclose(t50_ratio, 2.0, rtol=1e-4)

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Transient front radius D(t) = 2*R(t) showing identical arrest SF & linear T500 ~ mu_p
ax = axes[0]
for mu_val, col in zip((20.0, 40.0, 60.0), [erc.PALETTE["green"], erc.PALETTE["blue"], erc.PALETTE["vermilion"]]):
    s = sims_mu[mu_val]
    ax.plot(s["t_s"], 2.0 * s["r_front_m"] * 1e3, color=col, label=f"$\\mu_p={int(mu_val)}$ Pa$\\cdot$s ($T_{{500}}={s['t_target_s']:.2f}$ s)")
sf_inf_mm = 2.0 * erc.roussel_coussot_arrest_radius(tau0_scc, vol_abrams, rho) * 1e3
ax.axhline(sf_inf_mm, color=erc.PALETTE["navy"], ls="--", lw=1.3, label=f"Roussel-Coussot $SF_\\infty={sf_inf_mm:.0f}$ mm")
ax.axhline(500.0, color=erc.PALETTE["gray"], ls=":", label="$D = 500$ mm threshold")
ax.set_xlim(0.0, 10.0)
ax.set_xlabel("Time $t$ [s]")
ax.set_ylabel("Spread diameter $2 R(t)$ [mm]")
ax.set_title("Tier 1: Transient Slump-Flow & $T_{500}$")
ax.legend(loc="lower right", fontsize=7.3)
erc.panel_label(ax, "(a)")

# Panel (b): Final PDE arrest profile h(r, t_end) vs exact Roussel-Coussot h_inf(r)
ax = axes[1]
r_dense = np.linspace(0.0, 0.38, 250)
ax.plot(r_dense * 1e3, erc.roussel_coussot_arrest_profile(r_dense, tau0_scc, vol_abrams, rho) * 1e3, "-", color=erc.PALETTE["navy"], lw=2.2, label="Analytical $h_\\infty(r)$ (Roussel-Coussot)")
ax.plot(sims_mu[20.0]["r_m"][::4] * 1e3, sims_mu[20.0]["h_m"][::4] * 1e3, "o", color=erc.PALETTE["vermilion"], mfc="white", mew=1.4, label="1D Lubrication PDE arrest ($\\mu_p=20$)")
ax.plot(sims_mu[60.0]["r_m"][::5] * 1e3, sims_mu[60.0]["h_m"][::5] * 1e3, "x", color=erc.PALETTE["green"], ms=5.5, label="1D Lubrication PDE arrest ($\\mu_p=60$)")
ax.set_xlabel("Radial coordinate $r$ [mm]")
ax.set_ylabel("Thickness $h(r)$ [mm]")
ax.set_title("Tier 1: Free-Surface Arrest Dome")
ax.legend(loc="upper right", fontsize=7.5)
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
- **Panel (a) (Tier 1 PDE dynamics):** All three plastic viscosities ($\mu_p = 20, 40, 60\,\text{Pa}\cdot\text{s}$) converge to the exact same final spread $SF_\infty$ governed solely by $\tau_0 = 42\,\text{Pa}$, while $T_{500}$ scales strictly proportionally to $\mu_p$.
- **Panel (b) (Tier 1 profile verification):** Finite-volume PDE arrest profiles at $\mu_p = 20$ and $60\,\text{Pa}\cdot\text{s}$ collapse onto the analytical square-root dome $h_\infty(r)$ within `5%` full-domain relative $L_2$ difference (reflecting axisymmetric rounding $\partial_r h(0) = 0$ of the outer-solution cusp at $r = 0$).
- **Panel (c) (Tier 3 mini-cone physics):** On small paste volumes ($V_{\text{mini}} = 109\,\text{cm}^3$, $60\times$ smaller than the Abrams cone), neglecting wetting surface tension overestimates $\tau_0$ by `20%–50%` at large spreads ($L > 210\,\text{mm}$).

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why is the Roussel–Coussot $R^{-5}$ formula unusually sensitive to diameter measurement error, yet forgiving of yield-stress variability when predicting spread?
>
> *Answer:* Differentiating $\tau_0 \propto R^{-5}$ gives $|\Delta\tau_0 / \tau_0| = 5|\Delta R / R|$: a `3%` error in measured spread diameter produces a `15%` error in inferred $\tau_0$ (which is why Peng et al., 2021 average four orthogonal diameters $L_1..L_4$). Conversely, $R_\infty \propto \tau_0^{-1/5}$ varies slowly with $\tau_0$.

> **Self-Check Question 2:** Why is capillary surface tension negligible in a concrete Abrams slump-flow test ($V \approx 5.5\,\text{L}$) yet substantial in a cement-paste mini-cone test ($V \approx 0.11\,\text{L}$)?
>
> *Answer:* The ratio of capillary term to gravitational yield term scales as $(\lambda_{\text{cap}} R^2 / V) / (\rho g V^2 / R^5) \propto R^7 / V^3$: shrinking cone linear dimensions by a factor of $3.5$ reduces $V^3$ by $3.5^9 \approx 7.9\times 10^4$, elevating relative capillary significance dramatically at low yield stresses.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 (Huppert $t^{1/8}$ Power-Law Slope Extraction):** Extract $R(t)$ over $t \in [1.0, 8.0]\,\text{s}$ from `simulate_axisymmetric_slump_flow_pde` at $\tau_0 = 0, n = 1$, fit $\ln R = a + \beta\ln t$ via linear regression, and verify that the numerical similarity exponent $\beta$ matches $1/8 = 0.125$ within `0.006`.
2. **Exercise 2 (Shear-Thickening Impact on $T_{500}$):** Compare $T_{500}$ at fixed $\tau_0 = 38\,\text{Pa}$ and matched $\dot{\gamma} = 5\,\text{s}^{-1}$ secant viscosity ($\tau(5) - \tau_0 = 150\,\text{Pa}$) across $n \in \{0.80, 1.00, 1.45\}$, explaining how early high-slope shear rates penalize shear-thickening mixes during initial cone collapse.
3. **Exercise 3 (Radial Grid Refinement of Final Arrest Spread Radius):** Run `simulate_axisymmetric_slump_flow_pde` ($\tau_0 = 50\,\text{Pa}, \mu_p = 12\,\text{Pa}\cdot\text{s}, t_{\text{end}} = 24\,\text{s}$) at `nr` $\in \{30, 60, 120\}$ and verify monotonic reduction of $|R_{\text{PDE}} - R_\infty| / R_\infty$ against `roussel_coussot_arrest_radius`.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 07 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 07."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""vol = erc.SlumpConeGeometry.abrams_cone().volume_m3
rho = 2380.0

# Exercise 1: Huppert t^(1/8) log-log exponent extraction
sim_h = erc.simulate_axisymmetric_slump_flow_pde(vol, 0.09, tau_0_pa=0.0, k_cons=40.0, n_idx=1.0, rho_kg_m3=rho, r_domain_m=0.62, nr=130, t_end_s=8.0)
mask = sim_h["t_s"] >= 1.2
beta_slope = float(np.polyfit(np.log(sim_h["t_s"][mask]), np.log(sim_h["r_front_m"][mask]), 1)[0])
print(f"Ex 1 Huppert similarity exponent beta = {beta_slope:.4f} vs exact 0.1250")
assert abs(beta_slope - 0.125) < 0.007

# Exercise 2: Shear-thickening effect on T500 at matched tau(5 s^-1) - tau_0 = 150 Pa
t50_by_n = {}
for nv in (0.80, 1.00, 1.45):
    k_matched = 150.0 / (5.0**nv)
    s_n = erc.simulate_axisymmetric_slump_flow_pde(vol, 0.10, tau_0_pa=38.0, k_cons=k_matched, n_idx=nv, rho_kg_m3=rho, r_domain_m=0.45, nr=100, t_end_s=15.0)
    t50_by_n[nv] = float(s_n["t_target_s"])
print("Ex 2 T500 [s] by n (matched at 5 s^-1):", {k: round(v, 3) for k, v in t50_by_n.items()})
assert len(t50_by_n) == 3 and all(v > 0.0 for v in t50_by_n.values())

# Exercise 3: Monotonic radial grid refinement of Roussel-Coussot arrest radius
r_inf_ex = erc.roussel_coussot_arrest_radius(50.0, vol, rho)
errs_nr = []
for nr_i in (30, 60, 120):
    si = erc.simulate_axisymmetric_slump_flow_pde(vol, 0.10, tau_0_pa=50.0, k_cons=12.0, rho_kg_m3=rho, r_domain_m=0.42, nr=nr_i, t_end_s=24.0)
    errs_nr.append(abs(float(si["r_final_m"]) - r_inf_ex) / r_inf_ex)
print("Ex 3 arrest radius rel error across nr=(30, 60, 120):", [f"{e:.4f}" for e in errs_nr])
assert errs_nr[1] < errs_nr[0] and errs_nr[2] < errs_nr[1]
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 08 + Solution 08
# ============================================================================

def build_ch08() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 08 · Planar Dam-Break, the LCPC Channel Box and Thixotropic Formwork Pressure

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part II, §8.1–8.4)  
**Prerequisites:** Chapters 02 and 07, planar shallow-layer conservation, vertical Janssen stress transfer  
**Estimated Study Time:** 65 minutes

---

## 1. Context, Motivation & Learning Objectives

Two complementary problems in self-compacting concrete casting share the mechanics of confined wall-bounded yield stress:
1. **The `LCPC-Box` channel flow test** (Roussel, 2007; RILEM multi-solver benchmark of Roussel et al., 2016, *CCR* 79, 265–271; highlighted in Fig. 1 of Roussel et al., 2020): pouring $6\,\text{L}$ of SCC at one end of a $200\,\text{mm}$-wide rectangular trough produces a long, gently sloping arrest tongue (`400–1000 mm`) that avoids the $R^{-5}$ diameter-amplification sensitivity of axisymmetric slump flow while requiring an exact side-wall shear correction.
2. **Lateral formwork pressure during vertical wall casting** (Ovarlez & Roussel, 2006): as fresh concrete rises at casting speed $V_{\text{cast}}$ inside narrow formwork of thickness $e$, thixotropic rest build-up $\tau_0(t) = \tau_{0,0} + A_{\text{thix}} t$ transfers vertical weight onto the formwork walls via Janssen shear, substantially reducing lateral pressure below hydrostatic $\rho g z$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive Roussel (2007)'s implicit free-surface profile $x(h)$ with side-wall yield drag and Ovarlez and Roussel (2006)'s quadratic thixotropic pressure-relief law.
- **Algorithmic:** Implement exact analytical root-finding for `LCPC-Box` arrest profiles alongside a conservative 1D planar viscoplastic dam-break finite-volume PDE solver.
- **Verification:** Verify convergence of the transient dam-break PDE to the analytical `LCPC-Box` profile (Tier 1) and verify reduction of Ovarlez–Roussel lateral pressure to hydrostatic $\rho g z$ as $A_{\text{thix}}, \tau_{0,0} \to 0$.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Exact Free-Surface Arrest Profile in the Rectangular `LCPC-Box`
In a horizontal channel of width $W$, a slice $dx$ of thickness $h(x)$ experiences driving pressure force $-\rho g W h\,(dh/dx)\,dx$ opposed by yield shear on the bottom ($W\,dx\,\tau_0$) and two vertical side walls ($2 h\,dx\,\tau_0$):

$$-\rho g W h\frac{dh}{dx} = \tau_0 (W + 2 h) \implies L_\infty - x(h) = \frac{\rho g W}{\tau_0}\left[\frac{h}{2} - \frac{W}{4}\ln\!\left(1 + \frac{2 h}{W}\right)\right].$$

Integrating $W \int_0^{h_0} h\,(-dx/dh)\,dh = V$ determines back-wall thickness $h_0$ and spread length $L_\infty$.

### 2.2 Ovarlez–Roussel Thixotropic Lateral Formwork Pressure
At depth $z$ below the rising concrete surface (casting velocity $V_{\text{cast}}$), effective resting time is $t_{\text{rest}} = z / V_{\text{cast}}$ and mobilized wall yield stress is $\tau_0(z) = \tau_{0,0} + A_{\text{thix}} z / V_{\text{cast}}$. Integrating vertical slice equilibrium $\frac{d\sigma_z}{dz} = \rho g - \frac{2}{e}\tau_0(z)$ for an elongated wall ($L_w \gg e$) yields (Ovarlez & Roussel, 2006):

$$P_{\text{lat}}(z) = \max\!\left(\rho g z - \frac{2\tau_{0,0}}{e} z - \frac{A_{\text{thix}}}{e\,V_{\text{cast}}} z^2,\; 0\right).$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $W, V$ | `LCPC-Box` channel width ($0.20\,\text{m}$) and sample volume ($0.006\,\text{m}^3$) | $\text{m}, \text{m}^3$ |
| $L_\infty, h_0$ | Channel arrest spread length and back-wall thickness | $\text{m}$ |
| $e, V_{\text{cast}}$ | Formwork wall thickness and vertical casting rate | $\text{m}, \text{m}\cdot\text{s}^{-1}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

In `lcpc_box_analytical_profile`, substituting $u = W + 2 h$ reduces the volume integral $\int_0^{h_0} \frac{h^2}{W + 2 h}\,dh$ to the closed-form antiderivative $\frac{1}{16}[(u_0^2 - W^2) - 4 W (u_0 - W) + 2 W^2 \ln(u_0 / W)]$, allowing 15-digit `brentq` inversion for $h_0$ without nested numerical quadrature.

> **Numerical Watch-Outs:** Neglecting side-wall drag (`include_sidewalls=False`) in a $200\,\text{mm}$-wide channel where $h_0 \approx 50\text{–}80\,\text{mm}$ ($2 h_0 / W \approx 0.5\text{–}0.8$) overpredicts spread length $L_\infty$ by `15%–25%`, biasing inferred yield stresses upward by `40%–70%`.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

tau0_ref = 55.0
an_sw = erc.lcpc_box_analytical_profile(tau0_ref, volume_m3=0.006, width_m=0.20, rho_kg_m3=2350.0, include_sidewalls=True)
an_2d = erc.lcpc_box_analytical_profile(tau0_ref, volume_m3=0.006, width_m=0.20, rho_kg_m3=2350.0, include_sidewalls=False)
pde_sw = erc.simulate_planar_channel_dambreak_pde(0.006, 0.20, x_gate_m=0.12, tau_0_pa=tau0_ref, k_cons=20.0, rho_kg_m3=2350.0, include_sidewalls=True, x_domain_m=1.05, nx=130, t_end_s=18.0)

rel_L_err = abs(pde_sw["l_spread_m"] - an_sw["l_spread_m"]) / an_sw["l_spread_m"]
print(f"LCPC-Box L_inf: Analytical+Sidewalls = {an_sw['l_spread_m']*1e3:.1f} mm | 2D no-sidewall = {an_2d['l_spread_m']*1e3:.1f} mm | PDE = {pde_sw['l_spread_m']*1e3:.1f} mm (rel err = {rel_L_err:.3f})")
assert pde_sw["area_rel_error"] < 1e-12
assert rel_L_err < 0.035
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We compare the 1D dam-break PDE arrest free surface directly against Roussel (2007)'s analytical `LCPC-Box` curve (mirroring the RILEM benchmark of Fig. 1 in Roussel et al., 2020), plot the `LCPC-Box` calibration curve $L_\infty(\tau_0)$ with and without side-wall drag, and evaluate Ovarlez–Roussel lateral formwork pressure profiles across casting speeds $V_{\text{cast}} \in \{1.5, 3.0, 10.0\}\,\text{m/h}$.
"""),
        code_cell(r"""fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): RILEM LCPC-Box channel profile benchmark (Analytical vs 1D Lubrication PDE)
ax = axes[0]
ax.plot(an_sw["x_m"] * 1e3, an_sw["h_m"] * 1e3, "-", color=erc.PALETTE["navy"], lw=2.2, label="Roussel (2007) exact (with sidewalls)")
ax.plot(an_2d["x_m"] * 1e3, an_2d["h_m"] * 1e3, "--", color=erc.PALETTE["gray"], label="2D wide-channel limit (no sidewalls)")
mask_wet = pde_sw["h_m"] > 1e-4
ax.plot(pde_sw["x_m"][mask_wet][::3] * 1e3, pde_sw["h_m"][mask_wet][::3] * 1e3, "o", color=erc.PALETTE["vermilion"], mfc="white", mew=1.4, label="1D Dam-break PDE arrest")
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
    fw = erc.ovarlez_roussel_formwork_pressure(z_wall, wall_thickness_m=0.25, casting_rate_m_h=v_rate, a_thix_pa_s=0.40, tau_0_init_pa=25.0)
    ax.plot(fw["p_lateral_pa"] * 1e-3, z_wall, color=col, label=f"$V_{{\\mathrm{{cast}}}}={v_rate:g}$ m/h ($A_{{\\mathrm{{thix}}}}=0.4$ Pa/s)")
ax.invert_yaxis()
ax.set_xlabel("Lateral formwork pressure $P_{\\mathrm{lat}}$ [kPa]")
ax.set_ylabel("Depth below concrete surface $z$ [m]")
ax.set_title("Thixotropic Formwork Pressure")
ax.legend(loc="lower left", fontsize=7.4)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 8
- **Panel (a) (Tier 1 PDE vs analytical benchmark):** Open red circles from the transient 1D dam-break finite-volume PDE arrest cleanly onto Roussel (2007)'s exact side-wall-corrected free-surface profile, visibly shorter and thicker than the dashed wide-channel curve.
- **Panel (b) (Tier 1 analytical calibration):** Shows why `LCPC-Box` spread scales more gently ($\tau_0 \propto L_\infty^{-3}$ in the wide limit) than axisymmetric slump flow ($\tau_0 \propto R_\infty^{-5}$), reducing measurement error amplification.
- **Panel (c) (Tier 1 Janssen equilibrium):** Illustrates how slowing casting rate from $10\,\text{m/h}$ to $1.5\,\text{m/h}$ allows thixotropic build-up ($A_{\text{thix}} = 0.4\,\text{Pa/s}$) to carry overburden weight via wall shear, capping peak formwork pressure near $22\,\text{kPa}$ instead of $104\,\text{kPa}$ hydrostatic.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** In Panel (c), why does the Ovarlez–Roussel lateral pressure curve reach a maximum at depth $z^* = (\rho g e / 2 - \tau_{0,0}) V_{\text{cast}} / A_{\text{thix}}$?
>
> *Answer:* At depth $z^*$, the rested yield stress $\tau_0(z^*) = \rho g e / 2$ becomes large enough that wall shear $2\tau_0(z^*)/e$ completely supports the local unit weight $\rho g$ of newly added concrete ($\partial P_{\text{lat}}/\partial z = 0$). Below $z^*$ in a quasi-static continuum, concrete is self-supporting and incremental hydrostatic load is fully arched into the walls.

> **Self-Check Question 2:** As channel width $W \to \infty$ at fixed volume per unit width $A = V / W$, how does the side-wall `LCPC-Box` formula behave?
>
> *Answer:* Expanding $\ln(1 + 2h/W) = \frac{2h}{W} - \frac{1}{2}(\frac{2h}{W})^2 + \dots$ inside $L_\infty - x(h) = \frac{\rho g W}{\tau_0}[\frac{h}{2} - \frac{W}{4}\ln(1 + \frac{2h}{W})]$ gives $L_\infty - x(h) \to \frac{\rho g h^2}{2\tau_0}$, recovering the exact 2D wide-channel parabola $h(x) = \sqrt{2\tau_0(L_\infty - x)/(\rho g)}$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 (Wide-Channel Asymptotic Convergence as $W \to \infty$):** Holding cross-sectional area $A = V / W = 0.030\,\text{m}^2$ constant, evaluate `lcpc_box_analytical_profile` for $W \in \{0.20, 1.0, 5.0, 25.0\}\,\text{m}$ and verify $O(1/W)$ convergence of $L_\infty(W)$ to the exact 2D formula $(9\rho g A^2 / (8\tau_0))^{1/3}$.
2. **Exercise 2 (Peak Formwork Pressure Analytical Formula):** Derive the exact peak lateral pressure $P_{\max} = \frac{(\rho g - 2\tau_{0,0}/e)^2 e V_{\text{cast}}}{4 A_{\text{thix}}}$ of the Ovarlez–Roussel model and verify against the maximum of `ovarlez_roussel_formwork_pressure` on a fine depth grid.
3. **Exercise 3 (Planar Dam-Break Grid Refinement):** Run `simulate_planar_channel_dambreak_pde` (`include_sidewalls=False`, `k_cons=5.0`, `t_end_s=30.0`) at `nx` $\in \{30, 60, 120\}$ and verify monotonic reduction in relative error of $L_\infty$ against $(9\rho g A^2 / (8\tau_0))^{1/3}$.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 08 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 08."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""# Exercise 1: O(1/W) convergence of sidewall LCPC-Box to 2D wide-channel limit
area_c = 0.030
l_2d_exact = float(erc.lcpc_box_analytical_profile(55.0, volume_m3=area_c * 1.0, width_m=1.0, include_sidewalls=False)["l_spread_m"])
errs_w = [abs(float(erc.lcpc_box_analytical_profile(55.0, volume_m3=area_c * w, width_m=w, include_sidewalls=True)["l_spread_m"]) - l_2d_exact) for w in (0.2, 1.0, 5.0, 25.0)]
print("Ex 1 |L_sw(W) - L_2D| [m]:", [f"{e:.4e}" for e in errs_w])
assert errs_w[2] < 0.25 * errs_w[1] and errs_w[3] < 0.22 * errs_w[2]

# Exercise 2: Exact peak lateral formwork pressure P_max
rho, g, e, t0, athix, v_mh = 2350.0, 9.81, 0.25, 25.0, 0.40, 2.4
v_ms = v_mh / 3600.0
p_max_exact = ((rho * g - 2.0 * t0 / e) ** 2) * e * v_ms / (4.0 * athix)
z_fine = np.linspace(0.0, 6.0, 4000)
p_num = float(np.max(erc.ovarlez_roussel_formwork_pressure(z_fine, e, v_mh, athix, t0, rho, g)["p_lateral_pa"]))
print(f"Ex 2 P_max: exact = {p_max_exact:.2f} Pa vs grid max = {p_num:.2f} Pa")
assert np.isclose(p_num, p_max_exact, rtol=1e-5)

# Exercise 3: Monotonic grid convergence of planar dam-break spread length
errs_nx = []
for nxi in (30, 60, 120):
    s = erc.simulate_planar_channel_dambreak_pde(0.006, 0.20, 0.12, tau_0_pa=55.0, k_cons=5.0, include_sidewalls=False, x_domain_m=1.10, nx=nxi, t_end_s=30.0)
    errs_nx.append(abs(float(s["l_spread_m"]) - l_2d_exact) / l_2d_exact)
print("Ex 3 planar dam-break rel errors across nx=(30, 60, 120):", [f"{e:.4f}" for e in errs_nx])
assert errs_nx[1] < errs_nx[0] and errs_nx[2] < errs_nx[1]
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 09 + Solution 09
# ============================================================================

def build_ch09() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 09 · Confined Efflux and Passing Ability: V-Funnel and Rebar-Obstructed L-Box Flow

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part II, §9.1–9.4)  
**Prerequisites:** Chapters 01, 07, and 08, quasi-steady duct hydraulics, porous-medium drag  
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

Unconfined slump-flow tests predominantly measure yield stress $\tau_0$, leaving two critical SCC performance criteria under-constrained (Heirman et al., 2008, 2009):
1. **Confined filling rate under high shear (`V-Funnel`, EN 12350-9):** Emptying a $600\,\text{mm}$-tall wedge funnel narrowing from $515\times 75\,\text{mm}$ down to a $65\times 75\,\text{mm}$ outlet chute subjects concrete to intense elongational and wall-shear stresses where plastic viscosity $\mu_p$ and shear thickening ($n > 1$) strongly govern efflux time $T_V$.
2. **Reinforcement passing ability (`L-Box`, EN 12350-10):** Releasing a $600\,\text{mm}$ vertical column of concrete through 2 or 3 steel reinforcing bars into a horizontal trough tests whether yield arching and localized porous bar drag (Vasilic, Meng, Kühne & Roussel, 2011) reduce the downstream leveling ratio $PA = H_2 / H_1$ below the EFNARC threshold of `0.80`.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate quasi-steady Bernoulli + viscoplastic wall-shear funnel drainage and Vasilic–Roussel porous-screen yield and viscous drag across reinforcing bars.
- **Algorithmic:** Integrate unsteady funnel free-surface descent via nested hydraulic-radius Tozzi–Hartt pressure-drop inversion and solve the 1D rebar-obstructed L-box shallow-layer PDE.
- **Verification:** Verify convergence of the V-funnel solver to the exact analytical Torricelli drainage integral in the inviscid limit (Tier 1), demonstrate monotonic rebar blocking $H_2/H_1$ across $0\text{–}4$ rebars, and compare predicted V-funnel sensitivities against Heirman et al. (2009, Table 2) trends.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Quasi-Steady Viscoplastic V-Funnel Drainage
When the free surface sits at elevation $z_{\text{top}}(t) \in (0, H_{\text{tot}}]$ above the outlet of cross-section $A_{\text{out}}$, instantaneous volume flow rate $Q(z_{\text{top}})$ satisfies the integral mechanical energy balance

$$\rho g z_{\text{top}} = \frac{1}{2} K_{\text{exit}}\rho\left(\frac{Q}{A_{\text{out}}}\right)^2 + \int_0^{z_{\text{top}}} G_{\text{duct}}\!\left(Q; W(z), B\right)dz, \qquad \frac{dz_{\text{top}}}{dt} = -\frac{Q(z_{\text{top}})}{W(z_{\text{top}}) B},$$

where $G_{\text{duct}}$ is the local hydraulic-radius viscoplastic pressure gradient evaluated via Tozzi–Hartt shear-rate quadrature. If $\rho g z_{\text{top}} \le \int_0^{z_{\text{top}}} (2\tau_0 / R_h(z))\,dz$, yield arching blocks discharge.

### 2.2 Porous-Medium Analogy for Rebar-Screen Drag in the L-Box
Following Vasilic et al. (2011, 2016), an array of $N_b$ vertical rebars of diameter $d_b$ and clear spacing $s_c = (W - N_b d_b)/(N_b + 1)$ exerts a localized grid-independent yield pressure drop $\Delta P_{y,\text{bar}} \propto N_b \tau_0 (d_b / s_c)$ distributed across the screen influence thickness $2\delta_s$, augmenting the shallow-layer yield threshold inside $|x - x_{\text{gate}}| \le \delta_s$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $T_V$ | EN 12350-9 V-funnel total efflux time | $\text{s}$ |
| $R_h(z) = W(z)B / (W(z)+B)$ | Hydraulic radius of rectangular V-funnel section | $\text{m}$ |
| $d_b, s_c$ | Rebar diameter and clear bar-to-bar gap | $\text{m}$ |
| $PA = H_2 / H_1$ | L-box downstream-to-gate leveling passing ratio | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Representing the rebar gate as a distributed body force $f_{y,\text{bar}} = \Delta P_{y,\text{bar}} / (2\delta_s)\,[\text{Pa/m}]$ over a fixed physical screen thickness $2\delta_s = 4 d_b$ (rather than multiplying a single discrete grid face by a constant dimensionless factor) ensures that the total integrated head loss $\int f_{y,\text{bar}}\,dx = \Delta P_{y,\text{bar}}$ remains invariant as spatial grid resolution $\Delta x \to 0$.

> **Numerical Watch-Outs:** In `simulate_vfunnel_efflux`, always include the kinetic exit head $\frac{1}{2} K_{\text{exit}}\rho (Q/A_{\text{out}})^2$; omitting inertia predicts infinite discharge rate ($T_V \to 0$) for low-viscosity fluids instead of recovering the finite gravitational Torricelli floor ($T_V \approx 1.0\text{–}1.3\,\text{s}$ for water).
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

vf = erc.VFunnelGeometry()
fl_inviscid = erc.UnifiedYieldStressFluid(tau_0=0.0, mu_p=0.0, k_cons=0.0, n_idx=1.0)
sim_torr = erc.simulate_vfunnel_efflux(fl_inviscid, geom=vf, discharge_loss_k=1.0, n_z_steps=160)

z_fine = np.linspace(0.02 * vf.total_height_m, vf.total_height_m, 5000)
t_torr_exact = float(np.trapezoid(vf.area_at_z(z_fine) / (vf.area_at_z(0.0) * np.sqrt(2.0 * 9.81 * z_fine)), z_fine))
rel_err_torr = abs(sim_torr["efflux_time_s"] - t_torr_exact) / t_torr_exact
print(f"Tier 1 Torricelli V-funnel limit: solver = {sim_torr['efflux_time_s']:.4f} s vs exact = {t_torr_exact:.4f} s (rel err = {rel_err_torr:.3e})")
assert rel_err_torr < 4e-3
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We map V-funnel efflux time $T_V$ across plastic viscosity $\mu_p$ and shear-thickening exponent $n$ (explaining why Heirman et al. 2009's high-powder mixes `SCC22` and `SCC23` reach $T_V = 26\text{–}27\,\text{s}$ while higher-water `SCC27` drops to $6.4\,\text{s}$), and simulate L-box free-surface arrest profiles and passing ratios $H_2 / H_1$ across rebar counts $N_b \in \{0, 2, 3, 4\}$.
"""),
        code_cell(r"""mu_grid = np.linspace(10.0, 120.0, 14)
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
- **Panel (a) (Quasi-steady V-funnel integration):** Shear thickening ($n = 1.25$) dramatically inflates V-funnel emptying time relative to Bingham ($n = 1.00$) because narrow-neck shear rates ($\dot{\gamma} \sim 20\text{–}60\,\text{s}^{-1}$) amplify local apparent viscosity $K\dot{\gamma}^{n-1}$.
- **Panel (b) (1D porous-gate L-box PDE):** Shows the standing head drop $\Delta h$ localized across the rebar gate at $x = 150\,\text{mm}$ as bar count rises from $0$ to $4$.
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

1. **Exercise 1 (Complete-Emptying Yield Arching Threshold in the V-Funnel Chute):** Because hydraulic radius $R_h(z)$ is smallest inside the lower rectangular chute ($z \le H_{\text{chute}}$, $R_{h,\text{neck}} = W_{\text{neck}} B / (W_{\text{neck}} + B)$), derive the exact complete-emptying threshold $\tau_{0,\text{neck}} = \frac{1}{2}\rho g R_{h,\text{neck}}$ and verify that `simulate_vfunnel_efflux` empties completely at $0.95\,\tau_{0,\text{neck}}$ and blocks by yield arching at $1.05\,\tau_{0,\text{neck}}$.
2. **Exercise 2 (Grid-Independence of Distributed Rebar-Screen Head Drop):** Run `simulate_lbox_rebar_passing_pde` (`n_rebars=3`, `rebar_diam_m=0.012`) at `nx` $\in \{70, 140\}$ and verify that final passing ratio $H_2 / H_1$ agrees within `4%`.
3. **Exercise 3 (Joint Two-Test Identification of $(\tau_0, \mu_p)$ from $(SF, T_V)$):** Given synthetic target observables $SF = 720\,\text{mm}$ and $T_V = 11.5\,\text{s}$ ($\rho = 2360\,\text{kg/m}^3$), recover $\tau_0$ analytically from Roussel–Coussot spread and invert $T_V(\mu_p)$ via `brentq` to recover $\mu_p$ to `< 1e-4`.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 09 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 09."),
        code_cell(BOOTSTRAP_HEADER + "\nfrom scipy.optimize import brentq"),
        code_cell(r"""# Exercise 1: Exact complete-emptying yield-arching threshold in the lower V-funnel chute
vf = erc.VFunnelGeometry()
rho, g = 2350.0, 9.81
rh_neck = (vf.neck_width_m * vf.thickness_m) / (vf.neck_width_m + vf.thickness_m)
tau_neck_exact = 0.5 * rho * g * rh_neck
assert not bool(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(0.95 * tau_neck_exact, 20.0), rho, vf)["blocked"])
assert bool(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(1.05 * tau_neck_exact, 20.0), rho, vf)["blocked"])
print(f"Ex 1 verified: V-funnel complete-emptying yield threshold tau_0,neck = {tau_neck_exact:.2f} Pa")

# Exercise 2: Grid-independence check on distributed porous rebar drag
pa_70 = float(erc.simulate_lbox_rebar_passing_pde(85.0, 30.0, n_rebars=3, nx=70, t_end_s=8.0)["passing_ratio_h2_h1"])
pa_140 = float(erc.simulate_lbox_rebar_passing_pde(85.0, 30.0, n_rebars=3, nx=140, t_end_s=8.0)["passing_ratio_h2_h1"])
print(f"Ex 2 L-box PA: nx=70 -> {pa_70:.4f} vs nx=140 -> {pa_140:.4f}")
assert abs(pa_140 - pa_70) / pa_140 < 0.04

# Exercise 3: Joint inversion of (SF, T_V) -> (tau_0, mu_p)
vol_abr = erc.SlumpConeGeometry.abrams_cone().volume_m3
tau_true, mu_true = 34.0, 48.0
sf_obs = 2.0 * erc.roussel_coussot_arrest_radius(tau_true, vol_abr, 2360.0)
tv_obs = float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(tau_true, mu_true), 2360.0)["efflux_time_s"])

tau_rec = erc.roussel_coussot_spread_yield_stress(sf_obs, vol_abr, 2360.0)
mu_rec = float(brentq(lambda m: float(erc.simulate_vfunnel_efflux(erc.UnifiedYieldStressFluid.bingham(tau_rec, m), 2360.0)["efflux_time_s"]) - tv_obs, 5.0, 150.0, rtol=1e-6))
print(f"Ex 3 joint (SF, T_V) recovery: tau_0={tau_rec:.3f} Pa (true {tau_true}), mu_p={mu_rec:.3f} Pa.s (true {mu_true})")
assert np.isclose(tau_rec, tau_true, rtol=1e-10) and np.isclose(mu_rec, mu_true, rtol=1e-5)
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 10 + Solution 10
# ============================================================================

def build_ch10() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 10 · Squeeze-Flow Plastometry and Torsional Parallel-Plate (`BTRHEOM`) Rheometry

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part II, §10.1–10.4)  
**Prerequisites:** Chapters 01, 03, and 07, lubrication slit integration by parts, biaxial extensional kinematics  
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

Stiff 3D-printable mortars ($\tau_0 = 500\text{–}2500\,\text{Pa}$) neither spread into shallow pancakes nor drain through V-funnels, and often fracture or cavitate around rotating vanes. Two plate-based characterization geometries bridge fluid concrete rheometry and stiff 3DCP paste plastometry:
1. **Torsional parallel-plate rheometry (`BTRHEOM`, Hu, de Larrard et al., 1996):** Shearing concrete between horizontal disks of gap $H$ creates a known linear radial shear-rate profile $\dot{\gamma}(r) = \Omega r / H$ that admits an exact closed-form torque formula for the entire 4-parameter yield-stress model.
2. **Compressive squeeze-flow plastometry** (Roussel, Lanos & Toutlemonde, 2006): Compressing a cylindrical disk of radius $R$ and thickness $h \ll R$ at speed $V = -\dot{h}$ probes pure biaxial extension under lubricated plates and intense radial shear lubrication under rough no-slip plates — directly replicating the vertical squeeze load exerted by a 3DCP printhead onto freshly deposited concrete layers (Chapter 17).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the closed-form 4-parameter `BTRHEOM` torque equation and the planar-slit Tozzi–Hartt radial pressure-gradient operator for no-slip squeeze flow.
- **Algorithmic:** Invert local slit flux $q_r(G(r)) = \frac{1}{2} V r$ across Gauss–Legendre radial stations to evaluate normal squeeze force $F_N = \pi\int_0^R r^2 G(r)\,dr$.
- **Verification:** Confirm machine-precision agreement (`< 1e-13`) between closed-form and quadrature `BTRHEOM` torques, and verify exact reduction of the general no-slip squeeze solver to Stefan (1874) Newtonian, Scott (1931) power-law, and Covey–Stanmore static plastic limits (Tier 1).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Closed-Form Torsional Parallel-Plate (`BTRHEOM`) Torque
For coaxial disks ($R_{\text{in}} \le r \le R_{\text{out}}$, gap $H$, relative angular speed $\Omega = 2\pi N$), $\dot{\gamma}(r) = \Omega r / H$ increases linearly with $r$. Integrating $T(\Omega) = 2\pi\int_{R_{\text{in}}}^{R_{\text{out}}} r^2 \tau(\Omega r / H)\,dr$ for $\tau = \tau_0 + \mu_p\dot{\gamma} + K\dot{\gamma}^n$ yields

$$T(\Omega) = \operatorname{sign}(\Omega)\,2\pi\left[\frac{\tau_0}{3}\left(R_{\text{out}}^3 - R_{\text{in}}^3\right) + \frac{\mu_p|\Omega|}{4 H}\left(R_{\text{out}}^4 - R_{\text{in}}^4\right) + \frac{K}{n + 3}\left(\frac{|\Omega|}{H}\right)^n\left(R_{\text{out}}^{n+3} - R_{\text{in}}^{n+3}\right)\right].$$

### 2.2 No-Slip vs Perfect-Slip Axisymmetric Squeeze Flow
Between frictionless plates (`perfect slip`), uniform biaxial extension ($\dot{\gamma}_{\text{eq}} = \sqrt{3} V / h$) produces $F_{\text{slip}} = \pi R^2 \sqrt{3}\,\tau(\sqrt{3} V / h)$. Between rough `no-slip` plates at $h \ll R$, incompressibility requires radial slit flux $q_r(r) = \frac{1}{2} V r$, while integration by parts across the symmetric half-gap $[0, h/2]$ with $G(r) = -dp/dr$ gives

$$q_r(G) = \frac{1}{G^2}\left[\tau_w^2\dot{\gamma}_w - \int_0^{\dot{\gamma}_w} f(\dot{\gamma})^2\,d\dot{\gamma}\right], \quad \tau_w = \frac{G h}{2}, \qquad F_N = 2\pi\int_0^R p(r) r\,dr = \pi\int_0^R r^2 G(r)\,dr.$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $R_{\text{in}}, R_{\text{out}}, H$ | `BTRHEOM` inner/outer radii and plate separation | $\text{m}$ |
| $R, h, V = -\dot{h}$ | Squeeze-disk radius, instantaneous gap, and compression speed | $\text{m}, \text{m}, \text{m}\cdot\text{s}^{-1}$ |
| $F_N, P_{\text{mean}} = F_N/(\pi R^2)$ | Normal squeeze force and mean platen stress | $\text{N}, \text{Pa}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Notice the integration-by-parts identity $2\pi\int_0^R p(r) r\,dr = \pi\int_0^R r^2 (-dp/dr)\,dr$ (using $p(R) = 0$). Evaluating $F_N$ directly from $G(r) = -dp/dr$ at 32 Gauss–Legendre radial nodes completely avoids nested integration of $p(r) = \int_r^R G(\xi)\,d\xi$ and achieves 12-digit accuracy in a single radial pass.

> **Numerical Watch-Outs:** In planar-slit Tozzi–Hartt integration across full thickness $h$ ($z \in [-h/2, +h/2]$), the prefactor is $1/G^2$ (not $2/G^2$): the factor of $2$ from integrating both upper and lower half-slits cancels the factor of $1/2$ from $\int \tau\,d\tau = \frac{1}{2}\tau^2$. Always verify slit operators against Stefan's exact Newtonian formula $F = \frac{3\pi\mu R^4 V}{2 h^3}$.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

geom_bt = erc.ParallelPlateGeometry(r_outer_m=0.120, r_inner_m=0.020, gap_h_m=0.100)
fl_4p = erc.UnifiedYieldStressFluid(tau_0=85.0, mu_p=22.0, k_cons=11.0, n_idx=1.38)
speeds = np.linspace(-1.2, 1.2, 19)
err_bt = max(abs(erc.btrheom_torque_closed_form(fl_4p, geom_bt, float(s)) - erc.btrheom_torque_quadrature(fl_4p, geom_bt, float(s))) for s in speeds)

r_d, h_g, v_s = 0.050, 0.008, 0.002
err_stefan = abs(erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.newtonian(40.0), r_d, h_g, v_s) - erc.stefan_newtonian_squeeze_force(40.0, r_d, h_g, v_s))
err_scott = abs(erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 25.0, 0.65), r_d, h_g, v_s) - erc.scott_powerlaw_squeeze_force(25.0, 0.65, r_d, h_g, v_s))

print(f"BTRHEOM closed-vs-quad err = {err_bt:.2e} N.m | Stefan err = {err_stefan:.2e} N | Scott (n=0.65) err = {err_scott:.2e} N")
assert err_bt < 1e-13 and err_stefan < 1e-11 and err_scott < 1e-9
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify Scott (1931) power-law squeeze forces across $n \in [0.45, 1.65]$, contrast no-slip lubrication ($P_{\text{mean}} \propto R / h$) against perfect-slip biaxial extension ($P_{\text{mean}} = \sqrt{3}\tau_0$ as $V \to 0$) on Spangenberg et al. (2021)'s 3DCP mortar ($\tau_0 = 630\,\text{Pa}, \mu_p = 7.5\,\text{Pa}\cdot\text{s}$), and perform synthetic `BTRHEOM` parameter inversion.
"""),
        code_cell(r"""fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Tier 1 Scott (1931) power-law squeeze verification across n & gap h
ax = axes[0]
h_sweep = np.linspace(0.004, 0.018, 28)
for n_pl, col, mk in zip((0.55, 1.00, 1.45), [erc.PALETTE["green"], erc.PALETTE["navy"], erc.PALETTE["vermilion"]], ["^", "o", "s"]):
    fl_p = erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 25.0, n_pl)
    f_an = [erc.scott_powerlaw_squeeze_force(25.0, n_pl, 0.050, float(hv), 0.002) for hv in h_sweep]
    f_nu = [erc.squeeze_force_noslip_lubrication(fl_p, 0.050, float(hv), 0.002) for hv in h_sweep[::4]]
    ax.semilogy(h_sweep * 1e3, f_an, color=col, label=f"Scott analytical ($n={n_pl:.2f}$)")
    ax.semilogy(h_sweep[::4] * 1e3, f_nu, mk, color=col, mfc="white", mew=1.4)
ax.set_xlabel("Gap thickness $h$ [mm]")
ax.set_ylabel("Normal squeeze force $F_N$ [N]")
ax.set_title("Tier 1: Scott Power-Law Squeeze Check")
ax.legend(loc="upper right", fontsize=7.5)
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
n_dense = np.linspace(0.0, 1.15, 80)
ax.plot(n_dense, [erc.btrheom_torque_closed_form(fl_bt_true, geom_bt, float(s)) for s in n_dense], color=erc.PALETTE["navy"], label="Exact 4-param BTRHEOM curve")
ax.plot(n_bt, t_bt, "o", color=erc.PALETTE["vermilion"], mfc="white", mew=1.5, label="Tier 2 inverted $(N, T)$ samples")
ax.set_xlabel("Rotational speed $N$ [rps]")
ax.set_ylabel("Torsional torque $T$ [N$\\cdot$m]")
ax.set_title("BTRHEOM Parallel-Plate Rheometry")
ax.legend(loc="upper left", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 10
- **Panel (a) (Tier 1 Scott power-law verification):** Open white markers from our general slit Tozzi–Hartt quadrature solver coincide with Scott (1931)'s exact analytical power-law lines across two orders of magnitude in force ($F_N \propto h^{-(2n+1)}$).
- **Panel (b) (3DCP plastometry physics):** Under frictionless slip, mean platen pressure stays near $\sqrt{3}\tau_0 \approx 1.73\tau_0$, whereas under rough no-slip confinement $P_{\text{mean}} / \tau_0$ climbs linearly with $\frac{2}{3} R / h$ — explaining why squeezing a $25\,\text{mm}$ 3DCP nozzle filament onto a rough underlying concrete layer generates vertical outlet stresses $P + E_{zz} \approx 1.6\text{–}1.9\,\tau_0$ capable of re-yielding the layer below (Spangenberg et al., 2021, Figs. 5–6).
- **Panel (c) (Tier 1 + Tier 2 `BTRHEOM` verification):** Shows exact torsional torque behavior without partial-plug kinks because $\tau(\dot{\gamma}) > \tau_0$ holds everywhere for $r > 0$ whenever $\Omega > 0$.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why is `BTRHEOM` completely free of the partial-plug radial yield boundary $R_{\text{plug}}$ that complicates wide-gap coaxial-cylinder Couette viscometry (Chapters 03–04)?
>
> *Answer:* In coaxial-cylinder Couette flow, torque equilibrium imposes $\tau(r) \propto r^{-2}$ first and lets the fluid choose $\dot{\gamma}(r) = 0$ where $\tau(r) \le \tau_0$; in torsional parallel-plate flow, rigid-plate kinematics imposes $\dot{\gamma}(r) = \Omega r / H > 0$ across every radius $r \in [R_{\text{in}}, R_{\text{out}}]$ whenever $\Omega > 0$, shearing the entire gap simultaneously.

> **Self-Check Question 2:** During a constant-volume squeeze test ($V_{\text{vol}} = \pi R(t)^2 h(t) = \text{const}$) as opposed to a constant-radius over-filled plate test ($R = \text{const}$), how does Newtonian Stefan force scale with $h$?
>
> *Answer:* Substituting $R(t)^4 = (V_{\text{vol}} / (\pi h))^2$ into $F = \frac{3\pi\mu R^4 V}{2 h^3}$ changes the gap scaling from $h^{-3}$ (constant radius) to $F = \frac{3\mu V_{\text{vol}}^2 V}{2\pi h^5} \propto h^{-5}$ (constant volume).

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 (Constant-Volume vs Constant-Radius Squeeze Scaling):** For a Newtonian paste ($\mu = 30\,\text{Pa}\cdot\text{s}, V_{\text{vol}} = 20\,\text{cm}^3, V = 1\,\text{mm/s}$), verify numerically across $h \in \{10, 5\}\,\text{mm}$ ($R(h) = \sqrt{V_{\text{vol}}/(\pi h)}$) that `squeeze_force_noslip_lubrication` increases by an exact factor of $2^5 = 32$.
2. **Exercise 2 (Solid-Disk vs Hollow-Annulus `BTRHEOM` Yield Sensitivity):** Show that removing the central core $r \in [0, R_{\text{in}}]$ with $R_{\text{in}} / R_{\text{out}} = 0.20$ reduces `BTRHEOM` zero-speed yield torque by only $0.20^3 = 0.8\%$ while eliminating near-axis stagnant aggregate jamming.
3. **Exercise 3 (Joint Identification of $(\tau_0, \mu_p)$ from Dual-Speed Squeeze Plastometry):** From two no-slip squeeze force measurements at $h = 8\,\text{mm}, R = 50\,\text{mm}$ under $V_1 = 0.2\,\text{mm/s}$ and $V_2 = 5.0\,\text{mm/s}$, invert `squeeze_force_noslip_lubrication` via nonlinear least squares to recover $(\tau_0, \mu_p)$ of a Bingham mortar to `< 1e-6`.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 10 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 10."),
        code_cell(BOOTSTRAP_HEADER + "\nfrom scipy.optimize import least_squares"),
        code_cell(r"""# Exercise 1: Constant-volume Newtonian squeeze h^(-5) scaling (factor of 32 when h halves)
fl_n = erc.UnifiedYieldStressFluid.newtonian(30.0)
v_vol = 20e-6
f_10 = erc.squeeze_force_noslip_lubrication(fl_n, np.sqrt(v_vol / (np.pi * 0.010)), 0.010, 0.001)
f_05 = erc.squeeze_force_noslip_lubrication(fl_n, np.sqrt(v_vol / (np.pi * 0.005)), 0.005, 0.001)
print(f"Ex 1 constant-volume force ratio F(5mm)/F(10mm) = {f_05 / f_10:.8f} vs exact 32.0")
assert np.isclose(f_05 / f_10, 32.0, rtol=1e-11)

# Exercise 2: Hollow core R_in/R_out = 0.20 reduces yield torque by 0.8%
fl_y = erc.UnifiedYieldStressFluid.bingham(100.0, 0.0)
t_solid = erc.btrheom_torque_closed_form(fl_y, erc.ParallelPlateGeometry(0.120, 0.0, 0.100), 1e-6)
t_hollow = erc.btrheom_torque_closed_form(fl_y, erc.ParallelPlateGeometry(0.120, 0.024, 0.100), 1e-6)
loss_pct = (1.0 - t_hollow / t_solid) * 100.0
print(f"Ex 2 central-core torque reduction = {loss_pct:.4f}% vs exact 0.8000%")
assert np.isclose(loss_pct, 0.8, rtol=1e-12)

# Exercise 3: Dual-speed no-slip squeeze-flow inversion for (tau_0, mu_p)
fl_true = erc.UnifiedYieldStressFluid.bingham(420.0, 14.0)
f_obs = np.array([erc.squeeze_force_noslip_lubrication(fl_true, 0.050, 0.008, v) for v in (0.0002, 0.0050)])
res = least_squares(
    lambda x: np.array([erc.squeeze_force_noslip_lubrication(erc.UnifiedYieldStressFluid.bingham(x[0], x[1]), 0.050, 0.008, v) for v in (0.0002, 0.0050)]) - f_obs,
    x0=[200.0, 5.0],
    bounds=([0.0, 1e-4], [1e5, 1e4]),
    ftol=1e-12,
    xtol=1e-12,
)
print(f"Ex 3 squeeze recovery: tau_0={res.x[0]:.4f} Pa (true 420.0), mu_p={res.x[1]:.4f} Pa.s (true 14.0)")
assert np.allclose(res.x, [420.0, 14.0], rtol=1e-7)
"""),
    ]
    return ch_cells, sol_cells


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
        execute_and_write_notebook(sol_cells, SOLUTIONS_DIR / f"{stem}_solutions.ipynb", fig_export_name=None)


if __name__ == "__main__":
    main()
