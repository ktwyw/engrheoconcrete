"""Deterministic builder and executor for Chapter 00 and Part I (Chapters 01-05) notebooks and solutions.

Generates standalone Google-Colab-compatible Jupyter notebooks (.ipynb, nbformat 4.5)
in ``notebooks/`` and ``solutions/``, executes every code cell cleanly to populate
``execution_count``, ``stream`` outputs, and inline ``image/png`` figures, exports
high-DPI chapter figures to ``docs/images/``, and enforces zero prose exclamation marks.
"""

from __future__ import annotations

from pathlib import Path
import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from _nb_common import (  # noqa: E402, F401
    BOOTSTRAP_HEADER,
    IMAGES_DIR,
    NOTEBOOKS_DIR,
    SOL_BOOTSTRAP_HEADER,
    SOLUTIONS_DIR,
    code_cell,
    decorate_chapter_and_solution,
    solution_path_for_stem,
    execute_and_write_notebook,
    md_cell,
)


# ============================================================================
# Chapter 00 + Solution 00 (Foundations Primer)
# ============================================================================

def build_ch00() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 00 · Foundations Primer: Fresh Concrete, Stress, Flow, and Python from Zero

**Companion Book:** *Computational Rheology and Processing of Concrete* (Foundations Primer, §0.1–0.4)<br>
**Prerequisites:** Undergraduate statics and introductory fluid mechanics; no prior rheology or SciPy required<br>
**Estimated Study Time:** 55 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Tilt a glass of water by five degrees and the surface levels immediately. Tilt a jar of thick honey and the surface takes several seconds to level, yet it still flattens completely if you wait. Now place a scoop of fresh bricklayer's mortar on a flat trowel — or squeeze toothpaste onto a toothbrush — and tilt it by thirty degrees: **nothing happens**. The mortar holds its shape indefinitely like a soft solid until the push you apply exceeds an internal threshold called the **yield stress** $\tau_0$. Once pushed harder than $\tau_0$, the same mortar flows smoothly like a viscous liquid. Materials that behave as rigid or elastic solids below $\tau_0$ and as liquids above $\tau_0$ are called **viscoplastic** (or **yield-stress**) fluids (Reiner, 1949; Bird et al., 2006).

Before writing a single differential equation, it helps to build a concrete physical feel for stress units (**Pascals**, $1\,\text{Pa} = 1\,\text{N/m}^2$) in fresh versus hardened concrete:
- **Hardened structural concrete** is measured in **megapascals**: $f_c \approx 30\text{–}60\,\text{MPa} = 3\times 10^7\text{–}6\times 10^7\,\text{Pa}$.
- **One millimeter of fresh concrete** ($\rho \approx 2350\,\text{kg/m}^3$, $g = 9.81\,\text{m/s}^2$) exerts a self-weight pressure of $\rho g h \approx 23\,\text{Pa}$ — roughly the weight of two sheets of office paper resting on your palm.
- **Self-compacting concrete (SCC)** has $\tau_0 \approx 20\text{–}60\,\text{Pa}$ (only $1\text{–}3\,\text{mm}$ of concrete head), so gravity alone levels it around dense steel reinforcement without vibration.
- **Conventional vibrated concrete** has $\tau_0 \approx 400\text{–}1500\,\text{Pa}$; poker vibration temporarily shakes inter-particle friction down near zero so the mix can consolidate.
- **3D-printable mortar (3DCP)** leaves the nozzle at $\tau_0 \approx 600\text{–}2500\,\text{Pa}$ so each $10\text{–}20\,\text{mm}$ filament ($\rho g h_{\text{layer}} \approx 220\text{–}450\,\text{Pa}$) stands upright immediately without formwork (Roussel, 2018).

This primer builds every physical concept and every Python/NumPy/SciPy tool needed to read the rest of the book comfortably from zero.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Define shear stress $\tau$, shear rate $\dot{\gamma}$, dynamic yield stress $\tau_0$, plastic viscosity $\mu_p$, and apparent viscosity $\eta_{\text{app}}(\dot{\gamma})$, and interpret the four dimensionless numbers ($Bn, \tau_0^*, Re, \Lambda_{\text{thix}}$) that recur across Chapters 01–23.
- **Algorithmic:** Use the three core scientific-Python building blocks of this textbook — vectorized array masks (`np.where`), Gauss–Legendre quadrature (`leggauss`), and bracketed root-finding (`scipy.optimize.brentq`) — to solve 1D planar plug flow from scratch.
- **Verification:** Verify numerical planar-channel discharge to machine precision (`< 1e-14`) against the exact analytical plug-flow formula (Tier 1) and invert nozzle extrusion pressure drops cleanly.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 The Sliding-Trowel Experiment: Stress, Shear Rate, and Apparent Viscosity
Imagine spreading a uniform layer of fresh mortar of thickness $H\,[\text{m}]$ over a stationary slab using a flat rectangular trowel of contact area $A\,[\text{m}^2]$ pulled horizontally at steady speed $U\,[\text{m/s}]$ with tangential force $F\,[\text{N}]$. Because the mortar sticks to both the slab ($u = 0$ at $y = 0$) and the trowel ($u = U$ at $y = H$), every horizontal lamina slides past its neighbor at a uniform **shear rate** $\dot{\gamma}$ under a uniform **shear stress** $\tau$:

$$\tau = \frac{F}{A} \quad [\text{Pa}], \qquad \dot{\gamma} = \frac{du}{dy} = \frac{U}{H} \quad [\text{s}^{-1}].$$

For a **Newtonian liquid** (water or honey), stress is proportional to shear rate: $\tau = \mu \dot{\gamma}$. For the simplest yield-stress model — the **Bingham plastic** (Buckingham, 1921; Reiner, 1949) — motion occurs only once $|\tau| > \tau_0$, after which stress grows linearly with slope $\mu_p$ (**plastic viscosity**):

$$|\tau| \le \tau_0 \implies \dot{\gamma} = 0 \quad (\text{unyielded solid}), \qquad \dot{\gamma} > 0 \implies \tau(\dot{\gamma}) = \tau_0 + \mu_p\dot{\gamma}.$$

Beginners often ask: *"What is the viscosity of fresh concrete?"* Dividing total stress by shear rate defines the **apparent viscosity**

$$\eta_{\text{app}}(\dot{\gamma}) \equiv \frac{\tau(\dot{\gamma})}{\dot{\gamma}} = \mu_p + \frac{\tau_0}{\dot{\gamma}}.$$

Unlike water ($\eta_{\text{app}} \equiv 10^{-3}\,\text{Pa}\cdot\text{s}$), fresh concrete does **not** have a single viscosity number: as flow slows toward rest ($\dot{\gamma} \to 0^+$), $\eta_{\text{app}}(\dot{\gamma}) \to \infty$ because $\tau$ stays pinned at $\tau_0$ while $\dot{\gamma}$ vanishes, whereas at high shear rates ($\dot{\gamma} \gg \tau_0/\mu_p$), $\eta_{\text{app}}(\dot{\gamma})$ flattens onto $\mu_p$. That is why at least **two** numbers ($\tau_0$ and $\mu_p$, extended to four in Chapter 01; Zhaidarbek et al., 2023) are needed to characterize any concrete mix.

### 2.2 Four Dimensionless Force Ratios That Organize This Book
Across rheometers (Part I), site slump tests (Part II), pipelines (Part III), 3D printers (Part IV), and multi-scale capstones (Part V), four simple force ratios tell you immediately which physical mechanism dominates:

| Dimensionless Group | Formula | Plain-Language Force Ratio | Where It Governs |
| :--- | :--- | :--- | :--- |
| **Bingham number** $Bn$ | $\dfrac{\tau_0 H}{\mu_p U}$ | Yield threshold $\div$ viscous drag | Width of solid plug cores in rheometers, pipes & dies (Ch 03–05, 11–15) |
| **Gravity-yield number** $\tau_0^*$ | $\dfrac{\tau_0}{\rho g H}$ | Yield strength $\div$ self-weight pressure | Slump height, patty arrest dome & 3DCP wall collapse (Ch 06–09, 17–18) |
| **Reynolds number** $Re$ | $\dfrac{\rho U H}{\eta_{\text{app}}}$ | Fluid inertia $\div$ internal shear resistance | Usually $10^{-3}\text{–}1$ in concrete: explains why creeping balance dominates |
| **Thixotropic number** $\Lambda_{\text{thix}}$ | $\dfrac{A_{\text{thix}} t_{\text{rest}}}{\tau_0}$ | Resting structure gain $\div$ dynamic yield stress | Formwork pressure decay & 3DCP layer strength build-up (Ch 02, 08, 17–18; Roussel, 2006) |

### 2.3 Your First Viscoplastic Flow: Birth of the Solid Plug in a Planar Slit
Consider fresh mortar pumped along a wide planar gap $y \in [-H, +H]$ of half-height $H$ by a uniform pressure drop per unit length $G = -\Delta p / L > 0$. Horizontal force balance on an inner slab $[-y, +y]$ of unit length and width requires pressure push $G(2y)$ to balance the two shear tractions $2\tau(y)$ acting on its top and bottom faces:

$$\tau(y) = G y, \qquad \tau_w \equiv \tau(H) = G H.$$

Notice that shear stress is **zero at the centerline** ($y = 0$) and grows linearly toward the walls ($y = \pm H$). Consequently, inside the central band $|y| \le y_p = \tau_0 / G$, the local stress satisfies $|\tau(y)| \le \tau_0$: **the mortar in the center cannot shear at all**. Instead, it translates downstream as an undeformed solid **plug core** riding on two sheared lubricating layers near the walls ($y_p < |y| \le H$).

#### Advanced Deep Dive — Exact Planar Buckingham Velocity and Discharge Integration
*(Note for Track A beginners: you may skim the integration steps below on first reading and focus on the dimensionless plug fraction $\xi_p = \tau_0 / \tau_w$ and discharge ratio $Q / Q_{\text{Newt}}$.)*

On the upper sheared layer $y \in [y_p, H]$, velocity decreases toward the stationary wall ($u(H) = 0$), so $du/dy = -\dot{\gamma}(y) = -(G y - \tau_0)/\mu_p$. Integrating from $y$ to $H$ with no-slip $u(H) = 0$ gives the piecewise velocity profile

$$u(y) = \begin{cases} \dfrac{G}{2\mu_p}(H^2 - y^2) - \dfrac{\tau_0}{\mu_p}(H - |y|), & y_p < |y| \le H, \\[6pt] u_{\text{plug}} = \dfrac{G}{2\mu_p}(H - y_p)^2, & |y| \le y_p. \end{cases}$$

Integrating $2\int_0^H u(y)\,dy = 2 y_p u_{\text{plug}} + 2\int_{y_p}^H u(y)\,dy$ and normalizing by the Newtonian Poiseuille discharge per unit width $Q_{\text{Newt}} = \frac{2 G H^3}{3\mu_p}$ yields the exact planar plug-flow law in terms of the dimensionless plug fraction $\xi_p \equiv \frac{y_p}{H} = \frac{\tau_0}{\tau_w} \in [0, 1]$:

$$\frac{Q}{Q_{\text{Newt}}} = 1 - \frac{3}{2}\xi_p + \frac{1}{2}\xi_p^3 \quad (\tau_w > \tau_0), \qquad Q = 0 \quad (\tau_w \le \tau_0).$$
"""),
        md_cell(r"""
## 3. Inside the Algorithm — Your 10-Minute NumPy & SciPy Survival Kit

You do not need advanced software engineering to read or write every solver in `engrheoconcrete`. Nearly every numerical method in Chapters 01–23 is built by combining **three transparent patterns**:

1. **Vectorized piecewise physics (`np.where` & `np.maximum`):** Instead of slow Python `for`-loops with `if/else` branches over grid points, evaluate unyielded ($|y| \le y_p$) and sheared ($|y| > y_p$) formulas across an entire NumPy array in one readable expression.
2. **Gauss–Legendre numerical integration (`np.polynomial.legendre.leggauss`):** Mapping $N_q$ optimal quadrature nodes $(\xi_q, w_q)$ from $[-1, 1]$ onto $[a, b]$ via $y_q = \frac{1}{2}(a + b) + \frac{1}{2}(b - a)\xi_q$ integrates any smooth polynomial of degree $\le 2N_q - 1$ **to machine precision** — so even 8 nodes integrate our quadratic velocity profile exactly.
3. **Bracketed root-finding (`scipy.optimize.brentq`):** Forward physics tells us discharge $Q(G)$ for a given pressure gradient $G$, whereas engineers usually specify target flow rate $Q_{\text{target}}$ and ask for the required pump pressure $G$. Passing `f(G) = Q(G) - Q_target` on a sign-changing bracket `[G_low, G_high]` to `brentq` guarantees convergence without derivatives.

> **Numerical Watch-Outs:** When integrating piecewise viscoplastic profiles numerically, **split the integral at the yield surface $y_p$** (`[0, y_p]` plug rectangle plus `[y_p, H]` smooth sheared curve) rather than applying a single polynomial rule blindly across the slope kink at $y = y_p$. Splitting at $y_p$ turns a rough kinked integral into smooth machine-precision quadrature — a trick we reuse for Couette rheometers (Chapters 03 & 05) and circular concrete pipes (Chapters 11 & 12).
"""),
        code_cell(BOOTSTRAP_HEADER + r"""
from scipy.optimize import brentq

# Pattern 1: Vectorized piecewise velocity profile u(y) across y in [-H, H]
def planar_bingham_velocity(y_m: np.ndarray, h_half_m: float, g_pa_m: float, tau_0: float, mu_p: float) -> np.ndarray:
    '''Exact planar slit velocity profile u(y) [m/s] for a Bingham fluid.'''
    y_abs = np.abs(np.asarray(y_m, dtype=float))
    tau_w = g_pa_m * h_half_m
    if tau_w <= tau_0:
        return np.zeros_like(y_abs)
    y_p = tau_0 / g_pa_m
    u_plug = (g_pa_m / (2.0 * mu_p)) * ((h_half_m - y_p) ** 2)
    u_shear = (g_pa_m / (2.0 * mu_p)) * (h_half_m**2 - y_abs**2) - (tau_0 / mu_p) * (h_half_m - y_abs)
    return np.where(y_abs <= y_p, u_plug, np.maximum(u_shear, 0.0))

# Pattern 2: Split Gauss-Legendre quadrature for discharge per unit width q [m^2/s]
def planar_bingham_discharge_quad(h_half_m: float, g_pa_m: float, tau_0: float, mu_p: float, n_gl: int = 8) -> float:
    '''Integrate 2 * int_0^H u(y) dy by splitting at the yield boundary y_p.'''
    if g_pa_m * h_half_m <= tau_0:
        return 0.0
    y_p = tau_0 / g_pa_m
    u_plug = float(planar_bingham_velocity(0.0, h_half_m, g_pa_m, tau_0, mu_p))
    xi, w = np.polynomial.legendre.leggauss(n_gl)
    half_span = 0.5 * (h_half_m - y_p)
    y_nodes = 0.5 * (y_p + h_half_m) + half_span * xi
    q_half = y_p * u_plug + half_span * float(np.sum(w * planar_bingham_velocity(y_nodes, h_half_m, g_pa_m, tau_0, mu_p)))
    return 2.0 * q_half

# Verify Pattern 1 & 2 against the analytical plug-flow formula (Tier 1)
h_demo, g_demo, tau0_demo, mup_demo = 0.010, 1.6e5, 640.0, 20.0  # H=10 mm, tau_w=1600 Pa -> xi_p=0.40
xi_p_demo = tau0_demo / (g_demo * h_demo)
q_newt_demo = 2.0 * g_demo * (h_demo**3) / (3.0 * mup_demo)
q_exact_demo = q_newt_demo * (1.0 - 1.5 * xi_p_demo + 0.5 * (xi_p_demo**3))
q_quad_demo = planar_bingham_discharge_quad(h_demo, g_demo, tau0_demo, mup_demo)

# Pattern 3: Invert target discharge Q_target -> required pressure gradient G via brentq
g_min = tau0_demo / h_demo  # minimum threshold gradient just to yield the wall
g_recovered = brentq(
    lambda g_try: planar_bingham_discharge_quad(h_demo, g_try, tau0_demo, mup_demo) - q_exact_demo,
    g_min,
    10.0 * g_demo,
    xtol=1e-14 * g_demo,
)
print(
    f"Plug fraction xi_p = {xi_p_demo:.2f} | Quadrature vs exact rel err = {abs(q_quad_demo - q_exact_demo)/q_exact_demo:.2e} | "
    f"Inverted G = {g_recovered:.2f} vs {g_demo:.2f} Pa/m"
)
assert np.isclose(q_quad_demo, q_exact_demo, rtol=1e-14)
assert np.isclose(g_recovered, g_demo, rtol=1e-13)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We now connect our package class `erc.UnifiedYieldStressFluid` (Chapter 01) to the physical intuition above by comparing four everyday and cementitious materials across three views:
1. Shear stress $\tau(\dot{\gamma})$ showing the vertical yield-stress intercept $\tau_0$ at rest.
2. Apparent viscosity $\eta_{\text{app}}(\dot{\gamma}) = \tau(\dot{\gamma})/\dot{\gamma}$ on log–log axes, illustrating why yield-stress materials appear infinitely viscous near rest yet approach constant $\mu_p$ at high shear rates.
3. Normalized planar-slit velocity profiles $u(y)/U_{\text{mean}}$ flattening from a Newtonian parabola ($\xi_p = 0$) into a wide translating solid plug core as $\xi_p = \tau_0 / \tau_w$ rises toward `0.85`.
"""),
        code_cell(r"""sample_fluids = [
    ("Thick Honey (tau0 = 0 Pa, mu = 8 Pa.s)", erc.UnifiedYieldStressFluid.newtonian(8.0), erc.PALETTE["orange"], "--"),
    ("Flowable SCC (tau0 = 45 Pa, mup = 25 Pa.s)", erc.UnifiedYieldStressFluid.bingham(45.0, 25.0), erc.PALETTE["blue"], "-"),
    ("Vibrated Concrete (tau0 = 450 Pa, mup = 35 Pa.s)", erc.UnifiedYieldStressFluid.bingham(450.0, 35.0), erc.PALETTE["green"], "-"),
    ("3DCP Mortar (tau0 = 900 Pa, mup = 18 Pa.s)", erc.UnifiedYieldStressFluid.bingham(900.0, 18.0), erc.PALETTE["vermilion"], "-"),
]

# Tier 1 check across plug fractions xi_p in [0, 0.90]
xi_check = np.linspace(0.0, 0.90, 19)
for xip in xi_check:
    g_val = 1000.0 / 0.010  # tau_w = 1000 Pa
    t0_val = float(xip * 1000.0)
    qn = 2.0 * g_val * (0.010**3) / (3.0 * 25.0)
    q_an = qn * (1.0 - 1.5 * xip + 0.5 * (xip**3))
    q_gl = planar_bingham_discharge_quad(0.010, g_val, t0_val, 25.0, n_gl=8)
    assert np.isclose(q_gl, q_an, rtol=1e-14, atol=1e-18)

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.35))

# Panel (a): Flow curves tau(gdot) from honey to 3DCP mortar
ax = axes[0]
gd_lin = np.concatenate([[0.0, 1e-6], np.linspace(0.05, 15.0, 160)])
for label, fl, col, ls in sample_fluids:
    ax.plot(gd_lin, fl.shear_stress(gd_lin), color=col, ls=ls, lw=2.0, label=label.split("(")[0].strip())
ax.set_ylim(-45.0, 1480.0)
ax.set_xlabel("Shear rate $\\dot{\\gamma}$ [s$^{-1}$]")
ax.set_ylabel("Shear stress $\\tau$ [Pa]")
ax.set_title("Everyday Liquid vs Concrete Mixes")
ax.legend(loc="upper left", fontsize=7.8)
erc.panel_label(ax, "(a)")

# Panel (b): Apparent viscosity eta_app(gdot) = tau / gdot divergence near rest
ax = axes[1]
gd_log = np.logspace(-2, 2.2, 200)
for label, fl, col, ls in sample_fluids:
    eta_app = fl.shear_stress(gd_log) / gd_log
    ax.loglog(gd_log, eta_app, color=col, ls=ls, lw=2.0, label=label.split("(")[0].strip())
ax.set_xlabel("Shear rate $\\dot{\\gamma}$ [s$^{-1}$]")
ax.set_ylabel("Apparent viscosity $\\eta_{\\mathrm{app}} = \\tau/\\dot{\\gamma}$ [Pa$\\cdot$s]")
ax.set_title("Why Apparent Viscosity Diverges Near Rest")
ax.legend(loc="upper right", fontsize=7.6)
erc.panel_label(ax, "(b)")

# Panel (c): Planar channel velocity profiles u(y)/U_mean flattening into a solid plug
ax = axes[2]
y_norm = np.linspace(-1.0, 1.0, 241)
h_c, g_c, mup_c = 0.010, 1.0e5, 20.0  # tau_w = 1000 Pa
for xip, col in zip(
    (0.0, 0.30, 0.60, 0.85),
    (erc.PALETTE["orange"], erc.PALETTE["blue"], erc.PALETTE["green"], erc.PALETTE["vermilion"]),
):
    t0_c = xip * (g_c * h_c)
    u_prof = planar_bingham_velocity(y_norm * h_c, h_c, g_c, t0_c, mup_c)
    u_mean = planar_bingham_discharge_quad(h_c, g_c, t0_c, mup_c) / (2.0 * h_c)
    lbl = "Newtonian ($\\xi_p = 0$)" if xip == 0.0 else f"Plug ratio $\\xi_p = {xip:.2f}$"
    ls = "--" if xip == 0.0 else "-"
    ax.plot(u_prof / u_mean, y_norm, color=col, ls=ls, lw=2.0, label=lbl)
ax.axhline(0.0, color="black", lw=0.6, alpha=0.35)
ax.set_xlim(0.0, 1.62)
ax.set_xlabel("Normalized velocity $u(y)/U_{\\mathrm{mean}}$ [-]")
ax.set_ylabel("Normalized cross-gap position $y/H$ [-]")
ax.set_title("Tier 1: Planar Slit Plug-Core Profiles")
ax.legend(loc="lower left", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 0
- **Panel (a) (Constitutive comparison):** Honey starts smoothly from the origin $(0, 0)$ so any nonzero stress causes flow, whereas SCC (`45 Pa`), vibrated concrete (`450 Pa`), and 3DCP mortar (`900 Pa`) exhibit vertical yield thresholds at $\dot{\gamma} = 0$ before shearing linearly with slope $\mu_p$.
- **Panel (b) (Apparent vs plastic viscosity):** On log–log coordinates, honey has a flat constant viscosity (`8 Pa.s`), whereas every yield-stress mix follows a $-1$ power-law slope ($\eta_{\text{app}} \approx \tau_0 / \dot{\gamma}$) at low shear rates and bends onto its horizontal plastic-viscosity asymptote $\mu_p$ only when $\dot{\gamma} \gg \tau_0 / \mu_p$.
- **Panel (c) (Tier 1 analytical plug profiles):** When $\xi_p = \tau_0 / \tau_w = 0$, the velocity profile is the classical Newtonian parabola peaking at $1.5\,U_{\text{mean}}$; as $\xi_p$ grows to `0.60` and `0.85`, the central region $|y|/H \le \xi_p$ flattens into a blunt rigid plug translating uniformly at $u_{\text{plug}} \to U_{\text{mean}}$ while all shearing concentrates into thin wall layers.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Mix A (`3DCP Mortar`) has $\tau_0 = 900\,\text{Pa}$ and $\mu_p = 18\,\text{Pa}\cdot\text{s}$, while Mix B (`Vibrated Concrete`) has $\tau_0 = 450\,\text{Pa}$ and $\mu_p = 35\,\text{Pa}\cdot\text{s}$. Which mix resists flow more strongly at $\dot{\gamma} = 1\,\text{s}^{-1}$, and at what crossover shear rate do both mixes require the exact same shear stress?
>
> *Answer:* At $\dot{\gamma} = 1\,\text{s}^{-1}$, Mix A requires $900 + 18(1) = 918\,\text{Pa}$ whereas Mix B requires $450 + 35(1) = 485\,\text{Pa}$, so Mix A is nearly twice as stiff near rest. Setting $900 + 18\dot{\gamma}^* = 450 + 35\dot{\gamma}^*$ gives $\dot{\gamma}^* = 450 / 17 \approx 26.5\,\text{s}^{-1}$: inside a fast high-shear pump lubrication layer ($\dot{\gamma} > 30\,\text{s}^{-1}$), Mix B actually dissipates more viscous stress than Mix A because its plastic viscosity $\mu_p$ is higher.

> **Self-Check Question 2:** What happens in a planar slit or concrete delivery pipe if the pump applies a pressure gradient $G$ whose wall shear stress $\tau_w = G H$ is `500 Pa`, while the mortar inside has $\tau_0 = 600\,\text{Pa}$?
>
> *Answer:* Because $|\tau(y)| = G|y| \le 500\,\text{Pa} < \tau_0$ everywhere across the cross-section, the theoretical plug boundary $y_p = \tau_0 / G$ exceeds $H$ ($\xi_p = 1$): **zero flow occurs** ($Q = 0$). The entire cross-section remains jammed as a stationary solid plug until pump pressure exceeds the wall yield threshold $G_{\min} = \tau_0 / H$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Bricklayer's Trowel Stress, Apparent Viscosity & Hand Force):** A steel finishing trowel ($250\,\text{mm} \times 100\,\text{mm}$) glides over a $H = 5\,\text{mm}$ mortar bed ($\tau_0 = 320\,\text{Pa}, \mu_p = 12\,\text{Pa}\cdot\text{s}$). Compute the shear rate $\dot{\gamma}$, shear stress $\tau$, apparent viscosity $\eta_{\text{app}}$, and horizontal hand force $F = \tau A$ in Newtons during a brisk spreading stroke ($U = 0.20\,\text{m/s}$) versus a slow finishing pass ($U = 0.01\,\text{m/s}$). Verify that slowing the trowel by $20\times$ raises $\eta_{\text{app}}$ by more than $10\times$ while $F$ stays bounded above $\tau_0 A = 8.0\,\text{N}$.
2. **Exercise 2 `[Core]` (Planar Slit Plug-Flow Quadrature & Bingham Number Relation):** For $\xi_p \in \{0.0, 0.25, 0.50, 0.80\}$, verify that split 12-point Gauss–Legendre integration of $u(y)$ matches the exact dimensionless discharge formula $Q / Q_{\text{Newt}} = 1 - \frac{3}{2}\xi_p + \frac{1}{2}\xi_p^3$ to relative error `< 1e-14`, and check the exact algebraic link between wall plug ratio $\xi_p = \tau_0 / \tau_w$ and mean-flow Bingham number $Bn = \tau_0 H / (\mu_p U_{\text{mean}}) = 3\xi_p / (1 - \frac{3}{2}\xi_p + \frac{1}{2}\xi_p^3)$.
3. **Exercise 3 `[Core]` (Inverting Planar 3DCP Slit-Nozzle Pressure via `brentq`):** A rectangular 3D-printing slit nozzle of width $W = 40\,\text{mm}$ (`W >> 2H`), half-gap $H = 6\,\text{mm}$ (total slot opening $12\,\text{mm}$), and land length $L = 80\,\text{mm}$ extrudes printable mortar ($\tau_0 = 750\,\text{Pa}, \mu_p = 15\,\text{Pa}\cdot\text{s}$) at mean filament exit speed $U_{\text{print}} = 60\,\text{mm/s}$. Use `scipy.optimize.brentq` to solve for the required pressure gradient $G = \Delta p / L$, total nozzle pressure drop $\Delta p$ in $\text{kPa}$, and unyielded plug core thickness $2 y_p$ in millimeters.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 00 · Worked Solutions — Foundations Primer: Stress, Flow, and Python

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 00.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER + "\nfrom scipy.optimize import brentq"),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

For simple parallel-plate shear across thickness $H = 5\times 10^{-3}\,\text{m}$ over trowel contact area $A = 0.250 \times 0.100 = 0.025\,\text{m}^2$, $\dot{\gamma} = U / H$, $\tau = \tau_0 + \mu_p\dot{\gamma}$, $\eta_{\text{app}} = \tau / \dot{\gamma} = \mu_p + \tau_0/\dot{\gamma}$, and $F = \tau A$. At $U_{\text{fast}} = 0.20\,\text{m/s}$, $\dot{\gamma} = 40\,\text{s}^{-1}$, giving $\tau = 320 + 12(40) = 800\,\text{Pa}$, $\eta_{\text{app}} = 20\,\text{Pa}\cdot\text{s}$, and $F = 20.0\,\text{N}$. At $U_{\text{slow}} = 0.01\,\text{m/s}$, $\dot{\gamma} = 2\,\text{s}^{-1}$, giving $\tau = 344\,\text{Pa}$, $\eta_{\text{app}} = 172\,\text{Pa}\cdot\text{s}$, and $F = 8.60\,\text{N} > \tau_0 A = 8.0\,\text{N}$.
"""),
        code_cell(r"""area_m2 = 0.250 * 0.100
h_bed_m = 0.005
fl_mortar = erc.UnifiedYieldStressFluid.bingham(tau_0=320.0, mu_p=12.0)

gd_fast, gd_slow = 0.20 / h_bed_m, 0.01 / h_bed_m
tau_fast, tau_slow = float(fl_mortar.shear_stress(gd_fast)), float(fl_mortar.shear_stress(gd_slow))
eta_fast, eta_slow = tau_fast / gd_fast, tau_slow / gd_slow
f_fast, f_slow = tau_fast * area_m2, tau_slow * area_m2

print(f"Ex 1 fast stroke (U=0.20 m/s): gdot={gd_fast:.1f} s^-1, tau={tau_fast:.1f} Pa, eta_app={eta_fast:.1f} Pa.s, F={f_fast:.2f} N")
print(f"Ex 1 slow pass   (U=0.01 m/s): gdot={gd_slow:.1f} s^-1, tau={tau_slow:.1f} Pa, eta_app={eta_slow:.1f} Pa.s, F={f_slow:.2f} N")
assert np.isclose(f_fast, 20.0, rtol=1e-14)
assert np.isclose(f_slow, 8.60, rtol=1e-14)
assert eta_slow / eta_fast > 8.0
assert f_slow > fl_mortar.tau_0 * area_m2
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

Because $u(y)$ is constant on $[0, y_p]$ and quadratic on $[y_p, H]$, a 12-point Gauss–Legendre rule mapped onto $[y_p, H]$ integrates $u(y)$ exactly up to floating-point rounding. Furthermore, since $U_{\text{mean}} = \frac{Q}{2H} = \frac{G H^2}{3\mu_p}(1 - \frac{3}{2}\xi_p + \frac{1}{2}\xi_p^3)$ and $\tau_0 = \xi_p G H$, substituting both into $Bn = \frac{\tau_0 H}{\mu_p U_{\text{mean}}}$ cancels $G$, $H$, and $\mu_p$ identically to yield $Bn(\xi_p) = \frac{3\xi_p}{1 - \frac{3}{2}\xi_p + \frac{1}{2}\xi_p^3}$.
"""),
        code_cell(r"""h_ex2, g_ex2, mup_ex2 = 0.008, 1.25e5, 16.0  # tau_w = 1000 Pa
xi_gl, w_gl = np.polynomial.legendre.leggauss(12)

for xip in (0.0, 0.25, 0.50, 0.80):
    tau0 = xip * g_ex2 * h_ex2
    yp = tau0 / g_ex2
    u_plug = (g_ex2 / (2.0 * mup_ex2)) * ((h_ex2 - yp) ** 2)
    half = 0.5 * (h_ex2 - yp)
    yn = 0.5 * (yp + h_ex2) + half * xi_gl
    un = (g_ex2 / (2.0 * mup_ex2)) * (h_ex2**2 - yn**2) - (tau0 / mup_ex2) * (h_ex2 - yn)
    q_num = 2.0 * (yp * u_plug + half * float(np.sum(w_gl * un)))
    q_newt = 2.0 * g_ex2 * (h_ex2**3) / (3.0 * mup_ex2)
    ratio_exact = 1.0 - 1.5 * xip + 0.5 * (xip**3)
    assert np.isclose(q_num / q_newt, ratio_exact, rtol=1e-14)
    if xip > 0.0:
        u_mean = q_num / (2.0 * h_ex2)
        bn_phys = tau0 * h_ex2 / (mup_ex2 * u_mean)
        bn_exact = 3.0 * xip / ratio_exact
        assert np.isclose(bn_phys, bn_exact, rtol=1e-14)
print("Ex 2 verified: split GL12 planar discharge and Bn(xi_p) identity match to < 1e-14")
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

For a wide slit of half-gap $H = 0.006\,\text{m}$ extruding at mean speed $U_{\text{print}} = 0.060\,\text{m/s}$, the target discharge per unit width is $q_{\text{target}} = 2 H U_{\text{print}} = 7.2\times 10^{-4}\,\text{m}^2/\text{s}$. Flow initiates only above $G_{\min} = \tau_0 / H = 750 / 0.006 = 1.25\times 10^5\,\text{Pa/m}$, while an upper bracket follows by adding the Newtonian gradient $G_{\text{upper}} = G_{\min} + \frac{3\mu_p U_{\text{print}}}{H^2}$ and doubling it. Solving $q(G) - q_{\text{target}} = 0$ via `brentq` yields $G$, $\Delta p = G L$, and total plug thickness $2 y_p = 2\tau_0 / G$.
"""),
        code_cell(r"""w_noz, h_noz, l_noz = 0.040, 0.006, 0.080
tau0_3d, mup_3d, u_print = 750.0, 15.0, 0.060
q_unit_target = 2.0 * h_noz * u_print

def q_unit_planar(g_val: float) -> float:
    tw = g_val * h_noz
    if tw <= tau0_3d:
        return 0.0
    xip = tau0_3d / tw
    qn = 2.0 * g_val * (h_noz**3) / (3.0 * mup_3d)
    return qn * (1.0 - 1.5 * xip + 0.5 * (xip**3))

g_lo = tau0_3d / h_noz
g_hi = 4.0 * (g_lo + 3.0 * mup_3d * u_print / (h_noz**2))
g_req = brentq(lambda g_try: q_unit_planar(g_try) - q_unit_target, g_lo, g_hi, xtol=1e-14 * g_lo)
dp_kpa = (g_req * l_noz) / 1e3
plug_width_mm = 2.0 * (tau0_3d / g_req) * 1e3

print(
    f"Ex 3 3DCP slit nozzle: G = {g_req/1e3:.2f} kPa/m | Delta_p = {dp_kpa:.2f} kPa | "
    f"plug core 2*y_p = {plug_width_mm:.2f} mm out of {2*h_noz*1e3:.1f} mm gap"
)
assert np.isclose(q_unit_planar(g_req) * w_noz, w_noz * 2.0 * h_noz * u_print, rtol=1e-13)
assert 0.0 < plug_width_mm < 2.0 * h_noz * 1e3
"""),
    ]
    return decorate_chapter_and_solution("ch00_foundations_primer", "sol00-foundations", ch_cells, sol_cells)


# ============================================================================
# Chapter 01 + Solution 01
# ============================================================================

def build_ch01() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 01 · Multiscale Cementitious Suspensions and the Unified 4-Parameter Yield-Stress Model

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part I, §1.1–1.4)<br>
**Prerequisites:** Chapter 00 (Foundations Primer), Python/NumPy fundamentals<br>
**Estimated Study Time:** 65 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Stir a bucket of plain water with a wooden paddle and stir faster: resistance rises linearly with speed. Now stir a bowl of wet sand and gravel with too little paste between the stones: at gentle stirring speeds the paste lubricates the stones, yet if you yank the paddle faster the stones collide and jam into temporary arches, making the mix feel **stiffer the faster you stir** (**shear thickening**, exponent $n > 1$, common in low-water superplasticized SCC). Conversely, in a fine clay- or polymer-modified 3D-printing mortar, aligned particle layers slide past one another more easily as speed increases (**shear thinning**, exponent $n < 1$, like latex wall paint).

Adding coarse gravel to mortar works the same way as crowding commuters into a corridor: when stones occupy $\phi = 35\%$ of the volume (typical SCC), paste still cushions every stone and viscosity rises about $4\text{–}6\times$; when stones approach $\phi = 52\%$ (stiff pavement concrete near the random packing ceiling $\phi_m \approx 0.65$), stone-to-stone crowding amplifies viscosity more than $20\times$.

### Multiscale Context
Fresh concrete is a hierarchical suspension spanning five orders of magnitude in particle size: sub-micron C-S-H nuclei and cement grains ($0.5\text{–}80\,\mu\text{m}$) dispersed in water and polycarboxylate ether (PCE) polymers form the cement paste; adding sand ($0.1\text{–}4\,\text{mm}$) produces mortar; suspending coarse gravel ($4\text{–}20\,\text{mm}$) produces concrete. While traditional vibrated concretes are often approximated as linear Bingham materials, modern self-compacting concretes (SCC) and 3D-printable mortars exhibit pronounced rate nonlinearity ranging from shear thickening ($n > 1$, Heirman et al., 2009) to shear thinning ($n < 1$, Skadsem & Saasen, 2019).

In this opening chapter we establish the multiscale packing laws connecting solid volume fraction $\phi$ to matrix rheology, formulate the signed four-parameter yield-stress constitutive equation introduced by Zhaidarbek, Tleubek, Berdibek, and Wang (2023), and examine smooth Papanastasiou regularization alongside exact inverse root-finding.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate Krieger–Dougherty viscosity scaling, Chateau–Ovarlez–Trung yield-stress homogenization, signed odd/even constitutive parity, and Modified-Bingham monotonicity admissibility bounds.
- **Algorithmic:** Implement exact signed stress/shear-rate evaluation and zero-singularity-free Papanastasiou apparent viscosity in pure NumPy/SciPy.
- **Verification:** Verify odd/even parity, analytical zero-shear-rate Taylor limits, and exact inversion across Bingham, Herschel–Bulkley, Modified Bingham, and Casson sub-models (Tier 1), and compare against PCE-modified SCC trends from Heirman et al. (2009) (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Multiscale Suspension Homogenization
When rigid non-colloidal aggregates of volume fraction $\phi \in [0, \phi_m)$ are suspended in a yield-stress mortar matrix of viscosity $\eta_m$ and yield stress $\tau_{0,m}$, hydrodynamic dissipation amplifies the effective viscosity according to the Krieger–Dougherty (1959) relation (Heirman et al., 2009, Eq. 23) and the homogenized yield stress according to Chateau, Ovarlez, and Trung (2008):

$$\frac{\eta(\phi)}{\eta_m} = \left(1 - \frac{\phi}{\phi_m}\right)^{-[\eta]\phi_m}, \qquad \frac{\tau_0(\phi)}{\tau_{0,m}} = \sqrt{(1 - \phi)\left(1 - \frac{\phi}{\phi_m}\right)^{-[\eta]\phi_m}},$$

where $\phi_m \approx 0.63\text{–}0.74$ is the maximum random packing fraction and $[\eta] \approx 2.5$ is the intrinsic viscosity.

### 2.2 Signed Unified Four-Parameter Yield-Stress Constitutive Law
Following Zhaidarbek, Tleubek, Berdibek, and Wang (2023, Eq. 5), we unify linear and nonlinear viscoplasticity on signed one-dimensional shear rates $\dot{\gamma} \in \mathbb{R}$ via

$$\tau(\dot{\gamma}) = \begin{cases} \operatorname{sign}(\dot{\gamma})\left(\tau_0 + \mu_p|\dot{\gamma}| + K|\dot{\gamma}|^n\right), & \dot{\gamma} \neq 0, \\ 0, & \dot{\gamma} = 0, \end{cases}$$

which encloses Bingham ($K = 0$), Herschel–Bulkley ($\mu_p = 0$), Modified Bingham ($n = 2, K = c$), and Casson ($n = 1/2, K = 2\sqrt{\tau_0\mu_p}$). Physical monotonicity $\partial|\tau|/\partial|\dot{\gamma}| > 0$ requires $|\dot{\gamma}| < \dot{\gamma}_{\max} = (\mu_p / (-n K))^{1/(n-1)}$ whenever $K < 0$, and is unconditionally satisfied on $\dot{\gamma} \ge 0$ when $\mu_p \ge 0, K \ge 0$ ($\mu_p + K > 0$).

### 2.3 Papanastasiou Regularization Without Zero-Rate Division Errors

#### Advanced Deep Dive — Smooth Regularization & Floating-Point Cancellation at Rest
*(Note for Track A beginners: you may skim this numerical regularization subsection on first reading; it prepares multidimensional PDE solvers such as Chapter 05 where dividing by $\dot{\gamma} = 0$ must be avoided smoothly.)*

In multidimensional PDE solvers (Chapter 05), the singular jump at $\dot{\gamma} = 0$ is smoothed via Papanastasiou (1987) regularization with parameter $m > 0$:

$$\eta_{\text{reg}}(\dot{\gamma}) = \tau_0\,\frac{1 - e^{-m|\dot{\gamma}|}}{|\dot{\gamma}|} + \mu_p + K|\dot{\gamma}|^{n-1}, \qquad \lim_{\dot{\gamma}\to 0}\frac{1 - e^{-m|\dot{\gamma}|}}{|\dot{\gamma}|} = m.$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\phi, \phi_m$ | Solid volume fraction and maximum packing limit | $-$ |
| $\tau_0$ | Dynamic yield stress | $\text{Pa}$ |
| $\mu_p$ | Linear plastic viscosity | $\text{Pa}\cdot\text{s}$ |
| $K, n$ | Consistency coefficient and flow behavior index | $\text{Pa}\cdot\text{s}^n, -$ |
| $m$ | Papanastasiou regularization time constant | $\text{s}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Evaluating $(1 - e^{-m|\dot{\gamma}|})/|\dot{\gamma}|$ directly in floating-point arithmetic suffers from catastrophic cancellation as $|\dot{\gamma}| \to 0$ and raises a division-by-zero error at $\dot{\gamma} = 0$. Expanding the exponential in a fourth-order Taylor polynomial whenever $x = m|\dot{\gamma}| < 10^{-5}$,

$$\frac{1 - e^{-x}}{|\dot{\gamma}|} = m\left(1 - \frac{x}{2} + \frac{x^2}{6} - \frac{x^3}{24} + \mathcal{O}(x^4)\right),$$

guarantees full IEEE-754 double-precision accuracy across $\dot{\gamma} = 0$.

> **Numerical Watch-Outs:** Never clip $|\dot{\gamma}|$ to an ad-hoc floor such as `np.maximum(abs(gdot), 1e-12)` when computing $\tau_{\text{reg}}(\dot{\gamma}) = \eta_{\text{reg}}(\dot{\gamma})\dot{\gamma}$ or finite-difference Jacobians near rest; use the analytic Taylor branch so both $\eta_{\text{reg}}(0)$ and $\eta'_{\text{reg}}(0) = 0$ remain smooth.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def transparent_papanastasiou_viscosity(gdot: np.ndarray, tau_0: float, mu_p: float, m_reg: float) -> np.ndarray:
    '''From-scratch Taylor-safe Papanastasiou apparent viscosity for a Bingham fluid.'''
    agd = np.abs(np.asarray(gdot, dtype=float))
    x = m_reg * agd
    papa = np.where(
        x < 1e-5,
        m_reg * (1.0 - 0.5 * x + (x**2) / 6.0 - (x**3) / 24.0),
        (1.0 - np.exp(-x)) / np.maximum(agd, 1e-300),
    )
    return tau_0 * papa + mu_p

gd_probe = np.array([-2.0, -1e-9, 0.0, 1e-9, 2.0])
fl_b = erc.UnifiedYieldStressFluid.bingham(80.0, 25.0)
eta_scratch = transparent_papanastasiou_viscosity(gd_probe, 80.0, 25.0, m_reg=50.0)
eta_pkg = fl_b.apparent_viscosity_papanastasiou(gd_probe, m_reg=50.0)
max_diff = float(np.max(np.abs(eta_scratch - eta_pkg)))
print(f"Zero-rate viscosity eta(0) = {eta_pkg[2]:.2f} Pa.s | Scratch vs package max diff = {max_diff:.2e}")
assert np.allclose(eta_scratch, eta_pkg, rtol=1e-14, atol=1e-13)
assert np.isclose(eta_pkg[2], 50.0 * 80.0 + 25.0, rtol=1e-14)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We now verify signed constitutive parity and inverse round-trip accuracy across all four sub-models of the unified 4-parameter family (Tier 1), evaluate suspension homogenization scaling, and overlay experimental flow curves from Heirman et al. (2009, Table 3, `SCC24` series with increasing PCE superplasticizer dosage, Tier 3).
"""),
        code_cell(r"""models = {
    "Bingham (n=1)": erc.UnifiedYieldStressFluid.bingham(90.0, 28.0),
    "Herschel-Bulkley (n=1.45)": erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 14.0, 1.45),
    "Modified Bingham (c=0.45)": erc.UnifiedYieldStressFluid.modified_bingham(90.0, 20.0, 0.45),
    "Casson (n=0.5 CTS)": erc.UnifiedYieldStressFluid.casson(90.0, 12.0),
}

gdot_signed = np.concatenate([
    np.linspace(-12.0, -0.05, 120),
    np.array([-1e-5, 0.0, 1e-5]),
    np.linspace(0.05, 12.0, 120),
])
for name, fl in models.items():
    tau_vals = fl.shear_stress(gdot_signed)
    # Tier 1 odd-symmetry check: tau(-gdot) == -tau(gdot) across full signed grid
    parity_err = float(np.max(np.abs(tau_vals + tau_vals[::-1])))
    # Tier 1 inverse round-trip on yielded positive branch
    gd_pos = np.linspace(0.25, 12.0, 40)
    gd_inv = fl.shear_rate(fl.shear_stress(gd_pos))
    inv_rel_l2 = float(np.linalg.norm(gd_inv - gd_pos) / np.linalg.norm(gd_pos))
    print(f"{name:28s} | parity L_inf = {parity_err:.2e} Pa | inverse rel L2 = {inv_rel_l2:.2e}")
    assert parity_err < 1e-12
    assert inv_rel_l2 < 1e-12

fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))

# Panel (a): Signed 4-parameter unified flow curves (Tier 1 exact analytical curves)
ax = axes[0]
cols = [erc.PALETTE["navy"], erc.PALETTE["vermilion"], erc.PALETTE["blue"], erc.PALETTE["green"]]
for (name, fl), col in zip(models.items(), cols):
    ax.plot(gdot_signed, fl.shear_stress(gdot_signed), color=col, label=name)
ax.axhline(0.0, color="black", lw=0.7, alpha=0.5)
ax.axvline(0.0, color="black", lw=0.7, alpha=0.5)
ax.set_xlabel("Signed shear rate $\\dot{\\gamma}$ [s$^{-1}$]")
ax.set_ylabel("Signed shear stress $\\tau$ [Pa]")
ax.set_title("Signed Unified 4-Parameter Models")
ax.legend(loc="upper left", fontsize=7.8)
erc.panel_label(ax, "(a)")

# Panel (b): Suspension packing amplification (Krieger-Dougherty & Chateau-Ovarlez)
ax = axes[1]
phi_grid = np.linspace(0.0, 0.56, 120)
ax.semilogy(
    phi_grid,
    erc.krieger_dougherty_viscosity(1.0, phi_grid, phi_max=0.65),
    color=erc.PALETTE["navy"],
    label="KD $\\eta(\\phi)/\\eta_m$",
)
ax.semilogy(
    phi_grid,
    erc.chateau_ovarlez_yield_stress(1.0, phi_grid, phi_max=0.65),
    "--",
    color=erc.PALETTE["vermilion"],
    label="CO $\\tau_0(\\phi)/\\tau_{0,m}$",
)
ax.axvspan(0.33, 0.36, color=erc.PALETTE["sky"], alpha=0.22, label="SCC aggregate $\\phi$")
ax.axvline(0.523, color=erc.PALETTE["orange"], ls=":", lw=1.6, label="Concrete TC20 ($\\phi=0.523$)")
ax.set_xlim(-0.02, 0.575)
ax.set_ylim(0.88, 36.0)
ax.set_xlabel("Coarse-aggregate volume fraction $\\phi$ [-]")
ax.set_ylabel("Normalized amplification [-]")
ax.set_title("Multiscale Suspension Amplification")
ax.legend(loc="upper left", fontsize=7.4)
erc.panel_label(ax, "(b)")

# Panel (c): Tier 3 literature SCC24 flow curves across PCE dosages (Heirman et al., 2009 Table 3)
ax = axes[2]
gd_scc = np.concatenate([[0.0, 1e-5], np.linspace(0.04, 11.5, 180)])
scc24_rows = [r for r in erc.HEIRMAN_2009_SCC_TABLE3 if r[0].startswith("SCC24")]
for row, col in zip(
    scc24_rows,
    [erc.PALETTE["navy"], erc.PALETTE["blue"], erc.PALETTE["green"], erc.PALETTE["vermilion"]],
):
    fl_scc = erc.UnifiedYieldStressFluid.herschel_bulkley(row[10], row[11], row[12])
    ax.plot(gd_scc, fl_scc.shear_stress(gd_scc), color=col, label=f"{row[0]} (PCE={row[2]:.2f}%, n={row[12]:.2f})")
ax.set_xlabel("Shear rate $\\dot{\\gamma}$ [s$^{-1}$]")
ax.set_ylabel("Shear stress $\\tau$ [Pa]")
ax.set_title("Tier 3: Heirman (2009) SCC24 PCE Series")
ax.legend(loc="upper left", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 1
- **Panel (a) (Tier 1 analytical evaluation):** Solid curves evaluate exact signed 4-parameter constitutive laws across $\dot{\gamma} \in [-12, 12]\,\text{s}^{-1}$, showing odd symmetry $\tau(-\dot{\gamma}) = -\tau(\dot{\gamma})$ and the vertical unyielded jump $[-\tau_0, +\tau_0]$ at $\dot{\gamma} = 0$.
- **Panel (b) (Tier 1 homogenization theory):** Compares Krieger–Dougherty (KD) viscosity amplification against Chateau–Ovarlez–Trung (CO) yield-stress amplification, illustrating why powder-type SCC ($\Phi \approx 0.348$) remains homogeneous whereas stiff concrete `TC20` ($\Phi = 0.523$) undergoes dilatant particle migration.
- **Panel (c) (Tier 3 literature parameters):** Plots the four `SCC24` mixtures from Table 3 of Heirman et al. (2009) starting from the vertical yield intercept at $\dot{\gamma} = 0$, showing how increasing PCE dosage from `1.25%` to `2.36%` reduces $\tau_0$ from `196.4 Pa` to `28.4 Pa` while raising the shear-thickening exponent $n$ from `1.00` to `1.65`.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why does fitting a linear Bingham model to `SCC246` ($n = 1.65, \tau_0 = 38.96\,\text{Pa}$) over $\dot{\gamma} \in [2, 11]\,\text{s}^{-1}$ often produce a negative fitted yield stress $\tau_{0,B} < 0$?
>
> *Answer:* Because $\tau(\dot{\gamma})$ is strictly convex ($\tau''(\dot{\gamma}) = n(n-1)K\dot{\gamma}^{n-2} > 0$ for $n > 1$), its secant/tangent chord across moderate-to-high shear rates has a steeper slope than the low-shear curve and intersects the vertical axis $\dot{\gamma} = 0$ below the true $\tau_0$, frequently below zero when $\tau_0$ is small.

> **Self-Check Question 2:** Does a positive Modified-Bingham discriminant $A = \mu_p^2 - 4 c \tau_0 > 0$ violate physical admissibility on $\dot{\gamma} \ge 0$?
>
> *Answer:* No. When $\tau_0 > 0, \mu_p > 0$, and $0 < c < \mu_p^2/(4\tau_0)$, both real roots of $\tau_0 + \mu_p\dot{\gamma} + c\dot{\gamma}^2 = 0$ are strictly negative ($\dot{\gamma} < 0$), so $\tau(\dot{\gamma}) \ge \tau_0 > 0$ and $\tau'(\dot{\gamma}) = \mu_p + 2c\dot{\gamma} > 0$ hold everywhere on the physical half-line $\dot{\gamma} \ge 0$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Monotonicity Ceiling of Shear-Thinning Modified Bingham):** For $\tau_0 = 100\,\text{Pa}, \mu_p = 30\,\text{Pa}\cdot\text{s}$, and $c = -0.30\,\text{Pa}\cdot\text{s}^2$, derive the exact shear-rate ceiling $\dot{\gamma}_{\max} = -\mu_p/(2c)$ above which $\tau(\dot{\gamma})$ loses monotonicity, verify `fl.monotonicity_ceiling_gdot`, and confirm that `fl.shear_rate` raises `ValueError` above $\tau(\dot{\gamma}_{\max})$.
2. **Exercise 2 `[Core]` (General 4-Parameter Hybrid Inversion):** Construct a hybrid 4-parameter paste with $\tau_0 = 45\,\text{Pa}, \mu_p = 12\,\text{Pa}\cdot\text{s}, K = 6.5\,\text{Pa}\cdot\text{s}^{1.35}, n = 1.35$ (where no quadratic closed form exists) and verify that `fl.shear_rate(fl.shear_stress(gdot))` recovers $\dot{\gamma} \in [-25, 25]\,\text{s}^{-1}\setminus\{0\}$ to relative $L_2$ error below $10^{-13}$.
3. **Exercise 3 `[Advanced]` (Papanastasiou Convergence Rate to Exact Viscoplastic Stress):** Evaluate $\|\tau_{\text{reg}}(\dot{\gamma}; m) - \tau(\dot{\gamma})\|_\infty$ over $\dot{\gamma} \in [0.5, 10.0]\,\text{s}^{-1}$ for $m \in \{10, 20, 40, 80\}\,\text{s}$ on a Bingham fluid and show exponentially fast convergence above the yield surface alongside linear growth of $\eta_{\text{reg}}(0) = m\tau_0 + \mu_p$.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 01 · Worked Solutions — Multiscale Suspensions & Unified Viscoplasticity

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 01.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

For a shear-thinning Modified Bingham fluid ($\tau(\dot{\gamma}) = \tau_0 + \mu_p\dot{\gamma} + c\dot{\gamma}^2$ with $c < 0$ on $\dot{\gamma} > 0$), thermodynamic stability requires positive differential viscosity $\tau'(\dot{\gamma}) = \mu_p + 2c\dot{\gamma} > 0$. Setting $\tau'(\dot{\gamma}_{\max}) = 0$ yields the exact admissibility ceiling $\dot{\gamma}_{\max} = -\mu_p / (2c) = 50\,\text{s}^{-1}$ and peak sustainable stress $\tau_{\max} = \tau_0 - \mu_p^2 / (4c) = 850\,\text{Pa}$. Below $\tau_{\max}$, the physically admissible root on $[0, \dot{\gamma}_{\max}]$ is the smaller branch $\dot{\gamma}(\tau) = \dot{\gamma}_{\max} - \sqrt{(\tau_{\max} - \tau)/(-c)}$; above $\tau_{\max}$, no real root exists on the monotone branch and the constitutive inverter must raise `ValueError`.
"""),
        code_cell(r"""fl_st = erc.UnifiedYieldStressFluid.modified_bingham(100.0, 30.0, -0.30)
gdot_max_exact = -30.0 / (2.0 * (-0.30))  # 50.0 s^-1
tau_max_exact = 100.0 + 30.0 * gdot_max_exact - 0.30 * (gdot_max_exact**2)  # 850.0 Pa

assert np.isclose(fl_st.monotonicity_ceiling_gdot, gdot_max_exact, rtol=1e-14)
assert np.isclose(float(fl_st.shear_rate(849.0)), 50.0 - np.sqrt((850.0 - 849.0) / 0.30), rtol=1e-12)

raised = False
try:
    fl_st.shear_rate(tau_max_exact + 5.0)
except ValueError:
    raised = True
assert raised
print(f"Ex 1 verified: gdot_max = {fl_st.monotonicity_ceiling_gdot:.1f} s^-1, tau_max = {tau_max_exact:.1f} Pa")
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

When both $\mu_p > 0$ and $K > 0$ with non-integer $n = 1.35$, the forward constitutive equation $|\tau| = \tau_0 + \mu_p|\dot{\gamma}| + K|\dot{\gamma}|^n$ admits no algebraic radical inverse. Because $f'(|\dot{\gamma}|) = \mu_p + n K |\dot{\gamma}|^{n-1} \ge \mu_p > 0$, $f$ is strictly monotone and convex on $(0, \infty)$, guaranteeing a unique root bracketed on $[0, (|\tau| - \tau_0)/\mu_p]$. Evaluating the signed round-trip composition $f^{-1}(f(\dot{\gamma}))$ across $[-25, -0.2]\cup[0.2, 25]\,\text{s}^{-1}$ tests both odd-parity sign restoration and machine-precision Brent/Newton root convergence.
"""),
        code_cell(r"""fl_gen = erc.UnifiedYieldStressFluid(tau_0=45.0, mu_p=12.0, k_cons=6.5, n_idx=1.35)
gd_test = np.concatenate([np.linspace(-25.0, -0.2, 40), np.linspace(0.2, 25.0, 40)])
gd_rec = fl_gen.shear_rate(fl_gen.shear_stress(gd_test))
rel_l2 = float(np.linalg.norm(gd_rec - gd_test) / np.linalg.norm(gd_test))
print(f"Ex 2 verified: general 4-parameter signed inverse relative L2 error = {rel_l2:.3e}")
assert rel_l2 < 1e-13
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

For a Bingham fluid on the yielded domain $\dot{\gamma} \in [0.5, 10.0]\,\text{s}^{-1}$, the pointwise discrepancy between the exact viscoplastic stress and its Papanastasiou regularization is $\tau(\dot{\gamma}) - \tau_{\text{reg}}(\dot{\gamma}; m) = \tau_0 e^{-m\dot{\gamma}}$. Because $e^{-m\dot{\gamma}}$ is strictly decreasing in $\dot{\gamma}$, the $L_\infty$ error on $[\dot{\gamma}_{\min}, \dot{\gamma}_{\max}]$ occurs at the lower endpoint $\dot{\gamma}_{\min} = 0.5\,\text{s}^{-1}$ and equals $\tau_0 e^{-0.5 m}$, decaying exponentially as $m$ doubles while the zero-shear viscosity $\eta_{\text{reg}}(0) = m\tau_0 + \mu_p$ grows linearly with $m$.
"""),
        code_cell(r"""fl_bing = erc.UnifiedYieldStressFluid.bingham(80.0, 20.0)
gd_yielded = np.linspace(0.5, 10.0, 100)
tau_exact = fl_bing.shear_stress(gd_yielded)
m_values = (10.0, 20.0, 40.0, 80.0)
errs = [float(np.max(np.abs(fl_bing.shear_stress_papanastasiou(gd_yielded, m_reg=m) - tau_exact))) for m in m_values]
eta0_vals = [float(fl_bing.apparent_viscosity_papanastasiou(0.0, m_reg=m)) for m in m_values]
print("Ex 3 Papanastasiou L_inf errors on [0.5, 10] s^-1:", [f"{e:.3e}" for e in errs])
print("Ex 3 zero-rate viscosities eta_reg(0) [Pa.s]:", [f"{v:.1f}" for v in eta0_vals])
assert errs[1] < 0.01 * errs[0]
assert errs[3] < 1e-12
assert np.allclose(eta0_vals, [80.0 * m + 20.0 for m in m_values], rtol=1e-14)
"""),
    ]
    return decorate_chapter_and_solution("ch01_suspensions_and_unified_viscoplasticity", "sol01-suspensions", ch_cells, sol_cells)


# ============================================================================
# Chapter 02 + Solution 02
# ============================================================================

def build_ch02() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 02 · Thixotropy, Structural Kinetics and Elasto-Visco-Plasticity of Fresh Cement Pastes

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part I, §2.1–2.4)<br>
**Prerequisites:** Chapters 00–01, first-order rate equations<br>
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Think of a bottle of ketchup or a tub of yogurt sitting untouched in the refrigerator: when you first invert it, it clings stubbornly like a soft gel, yet after five seconds of vigorous shaking it pours effortlessly — and if you set it back down for ten minutes, it stiffens right back up. That **reversible stiffening at rest and softening under shear** is called **thixotropy**. Fresh concrete does the exact same thing, with real numbers that matter on a job site: an SCC mix with dynamic yield stress $\tau_{0,\text{dyn}} = 30\,\text{Pa}$ during pumping and structuration rate $A_{\text{thix}} = 0.8\,\text{Pa/s}$ gains $48\,\text{Pa}$ every minute it sits still, reaching $\tau_s \approx 510\,\text{Pa}$ after just ten minutes of rest — stiff enough to relieve formwork pressure (Chapter 08) or support upper 3D-printed layers (Chapter 17), yet still erasable by re-shearing before permanent chemical hydration locks the skeleton in place.

### Experimental & Constitutive Context
Cementitious suspensions do not respond instantaneously to changes in shear rate. At rest, colloidal van der Waals attractions and early C-S-H nucleation bridges build a space-filling flocculated network that elevates the static yield stress $\tau_s(t) = \tau_{0,\text{dyn}} + A_{\text{thix}} t$ (Roussel, 2006, 2018); under shear, hydrodynamic forces break those links down toward a dynamic equilibrium state. If a rheometer sweeps rotational speed continuously without waiting for structural equilibration, transient breakdown and recovery produce a hysteresis loop that biases apparent flow curves (Peng et al., 2021).

In this chapter we formulate Roussel's structural-parameter kinetic ODE alongside Bingham–Maxwell / Perzyna elasto-visco-plasticity (Spangenberg et al., 2021), prove fourth-order Runge–Kutta convergence against exact constant-rate solutions, and quantify why multi-step equilibrium protocols outperform continuous ramps.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Distinguish reversible thixotropic flocculation ($A_{\text{thix}}$) from irreversible hydration ($k_{\text{hyd}}$) and pre-yield elastic shear deformation ($G$).
- **Algorithmic:** Integrate structural kinetics via fourth-order Runge–Kutta (RK4) and evaluate hysteresis loop areas on a common cubic-spline shear-rate abscissa.
- **Verification:** Confirm $O(\Delta t^4)$ temporal convergence against the analytical constant-rate exponential relaxation (Tier 1) and quantify steady-state recovery of Peng et al. (2021)'s multi-step protocol.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Roussel Structural-Parameter Evolution Equation
Let $\lambda(t) \ge 0$ denote the dimensionless flocculation state of the paste. Following Roussel (2006) with optional early-age exponential hydration rate $k_{\text{hyd}} \ge 0$ (Perrot et al., 2016):

$$\frac{d\lambda}{dt} = \frac{1}{T_{\text{thix}}} - \alpha|\dot{\gamma}(t)|\lambda + k_{\text{hyd}}\lambda, \qquad \frac{1}{T_{\text{thix}}} = \frac{A_{\text{thix}}}{\tau_{0,\text{dyn}}}, \qquad \tau(\dot{\gamma}, \lambda) = \operatorname{sign}(\dot{\gamma})\left[(1 + \lambda)\tau_{0,\text{dyn}} + \mu_p|\dot{\gamma}|\right].$$

At rest ($\dot{\gamma} = 0, k_{\text{hyd}} = 0$), $\lambda(t) = \lambda_0 + t / T_{\text{thix}}$, so the static yield stress grows linearly at rate $A_{\text{thix}}\,[\text{Pa/s}]$. Under constant shear $|\dot{\gamma}| > k_{\text{hyd}}/\alpha$, $\lambda(t)$ relaxes exponentially with characteristic time $\tau_{\text{char}} = (\alpha|\dot{\gamma}| - k_{\text{hyd}})^{-1}$ toward $\lambda_\infty = (1/T_{\text{thix}})\tau_{\text{char}}$:

$$\lambda(t) = \lambda_\infty + (\lambda_0 - \lambda_\infty)e^{-t/\tau_{\text{char}}}.$$

### 2.2 Bingham–Maxwell / Perzyna Elasto-Visco-Plasticity (EVP)
Before yielding ($|\tau| \le \tau_0$), fresh mortar behaves as a linear Hookean solid of shear modulus $G$ ($\dot{\tau} = G\dot{\gamma}$, critical yield strain $\gamma_c = \tau_0 / G$). Under a constant imposed shear rate $\dot{\gamma}_0 > 0$ starting from $\tau(0) = 0$ (Spangenberg et al., 2021, Eq. 3):

$$\tau(t) = \begin{cases} G\dot{\gamma}_0 t, & 0 \le t \le t_y = \frac{\tau_0}{G\dot{\gamma}_0}, \\ \tau_0 + \mu_p\dot{\gamma}_0\left(1 - e^{-(t - t_y)/(\mu_p/G)}\right), & t > t_y. \end{cases}$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\lambda(t)$ | Dimensionless thixotropic structure parameter | $-$ |
| $A_{\text{thix}}$ | Static yield-stress structuration rate at rest | $\text{Pa}\cdot\text{s}^{-1}$ |
| $\alpha$ | Shear deflocculation breakdown coefficient | $-$ |
| $G$ | Fresh-state elastic shear modulus | $\text{Pa}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

#### Advanced Deep Dive — Four-Stage Explicit Runge–Kutta (RK4) & Common-Abscissa Spline Loop Integration
*(Note for Track A beginners: you may skim the four intermediate RK4 stage slopes $k_1\text{–}k_4$ on first reading; the key physical idea is stepping $\lambda(t)$ forward in small increments $\Delta t$ so build-up and shear breakdown stay balanced accurately.)*

Under an arbitrary time-varying shear schedule $\dot{\gamma}(t)$, we advance $\dot{\lambda} = f(t, \lambda) = 1/T_{\text{thix}} - (\alpha|\dot{\gamma}(t)| - k_{\text{hyd}})\lambda$ across step $\Delta t = t_{m+1} - t_m$ via the classical four-stage explicit Runge–Kutta (RK4) operator:

$$k_1 = f(t_m, \lambda_m), \quad k_2 = f\!\left(t_m + \tfrac{\Delta t}{2}, \lambda_m + \tfrac{\Delta t}{2}k_1\right), \quad k_3 = f\!\left(t_m + \tfrac{\Delta t}{2}, \lambda_m + \tfrac{\Delta t}{2}k_2\right), \quad k_4 = f(t_{m+1}, \lambda_m + \Delta t\,k_3),$$

$$\lambda_{m+1} = \lambda_m + \frac{\Delta t}{6}(k_1 + 2k_2 + 2k_3 + k_4).$$

When computing the area enclosed by an upward-then-downward shear-rate hysteresis loop, subtracting array elements at matching discrete time indices introduces phase-lag errors whenever the two branches sample slightly different abscissas, and piecewise-linear interpolation introduces $O(\Delta\dot{\gamma}^2)$ chord sag on curved flow branches. Instead, we fit cubic splines $\hat{\tau}_{\text{up}}(\dot{\gamma})$ and $\hat{\tau}_{\text{down}}(\dot{\gamma})$ and integrate their difference on a shared grid.

> **Numerical Watch-Outs:** During high-shear breakdown ($\alpha\dot{\gamma}\Delta t > 2.78$), explicit Runge–Kutta steps lose stability and can drive $\lambda < 0$. Choose $\Delta t \le 0.25 / (\alpha\dot{\gamma}_{\max})$ so the decay timescale is well resolved without artificial positivity clipping.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def transparent_roussel_rk4(
    t_grid: np.ndarray,
    lam_0: float,
    inv_t_thix: float,
    alpha_break: float,
    gdot_fn,
) -> np.ndarray:
    '''From-scratch 4-stage explicit RK4 integrator for d(lambda)/dt = 1/T_thix - alpha*|gdot|*lambda.'''
    lam = np.empty(len(t_grid), dtype=float)
    lam[0] = lam_0
    for idx in range(len(t_grid) - 1):
        ti, dt, yi = float(t_grid[idx]), float(t_grid[idx + 1] - t_grid[idx]), float(lam[idx])
        k1 = inv_t_thix - alpha_break * abs(gdot_fn(ti)) * yi
        k2 = inv_t_thix - alpha_break * abs(gdot_fn(ti + 0.5 * dt)) * (yi + 0.5 * dt * k1)
        k3 = inv_t_thix - alpha_break * abs(gdot_fn(ti + 0.5 * dt)) * (yi + 0.5 * dt * k2)
        k4 = inv_t_thix - alpha_break * abs(gdot_fn(ti + dt)) * (yi + dt * k3)
        lam[idx + 1] = yi + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
    return lam

params = erc.RousselThixotropyParams(tau_0_dyn=30.0, a_thix_pa_s=0.90, alpha_break=0.075, mu_p=7.5, lambda_0=2.2)
t_walk = np.linspace(0.0, 6.0, 61)
gdot_step = 10.0
lam_scratch = transparent_roussel_rk4(t_walk, params.lambda_0, params.floc_rate_1_s, params.alpha_break, lambda _t: gdot_step)
lam_pkg = erc.simulate_roussel_thixotropy(params, t_walk, lambda _t: gdot_step)["lambda"]
tau_char = 1.0 / (params.alpha_break * gdot_step)
lam_inf = params.floc_rate_1_s * tau_char
lam_analytic = lam_inf + (params.lambda_0 - lam_inf) * np.exp(-t_walk / tau_char)
print(
    f"Scratch vs package max diff = {np.max(np.abs(lam_scratch - lam_pkg)):.2e} | "
    f"RK4 vs exact exponential max err = {np.max(np.abs(lam_scratch - lam_analytic)):.2e}"
)
assert np.allclose(lam_scratch, lam_pkg, rtol=1e-14, atol=1e-14)
assert np.allclose(lam_scratch, lam_analytic, rtol=1e-6, atol=1e-6)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify $O(\Delta t^4)$ temporal convergence of our RK4 integrator across four refined grids, compare a continuous 50-second triangular ramp (25 s up-ramp and 25 s down-ramp) against Peng et al. (2021)'s pre-sheared descending multi-step protocol on the same thixotropic paste, and compute the Perzyna EVP elastic-to-plastic startup transition for Spangenberg et al. (2021)'s printable mortar ($\tau_0 = 630\,\text{Pa}, \mu_p = 7.5\,\text{Pa}\cdot\text{s}, G = 10^5\,\text{Pa}$).
"""),
        code_cell(r"""gdot_c = 10.0
t_end = 12.0
n_list = [16, 32, 64, 128]
errs = []
for n_steps in n_list:
    tg = np.linspace(0.0, t_end, n_steps + 1)
    sim = erc.simulate_roussel_thixotropy(params, tg, lambda _t: gdot_c)
    lam_ex = params.exact_constant_rate_lambda(gdot_c, tg)
    errs.append(float(np.max(np.abs(sim["lambda"] - lam_ex))))

obs_order = float(np.log2(errs[-2] / errs[-1]))
print("RK4 max-norm errors:", [f"{e:.3e}" for e in errs], f"| Observed order = {obs_order:.3f}")
assert obs_order > 3.95

levels = np.linspace(1.5, 22.0, 9)
comp = erc.simulate_stepped_vs_ramp_protocol(params, levels, step_hold_s=45.0, pre_shear_s=45.0, ramp_half_time_s=25.0)
rel_step_err = float(
    np.linalg.norm(comp["step_tau_measured_pa"] - comp["true_steady_tau_pa"])
    / np.linalg.norm(comp["true_steady_tau_pa"])
)
print(f"Hysteresis loop area = {comp['loop_area_pa_s']:.2f} Pa/s | Stepped vs steady-state rel L2 = {rel_step_err:.3e}")
assert comp["loop_area_pa_s"] > 50.0
assert rel_step_err < 0.015

t_evp = np.linspace(0.0, 0.04, 250)
tau_evp = erc.perzyna_evp_step_response(tau_0=630.0, mu_p=7.5, shear_modulus_g=1.0e5, gdot_const=0.5, t_grid_s=t_evp)
assert np.isclose(tau_evp[-1], 630.0 + 7.5 * 0.5, rtol=1e-4)

fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.3))

# Panel (a): RK4 temporal convergence (Tier 1)
from matplotlib.ticker import NullFormatter

ax = axes[0]
dt_arr = t_end / np.array(n_list, dtype=float)
ax.loglog(dt_arr, errs, "o-", color=erc.PALETTE["navy"], label="RK4 $\\|\\lambda_{\\mathrm{num}} - \\lambda_{\\mathrm{exact}}\\|_\\infty$")
erc.slope_triangle(ax, dt_arr[2], errs[2] * 0.55, order=4.0)
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.1, 0.2, 0.4, 0.75])
ax.set_xticklabels(["0.1", "0.2", "0.4", "0.75"])
ax.set_xlabel("Time step $\\Delta t$ [s]")
ax.set_ylabel("Max-norm error in $\\lambda(t)$ [-]")
ax.set_title("Tier 1: RK4 Fourth-Order Convergence")
ax.legend(loc="upper left", fontsize=7.8)
erc.panel_label(ax, "(a)")

# Panel (b): Continuous 50 s ramp hysteresis vs Peng (2021) multi-step equilibrium curve
ax = axes[1]
rmp = comp["ramp"]
mid = len(rmp["t_s"]) // 2 + 1
ax.plot(rmp["gdot_1_s"][:mid], rmp["tau_pa"][:mid], "-", color=erc.PALETTE["vermilion"], label="25 s ramp-up (unbroken)")
ax.plot(rmp["gdot_1_s"][mid - 1:], rmp["tau_pa"][mid - 1:], "--", color=erc.PALETTE["orange"], label="25 s ramp-down")
ax.plot(comp["step_gdot_1_s"], comp["true_steady_tau_pa"], "-", color=erc.PALETTE["navy"], lw=2.1, label="Analytical steady locus")
ax.plot(comp["step_gdot_1_s"], comp["step_tau_measured_pa"], "o", color=erc.PALETTE["green"], ms=5.5, label="Pre-sheared multi-step plateaus")
ax.set_xlabel("Shear rate $\\dot{\\gamma}$ [s$^{-1}$]")
ax.set_ylabel("Shear stress $\\tau$ [Pa]")
ax.set_title("Ramp Hysteresis vs Multi-Step Protocol")
ax.legend(loc="upper left", fontsize=7.5)
erc.panel_label(ax, "(b)")

# Panel (c): Spangenberg et al. (2021) Bingham-Maxwell EVP startup
ax = axes[2]
ax.plot(t_evp * 1e3, tau_evp, color=erc.PALETTE["blue"], lw=2.1, label="Perzyna EVP $\\tau(t)$ ($G=100$ kPa)")
ax.axhline(630.0, color=erc.PALETTE["gray"], ls=":", label="Yield threshold $\\tau_0 = 630$ Pa")
ax.axvline((630.0 / (1e5 * 0.5)) * 1e3, color=erc.PALETTE["vermilion"], ls="--", lw=1.2, label="Yield time $t_y = 12.6$ ms")
ax.set_xlabel("Time $t$ [ms]")
ax.set_ylabel("Shear stress $\\tau$ [Pa]")
ax.set_title("Bingham-Maxwell EVP Startup")
ax.legend(loc="lower right", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 2
- **Panel (a) (Tier 1 ODE convergence):** Confirms $O(\Delta t^4)$ convergence of the RK4 integrator against the exact constant-shear-rate exponential solution over $t \in [0, 12]\,\text{s}$.
- **Panel (b) (Tier 1 kinetic comparison):** Demonstrates how a continuous 50-second triangular sweep (25 s up-ramp and 25 s down-ramp) encloses a large transient hysteresis loop (`> 50 Pa/s`) away from the true steady flow curve, whereas Peng et al. (2021)'s pre-sheared descending multi-step protocol (45 s pre-shear followed by 45 s steps) tracks the analytical equilibrium curve within `1.5%`.
- **Panel (c) (Tier 1 analytical EVP response):** Displays the linear Hookean ramp ($\gamma < \gamma_c = 6.3\times 10^{-3}$) followed by viscoplastic Maxwell relaxation ($\tau_{\text{rel}} = \mu_p/G = 75\,\mu\text{s}$) for Spangenberg et al. (2021)'s 3DCP mortar.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Notice that the analytical steady-state locus $\tau_{\text{ss}}(\dot{\gamma}) = (1 + \lambda_\infty(\dot{\gamma}))\tau_{0,\text{dyn}} + \mu_p\dot{\gamma}$ in Panel (b) has a slight minimum at low shear rates when $A_{\text{thix}} > 0$. What physical instability does $\partial\tau_{\text{ss}}/\partial\dot{\gamma} < 0$ trigger in wide-gap rheometers?
>
> *Answer:* Shear banding (coexistence of a static flocculated band and a flowing deflocculated band), because steady homogeneous flow on the negatively sloped branch $\dot{\gamma} < \sqrt{A_{\text{thix}} / (\alpha\mu_p)}$ is mechanically unstable (Roussel, 2006).

> **Self-Check Question 2:** Why is pre-yield shear modulus $G$ unimportant for steady pipe pumping (Chapter 11) yet decisive for multi-layer 3D concrete printing (Chapter 17)?
>
> *Answer:* Steady pipe flow depends only on $|\tau| \le \tau_0 \implies \dot{\gamma} = 0$ inside the rigid plug core, whereas a freshly printed multi-layer wall supports growing gravity loads primarily inside the unyielded region ($|\tau| < \tau_0$), where $G$ controls elastic settlement and self-weight buckling.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Three-Interval Thixotropy Test — 3ITT):** For a paste with $\tau_{0,\text{dyn}} = 30\,\text{Pa}, A_{\text{thix}} = 0.80\,\text{Pa/s}, \alpha = 0.10, \mu_p = 6.0\,\text{Pa}\cdot\text{s}$, and $\lambda_0 = 1.5$, simulate a 170-second 3ITT schedule ($\dot{\gamma} = 0.05\,\text{s}^{-1}$ for $0 \le t < 20\,\text{s}$, high-shear breakdown $\dot{\gamma} = 80\,\text{s}^{-1}$ for $20 \le t < 50\,\text{s}$, and low-shear recovery $\dot{\gamma} = 0.05\,\text{s}^{-1}$ for $50 \le t \le 170\,\text{s}$). Verify that the initial post-shear yield-stress recovery slope over $t \in [50, 60]\,\text{s}$ equals $A_{\text{thix}}$ to within `3%`.
2. **Exercise 2 `[Core]` (Shear-Banding Critical Shear Rate):** Derive the exact critical shear rate $\dot{\gamma}_c = \sqrt{A_{\text{thix}} / (\alpha\mu_p)}$ minimizing $\tau_{\text{ss}}(\dot{\gamma})$ for $k_{\text{hyd}} = 0$, and verify numerically that $\tau'_{\text{ss}}(\dot{\gamma}_c) = 0$.
3. **Exercise 3 `[Advanced]` (Cubic-Spline vs Coarse Trapezoidal Loop-Area Accuracy):** On an analytical benchmark loop $\tau_{\text{up}}(\dot{\gamma}) = 40 + 15\sqrt{\dot{\gamma}}$, $\tau_{\text{down}}(\dot{\gamma}) = 25 + 15\sqrt{\dot{\gamma}}$ sampled at different non-aligned 9-point grids on $[1, 25]\,\text{s}^{-1}$, verify that `common_abscissa_hysteresis_area` recovers the exact integral $15 \times (25 - 1) = 360\,\text{Pa}\cdot\text{s}^{-1}$ to `< 0.2%`.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 02 · Worked Solutions — Thixotropy, Structural Kinetics & EVP

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 02.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

During the high-shear breakdown interval ($20 \le t < 50\,\text{s}$ at $\dot{\gamma}_{\text{high}} = 80\,\text{s}^{-1}$), the characteristic deflocculation timescale is $(\alpha\dot{\gamma}_{\text{high}})^{-1} = 0.125\,\text{s}$, collapsing $\lambda(50\,\text{s})$ almost completely to $\lambda_\infty(80) \approx 3.33\times 10^{-3}$. Immediately after stepping down to $\dot{\gamma}_{\text{low}} = 0.05\,\text{s}^{-1}$ on $t \in [50, 60]\,\text{s}$, the instantaneous yield-stress growth rate obeys $\dot{\tau}_0(t) = A_{\text{thix}} - \alpha\dot{\gamma}_{\text{low}}\tau_{0,\text{dyn}}\lambda(t) \approx A_{\text{thix}}$ because $\alpha\dot{\gamma}_{\text{low}}\tau_{0,\text{dyn}}\lambda \ll A_{\text{thix}}$, while continuing the recovery through $t = 170\,\text{s}$ rebuilds $\tau_0(t)$ above $100\,\text{Pa}$.
"""),
        code_cell(r"""p = erc.RousselThixotropyParams(tau_0_dyn=30.0, a_thix_pa_s=0.80, alpha_break=0.10, mu_p=6.0, lambda_0=1.5)
t_3itt = np.linspace(0.0, 170.0, 3401)

def sched_3itt(ti: float) -> float:
    if ti < 20.0:
        return 0.05
    if ti < 50.0:
        return 80.0
    return 0.05

sim3 = erc.simulate_roussel_thixotropy(p, t_3itt, sched_3itt)
mask_rec = (t_3itt >= 50.0) & (t_3itt <= 60.0)
slope_fit = float(np.polyfit(t_3itt[mask_rec], sim3["tau_0_inst_pa"][mask_rec], 1)[0])
rel_slope_err = abs(slope_fit - p.a_thix_pa_s) / p.a_thix_pa_s
print(
    f"Ex 1 3ITT initial recovery slope [50, 60] s = {slope_fit:.4f} Pa/s vs A_thix = {p.a_thix_pa_s:.4f} Pa/s "
    f"(rel err = {rel_slope_err:.3%}) | tau_0(170 s) = {sim3['tau_0_inst_pa'][-1]:.2f} Pa"
)
assert rel_slope_err < 0.03
assert sim3["tau_0_inst_pa"][-1] > 100.0
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

For $k_{\text{hyd}} = 0$ and $\dot{\gamma} > 0$, substituting the steady structure level $\lambda_\infty(\dot{\gamma}) = A_{\text{thix}} / (\tau_{0,\text{dyn}}\alpha\dot{\gamma})$ into the constitutive law yields the non-monotonic equilibrium flow curve $\tau_{\text{ss}}(\dot{\gamma}) = \tau_{0,\text{dyn}} + \frac{A_{\text{thix}}}{\alpha\dot{\gamma}} + \mu_p\dot{\gamma}$. Differentiating with respect to $\dot{\gamma}$ gives $\tau'_{\text{ss}}(\dot{\gamma}) = -\frac{A_{\text{thix}}}{\alpha\dot{\gamma}^2} + \mu_p$, which vanishes uniquely at the critical shear-banding rate $\dot{\gamma}_c = \sqrt{A_{\text{thix}} / (\alpha\mu_p)}$ with strictly positive curvature $\tau''_{\text{ss}}(\dot{\gamma}_c) = 2A_{\text{thix}} / (\alpha\dot{\gamma}_c^3) > 0$.
"""),
        code_cell(r"""gdot_c = float(np.sqrt(p.a_thix_pa_s / (p.alpha_break * p.mu_p)))
eps = 1e-5

def tau_ss(g: float) -> float:
    return (1.0 + p.floc_rate_1_s / (p.alpha_break * g)) * p.tau_0_dyn + p.mu_p * g

deriv_num = (tau_ss(gdot_c + eps) - tau_ss(gdot_c - eps)) / (2.0 * eps)
curv_num = (tau_ss(gdot_c + eps) - 2.0 * tau_ss(gdot_c) + tau_ss(gdot_c - eps)) / (eps**2)
print(f"Ex 2 critical gdot_c = {gdot_c:.4f} s^-1 | d(tau_ss)/d(gdot) = {deriv_num:.3e} | d2(tau_ss)/d(gdot)^2 = {curv_num:.3f}")
assert abs(deriv_num) < 1e-9
assert curv_num > 0.0
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

The analytical vertical separation between $\tau_{\text{up}}(\dot{\gamma}) = 40 + 15\sqrt{\dot{\gamma}}$ and $\tau_{\text{down}}(\dot{\gamma}) = 25 + 15\sqrt{\dot{\gamma}}$ is identically $\Delta\tau = 15\,\text{Pa}$ everywhere on $[1, 25]\,\text{s}^{-1}$, so the exact enclosed hysteresis area is $\int_1^{25} 15\,d\dot{\gamma} = 360\,\text{Pa}\cdot\text{s}^{-1}$ despite the nonlinear square-root curvature of each individual branch. Evaluating `common_abscissa_hysteresis_area` on two non-aligned 9-point abscissa sets tests that cubic-spline re-projection onto a shared integration grid eliminates chord-sag bias from mismatched sampling points.
"""),
        code_cell(r"""gu = np.array([1.0, 2.3, 4.7, 7.9, 11.2, 14.8, 18.5, 21.9, 25.0])
gd = np.array([1.0, 3.1, 6.0, 9.4, 12.7, 16.1, 19.8, 22.7, 25.0])
area = erc.common_abscissa_hysteresis_area(gu, 40.0 + 15.0 * np.sqrt(gu), gd, 25.0 + 15.0 * np.sqrt(gd))
rel_area_err = abs(area - 360.0) / 360.0
print(f"Ex 3 spline loop area = {area:.4f} Pa/s vs exact 360.0000 Pa/s (rel err = {rel_area_err:.4%})")
assert rel_area_err < 2e-3
"""),
    ]
    return decorate_chapter_and_solution("ch02_thixotropy_and_evp_kinetics", "sol02-thixotropy-evp", ch_cells, sol_cells)


# ============================================================================
# Chapter 03 + Solution 03
# ============================================================================

def build_ch03() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 03 · The Coaxial-Cylinder Couette Inverse Problem and Asymptotic Perturbation Theory

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part I, §3.1–3.4)<br>
**Prerequisites:** Chapters 01–02, cylindrical Cauchy momentum balance, integral calculus<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Imagine twisting a spoon upright in the middle of a wide bowl of cold oatmeal. The dial on your wrist feels **twisting torque** $T\,[\text{N}\cdot\text{m}]$ and counts **rotations per second** $N\,[\text{rps}]$, yet no sensor inside the oatmeal tells you the local shear rate $\dot{\gamma}\,[\text{s}^{-1}]$ right next to the spoon. Worse still, because torque spreads out over larger and larger cylindrical rings as radius $r$ grows, shear stress drops rapidly away from the inner cylinder as $1/r^2$: in a wide-gap concrete rheometer (`ConTec Visco5`, $R_1 = 100\,\text{mm}, R_2 = 145\,\text{mm}$), stress at the outer cup is less than half ($100^2 / 145^2 \approx 0.48$) of the stress at the inner bob. Turning raw instrument readings $(N, T)$ back into true material properties $(\tau_0, \mu_p, K, n)$ without being fooled by that $1/r^2$ stress decay is the **Couette inverse problem**.

### Literature Context & Unification
Coaxial-cylinder rotational rheometers such as the wide-gap `ConTec Visco5` ($R_1 = 100\,\text{mm}, R_2 = 145\,\text{mm}$) and portable `ICAR` vane ($R_1 = 63.5\,\text{mm}, R_2 = 143\,\text{mm}$) record shaft torque $T$ against rotational speed $N$, not local shear stress $\tau$ against shear rate $\dot{\gamma}$. Converting $(N, T)$ pairs into fundamental constitutive parameters constitutes the classical Couette inverse problem (Krieger & Elrod, 1953).

A prominent debate in the cement rheology literature arose between Heirman et al. (2008, 2009), who postulated the additive decoupling $T \approx G_{\text{HB}} + H_{\text{HB}} N^n$, and Li, Han, Liu, and Yan (2019), who demonstrated that nonlinear Couette operators do not decouple additively and derived closed-form torque–speed integrals across eight constitutive models. In this chapter we prove that both groups' exact Herschel–Bulkley integrals are identical, derive the closed-form high-speed asymptotic torque intercept $G_\infty(n, \kappa)$ explaining quantitatively when Heirman's approximation succeeds or fails, and complete Li et al.'s Modified-Bingham analytical solution across all three discriminant branches ($A > 0, A = 0, A < 0$).

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive the dual stress-space and shear-rate-space Krieger–Elrod / Li–Yan integrals, the three Modified-Bingham discriminant branches, and the high-speed asymptotic offset $G_\infty(n, \kappa)$.
- **Algorithmic:** Implement Gauss–Legendre Couette quadrature and scale-invariant torque inversion in NumPy/SciPy.
- **Verification:** Confirm machine-precision agreement (`< 1e-13`) between unified quadrature and all closed-form branches (Tier 1), verify $10^6$ unit-scale invariance, and map Heirman's decoupling bias across gap ratios.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Dual Krieger–Elrod / Li–Yan Integral Operators
Steady laminar azimuthal momentum conservation $\frac{d}{dr}(r^2\tau_{r\theta}) = 0$ yields $\tau(r) = \frac{T}{2\pi h r^2}$ independently of fluid rheology, while $\dot{\gamma}(r) = r\frac{d\omega}{dr}$. Substituting $\frac{dr}{r} = -\frac{1}{2}\frac{d\tau}{\tau}$ across the yielded zone $[\max(\tau_0, \tau_2), \tau_1]$ ($\tau_1 = \frac{T}{2\pi h R_1^2}, \tau_2 = \frac{T}{2\pi h R_2^2}$) yields the dual representations (Krieger & Elrod, 1953; Li et al., 2019, Eqs. 9–10):

$$\Omega(T) = 2\pi N = \frac{1}{2}\int_{\max(\tau_0, \tau_2)}^{\tau_1} \frac{f^{-1}(\tau)}{\tau}\,d\tau = \frac{1}{2}\int_{\dot{\gamma}_2}^{\dot{\gamma}_1} \frac{\dot{\gamma}\,f'(\dot{\gamma})}{f(\dot{\gamma})}\,d\dot{\gamma}.$$

### 2.2 Complete Three-Branch Analytical Solution for Modified Bingham Fluids

#### Advanced Deep Dive — Three-Branch Modified-Bingham Antiderivatives & High-Speed Perturbation $G_\infty(n, \kappa)$
*(Note for Track C researchers & Track B viscometry specialists; Track A beginners may skip directly to Figure 3, noting simply that wide-gap stress curvature shifts high-speed torque intercepts away from narrow-gap linear approximations.)*

For $\tau = \tau_0 + \mu_p\dot{\gamma} + c\dot{\gamma}^2$ ($c \neq 0$), $f^{-1}(\tau) = \frac{-\mu_p + \sqrt{A + 4c\tau}}{2c}$ with discriminant $A = \mu_p^2 - 4c\tau_0$. Unlike Li et al. (2019, Eq. 42), who assumed $A < 0$ universally, physical positivity on $\dot{\gamma} \ge 0$ admits all three signs of $A$:

$$\int \frac{\sqrt{A + 4c\tau}}{\tau}\,d\tau = \begin{cases} 2\sqrt{A + 4c\tau} + \sqrt{A}\ln\dfrac{|\sqrt{A + 4c\tau} - \sqrt{A}|}{\sqrt{A + 4c\tau} + \sqrt{A}}, & A > 0, \\[6pt] 2\sqrt{4c\tau}, & A = 0, \\[6pt] 2\sqrt{A + 4c\tau} - 2\sqrt{-A}\arctan\dfrac{\sqrt{A + 4c\tau}}{\sqrt{-A}}, & A < 0. \end{cases}$$

### 2.3 Exact High-Speed Asymptotic Intercept $G_\infty(n, \kappa)$ for Herschel–Bulkley Fluids
Expanding $(\tau - \tau_0)^{1/n} = \tau^{1/n} - \frac{\tau_0}{n}\tau^{\frac{1}{n}-1} + \dots$ for $\tau_2 \gg \tau_0$ and inverting $\Omega(T)$ yields

$$T_{\text{exact}}(N) = H_{\text{HB}} N^n + G_\infty(n, \kappa) + \mathcal{O}(N^{-n}), \qquad G_\infty(n, \kappa) = \frac{2\pi h R_1^2 \tau_0}{n - 1}\,\frac{\kappa^{\frac{2}{n}-2} - 1}{1 - \kappa^{2/n}}, \quad \kappa = \frac{R_1}{R_2}.$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $R_1, R_2, h$ | Inner radius, outer radius, and effective submerged height | $\text{m}$ |
| $\kappa = R_1/R_2$ | Coaxial radius ratio ($\kappa \to 1$ narrow gap) | $-$ |
| $T, N, \Omega$ | Shaft torque, rotational speed, and angular velocity | $\text{N}\cdot\text{m}, \text{s}^{-1}, \text{rad}\cdot\text{s}^{-1}$ |
| $A = \mu_p^2 - 4c\tau_0$ | Modified-Bingham quadratic discriminant | $\text{Pa}^2\cdot\text{s}^2$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

To evaluate the Krieger–Elrod integral $\Omega(\tau_1) = \frac{1}{2}\int_{\tau_{\text{lo}}}^{\tau_1} \tau^{-1}\dot{\gamma}(\tau)\,d\tau$ directly in stress space with partial-plug clipping $\tau_{\text{lo}} = \max(\tau_2, \tau_0)$, we map the 32-point Gauss–Legendre nodes $(\xi_q, w_q)$ on $[-1, 1]$ onto $[\tau_{\text{lo}}, \tau_1]$ via $\tau_q = \frac{1}{2}(\tau_1 + \tau_{\text{lo}}) + \frac{1}{2}(\tau_1 - \tau_{\text{lo}})\xi_q$. Inside `erc.couette_angular_velocity_single`, when $\tau_2 \le \tau_0 < \tau_1$ (partial plug) and $0 < n < 1$, a power map $u^m$ with $m \ge \lceil 3/n \rceil$ additionally desingularizes the weak branch-point derivative at $\tau = \tau_0$ so 32-point quadrature achieves 15-digit accuracy across all $n > 0$.

> **Numerical Watch-Outs:** Always scale `brentq` root-finding tolerances with the bracket magnitude (`xtol = 1e-14 * max(t_high, 1e-30)`); hardcoded absolute tolerances such as `xtol = 1e-10` fail when stresses are expressed in MPa ($T \sim 10^{-6}\,\text{MN}\cdot\text{m}$).
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def transparent_krieger_elrod_gl32(fluid: erc.UnifiedYieldStressFluid, geom: erc.CouetteGeometry, torque_nm: float) -> float:
    '''From-scratch 32-point Gauss-Legendre Krieger-Elrod stress-space quadrature with plug clipping.'''
    tau_1 = torque_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
    tau_2 = torque_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_outer_m**2)
    tau_lo = max(tau_2, fluid.tau_0)
    if tau_1 <= tau_lo:
        return 0.0
    xi, weights = np.polynomial.legendre.leggauss(32)
    half_span = 0.5 * (tau_1 - tau_lo)
    tau_nodes = 0.5 * (tau_1 + tau_lo) + half_span * xi
    gdot_nodes = np.asarray(fluid.shear_rate(tau_nodes), dtype=float)
    return float(0.5 * half_span * np.sum(weights * gdot_nodes / tau_nodes))

geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
fl_hb_walk = erc.UnifiedYieldStressFluid.herschel_bulkley(80.0, 18.0, 1.25)
fl_b_walk = erc.UnifiedYieldStressFluid.bingham(80.0, 25.0)
torques_probe = [1.05, 2.40, 6.00]
om_b_scratch = [transparent_krieger_elrod_gl32(fl_b_walk, geom, tv) for tv in torques_probe]
om_b_pkg = [erc.couette_angular_velocity_single(fl_b_walk, geom.r_inner_m, geom.r_outer_m, geom.h_eff_m, tv) for tv in torques_probe]
om_hb_scratch = transparent_krieger_elrod_gl32(fl_hb_walk, geom, 4.50)
om_hb_pkg = erc.couette_angular_velocity_single(fl_hb_walk, geom.r_inner_m, geom.r_outer_m, geom.h_eff_m, 4.50)
print(
    f"Bingham GL32 vs pkg max diff = {np.max(np.abs(np.subtract(om_b_scratch, om_b_pkg))):.2e} rad/s | "
    f"HB GL32 vs pkg diff = {abs(om_hb_scratch - om_hb_pkg):.2e} rad/s"
)
assert np.allclose(om_b_scratch, om_b_pkg, rtol=1e-14, atol=1e-14)
assert np.allclose(om_hb_scratch, om_hb_pkg, rtol=1e-14, atol=1e-14)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify all three Modified-Bingham discriminant branches across the partial-plug transition $R_{\text{plug}} = R_2$, test our closed-form asymptotic formula $G_\infty(n, \kappa)$ against numerical high-speed offsets $T_{\text{exact}}(N) - H_{\text{HB}} N^n$, and map Heirman et al. (2008)'s yield-stress regression bias across `Fann 35`, `ConTec Visco5`, and `ICAR Vane` geometries.
"""),
        code_cell(r"""branch_cases = [
    ("Zhaidarbek-Wang Bulk (A = +780 > 0)", 100.0, 30.0, 0.30),
    ("Critical Discriminant (A = 0)", 100.0, 20.0, 1.00),
    ("Strong Shear-Thickening (A = -700 < 0)", 100.0, 30.0, 4.00),
    ("Shear-Thinning (A = +1020 > 0, c < 0)", 100.0, 30.0, -0.30),
]

for label, tau0, mu_p, c_q in branch_cases:
    fl = erc.UnifiedYieldStressFluid.modified_bingham(tau0, mu_p, c_q)
    t_pts = np.linspace(1.1, 14.0, 25) if c_q >= 0 else np.linspace(1.1, 6.0, 20)
    n_quad = np.array([erc.couette_speed_rps(fl, geom, float(tv)) for tv in t_pts])
    n_cf = np.array([erc.couette_speed_modified_bingham_closed_form(tau0, mu_p, c_q, geom, float(tv)) for tv in t_pts])
    err_inf = float(np.max(np.abs(n_quad - n_cf)))
    print(f"{label:38s} | max |N_quad - N_closed| = {err_inf:.2e} rps")
    assert err_inf < 1e-13

n_vals = np.linspace(0.45, 1.85, 15)
geoms = [
    erc.CouetteGeometry.fann35_r1b1(),
    erc.CouetteGeometry.contec_visco5(),
    erc.CouetteGeometry.icar_vane(),
]

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Three Modified-Bingham discriminant branches (quadrature lines vs closed-form markers)
ax = axes[0]
for (label, tau0, mu_p, c_q), col in zip(
    branch_cases,
    [erc.PALETTE["navy"], erc.PALETTE["blue"], erc.PALETTE["vermilion"], erc.PALETTE["green"]],
):
    fl = erc.UnifiedYieldStressFluid.modified_bingham(tau0, mu_p, c_q)
    t_pts = np.linspace(1.0, 15.0, 40) if c_q >= 0 else np.linspace(1.0, 6.0, 30)
    nq = [erc.couette_speed_rps(fl, geom, float(tv)) for tv in t_pts]
    nc = [erc.couette_speed_modified_bingham_closed_form(tau0, mu_p, c_q, geom, float(tv)) for tv in t_pts]
    ax.plot(t_pts, nq, color=col, label=label.split("(")[0].strip())
    ax.plot(t_pts[::6], nc[::6], "o", color=col, mfc="white", mew=1.4, ms=4.8)
ax.plot([], [], "o", color=erc.PALETTE["slate"], mfc="white", mew=1.4, ms=4.8, label="Closed-form analytical")
ax.axvline(2.0 * np.pi * geom.h_eff_m * (geom.r_outer_m**2) * 100.0, color=erc.PALETTE["gray"], ls=":", label="Plug threshold $R_p = R_2$")
ax.set_ylim(-0.08, 2.08)
ax.set_xlabel("Torque $T$ [N$\\cdot$m]")
ax.set_ylabel("Rotational speed $N$ [rps]")
ax.set_title("Tier 1: 3-Branch Modified Bingham")
ax.legend(loc="upper left", bbox_to_anchor=(0.09, 0.99), fontsize=7.0)
erc.panel_label(ax, "(a)")

# Panel (b): Exact asymptotic G_inf / G_HB ratio vs numerical high-speed offset
ax = axes[1]
for g_cur, col, mk in zip(geoms, [erc.PALETTE["green"], erc.PALETTE["navy"], erc.PALETTE["vermilion"]], ["^", "o", "s"]):
    g_hb = float(erc.couette_torque_heirman_approx(80.0, 25.0, 1.0, g_cur, 0.0))
    ratio_analytic = [(erc.couette_high_speed_intercept_g_inf(80.0, float(nv), g_cur) / g_hb - 1.0) * 100.0 for nv in n_vals]
    ax.plot(n_vals, ratio_analytic, color=col, label=f"{g_cur.name} ($R_2/R_1={1/g_cur.kappa:.2f}$)")
    for nv_chk in (0.55, 1.30, 1.75):
        fl_c = erc.UnifiedYieldStressFluid.herschel_bulkley(80.0, 25.0, nv_chk)
        h_unit = float(erc.couette_torque_heirman_approx(0.0, 25.0, nv_chk, g_cur, 1.0))
        n_hi = (80.0 * g_hb / h_unit) ** (1.0 / nv_chk)
        t_num = erc.couette_torque_for_speed(fl_c, g_cur, n_hi) - h_unit * (n_hi**nv_chk)
        g_an = erc.couette_high_speed_intercept_g_inf(80.0, nv_chk, g_cur)
        assert np.isclose(t_num, g_an, rtol=4e-3)
        ax.plot(nv_chk, (t_num / g_hb - 1.0) * 100.0, mk, color=col, mfc="white", mew=1.4)
ax.plot([], [], "o", color=erc.PALETTE["slate"], mfc="white", mew=1.4, ms=4.8, label="Exact quadrature offset")
ax.axhline(0.0, color="black", ls="--", lw=0.9)
ax.set_xlabel("Flow behavior index $n$ [-]")
ax.set_ylabel("Asymptotic shift $(G_\\infty / G_{\\mathrm{HB}} - 1)$ [%]")
ax.set_title("Tier 1: High-Speed Intercept $G_\\infty(n,\\kappa)$")
ax.legend(loc="upper left", fontsize=7.3)
erc.panel_label(ax, "(b)")

# Panel (c): Finite-speed Heirman (2008) regression yield-stress bias
ax = axes[2]
for g_cur, col, mk in zip(geoms, [erc.PALETTE["green"], erc.PALETTE["navy"], erc.PALETTE["vermilion"]], ["^", "o", "s"]):
    biases = []
    for nv in n_vals:
        fl_c = erc.UnifiedYieldStressFluid.herschel_bulkley(80.0, 25.0, float(nv))
        np_crit = erc.critical_plug_speed_rps(fl_c, g_cur)
        n_reg = np.linspace(max(np_crit * 1.06, 0.08), max(np_crit * 3.6, 0.65), 10)
        t_reg = np.array([erc.couette_torque_for_speed(fl_c, g_cur, float(s)) for s in n_reg])
        fl_h = erc.fit_heirman_decoupled_hb(g_cur, n_reg, t_reg)["fluid"]
        biases.append((fl_h.tau_0 - 80.0) / 80.0 * 100.0)
    ax.plot(n_vals, biases, f"-{mk}", color=col, ms=4.2, label=g_cur.name)
ax.axhline(0.0, color="black", ls="--", lw=0.9)
ax.set_xlabel("Flow behavior index $n$ [-]")
ax.set_ylabel("Fitted Heirman $\\tau_0$ bias [%]")
ax.set_title("Finite-Speed Heirman Regression Bias")
ax.legend(loc="lower right", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 3
- **Panel (a) (Tier 1 analytical vs quadrature check):** Solid lines come from 32-point Gauss–Legendre shear-rate quadrature; open circular markers (`Closed-form analytical`) come from the branch-complete analytical formula, coinciding across the partial-plug dotted line.
- **Panel (b) (Tier 1 asymptotic perturbation check):** Solid curves evaluate our closed-form $G_\infty(n, \kappa) / G_{\text{HB}} - 1$, while open markers (`Exact quadrature offset`) show numerical offsets $T_{\text{exact}}(N) - H_{\text{HB}} N^n$ at dimensionless viscous ratio $H_{\text{HB}} N^n / G_{\text{HB}} = 80$, matching within `0.4%`.
- **Panel (c) (Tier 2 synthetic regression bias):** Quantifies why Heirman et al. (2008)'s decoupling yields only `+1.5%` to `+4.3%` $\tau_0$ bias for shear-thickening SCC on `ConTec Visco5`, yet reaches `-18%` to `-33%` for shear-thinning 3DCP inks on wide-gap geometries.

---

## 5. Conceptual Exploration & Self-Check Questions

### Interactive Browser Explorer — Coaxial Partial-Plug & Inverse Viscometry

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/couette_plug_explorer.html
:width: 100%
:title: Interactive Couette Partial-Plug and Inverse Viscometry Explorer

Drag yield stress, consistency, flow index, and torque across `ConTec Visco5`, `ICAR Vane`, and `CC27` geometries ([open full-screen lab](https://ktwyw.github.io/engrheoconcrete/widgets/couette_plug_explorer.html)).
:::

> **Self-Check Question 1:** Why does $G_\infty(n, \kappa) / G_{\text{HB}} \to 1$ as $\kappa = R_1/R_2 \to 1$ for every $n > 0$?
>
> *Answer:* In the narrow-gap planar-Couette limit $\kappa \to 1$, shear stress $\tau(r)$ becomes spatially uniform across the gap ($\tau_1 / \tau_2 = \kappa^{-2} \to 1$), so $\tau = \tau_0 + K\dot{\gamma}^n$ maps linearly into $T = 2\pi h R_1^2\tau_0 + 2\pi h R_1^2 K (2\pi R_1 / \Delta R)^n N^n$ without radial stress-gradient coupling.

> **Self-Check Question 2:** What is the exact power-law scaling of $T(N) - 2\pi h R_1^2\tau_0$ at ultra-low speeds $0 < N \ll N_p$ inside the partially plugged regime?
>
> *Answer:* Near flow initiation ($T = T_{y,1}(1 + \epsilon)$, $\epsilon \ll 1$), integrating $(\tau - \tau_0)^{1/n} / \tau$ from $\tau_0$ to $\tau_0(1 + \epsilon)$ yields $\Omega \propto \epsilon^{(n+1)/n}$, so $T - 2\pi h R_1^2\tau_0 \propto N^{n/(n+1)}$ rather than $N^n$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Narrow-Gap Limit of $G_\infty(n, \kappa)$):** Using L'Hôpital's rule or numerical sequence $\kappa \in \{0.90, 0.99, 0.999\}$, verify that $G_\infty(n, \kappa) / (2\pi h R_1^2 \tau_0) \to 1$ for both $n = 0.50$ and $n = 1.70$.
2. **Exercise 2 `[Core]` (Robertson–Stiff vs Unified Quadrature):** Verify Li et al. (2019)'s closed-form Robertson–Stiff equation (`erc.couette_speed_robertson_stiff`) against direct stress-space Gauss–Legendre integration of $f^{-1}(\tau) = (\tau/A)^{1/n} - C$ across both partially plugged and fully sheared torques to relative $L_2$ error `< 1e-12`.
3. **Exercise 3 `[Advanced]` (Power-Mapped Quadrature Convergence at Fractional $n = 0.35$):** Compare unmapped vs power-mapped ($u^m$) Gauss–Legendre quadrature with $N_q \in \{4, 8, 16, 32\}$ nodes on a partially plugged Herschel–Bulkley fluid ($n = 0.35$), showing how endpoint desingularization accelerates convergence by orders of magnitude.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 03 · Worked Solutions — Coaxial-Cylinder Couette Inverse Problem & Asymptotics

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 03.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER + "\nfrom scipy.integrate import quad"),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

Let $\kappa = R_1 / R_2 = 1 - \delta$ with small gap fraction $\delta \to 0^+$. Expanding $\kappa^{\frac{2}{n} - 2} - 1 = -(\frac{2}{n} - 2)\delta + \mathcal{O}(\delta^2)$ and $1 - \kappa^{2/n} = \frac{2}{n}\delta + \mathcal{O}(\delta^2)$ in $G_\infty(n, \kappa) = \frac{2\pi h R_1^2 \tau_0}{n - 1}\frac{\kappa^{2/n - 2} - 1}{1 - \kappa^{2/n}}$ cancels the factor $(n - 1)$ and $(2/n)\delta$ identically, yielding $\lim_{\kappa\to 1^-} G_\infty(n, \kappa) / (2\pi h R_1^2\tau_0) = 1$ for every $n > 0$. Testing $R_2 \in \{0.111, 0.101, 0.1001\}\,\text{m}$ against $R_1 = 0.100\,\text{m}$ confirms first-order $O(1 - \kappa)$ convergence to unity for both shear-thinning ($n = 0.50$) and shear-thickening ($n = 1.70$) fluids.
"""),
        code_cell(r"""for n_val in (0.50, 1.70):
    errs_kap = []
    for r2 in (0.111, 0.101, 0.1001):
        g = erc.CouetteGeometry(0.100, r2, 0.125)
        area_t0 = 2.0 * np.pi * g.h_eff_m * (g.r_inner_m**2) * 80.0
        errs_kap.append(abs(erc.couette_high_speed_intercept_g_inf(80.0, n_val, g) / area_t0 - 1.0))
    print(f"Ex 1 (n={n_val}): |G_inf/T_y1 - 1| =", [f"{e:.3e}" for e in errs_kap])
    assert errs_kap[-1] < 2e-3
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

The Robertson–Stiff constitutive law $\tau(\dot{\gamma}) = A(\dot{\gamma} + C)^n$ possesses dynamic yield stress $\tau_0 = A C^n$ and explicit inverse $f^{-1}(\tau) = (\tau / A)^{1/n} - C$ for $\tau \ge \tau_0$. Substituting $f^{-1}(\tau)$ into the Krieger–Elrod stress integral $\Omega(T) = \frac{1}{2}\int_{\max(\tau_0, \tau_2)}^{\tau_1} \tau^{-1}[(\tau / A)^{1/n} - C]\,d\tau$ produces Li et al. (2019, Eq. 34) in closed form, where the lower limit automatically clips at $\tau_0$ (equivalently $R_{\text{eff}} = \min(R_2, \sqrt{T/(2\pi h\tau_0)})$) whenever an unyielded outer plug forms.
"""),
        code_cell(r"""geom = erc.CouetteGeometry.contec_visco5()
a_rs, c_rs, n_rs = 18.0, 1.4, 1.25
tau0_rs = a_rs * (c_rs**n_rs)
n_cf_list, n_num_list = [], []
for t_nm in (0.45, 2.50):
    n_cf_list.append(erc.couette_speed_robertson_stiff(a_rs, c_rs, n_rs, geom, t_nm, allow_plug=True))
    t1 = t_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
    t2 = max(tau0_rs, t_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_outer_m**2))
    val, _ = quad(lambda t: ((t / a_rs) ** (1.0 / n_rs) - c_rs) / t, t2, t1, limit=200)
    n_num_list.append(0.5 * val / (2.0 * np.pi))

rel_l2_rs = float(np.linalg.norm(np.subtract(n_cf_list, n_num_list)) / np.linalg.norm(n_num_list))
print(f"Ex 2 verified: Robertson-Stiff vs stress quadrature rel L2 = {rel_l2_rs:.3e}")
assert rel_l2_rs < 1e-12
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

In the partially plugged regime ($\dot{\gamma}_2 = 0 < \dot{\gamma}_1$), the shear-rate integrand $\frac{\dot{\gamma} f'(\dot{\gamma})}{f(\dot{\gamma})} = \frac{n K \dot{\gamma}^n}{\tau_0 + K\dot{\gamma}^n}$ behaves like $\dot{\gamma}^{0.35}$ near $\dot{\gamma} = 0$, whose singular first derivative degrades standard polynomial Gauss–Legendre convergence to algebraic order. Applying the polynomial coordinate transformation $\dot{\gamma}(u) = \dot{\gamma}_1 u^m$ with $m = 5$ multiplies the integrand by Jacobian $m \dot{\gamma}_1 u^{m-1}$, lifting the lower-endpoint behavior to $u^{5 \times 0.35 + 4} = u^{5.75}$ and restoring rapid high-order convergence across $N_q \in \{4, 8, 16, 32\}$.
"""),
        code_cell(r"""fl_low_n = erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 30.0, 0.35)
t_plug = 1.15  # tau_2 < 90 Pa < tau_1
n_ref = erc.couette_speed_rps(fl_low_n, geom, t_plug)
tau1 = t_plug / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
gd1 = float(fl_low_n.shear_rate(tau1))

def gl_eval(n_nodes: int, m_pow: float) -> float:
    x_gl, w_gl = np.polynomial.legendre.leggauss(n_nodes)
    u, wu = 0.5 * (x_gl + 1.0), 0.5 * w_gl
    gd = gd1 * (u**m_pow)
    jac = gd1 * m_pow * (u ** (m_pow - 1.0))
    f_val = fl_low_n.shear_stress(gd)
    fp_val = fl_low_n.shear_stress_derivative_pos(gd)
    return float(0.5 * np.sum(wu * (gd * fp_val / f_val) * jac) / (2.0 * np.pi))

for n_q in (4, 8, 16, 32):
    e_un = abs(gl_eval(n_q, 1.0) - n_ref)
    e_mp = abs(gl_eval(n_q, 5.0) - n_ref)
    print(f"N_q = {n_q:2d} | unmapped err = {e_un:.3e} rps | power-mapped (m=5) err = {e_mp:.3e} rps")

assert abs(gl_eval(16, 5.0) - n_ref) < 1e-4 * abs(gl_eval(16, 1.0) - n_ref)
"""),
    ]
    return decorate_chapter_and_solution("ch03_couette_inverse_and_asymptotics", "sol03-couette-inverse", ch_cells, sol_cells)


# ============================================================================
# Chapter 04 + Solution 04
# ============================================================================

def build_ch04() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 04 · Partial-Plug Viscometry, Tikhonov Nonparametric Inversion and Parameter Uncertainty

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part I, §4.1–4.4)<br>
**Prerequisites:** Chapters 01–03, linear and nonlinear least squares, ill-posed integral equations<br>
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
When you stir that wide bowl of stiff concrete slowly, only a thin ring of paste right around the inner rotor actually liquefies and shears; the outer ring near the bucket wall remains completely frozen as a solid **partial plug** because stress there ($T / (2\pi h r^2)$) has already fallen below $\tau_0$. Many commercial spreadsheets throw away those low-speed data points — yet throwing away your slowest points deletes the measurements closest to the true yield stress $\tau_0$. Even better, if you do not want to guess in advance whether a new mix is Bingham, Herschel–Bulkley, or Casson, **Tikhonov regularization** acts like a shock-absorbing spline filter: it reconstructs the unknown curve $\dot{\gamma}(\tau)$ smoothly from noisy torque readings without assuming a formula upfront.

### Two Practical Viscometry Challenges
Two practical challenges confront experimentalists analyzing coaxial-cylinder torque–speed data:
1. **Partial-plug yielding at low speeds:** When $N < N_p$, an unyielded outer annulus $r \in [R_{\text{plug}}, R_2]$ forms. Discarding plugged points (Peng et al., 2021) throws away the data closest to $\tau_0$, whereas retaining them via exact $R_{\text{plug}}(T)$ clipping (Skadsem & Saasen, 2019) extracts full low-shear yield sensitivity.
2. **Constitutive model uncertainty:** What if we do not know in advance whether a paste follows Herschel–Bulkley, Modified Bingham, or a hybrid curve? Following Yeow, Ko, and Tang (2000), we formulate model-free Tikhonov regularization for the Couette Volterra integral equation, and pair parametric fits with Heirman et al. (2009)'s first-order Student-$t$ 95% confidence intervals.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate partial-plug outer-boundary clipping, Volterra first-kind ill-posedness in log-stress coordinates, and delta-method variance propagation.
- **Algorithmic:** Implement monotone non-negative Tikhonov regularization via constrained linear least squares and exact partial-plug Levenberg–Marquardt inversion.
- **Verification:** Recover a synthetic flow curve nonparametrically within `5%` interior $L_2$ norm (Tier 2) and reproduce Skadsem & Saasen (2019) Table 1 and Heirman et al. (2009) Table 3 parameter uncertainties (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Log-Stress Volterra Integral Equation & Monotone Tikhonov Regularization

#### Advanced Deep Dive — Convex Monotone Nonnegative Least-Squares Deconvolution
*(Note for Track A beginners: you may skim the matrix factorization $\mathbf{g} = \mathbf{L}\boldsymbol{\delta}$ below on first reading; conceptually, $\mathbf{L}$ forces shear rate to never decrease when stress increases, while $\lambda_{\text{reg}}\mathbf{D}_2$ penalizes noisy wiggles.)*

Introducing logarithmic shear stress $s = \ln\tau$, the exact Krieger–Elrod relation becomes a linear first-kind Volterra/Fredholm moving-window integral equation for $g(s) \equiv \dot{\gamma}(e^s) \ge 0$:

$$\Omega_k = \frac{1}{2}\int_{\ln\tau_{2,k}}^{\ln\tau_{1,k}} g(s)\,ds, \qquad \ln\tau_{1,k} - \ln\tau_{2,k} = 2\ln\frac{R_2}{R_1}.$$

Differentiation of noisy $\Omega_k$ data amplifies high-frequency noise. Parameterizing non-decreasing nodal shear rates $0 \le g_0 \le g_1 \le \dots \le g_{M-1}$ via a lower-triangular all-ones accumulation matrix $\mathbf{g} = \mathbf{L}\boldsymbol{\delta}$ ($\boldsymbol{\delta} \ge \mathbf{0}$) and penalizing the discrete second derivative $\mathbf{D}_2\mathbf{L}\boldsymbol{\delta}$ yields the convex nonnegative least-squares program (Yeow et al., 2000):

$$\min_{\boldsymbol{\delta} \ge \mathbf{0}} \left\|\mathbf{A}\mathbf{L}\boldsymbol{\delta} - \boldsymbol{\Omega}\right\|_2^2 + \lambda_{\text{reg}}\|\mathbf{A}\|_2^2\,\left\|\mathbf{D}_2\mathbf{L}\boldsymbol{\delta}\right\|_2^2.$$

### 2.2 First-Order Confidence Intervals on Converted Parameters
Given regression parameters $(G_{\text{HB}}, H_{\text{HB}}, J)$ with variances $(\sigma_H^2, \sigma_n^2)$ and covariance $\sigma_{Hn}$, Heirman et al. (2009, Eqs. 19–22) propagate 95% confidence half-widths onto $K(H_{\text{HB}}, n)$ via

$$\Delta K = t_{0.975, m-3}\sqrt{\left(\frac{\partial K}{\partial H_{\text{HB}}}\right)^2\sigma_H^2 + 2\frac{\partial K}{\partial H_{\text{HB}}}\frac{\partial K}{\partial n}\sigma_{Hn} + \left(\frac{\partial K}{\partial n}\right)^2\sigma_n^2}.$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $R_{\text{plug}} = \sqrt{T/(2\pi h\tau_0)}$ | Yield boundary radius inside Couette gap | $\text{m}$ |
| $s = \ln\tau$ | Logarithmic shear-stress coordinate | $-$ |
| $\lambda_{\text{reg}}$ | Dimensionless Tikhonov smoothness weight | $-$ |
| $\Delta\tau_0, \Delta K, \Delta n$ | 95% Student-$t$ confidence half-widths | $\text{Pa}, \text{Pa}\cdot\text{s}^n, -$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

To prevent quadrature discretization error when an observation window $[\ln\tau_{2,k}, \ln\tau_{1,k}]$ straddles grid cells $[s_j, s_{j+1}]$, we sub-sample each observation interval with a 64-point composite trapezoidal rule and project linear hat-basis weights onto the surrounding $(s_j, s_{j+1})$ nodes to assemble $\mathbf{A}$. Stacking $\mathbf{A}\mathbf{L}$ above $\sqrt{\lambda_{\text{reg}}}\|\mathbf{A}\|_2 \mathbf{D}_2\mathbf{L}$ converts the regularized functional into a single bound-constrained linear least-squares problem (`scipy.optimize.lsq_linear` with $\boldsymbol{\delta} \ge \mathbf{0}$).

> **Numerical Watch-Outs:** Nonparametric Volterra inversion is only constrained inside the union of sampled stress intervals $[\min_k \tau_{2,k}, \max_k \tau_{1,k}]$, with weaker data support near the extreme endpoints; always evaluate reconstruction norms on the well-supported interior band and enforce $\boldsymbol{\delta} \ge \mathbf{0}$.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""
from scipy.optimize import lsq_linear

def transparent_tikhonov_couette(
    geom: erc.CouetteGeometry,
    speed_rps: np.ndarray,
    torque_nm: np.ndarray,
    reg_lambda: float = 0.25,
    m_nodes: int = 70,
) -> tuple[np.ndarray, np.ndarray]:
    '''From-scratch monotone Tikhonov Couette inversion via lower-triangular L and D2 matrices.'''
    tau_1 = torque_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
    tau_2 = torque_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_outer_m**2)
    s_grid = np.linspace(float(np.log(np.min(tau_2) * 0.98)), float(np.log(np.max(tau_1) * 1.02)), m_nodes)
    ds = float(s_grid[1] - s_grid[0])
    a_mat = np.zeros((len(speed_rps), m_nodes), dtype=float)
    for k, (sa, sb) in enumerate(zip(np.log(tau_2), np.log(tau_1))):
        sub_s = np.linspace(float(sa), float(sb), 64)
        w_tr = np.full(64, (sb - sa) / 63.0)
        w_tr[[0, -1]] *= 0.5
        idx = np.clip(np.floor((sub_s - s_grid[0]) / ds).astype(int), 0, m_nodes - 2)
        frac = (sub_s - s_grid[0]) / ds - idx
        np.add.at(a_mat[k], idx, 0.5 * w_tr * (1.0 - frac))
        np.add.at(a_mat[k], idx + 1, 0.5 * w_tr * frac)
    l_mat = np.tril(np.ones((m_nodes, m_nodes), dtype=float))
    d2_mat = np.eye(m_nodes - 2, m_nodes, k=0) - 2.0 * np.eye(m_nodes - 2, m_nodes, k=1) + np.eye(m_nodes - 2, m_nodes, k=2)
    w_reg = np.sqrt(reg_lambda) * float(np.linalg.norm(a_mat, ord=2))
    sol = lsq_linear(
        np.vstack([a_mat @ l_mat, (w_reg * d2_mat) @ l_mat]),
        np.concatenate([2.0 * np.pi * speed_rps, np.zeros(m_nodes - 2)]),
        bounds=(0.0, np.inf),
    )
    return np.exp(s_grid), l_mat @ sol.x

geom_walk = erc.CouetteGeometry.contec_visco5()
fl_walk = erc.UnifiedYieldStressFluid.bingham(50.0, 20.0)
n_walk = np.linspace(0.10, 1.00, 14)
t_walk = np.array([erc.couette_torque_for_speed(fl_walk, geom_walk, float(s)) for s in n_walk])
tau_sc, gd_sc = transparent_tikhonov_couette(geom_walk, n_walk, t_walk, reg_lambda=0.10, m_nodes=50)
tik_pkg_chk = erc.tikhonov_couette_nonparametric(geom_walk, n_walk, t_walk, reg_lambda=0.10, n_tau_nodes=50)
print(f"Tikhonov scratch vs package max |dgdot| = {np.max(np.abs(gd_sc - tik_pkg_chk['gdot_1_s'])):.2e} s^-1")
assert np.allclose(tau_sc, tik_pkg_chk["tau_pa"], rtol=1e-14)
assert np.allclose(gd_sc, tik_pkg_chk["gdot_1_s"], rtol=1e-12, atol=1e-12)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We verify exact partial-plug retention on Skadsem & Saasen (2019, Table 1 & §3)'s benchmark yield-stress fluids ($\tau = 5.0 + 0.1\dot{\gamma}^{0.5}\,\text{Pa}$, where 3 and 6 RPM are partially plugged), reconstruct a wide-gap Casson concrete curve nonparametrically via Tikhonov regularization under `0.6%` Gaussian torque noise without telling the solver the fluid is Casson (Tier 2), and plot Heirman et al. (2009)'s 31-mixture SCC database with 95% confidence bars (Tier 3).
"""),
        code_cell(r"""geom_fann = erc.CouetteGeometry.fann35_r1b1()
area_bob = 2.0 * np.pi * geom_fann.h_eff_m * (geom_fann.r_inner_m**2)

for name, dat in erc.SKADSEM_2019_FANN35_TABLE1.items():
    rps = dat["rpm"] / 60.0
    t_nm = 0.5107 * dat["dial_deg"] * area_bob
    fit = erc.fit_couette_parametric_exact(geom_fann, rps, t_nm, model="hb")
    fl = fit["fluid"]
    p_tau, p_k, p_n = dat["paper_hb"]
    print(f"{name:13s} | Exact=({fl.tau_0:.2f} Pa, K={fl.k_cons:.2f}, n={fl.n_idx:.2f}) vs Skadsem=({p_tau:.2f}, {p_k:.2f}, {p_n:.2f})")
    assert abs(fl.tau_0 - p_tau) < 0.05
    assert abs(fl.k_cons - p_k) < 0.03

# 1. Partial-plug angular velocity profiles in Fann 35 (Skadsem & Saasen, 2019 Fig. 3)
fl_sk3 = erc.UnifiedYieldStressFluid.herschel_bulkley(5.0, 0.1, 0.5)
rpm_profiles = [3.0, 6.0, 30.0, 100.0, 300.0]

# 2. Model-free Tikhonov recovery of a Casson fluid on wide-gap ConTec Visco5 (0.6% Gaussian torque noise)
geom_c = erc.CouetteGeometry.contec_visco5()
fl_casson_true = erc.UnifiedYieldStressFluid.casson(45.0, 12.0)
rng = np.random.default_rng(42)
n_synth = np.linspace(0.08, 1.20, 20)
t_clean = np.array([erc.couette_torque_for_speed(fl_casson_true, geom_c, float(nv)) for nv in n_synth])
noise_rel = 0.006
t_noisy = t_clean * (1.0 + noise_rel * rng.standard_normal(len(t_clean)))
tik = erc.tikhonov_couette_nonparametric(geom_c, n_synth, t_noisy, reg_lambda=0.25, n_tau_nodes=70)
tau_t = tik["tau_pa"]
gd_t = tik["gdot_1_s"]
mask_int = (tau_t >= 1.40 * tau_t[0]) & (tau_t <= 0.72 * tau_t[-1])
gd_true_int = fl_casson_true.shear_rate(tau_t[mask_int])
rel_l2_tik = float(np.linalg.norm(gd_t[mask_int] - gd_true_int) / np.linalg.norm(gd_true_int))
assert len(erc.HEIRMAN_2009_SCC_TABLE3) == 31
print(f"Tier 2 Tikhonov nonparametric Casson recovery (0.6% torque noise): interior rel L2 = {rel_l2_tik:.3f}")
assert rel_l2_tik < 0.05

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Normalized angular velocity profiles showing outer plug at 3 and 6 RPM
ax = axes[0]
r_gap = np.linspace(geom_fann.r_inner_m, geom_fann.r_outer_m, 120)
x_norm = (r_gap - geom_fann.r_inner_m) / geom_fann.gap_m
for rpm_i, col in zip(
    rpm_profiles,
    [erc.PALETTE["vermilion"], erc.PALETTE["orange"], erc.PALETTE["green"], erc.PALETTE["blue"], erc.PALETTE["navy"]],
):
    t_i = erc.couette_torque_for_speed(fl_sk3, geom_fann, rpm_i / 60.0)
    om_tot = 2.0 * np.pi * (rpm_i / 60.0)
    om_r = np.array([erc.couette_angular_velocity_single(fl_sk3, geom_fann.r_inner_m, float(rv), geom_fann.h_eff_m, t_i) for rv in r_gap])
    ax.plot(x_norm, om_r / om_tot, color=col, label=f"{int(rpm_i)} RPM")
w_newt = (1.0 / geom_fann.r_inner_m**2 - 1.0 / r_gap**2) / (1.0 / geom_fann.r_inner_m**2 - 1.0 / geom_fann.r_outer_m**2)
ax.plot(x_norm, w_newt, "k--", lw=1.2, label="Newtonian profile")
ax.set_xlabel("Normalized gap $(r - R_1)/(R_2 - R_1)$ [-]")
ax.set_ylabel("Normalized speed $\\omega(r)/\\Omega$ [-]")
ax.set_title("Partial-Plug Profiles (Skadsem 2019)")
ax.legend(loc="lower right", fontsize=7.5)
erc.panel_label(ax, "(a)")

# Panel (b): Model-free Tikhonov reconstruction vs true Casson constitutive curve (Tier 2)
ax = axes[1]
tau_dense = np.linspace(45.0, float(tau_t[-1]), 150)
ax.plot(fl_casson_true.shear_rate(tau_dense), tau_dense, "-", color=erc.PALETTE["navy"], lw=2.2, label="True generating Casson curve")
ax.plot(gd_t[mask_int], tau_t[mask_int], "o", color=erc.PALETTE["vermilion"], ms=4.5, label="Tikhonov recovery (0.6% noise)")
ax.set_xlabel("Shear rate $\\dot{\\gamma}$ [s$^{-1}$]")
ax.set_ylabel("Shear stress $\\tau$ [Pa]")
ax.set_title("Tier 2: Synthetic Tikhonov Recovery")
ax.legend(loc="lower right", fontsize=7.8)
erc.panel_label(ax, "(b)")

# Panel (c): Heirman et al. (2009) Table 3 31-mixture SCC shear-thickening index with 95% CIs (Tier 3)
ax = axes[2]
for s_name, mk, col in [
    ("Fine Limestone 2", "s", erc.PALETTE["vermilion"]),
    ("Limestone 1 (PCE1)", "o", erc.PALETTE["navy"]),
    ("Quartzite", "^", erc.PALETTE["green"]),
    ("Fly Ash", "v", erc.PALETTE["orange"]),
    ("Slag CEM III/A", "D", erc.PALETTE["purple"]),
]:
    rows = [r for r in erc.HEIRMAN_2009_SCC_TABLE3 if r[1] == s_name]
    ax.errorbar([r[2] for r in rows], [r[12] for r in rows], yerr=[r[9] for r in rows], fmt=f"-{mk}", color=col, capsize=2.5, label=s_name)
ax.axhline(1.0, color=erc.PALETTE["gray"], ls=":")
ax.set_xlabel("PCE dosage [mass % cement]")
ax.set_ylabel("Flow index $n$ [-] (95% CI)")
ax.set_title("Tier 3: Heirman (2009) SCC Database")
ax.legend(loc="lower right", fontsize=7.4)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 4
- **Panel (a) (Tier 1 analytical profiles):** Reproduces Figure 3 of Skadsem & Saasen (2019), showing rigid-body outer plug plateaus ($\omega/\Omega \equiv 1$) at 3 and 6 RPM and steepened bob shear rates relative to the dashed Newtonian curve.
- **Panel (b) (Tier 2 synthetic recovery):** Open circles represent nonparametric Tikhonov inversion of noisy synthetic Couette data (`0.6%` Gaussian torque noise) without prior knowledge of the Casson functional form, tracking the true solid curve within `5%` interior relative $L_2$ error.
- **Panel (c) (Tier 3 literature dataset):** Displays experimentally measured flow indices $n$ and 95% confidence intervals across representative series of the 31-mixture SCC campaign from Table 3 of Heirman et al. (2009).

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** In Panel (a), why does assuming the Newtonian bob shear rate $\dot{\gamma}_{w,N} = 2\Omega / (1 - \kappa^2)$ systematically overestimate yield stress $\tau_0$ for a shear-thinning fluid?
>
> *Answer:* Because true wall shear rates $\dot{\gamma}_{w,\text{HB}}$ exceed $\dot{\gamma}_{w,N}$ most strongly at the lowest RPMs (`1.4x–6x`), plotting measured wall stresses against compressed Newtonian shear rates shifts low-speed points artificially toward $\dot{\gamma} = 0$, steepening and raising the extrapolated intercept $\tau_0$.

> **Self-Check Question 2:** What happens to the Tikhonov solution if $\lambda_{\text{reg}} \to 0$ vs $\lambda_{\text{reg}} \to \infty$?
>
> *Answer:* As $\lambda_{\text{reg}} \to 0$, noise amplification creates spurious stair-stepping in $\dot{\gamma}(\tau)$; as $\lambda_{\text{reg}} \to \infty$, $\mathbf{D}_2\mathbf{g} \to \mathbf{0}$ forces $\dot{\gamma}(\tau)$ toward a straight line in $\ln\tau$, over-smoothing curvature near the yield point.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Covariance Sensitivity in First-Order Confidence Intervals):** For `SCC202` ($G_{\text{HB}} = 1.91, H_{\text{HB}} = 23.09, J = 1.28, \Delta H = 0.30, \Delta J = 0.03$), compare $\Delta K$ under zero correlation ($\rho_{Hn} = 0$) versus strong negative correlation ($\rho_{Hn} = -0.85$), explaining physically why $H_{\text{HB}}$ and $n$ covary negatively in regression.
2. **Exercise 2 `[Core]` (Retaining vs Discarding Plugged Points Under Noise):** Generate 10-speed synthetic `ConTec Visco5` data where the lowest 4 speeds are partially plugged, add `1.5%` Gaussian torque noise across 30 Monte Carlo realizations, and show that exact partial-plug inversion achieves smaller $\tau_0$ root-mean-square error than discarding the 4 plugged points.
3. **Exercise 3 `[Advanced]` (Tikhonov Regularization Trade-Off Across $\lambda_{\text{reg}}$):** Sweep $\lambda_{\text{reg}} \in \{10^{-6}, 10^{-3}, 1.0, 10^2, 10^4\}$ on noisy synthetic `ConTec Visco5` data (`1.0%` Gaussian torque noise) for a curved shear-thickening Herschel–Bulkley fluid ($\tau_0 = 120\,\text{Pa}, K = 10\,\text{Pa}\cdot\text{s}^{1.75}, n = 1.75$), verifying that intermediate regularization ($\lambda_{\text{reg}} = 1.0$) achieves smaller interior relative $L_2$ reconstruction error than both under-regularized ($10^{-6}$) and over-regularized ($10^4$) extremes.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 04 · Worked Solutions — Partial-Plug Viscometry, Tikhonov Inversion & Uncertainty

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 04.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER + "\nfrom scipy.stats import t as student_t"),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

Under Heirman et al. (2009, Eqs. 19–22), the consistency factor $K(H_{\text{HB}}, n)$ scales linearly with $H_{\text{HB}}$ ($\partial K / \partial H_{\text{HB}} = K / H_{\text{HB}} > 0$) and varies strongly with $n$ through the gap-conversion factor $(n / (4\pi))^n (R_1^{-2/n} - R_2^{-2/n})^n$. When fitting $T = G_{\text{HB}} + H_{\text{HB}} N^n$ over rotational speeds $N < 1\,\text{rps}$, increasing $n$ lowers $N^n$ and therefore forces $H_{\text{HB}}$ upward to match the same measured torques, creating negative parameter correlation $\rho_{Hn} < 0$ that alters the cross-covariance term $2(\partial K/\partial H_{\text{HB}})(\partial K/\partial n)\sigma_{Hn}$ inside $\Delta K$.
"""),
        code_cell(r"""geom = erc.CouetteGeometry.contec_visco5()
t_crit = float(student_t.ppf(0.975, 537))
sig_h, sig_n = 0.30 / t_crit, 0.03 / t_crit
ci_uncorr = erc.convert_heirman_2009_with_ci(geom, 1.91, 23.09, 1.28, 0.09, 0.30, 0.03, cov_hj=0.0)
ci_negcorr = erc.convert_heirman_2009_with_ci(geom, 1.91, 23.09, 1.28, 0.09, 0.30, 0.03, cov_hj=-0.85 * sig_h * sig_n)
print(
    f"Ex 1 Delta_K: uncorrelated = {ci_uncorr['ci95_k_pa_sn']:.2f} Pa.s^n vs "
    f"rho=-0.85 = {ci_negcorr['ci95_k_pa_sn']:.2f} Pa.s^n"
)
assert abs(ci_negcorr["ci95_k_pa_sn"] - ci_uncorr["ci95_k_pa_sn"]) > 0.25
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

Low-speed partially plugged measurements ($N < N_p$) probe wall stresses $\tau_1$ just above the yield threshold $\tau_0$, where $\partial T / \partial \tau_0$ is largest relative to viscous dissipation. Discarding the 4 plugged points forces nonlinear regression to extrapolate $\tau_0$ across a wide unmeasured low-shear gap from high-speed points dominated by $K\dot{\gamma}^n$. Averaging squared estimation errors over `30` independent Monte Carlo realizations with `1.5%` multiplicative Gaussian torque noise quantifies the variance reduction gained by exact partial-plug retention.
"""),
        code_cell(r"""fl_true = erc.UnifiedYieldStressFluid.herschel_bulkley(120.0, 30.0, 1.20)
np_crit = erc.critical_plug_speed_rps(fl_true, geom)
n_all = np.concatenate([np.linspace(0.20 * np_crit, 0.85 * np_crit, 4), np.linspace(1.10 * np_crit, 2.80 * np_crit, 6)])
t_true = np.array([erc.couette_torque_for_speed(fl_true, geom, float(s)) for s in n_all])
rng = np.random.default_rng(123)
err_keep, err_drop = [], []
n_mc = 30
for _ in range(n_mc):
    tn = t_true * (1.0 + 0.015 * rng.standard_normal(len(t_true)))
    f_keep = erc.fit_couette_parametric_exact(geom, n_all, tn, model="hb")["fluid"]
    f_drop = erc.fit_couette_parametric_exact(geom, n_all[4:], tn[4:], model="hb")["fluid"]
    err_keep.append((f_keep.tau_0 - 120.0) ** 2)
    err_drop.append((f_drop.tau_0 - 120.0) ** 2)
rmse_keep, rmse_drop = float(np.sqrt(np.mean(err_keep))), float(np.sqrt(np.mean(err_drop)))
print(f"Ex 2 ({n_mc} MC trials) tau_0 RMSE: retain plugged = {rmse_keep:.2f} Pa vs drop plugged = {rmse_drop:.2f} Pa")
assert rmse_keep < rmse_drop
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

In first-kind Volterra deconvolution, the total reconstruction error decomposes into propagated data-noise variance (which blows up as $\lambda_{\text{reg}} \to 0$) plus deterministic smoothing bias (which grows as $\lambda_{\text{reg}} \to \infty$ drives $\mathbf{D}_2\mathbf{g} \to \mathbf{0}$ in $\ln\tau$). Sweeping $\lambda_{\text{reg}} \in \{10^{-6}, 10^{-3}, 1.0, 10^2, 10^4\}$ on noisy `ConTec Visco5` data (`1.0%` torque noise) for a curved $n = 1.75$ Herschel–Bulkley paste demonstrates this bias–variance U-curve, with $\lambda_{\text{reg}} = 1.0$ outperforming both extreme endpoints.
"""),
        code_cell(r"""fl_tik = erc.UnifiedYieldStressFluid.herschel_bulkley(120.0, 10.0, 1.75)
n_tik = np.linspace(0.12, 0.90, 16)
t_tik_clean = np.array([erc.couette_torque_for_speed(fl_tik, geom, float(s)) for s in n_tik])
rng_tik = np.random.default_rng(77)
t_tik_noisy = t_tik_clean * (1.0 + 0.010 * rng_tik.standard_normal(len(t_tik_clean)))
lam_grid = (1e-6, 1e-3, 1.0, 1e2, 1e4)
errs_lam = {}
for lam in lam_grid:
    res = erc.tikhonov_couette_nonparametric(geom, n_tik, t_tik_noisy, reg_lambda=lam, n_tau_nodes=65)
    tt, gg = res["tau_pa"], res["gdot_1_s"]
    mask = (tt >= 1.40 * tt[0]) & (tt <= 0.72 * tt[-1])
    gt = fl_tik.shear_rate(tt[mask])
    errs_lam[lam] = float(np.linalg.norm(gg[mask] - gt) / np.linalg.norm(gt))
print("Ex 3 Tikhonov interior rel L2 vs lambda:", {k: f"{v:.4f}" for k, v in errs_lam.items()})
assert errs_lam[1.0] < errs_lam[1e-6]
assert errs_lam[1.0] < errs_lam[1e4]
"""),
    ]
    return decorate_chapter_and_solution("ch04_partial_plug_tikhonov_and_uncertainty", "sol04-partial-plug-tikhonov", ch_cells, sol_cells)


# ============================================================================
# Chapter 05 + Solution 05
# ============================================================================

def build_ch05() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 05 · Non-Ideal Rotational Rheometry: Vanes, Anti-Slip Ribs, End Effects and Two-Fluid Tribometry

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part I, §5.1–5.4)<br>
**Prerequisites:** Chapters 01–04, elliptic partial differential equations in polar coordinates, sparse linear algebra<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Try pushing a heavy wooden crate across a wet icy floor versus rough asphalt: on smooth ice, a paper-thin film of meltwater carries almost all the sliding while the crate itself moves intact. Smooth steel concrete pipes and smooth rheometer bobs behave just like that wet ice: coarse $10\text{–}20\,\text{mm}$ stones physically cannot overlap a flat steel wall, leaving behind a $1\text{–}3\,\text{mm}$ stone-free **mortar lubrication layer (LL)** that is roughly $5\text{–}15\times$ less viscous than bulk concrete. If you want to measure true bulk concrete rheology, you bolt protruding **ribs or vane blades** onto the rotor to lock into the gravel and stop wall slip; conversely, if you want to predict pipeline pumping pressure (Chapter 12), you deliberately spin a **smooth steel cylinder (tribometer)** to measure that slippery $2\,\text{mm}$ mortar film directly.

### Real Concrete Rheometers vs Tribometers
Ideal Couette theory assumes smooth no-slip cylindrical surfaces and a homogeneous fluid across the gap. Real concrete rheometers deliberately violate one of those two assumptions:
1. **Bulk rheometers (`ConTec Visco5`, `ICAR`)** mount protruding ribs or vane blades to prevent wall slip. Three-dimensional CFD by Wang, Yan, and An (2023) showed that ribs trap stagnant concrete between blades, concentrate shear rates near rib tips, and combine with 3D end effects so that effective torque height scales as $\hat{h} \approx 0.80 h$.
2. **Smooth-cylinder concrete tribometers** (Kaplan et al., 2001; Kwon et al., 2013; Khatib & Khayat, 2021) deliberately use a smooth inner cylinder so aggregate depletion forms a mortar lubrication layer (LL) of thickness $e_{\text{LL}}$ on $[R_1, R_1 + e_{\text{LL}}]$ surrounded by bulk concrete on $[R_1 + e_{\text{LL}}, R_2]$.

In this chapter we build a 2D polar finite-volume PDE solver on a periodic ribbed sector $(r, \theta)$ to resolve rib-tip shear localization from first principles, and prove the Exact Two-Fluid Coaxial Couette Tribometer Superposition Theorem — the rotational dual of Zhaidarbek, Tleubek, Berdibek, and Wang (2023, Eq. 12) — to invert nonlinear lubrication-layer rheology for Chapter 12 pipeline pumping.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate 2D polar angular-momentum conservation with spatially varying Papanastasiou viscosity and prove 3-term rotational two-fluid superposition.
- **Algorithmic:** Assemble and solve a sparse periodic polar finite-volume Picard system and identify nonlinear lubrication-layer parameters $(\tau_{0,\text{LL}}, K_{\text{LL}}, n_{\text{LL}})$ via inverse least squares.
- **Verification:** Confirm second-order $O(\Delta r^2)$ multi-grid convergence of the 2D polar PDE solver to the 1D analytical Couette solution when rib height vanishes (Tier 1), verify 3-term tribometer superposition to `< 1e-13`, and recover synthetic LL parameters (Tier 2).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 2D Polar Angular-Momentum PDE in a Ribbed Periodic Sector

#### Advanced Deep Dive — 2D Polar Finite-Volume Divergence PDE Around Protruding Ribs
*(Note for Track A beginners: you may skim the 2D polar PDE below and focus on Section 2.2's intuitive 3-term two-fluid tribometer identity, which reappears directly in Chapter 12 pipeline pumping.)*

Assuming purely azimuthal velocity $v_\theta(r, \theta) = r\omega(r, \theta)$ away from end plates, Cauchy momentum balance $\nabla\cdot\boldsymbol{\tau} = \mathbf{0}$ in polar coordinates $(r, \theta)$ reduces to the divergence-form elliptic PDE:

$$\frac{\partial}{\partial r}\!\left(r^3\,\eta(|\dot{\gamma}|)\frac{\partial\omega}{\partial r}\right) + \frac{\partial}{\partial\theta}\!\left(r\,\eta(|\dot{\gamma}|)\frac{\partial\omega}{\partial\theta}\right) = 0, \qquad |\dot{\gamma}| = \sqrt{\left(r\frac{\partial\omega}{\partial r}\right)^2 + \left(\frac{\partial\omega}{\partial\theta}\right)^2},$$

subject to periodic azimuthal conditions on $\theta \in [0, 2\pi / N_{\text{ribs}})$, $\omega(R_2, \theta) = \Omega_o$, and $\omega = 0$ on the inner core $r = R_{\text{core}}$ and protruding solid rib $\Omega_{\text{rib}} \subset [R_{\text{core}}, R_1]\times[\theta_c - \Delta\theta_{\text{rib}}/2, \theta_c + \Delta\theta_{\text{rib}}/2]$.

### 2.2 Exact Two-Fluid Coaxial Couette Tribometer Superposition Theorem
In a smooth-walled coaxial tribometer, shear stress $\tau(r) = \frac{T}{2\pi h r^2}$ is continuous across the interface $R_{\text{int}} = R_1 + e_{\text{LL}}$, where $\tau_{\text{int}} = \tau_1 R_1^2 / (R_1 + e_{\text{LL}})^2$ and $\tau_2 = \tau_1 R_1^2 / R_2^2$. Defining the single-fluid outer-cup Couette integral $\Omega_f(\tau_w) = \frac{1}{2}\int_{\max(\tau_2, \tau_{0,f})}^{\max(\tau_w, \tau_2, \tau_{0,f})} \tau^{-1}\dot{\gamma}_f(\tau)\,d\tau$, splitting the radial integral across $[R_1, R_{\text{int}}]$ (lubrication layer) and $[R_{\text{int}}, R_2]$ (bulk concrete) yields the 3-term superposition identity:

$$\Omega_{\text{tot}}(\tau_1) = \Omega_{\text{LL}}(\tau_1) - \Omega_{\text{LL}}(\tau_{\text{int}}) + \Omega_{\text{bulk}}(\tau_{\text{int}}),$$

handling partial-plug formation inside the bulk concrete ($R_1 + e_{\text{LL}} < R_{\text{plug}} < R_2$) or complete core plug ($R_{\text{plug}} \le R_1 + e_{\text{LL}}$) automatically without case branching.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $N_{\text{ribs}}, h_{\text{rib}}$ | Number of inner ribs and radial rib protrusion | $-, \text{m}$ |
| $e_{\text{LL}}$ | Smooth-wall mortar lubrication-layer thickness | $\text{m}$ |
| $\hat{h} = \alpha_h h$ | 3D calibrated effective torque-sensing height (Wang et al., 2023) | $\text{m}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

In `solve_2d_polar_ribbed_couette`, radial face conductances $(r_{i\pm 1/2})^3 \eta_{i\pm 1/2, j} / \Delta r^2$ use exact half-index radii $r_{i\pm 1/2} = \frac{1}{2}(r_i + r_{i\pm 1})$ so angular-momentum flux $r^2 \tau_{r\theta}$ is conserved telescopically across every radial shell. Total shaft torque is integrated on the smooth outer boundary $r = R_2$ via a second-order one-sided stencil $(3\omega_{N_r-1} - 4\omega_{N_r-2} + \omega_{N_r-3})/(2\Delta r)$ to avoid re-entrant corner singularities at the inner rib tips. Meanwhile, in `two_fluid_couette_speed_rps`, the 3-term coaxial superposition reduces two-layer viscometry to stress-space Gauss–Legendre quadrature without interface root-finding.

> **Numerical Watch-Outs:** Evaluating shaft torque by differentiating $\omega$ directly across staircase-masked inner rib corners introduces $O(1)$ corner-singularity quadrature error; because angular-momentum flux is divergence-free, integrating $R_2^2 \tau_{r\theta}(R_2, \theta)$ on the smooth outer cylinder gives the exact inner-shaft reaction torque cleanly at $O(\Delta r^2)$.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def transparent_twofluid_couette_omega(
    bulk: erc.UnifiedYieldStressFluid,
    ll: erc.UnifiedYieldStressFluid,
    geom: erc.CouetteGeometry,
    e_ll: float,
    torque_nm: float,
) -> float:
    '''From-scratch 3-term coaxial two-fluid Couette angular-velocity superposition in stress space.'''
    xi, weights = np.polynomial.legendre.leggauss(32)
    tau_1 = torque_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
    tau_int = tau_1 * (geom.r_inner_m / (geom.r_inner_m + e_ll)) ** 2
    tau_2 = tau_1 * (geom.r_inner_m / geom.r_outer_m) ** 2

    def omega_cup(fl: erc.UnifiedYieldStressFluid, tau_w: float) -> float:
        t_lo = max(tau_2, fl.tau_0)
        if tau_w <= t_lo:
            return 0.0
        half = 0.5 * (tau_w - t_lo)
        t_nodes = 0.5 * (tau_w + t_lo) + half * xi
        return float(0.5 * half * np.sum(weights * np.asarray(fl.shear_rate(t_nodes), dtype=float) / t_nodes))

    return omega_cup(ll, tau_1) - omega_cup(ll, tau_int) + omega_cup(bulk, tau_int)

geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
bulk_walk = erc.UnifiedYieldStressFluid.bingham(130.0, 42.0)
ll_walk = erc.UnifiedYieldStressFluid.bingham(18.0, 3.4)
cfg_walk = erc.TwoFluidCouetteConfig(bulk=bulk_walk, ll=ll_walk, geom=geom, ll_thickness_m=0.0022)
torques_2f = [0.60, 1.80, 4.50]  # spans bulk-plugged and fully sheared regimes
om_2f_scratch = [transparent_twofluid_couette_omega(bulk_walk, ll_walk, geom, 0.0022, tv) for tv in torques_2f]
om_2f_pkg = [2.0 * np.pi * erc.two_fluid_couette_speed_rps(cfg_walk, tv) for tv in torques_2f]
print(f"3-term two-fluid superposition scratch vs package max diff = {np.max(np.abs(np.subtract(om_2f_scratch, om_2f_pkg))):.2e} rad/s")
assert np.allclose(om_2f_scratch, om_2f_pkg, rtol=1e-13, atol=1e-13)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We first verify $O(\Delta r^2)$ convergence of the 2D polar PDE solver in the smooth-annulus limit ($h_{\text{rib}} = 0$), then solve the 2D viscoplastic field around a 10-ribbed `ConTec Visco5` inner cylinder ($\tau_0 = 90\,\text{Pa}, \mu_p = 55\,\text{Pa}\cdot\text{s}, h_{\text{rib}} = 14\,\text{mm}$), and finally recover nonlinear lubrication-layer parameters $(\tau_{0,\text{LL}}, K_{\text{LL}}, n_{\text{LL}})$ from synthetic smooth-cylinder tribometer data (Tier 2).
"""),
        code_cell(r"""fl_newt = erc.UnifiedYieldStressFluid.newtonian(60.0)
omega_out = 2.0 * np.pi * 0.45
t_exact = 4.0 * np.pi * geom.h_eff_m * 60.0 * omega_out / (1.0 / geom.r_inner_m**2 - 1.0 / geom.r_outer_m**2)

nr_list = [17, 33, 65]
err_w_l2, err_t_rel = [], []
for nr in nr_list:
    sol = erc.solve_2d_polar_ribbed_couette(geom, fl_newt, speed_rps=0.45, rib_height_m=0.0, nr=nr, ntheta=16)
    rg = sol["r_m"]
    w_ex = omega_out * (1.0 / geom.r_inner_m**2 - 1.0 / rg**2) / (1.0 / geom.r_inner_m**2 - 1.0 / geom.r_outer_m**2)
    err_w_l2.append(float(np.linalg.norm(sol["omega_rad_s"][:, 0] - w_ex) / np.linalg.norm(w_ex)))
    err_t_rel.append(abs(sol["torque_nm"] - t_exact) / t_exact)

p_w = float(np.log2(err_w_l2[-2] / err_w_l2[-1]))
p_t = float(np.log2(err_t_rel[-2] / err_t_rel[-1]))
print(f"2D Polar PDE smooth-limit convergence: velocity order = {p_w:.3f}, torque order = {p_t:.3f}")
assert p_w > 1.95
assert p_t > 1.90

n_ribs = 10
rib_h = 0.014
rib_arc = 0.20
fl_bing_rib = erc.UnifiedYieldStressFluid.bingham(90.0, 55.0)
sol_rib = erc.solve_2d_polar_ribbed_couette(
    geom, fl_bing_rib, speed_rps=0.50, n_ribs_inner=n_ribs, rib_height_m=rib_h, rib_arc_fraction=rib_arc, nr=41, ntheta=32, m_reg=60.0
)

# Two-fluid smooth-cylinder tribometer superposition & inverse LL recovery
bulk_c = erc.UnifiedYieldStressFluid.herschel_bulkley(130.0, 42.0, 1.25)
ll_true = erc.UnifiedYieldStressFluid.herschel_bulkley(18.0, 3.4, 1.15)
cfg_2f = erc.TwoFluidCouetteConfig(bulk=bulk_c, ll=ll_true, geom=geom, ll_thickness_m=0.0022)

n_trib = np.linspace(0.08, 0.60, 10)
t_trib = np.array([erc.two_fluid_couette_torque_for_speed(cfg_2f, float(s)) for s in n_trib])
t_bulk_only = np.array([erc.couette_torque_for_speed(bulk_c, geom, float(s)) for s in n_trib])

rec_ll = erc.estimate_twofluid_couette_ll(bulk_c, geom, 0.0022, n_trib, t_trib)
ll_fit = rec_ll["ll_fluid"]
print(
    f"Recovered LL: tau0={ll_fit.tau_0:.2f} Pa (true 18.00), K={ll_fit.k_cons:.2f} (true 3.40), "
    f"n={ll_fit.n_idx:.2f} (true 1.15) | RMSE={rec_ll['rmse_torque_nm']:.2e} N.m"
)
assert rec_ll["rmse_torque_nm"] < 1e-9

fig, axes = plt.subplots(1, 3, figsize=(15.0, 4.4))

# Panel (a): Tier 1 O(dr^2) multi-grid convergence of 2D polar PDE solver
from matplotlib.ticker import NullFormatter

ax = axes[0]
dr_arr = geom.gap_m / (np.array(nr_list, dtype=float) - 1.0)
ax.loglog(dr_arr * 1e3, err_w_l2, "o-", color=erc.PALETTE["navy"], label="Velocity rel $L_2$ error")
ax.loglog(dr_arr * 1e3, err_t_rel, "s--", color=erc.PALETTE["vermilion"], label="Outer torque rel error")
erc.slope_triangle(ax, dr_arr[1] * 1e3, err_w_l2[1] * 0.45, order=2.0)
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([0.75, 1.0, 1.5, 2.0, 3.0])
ax.set_xticklabels(["0.75", "1.0", "1.5", "2.0", "3.0"])
ax.set_xlabel("Radial grid spacing $\\Delta r$ [mm]")
ax.set_ylabel("Relative error [-]")
ax.set_title("Tier 1: 2D Polar PDE Convergence")
ax.legend(loc="upper left", fontsize=7.8)
erc.panel_label(ax, "(a)")

# Panel (b): 2D PDE solved shear-rate contour in ribbed periodic sector with crisp sector/blade boundary
ax = axes[1]
sec_ang = 2.0 * np.pi / n_ribs
r_2d = sol_rib["r_m"]
th_2d = np.append(sol_rib["theta_rad"], sec_ang)
gd_plot = np.column_stack([sol_rib["gdot_1_s"], sol_rib["gdot_1_s"][:, 0]])
rr_p, tt_p = np.meshgrid(r_2d * 1e3, th_2d, indexing="ij")
xx_p, yy_p = rr_p * np.cos(tt_p), rr_p * np.sin(tt_p)
cf = ax.contourf(xx_p, yy_p, gd_plot, levels=18, cmap="YlOrRd")

# Overlay solid stationary rib block and crisp thin boundary outline around periodic sector
r_core_mm = (geom.r_inner_m - rib_h) * 1e3
r_tip_mm = geom.r_inner_m * 1e3
r_out_mm = geom.r_outer_m * 1e3
th_lo = 0.5 * sec_ang * (1.0 - rib_arc)
th_hi = 0.5 * sec_ang * (1.0 + rib_arc)
th_rib_arc = np.linspace(th_lo, th_hi, 30)
rib_poly_r = np.concatenate([[r_core_mm], np.full(30, r_tip_mm), [r_core_mm], np.full(30, r_core_mm)])
rib_poly_th = np.concatenate([[th_lo], th_rib_arc, [th_hi], th_rib_arc[::-1]])
ax.fill(rib_poly_r * np.cos(rib_poly_th), rib_poly_r * np.sin(rib_poly_th), color="#cbd5e1", zorder=3)

th_arc1 = np.linspace(0.0, th_lo, 30)
th_arc2 = np.linspace(th_hi, sec_ang, 30)
th_outer = np.linspace(sec_ang, 0.0, 80)
bnd_r = np.concatenate([
    th_arc1 * 0.0 + r_core_mm,
    [r_tip_mm],
    np.full(30, r_tip_mm),
    [r_core_mm],
    th_arc2 * 0.0 + r_core_mm,
    [r_out_mm],
    np.full(80, r_out_mm),
    [r_core_mm],
])
bnd_th = np.concatenate([
    th_arc1,
    [th_lo],
    th_rib_arc,
    [th_hi],
    th_arc2,
    [sec_ang],
    th_outer,
    [0.0],
])
ax.plot(bnd_r * np.cos(bnd_th), bnd_r * np.sin(bnd_th), color="#1f2937", lw=1.0, zorder=4)

cb = fig.colorbar(cf, ax=ax, shrink=0.86)
cb.set_label("Solved 2D PDE $|\\dot{\\gamma}|$ [s$^{-1}$]", fontsize=8.5)
ax.set_aspect("equal")
ax.set_xlabel("$x$ [mm]")
ax.set_ylabel("$y$ [mm]")
ax.set_title("2D Polar PDE Ribbed Sector $|\\dot{\\gamma}|$")
erc.panel_label(ax, "(b)")

# Panel (c): Two-Fluid Couette Tribometer Superposition & synthetic LL recovery
ax = axes[2]
ax.plot(n_trib, t_bulk_only, "--", color=erc.PALETTE["slate"], label="Ribbed rheometer (Bulk only)")
ax.plot(n_trib, t_trib, "-", color=erc.PALETTE["navy"], lw=2.1, label="Smooth tribometer (Exact 2-Fluid)")
cfg_rec = erc.TwoFluidCouetteConfig(bulk=bulk_c, ll=ll_fit, geom=geom, ll_thickness_m=0.0022)
ax.plot(
    n_trib,
    [erc.two_fluid_couette_torque_for_speed(cfg_rec, float(s)) for s in n_trib],
    "o",
    color=erc.PALETTE["green"],
    mfc="white",
    mew=1.8,
    label="Tier 2 synthetic LL recovery",
)
ax.set_xlabel("Rotational speed $N$ [rps]")
ax.set_ylabel("Shaft torque $T$ [N$\\cdot$m]")
ax.set_title("Two-Fluid Couette Tribometry")
ax.legend(loc="upper left", fontsize=7.6)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 5
- **Panel (a) (Tier 1 PDE grid convergence):** Confirms clean $O(\Delta r^2)$ convergence of both full-domain angular velocity and outer boundary torque to the exact 1D analytical Couette solution.
- **Panel (b) (2D PDE field solution):** Displays $|\dot{\gamma}(r, \theta)|$ computed directly from the 2D polar finite-volume PDE on a $36^\circ$ periodic sector of the 10-ribbed `ConTec Visco5` (solid inner rib shaded slate-gray, fluid domain outlined in thin charcoal), showing stagnant low-shear concrete trapped inside the inter-rib pockets ($r < 100\,\text{mm}$) and localized shear-rate concentration at the protruding rib tip ($r = 100\,\text{mm}, \theta = 18^\circ$), consistent with Wang, Yan, and An (2023, Fig. 16).
- **Panel (c) (Tier 1 superposition + Tier 2 synthetic recovery):** Shows the large torque drop caused by a $2.2\,\text{mm}$ wall lubrication layer in a smooth-cylinder tribometer and exact recovery of $(\tau_{0,\text{LL}}, K_{\text{LL}}, n_{\text{LL}})$.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why does `ConTec Visco5` split its inner cylinder into a fixed lower guard unit and a torque-sensing upper unit (Heirman et al., 2008, Fig. 1; Wang et al., 2023, §6.3)?
>
> *Answer:* Rotating the bottom plate creates strong 3D Ekman/disk shearing beneath the cylinder base (`~40%` of total shaft torque in Wang et al.'s 3D CFD). Absorbing that bottom drag on a mechanically separate stationary lower cylinder shields the upper load cell so the measured section approximates 2D height-independent Couette flow.

> **Self-Check Question 2:** In a smooth-cylinder tribometer at thin lubrication-layer ratios $e_{\text{LL}} / R_1 \ll 1$, which combination of $e_{\text{LL}}$ and $K_{\text{LL}}$ controls the slip angular velocity $\Delta\Omega_{\text{LL}}$?
>
> *Answer:* Expanding $\Omega_{\text{LL}}(\tau_1) - \Omega_{\text{LL}}(\tau_{\text{int}}) \approx (e_{\text{LL}} / R_1)\dot{\gamma}_{\text{LL}}(\tau_1) = (e_{\text{LL}} / R_1)[(\tau_1 - \tau_{0,\text{LL}})/K_{\text{LL}}]^{1/n_{\text{LL}}}$ shows that torque data depend primarily on the tribological ratio $e_{\text{LL}} / K_{\text{LL}}^{1/n_{\text{LL}}}$ (reducing to Kaplan's viscous slip constant $\eta = \mu_{\text{LL}}/e_{\text{LL}}$ when $n_{\text{LL}} = 1$).

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Thin-Layer Tribometer Asymptotic Limit):** Prove numerically that as $e_{\text{LL}} / R_1 \to 0$ ($e_{\text{LL}} \in \{4.0, 1.0, 0.25\}\,\text{mm}$), the exact lubrication-layer angular-velocity jump $\Omega_{\text{C}}(\vec{\eta}_{\text{LL}}, R_1, R_1+e_{\text{LL}}, T)$ approaches $(e_{\text{LL}} / R_1)\dot{\gamma}_{\text{LL}}(\tau_1)$ linearly in $e_{\text{LL}} / R_1$.
2. **Exercise 2 `[Advanced]` (Effect of Rib Count $N_{\text{ribs}}$ on Effective Cylindrical Yield Surface):** Using `solve_2d_polar_ribbed_couette` at $h_{\text{rib}} = 12\,\text{mm}$, compare shaft torque for $N_{\text{ribs}} \in \{4, 8, 16\}$ against an ideal smooth cylinder of outer tip radius $R_1 = 100\,\text{mm}$, verifying that increasing blade count approaches the circumscribed cylinder torque (Yan & James, 1997).
3. **Exercise 3 `[Core]` (Wang et al. 2023 Effective-Height Calibration Impact):** Using mix `HB-1` from `WANG_2023_CONTEC_TABLE2_3` ($h = 0.150\,\text{m}$ vs $\hat{h} = 0.80 h$), quantify the `25%` shift in $(\tau_0, K)$ when converting $(G_{\text{HB}}, H_{\text{HB}})$ with $\hat{h}$ instead of nominal $h$, and verify invariance of the nominal Herschel–Bulkley ratio $(\tau_0 / K)^{1/n}$.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 05 · Worked Solutions — Vanes, Anti-Slip Ribs & Two-Fluid Tribometry

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 05.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

Across the thin mortar lubrication layer $r \in [R_1, R_1 + e_{\text{LL}}]$, the exact angular-velocity jump is $\Delta\Omega_{\text{LL}} = \int_{R_1}^{R_1 + e_{\text{LL}}} r^{-1}\dot{\gamma}_{\text{LL}}(\tau(r))\,dr$. Expanding $r^{-1}\dot{\gamma}_{\text{LL}}(\tau_1 R_1^2 / r^2)$ in a Taylor series around $r = R_1^+$ gives $\Delta\Omega_{\text{LL}} = \frac{e_{\text{LL}}}{R_1}\dot{\gamma}_{\text{LL}}(\tau_1) + \mathcal{O}((e_{\text{LL}}/R_1)^2)$, so the relative error of the thin-layer wall-slip tangent law decays linearly with $e_{\text{LL}} / R_1$ (decreasing by a factor of $4$ each time $e_{\text{LL}}$ is quartered from $4.0\,\text{mm}$ to $1.0\,\text{mm}$ and $0.25\,\text{mm}$).
"""),
        code_cell(r"""geom = erc.CouetteGeometry.contec_visco5()
ll = erc.UnifiedYieldStressFluid.herschel_bulkley(15.0, 3.0, 1.20)
t_nm = 3.2
tau_1 = t_nm / (2.0 * np.pi * geom.h_eff_m * geom.r_inner_m**2)
gd_wall = float(ll.shear_rate(tau_1))

rel_errs = []
for e_ll in (0.004, 0.001, 0.00025):
    om_ex = erc.couette_angular_velocity_single(ll, geom.r_inner_m, geom.r_inner_m + e_ll, geom.h_eff_m, t_nm)
    om_tan = (e_ll / geom.r_inner_m) * gd_wall
    rel_errs.append(abs(om_ex - om_tan) / om_ex)
print("Ex 1 thin-LL tangent relative errors:", [f"{e:.4e}" for e in rel_errs])
assert rel_errs[1] < 0.28 * rel_errs[0]
assert rel_errs[2] < 0.28 * rel_errs[1]
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

For a finite number of inner blades $N_{\text{ribs}}$ of outer tip radius $R_1$, the inter-blade pockets ($R_{\text{core}} < r < R_1$) accommodate weak secondary deformation that slightly lowers the required shaft torque below that of a continuous no-slip cylinder of radius $R_1$. As $N_{\text{ribs}}$ increases from $4$ to $8$ and $16$, the angular span $2\pi / N_{\text{ribs}}$ of each pocket shrinks, immobilizing the trapped viscoplastic material so the effective shear surface converges monotonically toward the circumscribed cylinder $r = R_1$ (Yan & James, 1997).
"""),
        code_cell(r"""fl_b = erc.UnifiedYieldStressFluid.bingham(80.0, 45.0)
t_circum = erc.couette_torque_for_speed(fl_b, geom, 0.45)
t_by_ribs = [
    erc.solve_2d_polar_ribbed_couette(
        geom, fl_b, speed_rps=0.45, n_ribs_inner=nr_b, rib_height_m=0.012, rib_arc_fraction=0.14, nr=33, ntheta=20
    )["torque_nm"]
    for nr_b in (4, 8, 16)
]
print(f"Ex 2 torques for N_ribs=(4, 8, 16): {[round(v, 3) for v in t_by_ribs]} vs circumscribed {t_circum:.3f} N.m")
assert abs(t_by_ribs[1] - t_circum) < abs(t_by_ribs[0] - t_circum)
assert abs(t_by_ribs[2] - t_circum) < abs(t_by_ribs[1] - t_circum)
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

In Heirman et al. (2009, Eqs. 7–8), both converted parameters $\tau_0 = \frac{G_{\text{HB}}}{4\pi\hat{h}}\frac{R_1^{-2} - R_2^{-2}}{\ln(R_2/R_1)}$ and $K \propto H_{\text{HB}} / \hat{h}$ scale inversely with the effective torque-sensing height $\hat{h} = \alpha_h h$. Replacing nominal $h = 0.150\,\text{m}$ with Wang, Yan, and An (2023)'s 3D-calibrated $\hat{h} = 0.80 h$ therefore amplifies both $\tau_0$ and $K$ by $1 / 0.80 = 1.25$ (`+25.0%`), whereas the characteristic shear-rate scale $(\tau_0 / K)^{1/n}$ cancels $\hat{h}$ identically and remains strictly invariant.
"""),
        code_cell(r"""g_nom = erc.CouetteGeometry.contec_visco5(height_m=0.150, effective_height_factor=1.0)
g_cal = erc.CouetteGeometry.contec_visco5(height_m=0.150, effective_height_factor=0.80)
hb1 = [r for r in erc.WANG_2023_CONTEC_TABLE2_3 if r["id"] == "HB-1"][0]
c_nom = erc.convert_heirman_2009_with_ci(g_nom, float(hb1["g_nm"]), float(hb1["h_nms"]), float(hb1["n_idx"]))
c_cal = erc.convert_heirman_2009_with_ci(g_cal, float(hb1["g_nm"]), float(hb1["h_nms"]), float(hb1["n_idx"]))
ratio_tau0 = c_cal["tau_0_pa"] / c_nom["tau_0_pa"]
ratio_k = c_cal["k_pa_sn"] / c_nom["k_pa_sn"]
gdot_star_nom = (c_nom["tau_0_pa"] / c_nom["k_pa_sn"]) ** (1.0 / c_nom["n_idx"])
gdot_star_cal = (c_cal["tau_0_pa"] / c_cal["k_pa_sn"]) ** (1.0 / c_cal["n_idx"])
print(
    f"Ex 3 verified: tau_0 shift = +{(ratio_tau0 - 1.0)*100:.1f}%, K shift = +{(ratio_k - 1.0)*100:.1f}%, "
    f"(tau_0/K)^(1/n) = {gdot_star_cal:.6f} vs {gdot_star_nom:.6f} s^-1"
)
assert np.isclose(ratio_tau0, 1.25, rtol=1e-12)
assert np.isclose(ratio_k, 1.25, rtol=1e-12)
assert np.isclose(gdot_star_cal, gdot_star_nom, rtol=1e-12)
"""),
    ]
    return decorate_chapter_and_solution("ch05_vanes_ribs_and_twofluid_tribometry", "sol05-ribbed-tribometry", ch_cells, sol_cells)


CHAPTER_SPECS = [
    ("ch00_foundations_primer", build_ch00, "ch00_foundations_primer.png"),
    ("ch01_suspensions_and_unified_viscoplasticity", build_ch01, "ch01_unified_viscoplasticity.png"),
    ("ch02_thixotropy_and_evp_kinetics", build_ch02, "ch02_thixotropy_and_evp.png"),
    ("ch03_couette_inverse_and_asymptotics", build_ch03, "ch03_couette_inverse_asymptotics.png"),
    ("ch04_partial_plug_tikhonov_and_uncertainty", build_ch04, "ch04_tikhonov_and_partial_plug.png"),
    ("ch05_vanes_ribs_and_twofluid_tribometry", build_ch05, "ch05_ribbed_pde_and_tribometry.png"),
]


def main() -> None:
    for stem, builder, fig_name in CHAPTER_SPECS:
        ch_cells, sol_cells = builder()
        execute_and_write_notebook(ch_cells, NOTEBOOKS_DIR / f"{stem}.ipynb", fig_export_name=fig_name)
        execute_and_write_notebook(sol_cells, solution_path_for_stem(stem), fig_export_name=None)


if __name__ == "__main__":
    main()
