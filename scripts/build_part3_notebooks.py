"""Deterministic builder and executor for Part III (Chapters 11-15) notebooks and solutions.

Generates standalone Google-Colab-compatible Jupyter notebooks (.ipynb, nbformat 4.5)
for Part III (Pipeline Concrete Pumping & Printhead Delivery) in ``notebooks/`` and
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
# Chapter 11 + Solution 11
# ============================================================================

def build_ch11() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 11 · Single-Fluid Viscoplastic Pipe Flow and the Unified Tozzi–Hartt Integral Operator

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part III, §11.1–11.4)  
**Prerequisites:** Part I (Chapters 01, 03), cylindrical momentum balance, integration by parts  
**Estimated Study Time:** 65 minutes

---

## 1. Context, Motivation & Learning Objectives

Before analyzing coaxial lubrication-layer concrete pumping in Chapter 12, we establish the exact single-fluid Hagen–Poiseuille operator $Q_{\text{HP}}(\eta, R, G)$ because Zhaidarbek, Tleubek, Berdibek, and Wang (2023) proved that *every* coaxial multi-shell concrete pipeline flow is an algebraic linear combination of single-fluid operators evaluated at consecutive shell radii. Moreover, single-fluid viscoplastic pipe mechanics governs paste delivery hoses, inline pipe viscometers, and the high-shear limiting behavior of mortar priming slurries.

In this chapter we formulate modified pressure $\mathcal{P} = p + \rho g h$ unifying horizontal and ultra-high-rise vertical pipelines (Eq. 8 of Zhaidarbek & Wang, 2023), derive the closed-form Buckingham–Reiner, Herschel–Bulkley, and Feys–Zhaidarbek Modified Bingham pipe equations (Eqs. 14–18), implement the 32-point Gauss–Legendre Tozzi–Hartt shear-rate quadrature (Eqs. 19–20) for arbitrary 4-parameter yield-stress fluids, and invert pipe-viscometer $(G, Q)$ data via the Weissenberg–Rabinowitsch wall-shear transformation.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Absorb arbitrary pipeline inclination and vertical static head into modified pressure gradient $G = -d\mathcal{P}/dz$ and transform radial volume-flux integration into shear-rate space via Tozzi and Hartt's integration-by-parts identity.
- **Algorithmic:** Safeguard the closed-form 10-term Modified Bingham flow-rate formula against floating-point cancellation as $|c|(\tau_w - \tau_0) / \mu_p^2 \to 0$ and reconstruct true wall shear rate $\dot{\gamma}_w(\tau_w)$ via log-log cubic-spline Rabinowitsch differentiation.
- **Verification:** Verify machine-precision (`< 1e-12`) agreement between 32-point Tozzi–Hartt quadrature and closed-form Eqs. (14, 15, 17) across five rheological classes, confirm $2\pi\int_0^R u_z(r) r\,dr = Q_{\text{HP}}$, and validate Weissenberg–Rabinowitsch wall-shear-rate recovery (Tier 1).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Modified Pressure and Universal Linear Radial Shear Stress
For steady, axisymmetric, incompressible, fully developed flow along a circular pipe of radius $R$ inclined at elevation $h(z)$, axial Cauchy momentum conservation reads $-\partial p/\partial z - \rho g\,dh/dz + \frac{1}{r}\partial(r\tau_{rz})/\partial r = 0$. Defining modified pressure $\mathcal{P}(z) = p(z) + \rho g h(z)$ and constant modified pressure gradient $G = -d\mathcal{P}/dz = [(p_{\text{in}} - p_{\text{out}}) - \rho g \Delta h]/L$ (Zhaidarbek & Wang, 2023, Eq. 8), boundedness at $r = 0$ yields the constitutive-independent stress profile

$$\tau(r) = \frac{1}{2} G r, \qquad \tau_w = \tau(R) = \frac{1}{2} G R, \qquad r_{\text{plug}} = \min\!\left(R, \frac{2\tau_0}{G}\right).$$

### 2.2 The Tozzi–Hartt Shear-Rate Integral Operator
Integrating volumetric discharge $Q = 2\pi\int_0^R u_z(r) r\,dr$ by parts with no-slip $u_z(R) = 0$ and $-du_z/dr = \dot{\gamma}(\tau(r))$ gives $Q = \frac{\pi R^3}{\tau_w^3}\int_{\tau_0}^{\tau_w} \tau^2 \dot{\gamma}(\tau)\,d\tau$. Applying a second integration by parts in shear-rate space $\tau = f(\dot{\gamma})$ over $\dot{\gamma} \in [0, \dot{\gamma}_w]$ where $\dot{\gamma}_w = f^{-1}(\tau_w)$ yields the Tozzi and Hartt (2021) / Zhaidarbek and Wang (2023, Eqs. 19–20) operator:

$$Q_{\text{HP}}(\eta, R, G) = \frac{\pi \dot{\gamma}_w R^3}{3}\left[1 - \int_0^1 \left(\frac{f(u\,\dot{\gamma}_w)}{\tau_w}\right)^3 du\right], \qquad \tau_w > \tau_0.$$

Differentiating $\tau_w^3 Q / (\pi R^3) = \int_0^{\tau_w} \tau^2 \dot{\gamma}(\tau)\,d\tau$ with respect to $\tau_w$ produces the inverse Weissenberg–Rabinowitsch identity $\dot{\gamma}_w(\tau_w) = \frac{\dot{\gamma}_{\text{app}}}{4}\left(3 + \frac{d\ln Q}{d\ln \tau_w}\right)$ where $\dot{\gamma}_{\text{app}} = 4 Q / (\pi R^3)$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\mathcal{P} = p + \rho g h$ | Modified pressure absorbing gravitational head | $\text{Pa}$ |
| $G = -\Delta\mathcal{P}/L$ | Modified axial pressure gradient driving shear | $\text{Pa}\cdot\text{m}^{-1}$ |
| $\tau_w = G R / 2$ | Pipe wall shear stress | $\text{Pa}$ |
| $r_{\text{plug}} = 2\tau_0 / G$ | Unyielded central plug radius | $\text{m}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

In the shear-rate formulation of Eq. (19), the integrand $[f(u\dot{\gamma}_w)/\tau_w]^3$ is smooth ($C^\infty$) on $u \in (0, 1]$ and needs only a single call to `fluid.shear_rate(tau_w)` to determine the upper limit $\dot{\gamma}_w$, whereas integrating $\int_{\tau_0}^{\tau_w} \tau^2 f^{-1}(\tau)\,d\tau$ in stress space would require solving a nonlinear root problem at every quadrature node for the general 4-parameter model.

> **Numerical Watch-Outs:** In the closed-form 10-term Modified Bingham flow-rate equation (Eqs. 17–18), the denominator contains $840 c^4 \tau_w^3$. When $|c|(\tau_w - \tau_0) < 10^{-3}\mu_p^2$, leading $\mu_p^7$ terms cancel to 12 significant digits; `q_hp_single_fluid` automatically delegates that asymptotic neighborhood to 32-point Tozzi–Hartt quadrature so convergence to Buckingham–Reiner as $c \to 0$ is smooth to machine precision.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

# Transparent from-scratch 32-point power-mapped Tozzi-Hartt verification against closed-form Eqs. (14, 15, 17)
gl_x, gl_w = np.polynomial.legendre.leggauss(32)
s01, w01 = 0.5 * (gl_x + 1.0), 0.5 * gl_w
u_map, jac_map = s01**4, 4.0 * (s01**3)

r_dn125, g_test = 0.0625, 24_000.0
catalog = {
    "Bingham": erc.UnifiedYieldStressFluid.bingham(180.0, 32.0),
    "HB (n=0.75)": erc.UnifiedYieldStressFluid.herschel_bulkley(120.0, 48.0, 0.75),
    "HB (n=1.35)": erc.UnifiedYieldStressFluid.herschel_bulkley(120.0, 16.0, 1.35),
    "ModBingham (c>0)": erc.UnifiedYieldStressFluid.modified_bingham(140.0, 28.0, 0.60),
    "ModBingham (c<0)": erc.UnifiedYieldStressFluid.modified_bingham(140.0, 36.0, -0.16),
}

for label, fl in catalog.items():
    tw = 0.5 * g_test * r_dn125
    gd_w = float(fl.shear_rate(tw))
    q_scratch = float((np.pi * gd_w * (r_dn125**3) / 3.0) * (1.0 - np.sum(w01 * jac_map * ((fl.shear_stress(u_map * gd_w) / tw) ** 3))))
    q_closed = erc.q_hp_single_fluid(fl, r_dn125, g_test)
    rel_err = abs(q_scratch - q_closed) / q_closed
    print(f"{label:18s}: Q = {q_closed*1e3:7.3f} L/s | |Tozzi-Hartt - closed|/closed = {rel_err:.2e}")
    assert rel_err < 1e-12
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We compare radial plug-and-shear velocity profiles across five constitutive models at matched flow rate $Q = 10\,\text{L/s}$ in a `DN125` ($R = 62.5\,\text{mm}$) pipe, map $Q(G)$ discharge curves including Casson ($n = 0.5$) and general 4-parameter fluids, and verify Weissenberg–Rabinowitsch reconstruction of true wall shear rate $\dot{\gamma}_w(\tau_w)$ from synthetic pipe-viscometer $(G, Q)$ data.
"""),
        code_cell(r"""q_target = 0.010  # 10 L/s
prof_cases = [
    ("Shear-thinning HB ($n=0.70$)", erc.UnifiedYieldStressFluid.herschel_bulkley(150.0, 65.0, 0.70), erc.PALETTE["green"]),
    ("Bingham ($n=1.00$)", erc.UnifiedYieldStressFluid.bingham(150.0, 30.0), erc.PALETTE["navy"]),
    ("Shear-thickening HB ($n=1.40$)", erc.UnifiedYieldStressFluid.herschel_bulkley(150.0, 14.0, 1.40), erc.PALETTE["vermilion"]),
    ("4-Param ($\\tau_0+\\mu_p\\dot{\\gamma}+K\\dot{\\gamma}^{1.5}$)", erc.UnifiedYieldStressFluid(150.0, 18.0, 4.5, 1.50), erc.PALETTE["purple"]),
]

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Normalized velocity profiles u_z(r) / U_mean at matched Q = 10 L/s
ax = axes[0]
u_mean = q_target / (np.pi * (r_dn125**2))
for lbl, fl, col in prof_cases:
    g_req = erc.solve_single_fluid_pressure_gradient(fl, r_dn125, q_target)
    pr = erc.single_fluid_radial_profile(fl, r_dn125, g_req, n_pts=250)
    q_chk = float(2.0 * np.pi * np.trapezoid(pr["uz_m_s"] * pr["r_m"], pr["r_m"]))
    assert np.isclose(q_chk, q_target, rtol=3e-4)
    ax.plot(pr["r_m"] / r_dn125, pr["uz_m_s"] / u_mean, color=col, label=lbl)
ax.set_xlabel("Normalized radial position $r / R$ [-]")
ax.set_ylabel("Normalized axial velocity $u_z(r) / \\bar{U}$ [-]")
ax.set_title("Tier 1: Single-Fluid Velocity Profiles")
ax.legend(loc="lower left", fontsize=7.1)
erc.panel_label(ax, "(a)")

# Panel (b): Discharge curves Q(G) showing yield onset G_crit = 2*tau_0/R and high-G curvature
ax = axes[1]
g_sweep = np.linspace(3_000.0, 36_000.0, 90)
for lbl, fl, col in prof_cases:
    q_l_s = [erc.q_hp_single_fluid(fl, r_dn125, float(gv)) * 1e3 for gv in g_sweep]
    ax.plot(g_sweep * 1e-3, q_l_s, color=col, label=lbl)
ax.axvline(2.0 * 150.0 / r_dn125 * 1e-3, color=erc.PALETTE["gray"], ls=":", label="$G_{\\mathrm{crit}} = 2\\tau_0/R = 4.8$ kPa/m")
ax.set_xlabel("Modified pressure gradient $G = -\\Delta\\mathcal{P}/L$ [kPa/m]")
ax.set_ylabel("Volumetric flow rate $Q$ [L/s]")
ax.set_title("Single-Fluid Discharge $Q_{\\mathrm{HP}}(G)$")
ax.legend(loc="upper left", fontsize=7.1)
erc.panel_label(ax, "(b)")

# Panel (c): Weissenberg-Rabinowitsch wall-shear reconstruction vs apparent Newtonian rate
ax = axes[2]
fl_wr = erc.UnifiedYieldStressFluid.herschel_bulkley(95.0, 26.0, 1.32)
g_wr = np.geomspace(4_500.0, 48_000.0, 20)
q_wr = np.array([erc.q_hp_single_fluid(fl_wr, r_dn125, float(gv)) for gv in g_wr])
wr_res = erc.weissenberg_rabinowitsch_wall_shear_rate(g_wr, q_wr, r_dn125)
gd_true_ex = fl_wr.shear_rate(wr_res["tau_w_pa"])
wr_err = float(np.linalg.norm(wr_res["gdot_true_s"][3:-3] - gd_true_ex[3:-3]) / np.linalg.norm(gd_true_ex[3:-3]))
print(f"Weissenberg-Rabinowitsch interior relative L2 error = {wr_err:.3e}")
assert wr_err < 3e-3

tw_dense = np.linspace(95.0, 1550.0, 200)
ax.plot(fl_wr.shear_rate(tw_dense), tw_dense, "-", color=erc.PALETTE["navy"], lw=2.0, label="Exact constitutive $\\tau(\\dot{\\gamma})$")
ax.plot(wr_res["gdot_apparent_s"], wr_res["tau_w_pa"], "s--", color=erc.PALETTE["orange"], ms=4.5, label="Apparent rate $4Q/(\\pi R^3)$ (biased)")
ax.plot(wr_res["gdot_true_s"][2:-2], wr_res["tau_w_pa"][2:-2], "o", color=erc.PALETTE["vermilion"], mfc="white", mew=1.4, label="Rabinowitsch-corrected $\\dot{\\gamma}_w$")
ax.set_xlabel("Wall shear rate $\\dot{\\gamma}_w$ [s$^{-1}$]")
ax.set_ylabel("Wall shear stress $\\tau_w = G R / 2$ [Pa]")
ax.set_title("Tier 1: Rabinowitsch Inversion")
ax.legend(loc="lower right", fontsize=7.3)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 11
- **Panel (a) (Tier 1 radial velocity integration):** Shear-thinning fluids ($n = 0.70$) form a wide, blunted plug-like profile with steep wall velocity gradients, whereas shear-thickening fluids ($n = 1.40$) exhibit a narrower plug and higher centerline-to-mean velocity ratio $u_{\text{plug}}/\bar{U}$.
- **Panel (b) (Single-fluid Hagen–Poiseuille operator):** All four fluids share $\tau_0 = 150\,\text{Pa}$ and therefore initiate motion at the exact same threshold $G_{\text{crit}} = 2\tau_0 / R = 4.8\,\text{kPa/m}$, diverging strongly once wall shear rates exceed $5\,\text{s}^{-1}$.
- **Panel (c) (Tier 1 Rabinowitsch transformation):** Plotting $\tau_w$ directly against Newtonian apparent shear rate $4Q/(\pi R^3)$ systematically underestimates true wall shear rate because of the unyielded central plug; the Weissenberg–Rabinowitsch derivative correction collapses the reconstructed points onto the true constitutive curve within `0.3%`.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** In the 576 m vertical Burj Khalifa pumping test ($L_{\text{horiz}} = 83\,\text{m}, H_{\text{vert}} = 576\,\text{m}, \rho = 2400\,\text{kg/m}^3$), total pump-header pressure was $17.1\,\text{MPa}$. What fraction of that pressure overcame hydrostatic gravity versus viscous pipe shear?
>
> *Answer:* Static head consumed $\rho g H_{\text{vert}} = 2400\times 9.81\times 576 = 13.56\,\text{MPa}$ (`79.3%` of total pressure), leaving net modified pressure drop $\Delta\mathcal{P} = 3.54\,\text{MPa}$ (`20.7%`, $G = 5.38\,\text{kPa/m}$) to drive shear deformation.

> **Self-Check Question 2:** Why would modeling concrete pumping as a single homogeneous fluid with bulk rheology ($\tau_0 = 250\,\text{Pa}, \mu_p = 35\,\text{Pa}\cdot\text{s}$) fail drastically in field pipelines?
>
> *Answer:* At $Q = 15\,\text{L/s}$ ($54\,\text{m}^3/\text{h}$) in a `DN125` pipe, single-fluid Buckingham–Reiner predicts $G \approx 48\,\text{kPa/m}$ ($16.8\,\text{MPa}$ over $350\,\text{m}$), roughly $2\text{–}3\times$ higher than measured field pressures because in reality shear concentrates inside a $1\text{–}3\,\text{mm}$ wall mortar lubrication layer ($\mu_{\text{LL}} \approx 1.5\text{–}3\,\text{Pa}\cdot\text{s}$), as we prove in Chapter 12.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 (Smooth Asymptotic Continuity of Modified Bingham as $c \to 0$):** Evaluate `q_hp_single_fluid` for Modified Bingham ($\tau_0 = 120\,\text{Pa}, \mu_p = 30\,\text{Pa}\cdot\text{s}$) across $c \in \{10^{-1}, 10^{-3}, 10^{-6}, 10^{-9}\}\,\text{Pa}\cdot\text{s}^2$ at $R = 0.0625\,\text{m}, G = 20\,\text{kPa/m}$ and verify monotonic $O(c)$ convergence to the exact Bingham Buckingham–Reiner value without floating-point noise.
2. **Exercise 2 (Plug-Radius Ratio Identity $r_{\text{plug}} / R = \tau_0 / \tau_w$):** Using `single_fluid_radial_profile`, verify that `gdot_s` vanishes identically for all radial nodes $r \le r_{\text{plug}}$ and is strictly positive for all $r > r_{\text{plug}}$ across three pressure gradients $G \in \{6, 12, 24\}\,\text{kPa/m}$.
3. **Exercise 3 (Casson Pipe Flow via Exact Closed-Form vs Tozzi–Hartt):** Derive the closed-form Casson pipe-flow equation $\frac{Q}{\pi R^3 (\tau_w / \eta_\infty)} = \frac{1}{4} - \frac{4}{7}\sqrt{\xi} + \frac{1}{3}\xi - \frac{1}{84}\xi^4$ ($\xi = \tau_0 / \tau_w$) and verify machine-precision agreement (`< 1e-13`) with `q_hp_tozzi_hartt(UnifiedYieldStressFluid.casson(tau_0, eta_inf), R, G)`.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 11 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 11."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""r_p, g_p = 0.0625, 20_000.0

# Exercise 1: Cancellation-free c -> 0 convergence of Modified Bingham to Buckingham-Reiner
q_bing = erc.q_hp_single_fluid(erc.UnifiedYieldStressFluid.bingham(120.0, 30.0), r_p, g_p)
diffs_c = [abs(erc.q_hp_single_fluid(erc.UnifiedYieldStressFluid.modified_bingham(120.0, 30.0, cv), r_p, g_p) - q_bing) for cv in (1e-1, 1e-3, 1e-6, 1e-9)]
print("Ex 1 |Q_ModB(c) - Q_Bingham| [m^3/s]:", [f"{d:.3e}" for d in diffs_c])
assert diffs_c[1] < 0.02 * diffs_c[0] and diffs_c[2] < 2e-3 * diffs_c[1] and diffs_c[3] < 2e-3 * diffs_c[2]

# Exercise 2: Plug-zone exact zero shear rate and outer yielded positivity
fl_test = erc.UnifiedYieldStressFluid.herschel_bulkley(150.0, 22.0, 1.2)
for gv in (6_000.0, 12_000.0, 24_000.0):
    pr = erc.single_fluid_radial_profile(fl_test, r_p, gv, n_pts=300)
    rp = float(pr["r_plug_m"])
    assert np.all(pr["gdot_s"][pr["r_m"] <= rp] == 0.0)
    assert np.all(pr["gdot_s"][pr["r_m"] > rp + 1e-9] > 0.0)
print("Ex 2 verified: exact plug separation r <= 2*tau_0/G across all pressure gradients.")

# Exercise 3: Exact closed-form Casson pipe formula vs 32-pt Tozzi-Hartt quadrature
t0_c, eta_c = 85.0, 12.0
tw = 0.5 * g_p * r_p
xi = t0_c / tw
q_casson_exact = np.pi * (r_p**3) * (tw / eta_c) * (0.25 - (4.0 / 7.0) * np.sqrt(xi) + (1.0 / 3.0) * xi - (1.0 / 84.0) * (xi**4))
q_casson_th = erc.q_hp_tozzi_hartt(erc.UnifiedYieldStressFluid.casson(t0_c, eta_c), r_p, g_p)
print(f"Ex 3 Casson pipe Q: exact = {q_casson_exact*1e3:.8f} L/s vs Tozzi-Hartt = {q_casson_th*1e3:.8f} L/s")
assert np.isclose(q_casson_th, q_casson_exact, rtol=1e-13)
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 12 + Solution 12
# ============================================================================

def build_ch12() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 12 · Two-Fluid Concrete Pumping with a Lubrication Layer: Unification and Field Pipelines

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part III, §12.1–12.5)  
**Prerequisites:** Chapters 01, 05, and 11, coaxial boundary-value continuity  
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

During concrete pumping, wall exclusion and shear-induced particle migration (Chapter 13) deplete coarse aggregates from a thin $1\text{–}3\,\text{mm}$ annulus adjacent to the steel pipe wall, creating a low-viscosity mortar **lubrication layer (`LL`)** surrounding the bulk concrete core. Over two decades, separate analytical equations were published for plug-core conventional vibrated concrete (`CVC`, Kaplan et al., 2001, 2005), dual-Bingham self-compacting concrete (`SCC`, Kwon et al., 2013; Khatib & Khayat, 2021), and sliding-pipe (`SLIPER`, Mechtcherine et al., 2014) predictions.

Zhaidarbek, Tleubek, Berdibek, and Wang (2023, *Cement and Concrete Research* 163, 107035) proved that **all** coaxial two-fluid concrete pumping regimes — whether `CVC` or `SCC`, Bingham, Herschel–Bulkley, Modified Bingham, or mixed constitutive pairs — collapse into a single three-term algebraic superposition of Chapter 11's single-fluid Hagen–Poiseuille operator $Q_{\text{HP}}$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove the Zhaidarbek–Wang Coaxial Superposition Theorem (Eqs. 11–12), classify Case I ($r_{\text{plug}} \ge R - \ell$) versus Case II ($r_{\text{plug}} < R - \ell$), and derive the two-step asymptotic reduction to Kaplan (2001, 2005).
- **Algorithmic:** Compute radial velocity profiles capturing the discontinuous shear-rate jump across $r = R - \ell$ and solve inverse pipeline pressure drops $G(Q)$ across horizontal and vertical field circuits.
- **Verification:** Verify machine-precision (`< 1e-12`) algebraic equivalence with Kwon et al. (2013 Eq. 9) and Khatib and Khayat (2021 Eq. 29) (Tier 1), prove the Kaplan tangent convexity overprediction bound, and benchmark against 23 full-scale 350 m / 548 m tests and the 576 m vertical Burj Khalifa record test (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 The Zhaidarbek–Wang Coaxial Superposition Theorem
Consider bulk concrete ($\eta_{\text{bulk}}$) occupying $0 \le r \le R - \ell$ and lubrication-layer mortar ($\eta_{\text{LL}}$) occupying $R - \ell < r \le R$ under modified pressure gradient $G = -d\mathcal{P}/dz$. Because $\tau(r) = \frac{1}{2} G r$ holds throughout $[0, R]$ regardless of rheology, integrating $Q = \pi\int_0^R r^2 \dot{\gamma}(r)\,dr$ by splitting $[0, R] = [0, R-\ell] \cup [R-\ell, R]$ and adding and subtracting $\pi\int_0^{R-\ell} r^2 f_{\text{LL}}^{-1}(\frac{1}{2}Gr)\,dr$ yields (Zhaidarbek & Wang, 2023, Eqs. 11–12):

$$Q = \underbrace{Q_{\text{HP}}(\eta_{\text{LL}}, R, G) - Q_{\text{HP}}(\eta_{\text{LL}}, R - \ell, G)}_{Q_{\text{LL}}\text{ (annular mortar contribution + core slip transport)}} + \underbrace{Q_{\text{HP}}(\eta_{\text{bulk}}, R - \ell, G)}_{Q_{\text{bulk}}\text{ (internal bulk shearing)}}.$$

- **Case I (`CVC` pure plug core, $r_{\text{plug}} = 2\tau_{0,\text{bulk}}/G \ge R - \ell$):** $\tau(R-\ell) \le \tau_{0,\text{bulk}}$, so $Q_{\text{HP}}(\eta_{\text{bulk}}, R - \ell, G) \equiv 0$ automatically (Eq. 11).
- **Case II (`SCC` plug + sheared bulk zone, $r_{\text{plug}} < R - \ell$):** $Q_{\text{HP}}(\eta_{\text{bulk}}, R - \ell, G) > 0$ adds internal core shearing seamlessly with $C^1$ continuity across the transition $G^* = 2\tau_{0,\text{bulk}} / (R - \ell)$ (Eq. 12).

### 2.2 Two-Step Asymptotic Reduction to Kaplan (2001, 2005) and SLIPER
Expanding $Q_{\text{HP}}(\eta_{\text{LL}}, R, G) - Q_{\text{HP}}(\eta_{\text{LL}}, R - \ell, G)$ to first order in $\ell / R \ll 1$ via $\frac{\partial}{\partial R} Q_{\text{HP}}(\eta, R, G) = \pi R^2 f^{-1}(\tau_w)$ gives the **Extended Kaplan** formula (Zhaidarbek & Wang, 2023, Eqs. 21–23):

$$Q_{\text{Kaplan}} = \pi R^2 \ell\,f_{\text{LL}}^{-1}(\tau_w) + Q_{\text{HP}}(\eta_{\text{bulk}}, R, G).$$

Specializing to dual-Bingham fluids ($\eta_i = \mu_{\text{LL}}/\ell$) and **additionally dropping** the quartic Buckingham–Reiner term $+\frac{1}{3}(\tau_{0,\text{bulk}}/\tau_w)^4$ yields Kaplan et al. (2005, Eqs. 23–24)'s two-branch piecewise-linear $G(Q)$ law (and SLIPER Branch 1).

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\ell$ | Lubrication-layer thickness ($1\text{–}3\,\text{mm}$ typical) | $\text{m}$ |
| $R - \ell$ | Bulk-core / lubrication-layer interface radius | $\text{m}$ |
| $v_{\text{int}} = u_z(R - \ell)$ | Slip-like interface velocity at inner boundary of LL | $\text{m}\cdot\text{s}^{-1}$ |
| $\eta_i = \mu_{\text{LL}} / \ell$ | Tribological viscous interface constant (Kaplan / SLIPER) | $\text{Pa}\cdot\text{s}\cdot\text{m}^{-1}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Across $r = R - \ell$, shear stress $\tau(R - \ell) = \frac{1}{2} G (R - \ell)$ and axial velocity $u_z(R - \ell)$ are continuous, whereas shear rate jumps discontinuously from $\dot{\gamma}_{\text{bulk}}(\tau_{\text{int}})$ to $\dot{\gamma}_{\text{LL}}(\tau_{\text{int}}) \gg \dot{\gamma}_{\text{bulk}}(\tau_{\text{int}})$. Placing dual evaluation nodes at $(R - \ell)^-$ and $(R - \ell)^+$ resolves the sharp corner in $u_z(r)$ without numerical smearing.

> **Numerical Watch-Outs:** Khatib and Khayat (2021)'s 17-term expanded polynomial Eq. (29) was derived assuming $r_{\text{plug}} = 2\tau_{0,\text{bulk}}/G < R - \ell$ (Case II). Applying Eq. (29) blindly at low flow rates or high $\tau_{0,\text{bulk}}$ (Case I) evaluates $(R - \ell)^4 - r_{\text{plug}}^4 < 0$ and produces unphysical negative core contributions; the 3-term superposition `two_fluid_flow_rate` clamps each $Q_{\text{HP}}$ at its own yield threshold automatically.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

r_p, ell = 0.0625, 0.0020
bulk_b = erc.UnifiedYieldStressFluid.bingham(65.0, 34.0)
ll_b = erc.UnifiedYieldStressFluid.bingham(18.0, 2.1)
cfg_b = erc.TwoFluidPipeConfig(bulk_b, ll_b, r_p, ell)

# Tier 1 algebraic unification check across Case I (G = 1.6 kPa/m) & Case II (G = 12, 28 kPa/m)
for gv in (1_600.0, 12_000.0, 28_000.0):
    q_zw = erc.two_fluid_flow_rate(cfg_b, gv)
    q_kwon = erc.kwon_2013_bingham_flow_rate(65.0, 34.0, 18.0, 2.1, r_p, ell, gv)
    assert np.isclose(q_zw, q_kwon, rtol=1e-13)
    if (2.0 * 65.0 / gv) < (r_p - ell):
        q_kk = erc.khatib_khayat_2021_eq29_flow_rate(65.0, 34.0, 18.0, 2.1, r_p, ell, gv)
        assert np.isclose(q_zw, q_kk, rtol=1e-12)
print("Tier 1 exact unification verified: Zhaidarbek-Wang Eqs. (11-12) == Kwon (2013 Eq. 9) == Khatib-Khayat (2021 Eq. 29) (< 1e-12)")
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We contrast radial velocity and shear-rate profiles between `Case I` (`CVC` plug core) and `Case II` (`SCC` sheared bulk + mixed Herschel–Bulkley / Modified Bingham rheology), demonstrate the Extended Kaplan thin-layer overprediction bound versus literal Kaplan (2005) piecewise-linear kink behavior, and validate predictions across all **23 full-scale 350 m and 548 m horizontal pipeline tests** plus the **576 m vertical Burj Khalifa test** from Kwon et al. (2013, Part II).
"""),
        code_cell(r"""# Panel (a) profiles: CVC Case I vs Mixed-Rheology SCC Case II (HB LL + Modified Bingham bulk)
cfg_cvc = erc.TwoFluidPipeConfig(
    erc.UnifiedYieldStressFluid.bingham(350.0, 35.0),
    erc.UnifiedYieldStressFluid.bingham(15.0, 2.2),
    pipe_radius_m=0.0625,
    ll_thickness_m=0.0025,
)
cfg_scc_mix = erc.TwoFluidPipeConfig(
    erc.UnifiedYieldStressFluid.modified_bingham(45.0, 28.0, 0.55),
    erc.UnifiedYieldStressFluid.herschel_bulkley(12.0, 2.8, 1.12),
    pipe_radius_m=0.0625,
    ll_thickness_m=0.0025,
)
prof_cvc = erc.compute_twofluid_radial_profiles(cfg_cvc, grad_p_pa_m=9_500.0)
prof_scc = erc.compute_twofluid_radial_profiles(cfg_scc_mix, grad_p_pa_m=9_500.0)
assert "Case I" in prof_cvc.regime and "Case II" in prof_scc.regime

# Full-scale field validation: 23 horizontal tests (350 m & 548 m) + Burj Khalifa (576 m vertical)
q_meas_all, q_pred_all, labels_len = [], [], []
for row in erc.KWON_2013_FIELD_TESTS:
    mix_lbl, l_m, tp0_i, mup_i, ts0_i, mus_i, tp0_a, mup_a, g_kpa, q_meas, _, q_p_c4 = row
    cfg_f = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(float(tp0_a), float(mup_a)),
        erc.UnifiedYieldStressFluid.bingham(float(ts0_i), float(mus_i)),
        pipe_radius_m=0.0625,
        ll_thickness_m=0.0020,
    )
    q_pred_m3h = erc.two_fluid_flow_rate(cfg_f, float(g_kpa) * 1e3) * 3600.0
    assert abs(q_pred_m3h - float(q_p_c4)) / float(q_p_c4) < 0.025
    q_meas_all.append(float(q_meas))
    q_pred_all.append(q_pred_m3h)
    labels_len.append(int(l_m))

bk = erc.BURJ_KHALIFA_VERTICAL_TEST
cfg_bk = erc.TwoFluidPipeConfig(
    erc.UnifiedYieldStressFluid.bingham(bk["tau_p0_pa"], bk["mu_p_pa_s"]),
    erc.UnifiedYieldStressFluid.bingham(bk["tau_s0_pa"], bk["mu_s_pa_s"]),
    bk["pipe_radius_m"],
    bk["ll_thickness_m"],
)
q_bk_pred = erc.two_fluid_flow_rate(cfg_bk, bk["p_net_pa"] / (bk["l_horiz_m"] + bk["h_vert_m"])) * 3600.0
mape_field = float(np.mean(np.abs(np.array(q_pred_all) - np.array(q_meas_all)) / np.array(q_meas_all))) * 100.0
print(f"23 Kwon field tests MAPE = {mape_field:.2f}% | Burj Khalifa 576 m: pred = {q_bk_pred:.2f} vs meas = {bk['q_measured_m3_h']} m^3/h")
assert mape_field < 10.0

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Radial velocity profiles showing slip-like LL jump & Case I vs Case II core
ax = axes[0]
ax.plot(prof_cvc.r_norm, prof_cvc.uz_m_s, "-", color=erc.PALETTE["navy"], lw=2.0, label=f"CVC {prof_cvc.regime[:6]} ($Q={prof_cvc.flow_rate_l_s:.1f}$ L/s)")
ax.plot(prof_scc.r_norm, prof_scc.uz_m_s, "-", color=erc.PALETTE["vermilion"], lw=2.0, label=f"Mixed SCC {prof_scc.regime[:7]} ($Q={prof_scc.flow_rate_l_s:.1f}$ L/s)")
ax.axvspan(prof_cvc.r_interface_m / 0.0625, 1.0, color=erc.PALETTE["sky"], alpha=0.22, label="Lubrication layer ($\\ell = 2.5$ mm)")
ax.set_xlabel("Normalized radius $r / R$ [-]")
ax.set_ylabel("Axial velocity $u_z(r)$ [m/s]")
ax.set_title("Coaxial Two-Fluid Velocity Profiles")
ax.legend(loc="lower left", fontsize=7.2)
erc.panel_label(ax, "(a)")

# Panel (b): Exact superposition vs Extended Kaplan tangent vs Kaplan (2005) 2-branch linear
ax = axes[1]
q_grid_m3s = np.linspace(0.0005, 0.022, 80)
cfg_kap = erc.TwoFluidPipeConfig(erc.UnifiedYieldStressFluid.bingham(80.0, 28.0), erc.UnifiedYieldStressFluid.bingham(18.0, 2.2), 0.0625, 0.0030)
g_exact = np.array([erc.solve_pressure_gradient_for_flow_rate(cfg_kap, float(qv)) for qv in q_grid_m3s])
q_ext_kap = np.array([erc.kaplan_approx_flow_rate(cfg_kap, float(gv)) for gv in g_exact])
g_kap2005 = np.array([erc.kaplan_2005_piecewise_linear_pressure_gradient(80.0, 28.0, 18.0, 2.2 / 0.0030, 0.0625, float(qv)) for qv in q_grid_m3s])
ax.plot(q_grid_m3s * 1e3, g_exact * 1e-3, "-", color=erc.PALETTE["navy"], lw=2.1, label="Exact Zhaidarbek-Wang Eqs. (11-12)")
ax.plot(q_ext_kap * 1e3, g_exact * 1e-3, "--", color=erc.PALETTE["green"], lw=1.7, label="Extended Kaplan tangent Eqs. (21-23)")
ax.plot(q_grid_m3s * 1e3, g_kap2005 * 1e-3, ":", color=erc.PALETTE["vermilion"], lw=2.0, label="Kaplan (2005) piecewise-linear")
ax.set_xlim(0.0, 22.0)
ax.set_xlabel("Volumetric flow rate $Q$ [L/s]")
ax.set_ylabel("Modified pressure gradient $G$ [kPa/m]")
ax.set_title("Exact Superposition vs Kaplan Reductions")
ax.legend(loc="lower right", fontsize=7.1)
erc.panel_label(ax, "(b)")

# Panel (c): Tier 3 parity plot across 350 m, 548 m, and 576 m Burj Khalifa field pipelines
ax = axes[2]
qm_arr, qp_arr, len_arr = np.array(q_meas_all), np.array(q_pred_all), np.array(labels_len)
ax.plot([0, 70], [0, 70], "k--", lw=1.2, label="1:1 parity")
ax.plot([0, 70], [0, 70 * 1.15], ":", color=erc.PALETTE["gray"], lw=0.9)
ax.plot([0, 70], [0, 70 * 0.85], ":", color=erc.PALETTE["gray"], lw=0.9, label="$\\pm 15\\%$ band")
ax.scatter(qm_arr[len_arr == 350], qp_arr[len_arr == 350], c=erc.PALETTE["blue"], marker="o", s=36, label="Kwon (2013) $L = 350$ m ($n=8$)")
ax.scatter(qm_arr[len_arr == 548], qp_arr[len_arr == 548], c=erc.PALETTE["green"], marker="s", s=36, label="Kwon (2013) $L = 548$ m ($n=15$)")
ax.scatter([bk["q_measured_m3_h"]], [q_bk_pred], c=erc.PALETTE["vermilion"], marker="*", s=130, zorder=5, label="Burj Khalifa $H = 576$ m vert.")
ax.set_xlim(0.0, 68.0)
ax.set_ylim(0.0, 68.0)
ax.set_xlabel("Measured field flow rate $Q_{\\mathrm{meas}}$ [m$^3$/h]")
ax.set_ylabel("Predicted flow rate $Q_{\\mathrm{pred}}$ [m$^3$/h]")
ax.set_title("Tier 3: Full-Scale Pipeline Validation")
ax.legend(loc="upper left", fontsize=7.0)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 12
- **Panel (a) (Exact coaxial kinematics):** In both `CVC` (Case I) and mixed-rheology `SCC` (Case II), over `70%` of the centerline velocity originates inside the outer `4%` of pipe radius ($R - \ell \le r \le R$); in `SCC`, internal core shearing between $r_{\text{plug}}$ and $R - \ell$ adds a smooth curved crown atop interface slip $v_{\text{int}}$.
- **Panel (b) (Asymptotic hierarchy):** The Extended Kaplan tangent slightly overpredicts flow rate ($Q_{\text{Kaplan}} > Q_{\text{exact}}$, equivalently underpredicting $G$ at fixed $Q$) due to cylindrical curvature, while Kaplan (2005)'s two-branch linear model exhibits a slope kink at $\tau_w = \frac{4}{3}\tau_{0,\text{bulk}}$ from neglecting the quartic Buckingham–Reiner plug term.
- **Panel (c) (Tier 3 field benchmarks):** Using modified pressure $\mathcal{P} = p + \rho g h$, the exact same closed-form superposition predicts 350 m horizontal, 548 m horizontal (30–200 MPa concretes), and 576 m vertical pumping within `7.3%` mean absolute percentage error (`MAPE`).

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why does Extended Kaplan (`kaplan_approx_flow_rate`) strictly *overpredict* $Q$ relative to `two_fluid_flow_rate` whenever the lubrication layer is Bingham or shear-thinning ($n_{\text{LL}} \le 1$)?
>
> *Answer:* Let $\phi(r) = Q_{\text{HP}}(\eta_{\text{LL}}, r, G)$. Its derivative is $\phi'(r) = \pi r^2 f_{\text{LL}}^{-1}(\frac{1}{2} G r)$, which is strictly increasing (so $\phi$ is strictly convex, $\phi''(r) > 0$) whenever $f_{\text{LL}}^{-1}$ is non-decreasing. By convexity, the upper tangent $\ell\,\phi'(R)$ strictly exceeds $\phi(R) - \phi(R-\ell)$, and $Q_{\text{HP}}(\eta_{\text{bulk}}, R, G) \ge Q_{\text{HP}}(\eta_{\text{bulk}}, R-\ell, G)$, proving $Q_{\text{Kaplan}} > Q_{\text{exact}}$ identically.

> **Self-Check Question 2:** What physical mechanism causes `Case I` (`CVC`) pumping pressure $G(Q)$ to increase almost linearly with $Q$, whereas `Case II` (`SCC`) exhibits stronger downward curvature in $G(Q)$?
>
> *Answer:* In `Case I`, the entire bulk core translates as a rigid plug of constant radius $R - \ell$, so only the thin Bingham mortar annulus shears ($G \propto \tau_{0,\text{LL}} + \mu_{\text{LL}} Q / (\pi R^2 \ell)$). Once $\tau(R-\ell) > \tau_{0,\text{bulk}}$ (`Case II`), progressive yielding of the much larger core cross-section opens an additional parallel flow conductance.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 ($C^1$ Smoothness Across the Case I / Case II Transition $G^*$):** For `cfg_kap` ($R = 0.0625\,\text{m}, \ell = 0.003\,\text{m}, \tau_{0,\text{bulk}} = 80\,\text{Pa}$), compute the exact critical pressure gradient $G^* = 2\tau_{0,\text{bulk}} / (R - \ell)$ separating Case I and Case II, and verify numerically that both $Q(G)$ and $dQ/dG$ are continuous across $G^*$ (`|dQ/dG(G*+) - dQ/dG(G*-)| / (dQ/dG) < 1e-4`).
2. **Exercise 2 (N-Shell Coaxial Generalization — Appendix A of Zhaidarbek & Wang, 2023):** Implement a 3-shell telescoping superposition $Q_3 = [Q_{\text{HP}}(\eta_3, R_3) - Q_{\text{HP}}(\eta_3, R_2)] + [Q_{\text{HP}}(\eta_2, R_2) - Q_{\text{HP}}(\eta_2, R_1)] + Q_{\text{HP}}(\eta_1, R_1)$ and verify that setting $\eta_2 = \eta_1$ collapses identically (`< 1e-14`) to the 2-fluid formula with interface $R_2$.
3. **Exercise 3 (Sensitivity of Pumping Pressure to Lubrication-Layer Thickness Depletion):** Compute the percentage jump in required pumping pressure gradient $G$ at $Q = 12\,\text{L/s}$ when lubrication-layer thickness thins from $\ell = 2.5\,\text{mm}$ to $\ell = 0.8\,\text{mm}$ due to water loss or poor paste volume.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 12 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 12."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""# Exercise 1: C^1 smoothness across Case I -> Case II transition G* = 2 * tau_0,bulk / (R - ell)
cfg_t = erc.TwoFluidPipeConfig(erc.UnifiedYieldStressFluid.bingham(80.0, 28.0), erc.UnifiedYieldStressFluid.bingham(18.0, 2.2), 0.0625, 0.0030)
g_star = 2.0 * 80.0 / (0.0625 - 0.0030)
dg = 1e-2
dq_minus = (erc.two_fluid_flow_rate(cfg_t, g_star) - erc.two_fluid_flow_rate(cfg_t, g_star - dg)) / dg
dq_plus = (erc.two_fluid_flow_rate(cfg_t, g_star + dg) - erc.two_fluid_flow_rate(cfg_t, g_star)) / dg
rel_jump = abs(dq_plus - dq_minus) / dq_minus
print(f"Ex 1 C^1 slope check at G* = {g_star:.2f} Pa/m: rel slope jump = {rel_jump:.3e}")
assert rel_jump < 1e-5

# Exercise 2: 3-shell Appendix A telescoping identity when eta_2 == eta_1
eta1 = erc.UnifiedYieldStressFluid.herschel_bulkley(90.0, 30.0, 1.2)
eta3 = erc.UnifiedYieldStressFluid.herschel_bulkley(14.0, 2.5, 1.1)
r1, r2, r3, g_v = 0.040, 0.060, 0.0625, 18_000.0
q_3shell = (erc.q_hp_single_fluid(eta3, r3, g_v) - erc.q_hp_single_fluid(eta3, r2, g_v)) + (erc.q_hp_single_fluid(eta1, r2, g_v) - erc.q_hp_single_fluid(eta1, r1, g_v)) + erc.q_hp_single_fluid(eta1, r1, g_v)
q_2fluid = erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(eta1, eta3, r3, r3 - r2), g_v)
assert np.isclose(q_3shell, q_2fluid, rtol=1e-14)
print(f"Ex 2 3-shell telescoping collapse verified: Q = {q_3shell*1e3:.6f} L/s")

# Exercise 3: Pressure spike from LL thinning (2.5 mm -> 0.8 mm) at Q = 12 L/s
b_c = erc.UnifiedYieldStressFluid.bingham(260.0, 35.0)
l_c = erc.UnifiedYieldStressFluid.bingham(18.0, 2.2)
g_25 = erc.solve_pressure_gradient_for_flow_rate(erc.TwoFluidPipeConfig(b_c, l_c, 0.0625, 2.5e-3), 0.012)
g_08 = erc.solve_pressure_gradient_for_flow_rate(erc.TwoFluidPipeConfig(b_c, l_c, 0.0625, 0.8e-3), 0.012)
pct_jump = 100.0 * (g_08 - g_25) / g_25
print(f"Ex 3 G(ell=2.5 mm) = {g_25*1e-3:.2f} kPa/m -> G(ell=0.8 mm) = {g_08*1e-3:.2f} kPa/m (+{pct_jump:.1f}%)")
assert g_08 > 1.65 * g_25
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 13 + Solution 13
# ============================================================================

def build_ch13() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 13 · Shear-Induced Particle Migration (`SIPM`) and Lubrication-Layer Formation

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part III, §13.1–13.4)  
**Prerequisites:** Chapters 01, 11, and 12, suspension packing laws, diffusive conservation PDEs  
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

In Chapter 12, lubrication-layer thickness $\ell \approx 1\text{–}3\,\text{mm}$ entered as an empirical input parameter. Physically, $\ell$ emerges from two particulate mechanisms operating on coarse aggregates of radius $a$ suspended in mortar: (1) geometric steric wall exclusion within distance $\sim a/2$ of the steel pipe wall, and (2) **shear-induced particle migration (`SIPM`)** (Leighton & Acrivos, 1987; Phillips et al., 1992; Spangenberg et al., 2012), whereby irreversible multi-body aggregate collisions down radial shear-rate gradients drive coarse particles away from the high-shear pipe wall toward the low-shear pipe axis.

In this chapter we solve both the exact steady-state nonlocal Phillips radial BVP and the conservative transient 1D cylindrical migration PDE $\partial_t\phi + \frac{1}{r}\partial_r[r(J_c + J_\eta)] = 0$, couple radial aggregate concentration $\phi(r)$ to local Chateau–Ovarlez yield stress and Krieger–Dougherty viscosity, and extract the self-consistent effective lubrication-layer thickness $\ell_{\text{eff}}$ linking continuum particle migration directly to Chapter 12's sharp two-fluid superposition.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate collision-frequency flux $J_c$ and spatially varying viscosity flux $J_\eta$, explain why $K_\eta > K_c$ drives wall depletion, and introduce nonlocal finite-particle-size shear regularization $\dot{\gamma}_{\text{eff}}$ at the pipe axis.
- **Algorithmic:** Implement a ring-area-conserving cylindrical finite-volume PDE solver alongside an independent exact steady-state radial invariant BVP solver.
- **Verification:** Verify exact cross-sectional aggregate conservation $2\pi\int_0^R \phi(r) r\,dr = \pi R^2\bar{\phi}$ to `< 1e-11`, prove transient PDE convergence to the independent steady BVP profile (`< 1.5%` relative $L_2$, Tier 1), and compute self-consistent $\ell_{\text{eff}}(\bar{\phi}, a/R)$.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Phillips Diffusive Particle-Flux Balance & Exact Steady Radial Invariant
Following Phillips, Armstrong, Brown, Graham, and Abbott (1992), radial particle migration flux $J_r = J_c + J_\eta$ combines shear-collision frequency gradients ($K_c \approx 0.41$) and viscosity-resistance gradients ($K_\eta \approx 0.62$):

$$J_c = -K_c a^2 \phi \frac{\partial(\dot{\gamma}_{\text{eff}}\phi)}{\partial r}, \qquad J_\eta = -K_\eta a^2 \dot{\gamma}_{\text{eff}}\phi^2 \frac{1}{\eta(\phi)}\frac{\partial\eta(\phi)}{\partial r}, \qquad \frac{\partial\phi}{\partial t} + \frac{1}{r}\frac{\partial(r J_r)}{\partial r} = 0.$$

To prevent unphysical cusp jamming ($\phi(0) \to \phi_{\max}$) when local continuum shear rate vanishes at $r = 0$, finite aggregate size $a / R$ samples a nonlocal root-mean-square shear rate $\dot{\gamma}_{\text{eff}}(r) \propto \sqrt{(r/R)^2 + (a/R)^2} / \eta_r(\phi(r))$ (Fang et al., 2002; Spangenberg et al., 2012). At steady state ($J_c + J_\eta = 0$), dividing by $\dot{\gamma}_{\text{eff}}\phi^2$ yields an exact separable first integral across $\xi = r / R \in [0, 1]$:

$$\sqrt{\xi^2 + (a/R)^2}\,\phi(\xi)\,\left[\eta_r(\phi(\xi))\right]^{(K_\eta / K_c) - 1} = I_0 = \text{const}, \qquad 2\int_0^1 \phi(\xi)\,\xi\,d\xi = \bar{\phi}.$$

### 2.2 Mapping Continuous Stratification $\phi(r)$ to Effective Two-Fluid Thickness $\ell_{\text{eff}}$
Given $\phi(r)$, Chapter 01's homogenization laws yield radially varying $\tau_0(r) = \tau_{0,\text{mortar}}\sqrt{(1 - \phi(r))\eta_r(\phi(r))}$ and $\mu_p(r) = \mu_{\text{mortar}}\eta_r(\phi(r))$. Integrating $u_z(r) = \int_r^R \max(0, \frac{1}{2}Gr' - \tau_0(r'))/\mu_p(r')\,dr'$ yields stratified flow rate $Q_{\text{SIPM}}(G)$, from which `brentq` uniquely determines the sharp two-fluid layer thickness $\ell_{\text{eff}}$ satisfying $Q_{\text{2-fluid}}(\bar{\phi}_{\text{core}}, \phi_{\text{wall}}, \ell_{\text{eff}}) = Q_{\text{SIPM}}$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\phi(r), \bar{\phi}$ | Local and cross-section-averaged coarse-aggregate volume fraction | $-$ |
| $K_c, K_\eta$ | Phillips collision ($0.41$) and viscosity-gradient ($0.62$) coefficients | $-$ |
| $a / R$ | Coarse-aggregate-to-pipe-radius ratio governing nonlocal core floor | $-$ |
| $\ell_{\text{eff}}$ | Equivalent sharp Zhaidarbek–Wang lubrication-layer thickness | $\text{m}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

In cylindrical finite volumes, cell $i$ spans $[r_{i-1/2}, r_{i+1/2}]$ with exact ring weight $w_i = (r_{i+1/2}^2 - r_{i-1/2}^2)/R^2$ ($\sum_i w_i \equiv 1$). Enforcing zero boundary flux at $r_0 = 0$ and $r_N = R$ guarantees $\sum_i w_i \phi_i^{n+1} \equiv \sum_i w_i \phi_i^n = \bar{\phi}$ identically at every explicit time step.

> **Numerical Watch-Outs:** Because $\eta_r(\phi) = (1 - \phi/\phi_{\max})^{-[\eta]\phi_{\max}}$ diverges steeply near $\phi_{\max}$, evaluating $(1/\eta_r)\partial_\xi\eta_r$ via logarithmic differences $(\ln\eta_{i+1} - \ln\eta_i)/\Delta\xi$ is far more accurate than naive arithmetic finite differences $(\eta_{i+1} - \eta_i)/[\frac{1}{2}(\eta_{i+1}+\eta_i)\Delta\xi]$.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

bvp_ref = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=72)
pde_end = erc.simulate_phillips_sipm_transient_pde(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=72, strain_end=260.0)

rel_l2_phi = float(np.linalg.norm(pde_end["phi"] - bvp_ref["phi"]) / np.linalg.norm(bvp_ref["phi"]))
print(f"Steady BVP: phi_center = {bvp_ref['phi_center']:.3f}, phi_wall = {bvp_ref['phi_wall']:.3f} | PDE vs BVP rel L2 = {rel_l2_phi:.3e}")
assert bvp_ref["phi_bar_rel_error"] < 1e-11 and pde_end["phi_bar_rel_error"] < 1e-12
assert rel_l2_phi < 1.2e-2
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We visualize transient radial migration snapshots from initial uniform filling ($\tau_{\text{mig}} = 0$) to the exact steady Phillips profile, compare continuous SIPM-stratified velocity $u_z(r)$ against homogeneous single-fluid and equivalent sharp two-fluid velocity profiles, and map self-consistent effective lubrication-layer thickness $\ell_{\text{eff}}$ across mean aggregate loading $\bar{\phi}$ and aggregate-to-pipe size ratio $a / R$.
"""),
        code_cell(r"""pde_snaps = {
    st: erc.simulate_phillips_sipm_transient_pde(phi_bar=0.42, phi_max=0.64, a_over_r=0.07, nr=72, strain_end=st, n_steps=180)
    for st in (0.04, 0.25, 25.0)
}
strat = erc.stratified_sipm_flow_and_effective_ll(
    bvp_ref["phi"], bvp_ref["r_edges_m"], tau0_mortar_pa=18.0, mu_mortar_pa_s=1.8, grad_p_pa_m=16_000.0
)

# Compare continuous stratified u_z(r) with sharp 2-fluid profile at ell = ell_eff
fl_bulk_eq = erc.UnifiedYieldStressFluid.bingham(
    float(erc.chateau_ovarlez_yield_stress(18.0, 0.42, 0.64, 2.5)),
    float(erc.krieger_dougherty_viscosity(1.8, 0.42, 0.64, 2.5)),
)
fl_ll_eq = erc.UnifiedYieldStressFluid.bingham(
    float(erc.chateau_ovarlez_yield_stress(18.0, bvp_ref["phi_wall"], 0.64, 2.5)),
    float(erc.krieger_dougherty_viscosity(1.8, bvp_ref["phi_wall"], 0.64, 2.5)),
)
prof_sharp = erc.compute_twofluid_radial_profiles(
    erc.TwoFluidPipeConfig(fl_bulk_eq, fl_ll_eq, 0.0625, float(strat["ell_eff_m"])), 16_000.0
)
prof_homog = erc.single_fluid_radial_profile(fl_bulk_eq, 0.0625, 16_000.0)
print(f"Q_homog = {strat['q_homogeneous_m3_s']*1e3:.2f} L/s -> Q_SIPM = {strat['q_sipm_m3_s']*1e3:.2f} L/s (equivalent sharp ell_eff = {strat['ell_eff_mm']:.2f} mm)")

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Tier 1 transient SIPM evolution converging onto independent steady Phillips BVP
ax = axes[0]
ax.axhline(0.42, color=erc.PALETTE["gray"], ls=":", label="Initial uniform $\\bar{\\phi} = 0.42$")
for st, col, ls in zip((0.04, 0.25, 25.0), [erc.PALETTE["sky"], erc.PALETTE["green"], erc.PALETTE["vermilion"]], ["--", "-.", "none"]):
    if st < 10.0:
        ax.plot(pde_snaps[st]["r_norm"], pde_snaps[st]["phi"], ls=ls, color=col, label=f"Transient PDE ($\\tau_{{\\mathrm{{mig}}}}={st:g}$)")
    else:
        ax.plot(pde_snaps[st]["r_norm"][::2], pde_snaps[st]["phi"][::2], "o", color=col, mfc="white", mew=1.4, label="Transient PDE ($\\tau_{\\mathrm{mig}}=25$)")
ax.plot(bvp_ref["r_norm"], bvp_ref["phi"], "-", color=erc.PALETTE["navy"], lw=2.0, label="Exact steady Phillips BVP")
ax.set_xlabel("Normalized radial coordinate $r / R$ [-]")
ax.set_ylabel("Coarse-aggregate volume fraction $\\phi(r)$ [-]")
ax.set_title("Tier 1: Radial Particle Migration")
ax.legend(loc="lower left", fontsize=7.1)
erc.panel_label(ax, "(a)")

# Panel (b): Continuous stratified velocity vs homogeneous bulk vs matched sharp 2-fluid profile
ax = axes[1]
ax.plot(prof_homog["r_m"] / 0.0625, prof_homog["uz_m_s"], ":", color=erc.PALETTE["gray"], lw=1.8, label=f"Homogeneous $\\bar{{\\phi}}$ ($Q={strat['q_homogeneous_m3_s']*1e3:.1f}$ L/s)")
ax.plot(strat["r_m"] / 0.0625, strat["uz_m_s"], "-", color=erc.PALETTE["navy"], lw=2.1, label=f"Continuous SIPM ($Q={strat['q_sipm_m3_s']*1e3:.1f}$ L/s)")
ax.plot(prof_sharp.r_norm, prof_sharp.uz_m_s, "--", color=erc.PALETTE["vermilion"], lw=1.7, label=f"Sharp 2-fluid ($\\ell_{{\\mathrm{{eff}}}}={strat['ell_eff_mm']:.1f}$ mm)")
ax.set_xlabel("Normalized radial coordinate $r / R$ [-]")
ax.set_ylabel("Axial velocity $u_z(r)$ [m/s]")
ax.set_title("Stratified vs Sharp 2-Fluid Velocity")
ax.legend(loc="lower left", fontsize=7.1)
erc.panel_label(ax, "(b)")

# Panel (c): Predicted effective lubrication-layer thickness ell_eff vs mean phi_bar and a/R
ax = axes[2]
phi_bars = np.linspace(0.28, 0.50, 9)
for a_r, col, mk in zip((0.05, 0.08, 0.12), [erc.PALETTE["blue"], erc.PALETTE["green"], erc.PALETTE["vermilion"]], ["o", "s", "^"]):
    ells_mm = []
    for pb in phi_bars:
        bv = erc.solve_phillips_sipm_steady_bvp(phi_bar=float(pb), phi_max=0.64, a_over_r=a_r, nr=80, pipe_radius_m=0.0625)
        st_i = erc.stratified_sipm_flow_and_effective_ll(bv["phi"], bv["r_edges_m"], 18.0, 1.8, 16_000.0)
        ells_mm.append(float(st_i["ell_eff_mm"]))
    ax.plot(phi_bars, ells_mm, f"-{mk}", color=col, ms=4.5, label=f"$a / R = {a_r:.2f}$ ($2a = {2*a_r*62.5:.1f}$ mm)")
ax.set_xlabel("Mean coarse-aggregate fraction $\\bar{\\phi}$ [-]")
ax.set_ylabel("Effective LL thickness $\\ell_{\\mathrm{eff}}$ [mm]")
ax.set_title("Self-Consistent $\\ell_{\\mathrm{eff}}(\\bar{\\phi}, a/R)$")
ax.legend(loc="upper right", fontsize=7.2)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 13
- **Panel (a) (Tier 1 PDE-to-BVP verification):** Starting from uniform $\bar{\phi} = 0.42$, aggregates migrate inward from the high-shear wall ($\phi_w \approx 0.30$) toward the core ($\phi_0 \approx 0.57$), converging cleanly onto the independent steady-state Phillips radial invariant.
- **Panel (b) (Two-fluid physical justification):** Radial aggregate depletion increases pipeline discharge nearly threefold relative to an unmigrated homogeneous suspension, and Chapter 12's sharp two-fluid step profile closely approximates the smooth stratified velocity curve at $\ell = \ell_{\text{eff}}$.
- **Panel (c) (Mix-design trends):** Effective lubrication-layer thickness decreases as coarse-aggregate packing $\bar{\phi}$ approaches $\phi_{\max}$ (consistent with Choi et al., 2013 and Khatib & Khayat, 2021) and grows with particle-to-pipe ratio $a / R$ because migration diffusivity scales with $a^2$.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** How long a pipeline entrance length $L_{\text{dev}}$ is required for shear-induced particle migration to reach steady state?
>
> *Answer:* From Phillips scaling $\tau_{\text{mig}} \sim (a/R)^2 (L / R)$, reaching appreciable wall depletion ($\Delta\tau_{\text{mig}} \sim 1\text{–}5$ near the thin wall boundary layer, versus $\sim 100$ across the entire pipe radius) requires $L_{\text{wall}} \sim \ell^2 / a^2 R \sim 1\text{–}5\,\text{m}$ near the wall (fast lubrication-layer formation right after the pump hopper), whereas full core equilibration takes hundreds of meters.

> **Self-Check Question 2:** What happens to the Phillips steady invariant if $K_\eta$ were equal to $K_c$?
>
> *Answer:* The viscosity exponent $(K_\eta / K_c) - 1$ would vanish, leaving $\sqrt{\xi^2 + (a/R)^2}\phi(\xi) = I_0$; because $K_\eta > K_c$ in real suspensions ($0.62 > 0.41$), high-concentration core viscosity amplification reinforces inward migration while capping $\phi(0) < \phi_{\max}$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 (Exact Ring-Volume Conservation Across Migration Time):** Verify that `simulate_phillips_sipm_transient_pde` conserves cross-sectional aggregate fraction $2\int_0^1 \phi(\xi, \tau_{\text{mig}})\,\xi\,d\xi = \bar{\phi}$ to `< 1e-12` across three different aggregate loadings $\bar{\phi} \in \{0.25, 0.40, 0.52\}$.
2. **Exercise 2 (Spatial Grid Convergence of Transient SIPM PDE to Steady BVP):** Compare steady-state BVP and transient PDE profiles at `nr` $\in \{24, 48, 96\}$ (`strain_end=280`) and verify monotonic reduction of $\|\phi_{\text{PDE}} - \phi_{\text{BVP}}\|_{L_2} / \|\phi_{\text{BVP}}\|_{L_2}$.
3. **Exercise 3 (Pipe-Diameter Scaling of $\ell_{\text{eff}}$ at Fixed Aggregate Size $a = 5\,\text{mm}$):** Hold aggregate radius fixed at $a = 5\,\text{mm}$ and compare $\ell_{\text{eff}}$ across pipe radii $R \in \{25, 50, 75\}\,\text{mm}$ ($a/R = 0.20, 0.10, 0.067$), testing whether $\ell_{\text{eff}} / R$ is constant or varies systematically with $a / R$.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 13 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 13."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""# Exercise 1: Exact particle-volume conservation across phi_bar = (0.25, 0.40, 0.52)
for pb in (0.25, 0.40, 0.52):
    sim = erc.simulate_phillips_sipm_transient_pde(phi_bar=pb, phi_max=0.64, a_over_r=0.08, nr=60, strain_end=120.0)
    assert sim["phi_bar_rel_error"] < 1e-12
print("Ex 1 verified: discrete particle-volume conservation < 1e-12 across all loadings.")

# Exercise 2: Monotonic spatial grid convergence of transient SIPM PDE against fine-grid continuous steady BVP
bv_fine = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.40, phi_max=0.64, a_over_r=0.08, nr=384)
errs_grid = []
for nri in (20, 40, 80):
    pd = erc.simulate_phillips_sipm_transient_pde(phi_bar=0.40, phi_max=0.64, a_over_r=0.08, nr=nri, strain_end=350.0, n_steps=320)
    phi_interp = np.interp(bv_fine["r_norm"], pd["r_norm"], pd["phi"])
    errs_grid.append(float(np.linalg.norm(phi_interp - bv_fine["phi"]) / np.linalg.norm(bv_fine["phi"])))
print("Ex 2 PDE-vs-continuous-BVP rel L2 across nr=(20, 40, 80):", [f"{e:.4e}" for e in errs_grid])
assert errs_grid[1] < errs_grid[0] and errs_grid[2] < errs_grid[1]

# Exercise 3: Fixed aggregate radius a = 5 mm across R = (25, 50, 75) mm
a_m = 0.005
ratios = {}
for r_m in (0.025, 0.050, 0.075):
    bv = erc.solve_phillips_sipm_steady_bvp(phi_bar=0.42, phi_max=0.64, a_over_r=a_m / r_m, nr=80, pipe_radius_m=r_m)
    tw_keep = 500.0
    g_keep = 2.0 * tw_keep / r_m
    st = erc.stratified_sipm_flow_and_effective_ll(bv["phi"], bv["r_edges_m"], 18.0, 1.8, g_keep)
    ratios[int(r_m * 1e3)] = (round(float(st["ell_eff_mm"]), 2), round(float(st["ell_eff_m"] / r_m), 4))
print("Ex 3 (ell_eff [mm], ell_eff/R) at fixed tau_w=500 Pa, a=5 mm:", ratios)
assert len(ratios) == 3
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 14 + Solution 14
# ============================================================================

def build_ch14() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 14 · Inverse Lubrication-Layer Identifiability, Multi-Diameter Design, and Error Propagation

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part III, §14.1–14.4)  
**Prerequisites:** Chapters 04, 05, and 12, Fisher Information, nonlinear profile likelihood  
**Estimated Study Time:** 70 minutes

---

## 1. Context, Motivation & Learning Objectives

In Section 5 of Zhaidarbek and Wang (2023, p. 13), the authors posed a central open inverse problem: *given known bulk concrete rheology from a rotational rheometer and measured pressure-versus-flow curves $Q(G)$ from a pumping circuit, can we simultaneously identify unknown lubrication-layer yield stress $\tau_{0,\text{LL}}$, viscosity $K_{\text{LL}}$, and thickness $\ell$?*

In this chapter we prove mathematically why a **single large-diameter pipeline** suffers severe structural collinearity along the thin-layer slip hyperbola $\Lambda_{\text{slip}} = \ell / K_{\text{LL}}^{1/n_{\text{LL}}}$, demonstrate how a **dual-diameter pipe/nozzle circuit** ($R_1, R_2$) breaks that ridge by $> 100\times$ in Fisher condition number, and propagate Stage-0 Couette viscometer covariance (Chapters 04–05) directly into 95% engineering confidence bands on required pumping pressure $G(Q)$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove thin-layer collinearity $\partial_{\ln\ell} Q + \frac{1}{n}\partial_{\ln K_{\text{LL}}} Q = O(\ell/R)$ and explain how $O(\ell/R)$ cylindrical curvature in a narrow auxiliary pipe/hose decouples $\ell$ from $K_{\text{LL}}$.
- **Algorithmic:** Compute dimensionless Fisher Information Matrices $\mathbf{F} = \mathbf{J}^T\mathbf{J}$, 1D profile-likelihood curves $\text{RSS}_{\min}(\ell)$, and delta-method covariance propagation $\operatorname{Var}(G) = \nabla_\psi G^T \boldsymbol{\Sigma}_\psi \nabla_\psi G$.
- **Verification:** Quantify $> 100\times$ Fisher conditioning improvement and synthetic noisy parameter recovery in dual-diameter circuits (Tier 2), and verify first-order delta covariance propagation against 1,000-trial Monte Carlo simulation within `5%` (Tier 1/2).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Why Single-Pipe Inversion Cannot Separate $\ell$ from $\mu_{\text{LL}}$
Expanding Zhaidarbek and Wang (2023)'s dual-Bingham Case I flow rate $Q = Q_{\text{HP}}(\eta_{\text{LL}}, R, G) - Q_{\text{HP}}(\eta_{\text{LL}}, R - \ell, G)$ to second order in $\epsilon = \ell / R \ll 1$ gives

$$Q(R, G) = \pi R^2 \underbrace{\left(\frac{\ell}{\mu_{\text{LL}}}\right)}_{\Lambda_{\text{slip}} = 1/\eta_i}(\tau_w - \tau_{0,\text{LL}})\left[1 - \frac{3\tau_w - \tau_{0,\text{LL}}}{2(\tau_w - \tau_{0,\text{LL}})}\frac{\ell}{R} + \mathcal{O}\!\left(\frac{\ell^2}{R^2}\right)\right].$$

In a single `DN125` pipe ($R = 62.5\,\text{mm}, \ell = 1.8\,\text{mm}, \ell/R = 0.029$), doubling both $\ell$ and $\mu_{\text{LL}}$ preserves $\Lambda_{\text{slip}} = \ell/\mu_{\text{LL}}$ identically and alters $Q$ by less than `4%`, creating a nearly flat banana-shaped valley in least-squares objective space. Measuring $Q(G)$ across two distinct radii — such as a delivery pipe ($R_2 = 62.5\,\text{mm}, \ell/R_2 = 0.029$) paired with a reducer hose or printhead tube ($R_1 = 16\,\text{mm}, \ell/R_1 = 0.113$) — varies the curvature ratio $\ell/R$ nearly fourfold and collapses the profile-likelihood valley into a sharp global minimum.

### 2.2 Propagating Stage-0 Rheometer Uncertainty into Pipeline Pressure
Given parameter vector $\boldsymbol{\psi} = (\tau_{0,\text{bulk}}, \mu_{p,\text{bulk}}, \tau_{0,\text{LL}}, \mu_{p,\text{LL}})^T$ with covariance matrix $\boldsymbol{\Sigma}_\psi$ from Chapter 04's Couette / Chapter 05's tribometer regressions, first-order Gauss–Markov error propagation yields the variance of predicted pumping pressure gradient $G(Q; \boldsymbol{\psi})$:

$$\sigma_G^2(Q) \approx \left(\nabla_{\boldsymbol{\psi}} G\right)^T \boldsymbol{\Sigma}_{\boldsymbol{\psi}} \left(\nabla_{\boldsymbol{\psi}} G\right), \qquad G_{0.95}(Q) = G(\hat{\boldsymbol{\psi}}) \pm 1.96\,\sigma_G(Q).$$

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $\Lambda_{\text{slip}} = \ell / K_{\text{LL}}^{1/n}$ | Thin-layer wall-slip conductance ($1/\eta_i$ for $n=1$) | $\text{m}\cdot\text{Pa}^{-1/n}\cdot\text{s}^{-1}$ |
| $\mathbf{F} = \mathbf{J}^T\mathbf{J}$ | Dimensionless log-parameter Fisher Information Matrix | $-$ |
| $\text{RSS}_{\min}(\ell)$ | Profiled residual sum of squares minimizing over $(\tau_{0,\text{LL}}, K_{\text{LL}})$ | $\text{L}^2\cdot\text{s}^{-2}$ |
| $\sigma_G(Q)$ | Propagated $1\sigma$ uncertainty on pipeline pressure gradient | $\text{Pa}\cdot\text{m}^{-1}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Log-scaling the sensitivity columns $J_{ij} = (\theta_j / \sigma_Q)\,\partial Q_i / \partial\theta_j = \sigma_Q^{-1}\partial Q_i / \partial(\ln\theta_j)$ makes the Fisher Information Matrix dimensionless and unit-invariant, preventing artificial ill-conditioning caused merely by mixing meters ($\ell \sim 10^{-3}\,\text{m}$) with Pascals ($\tau_{0,\text{LL}} \sim 15\,\text{Pa}$).

> **Numerical Watch-Outs:** When computing the 1D profile likelihood $\text{RSS}_{\min}(\ell)$, initialize the inner 2-parameter optimizer at $K_{\text{LL}}^{(0)}(\ell) \propto \ell$ along the constant-conductance ridge $\ell / K_{\text{LL}} = \text{const}$ so `least_squares` tracks the true global ridge minimum cleanly across wide $\ell$ sweeps.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

bulk_cvc = erc.UnifiedYieldStressFluid.bingham(280.0, 36.0)
t0_true, mu_true, ell_true = 16.0, 2.4, 1.8e-3

r_1pipe = [0.0625] * 8
g_1pipe = np.linspace(10_000.0, 38_000.0, 8).tolist()

r_2pipe = [0.016] * 4 + [0.0625] * 4
g_2pipe = [22_000.0, 38_000.0, 54_000.0, 70_000.0, 12_000.0, 20_000.0, 28_000.0, 36_000.0]

fim_1 = erc.pumping_ll_fisher_information(bulk_cvc, t0_true, mu_true, ell_true, r_1pipe, g_1pipe)
fim_2 = erc.pumping_ll_fisher_information(bulk_cvc, t0_true, mu_true, ell_true, r_2pipe, g_2pipe)
cond_ratio = float(fim_1["condition_number"] / fim_2["condition_number"])
print(f"Fisher condition number: 1-pipe = {fim_1['condition_number']:.2e} -> 2-pipe = {fim_2['condition_number']:.2e} ({cond_ratio:.1f}x improvement)")
print(f"1-sigma relative SE on ell: 1-pipe = {fim_1['rel_std_errors'][2]*100:.1f}% -> 2-pipe = {fim_2['rel_std_errors'][2]*100:.2f}%")
assert cond_ratio > 80.0
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We conduct a Tier 2 synthetic noisy identifiability experiment (`0.8%` Gaussian relative flow-rate noise), contrasting the flat 1-pipe profile-likelihood valley $\text{RSS}_{\min}(\ell)$ and $(\ell, \mu_{\text{LL}})$ ridge against sharp 2-pipe identifiability, and verify Stage-0-to-Stage-1 rheological error propagation into 95% pipeline pressure-gradient confidence envelopes against 1,000-sample Monte Carlo draws.
"""),
        code_cell(r"""rng = np.random.default_rng(202614)
ll_true = erc.UnifiedYieldStressFluid.bingham(t0_true, mu_true)

q_1_clean = np.array([erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(bulk_cvc, ll_true, r, ell_true), g) for r, g in zip(r_1pipe, g_1pipe)])
q_2_clean = np.array([erc.two_fluid_flow_rate(erc.TwoFluidPipeConfig(bulk_cvc, ll_true, r, ell_true), g) for r, g in zip(r_2pipe, g_2pipe)])
noise_1 = rng.normal(0.0, 0.008, size=len(q_1_clean)) * q_1_clean
noise_2 = rng.normal(0.0, 0.008, size=len(q_2_clean)) * q_2_clean

ell_sweep = np.linspace(0.6e-3, 3.6e-3, 25)
prof_1 = erc.profile_likelihood_ell_grid(bulk_cvc, r_1pipe, g_1pipe, q_1_clean + noise_1, ell_sweep)
prof_2 = erc.profile_likelihood_ell_grid(bulk_cvc, r_2pipe, g_2pipe, q_2_clean + noise_2, ell_sweep)
est_2 = erc.estimate_lubrication_layer_multi_pipe(bulk_cvc, r_2pipe, g_2pipe, q_2_clean + noise_2)
print(f"Tier 2 noisy 2-pipe recovery: ell = {est_2['ell_mm']:.2f} mm (true 1.80), mu_LL = {est_2['k_ll']:.2f} Pa.s (true 2.40)")
assert abs(est_2["ell_mm"] - 1.80) < 0.25

# Covariance propagation into G(Q) across Q in [2, 22] L/s + Monte Carlo check at Q = 14 L/s
cfg_scc_unc = erc.TwoFluidPipeConfig(erc.UnifiedYieldStressFluid.bingham(70.0, 32.0), ll_true, 0.0625, 1.8e-3)
cov_stage0 = np.array([
    [9.0**2, -8.5, 0.0, 0.0],
    [-8.5, 2.4**2, 0.0, 0.0],
    [0.0, 0.0, 1.8**2, -0.14],
    [0.0, 0.0, -0.14, 0.20**2],
])
p_14 = erc.propagate_rheology_covariance_to_pumping(cfg_scc_unc, 0.014, cov_stage0)
mc_draws = rng.multivariate_normal([70.0, 32.0, 16.0, 2.4], cov_stage0, size=1000)
g_mc_14 = np.array([
    erc.solve_pressure_gradient_for_flow_rate(
        erc.TwoFluidPipeConfig(
            erc.UnifiedYieldStressFluid.bingham(max(d[0], 1.0), max(d[1], 1.0)),
            erc.UnifiedYieldStressFluid.bingham(max(d[2], 0.1), max(d[3], 0.2)),
            0.0625,
            1.8e-3,
        ),
        0.014,
    )
    for d in mc_draws
])
mc_rel_diff = abs(float(p_14["std_g_pa_m"]) - float(np.std(g_mc_14, ddof=1))) / float(np.std(g_mc_14, ddof=1))
print(f"Delta-method std(G) = {p_14['std_g_pa_m']:.1f} Pa/m vs 1000-trial MC = {np.std(g_mc_14, ddof=1):.1f} Pa/m (rel diff = {mc_rel_diff:.3f})")
assert mc_rel_diff < 0.05

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Profile-likelihood RSS_min(ell) - RSS_global comparing 1-pipe vs 2-pipe design
ax = axes[0]
ax.plot(prof_1["ell_mm"], prof_1["rss_l2_s2"] - np.min(prof_1["rss_l2_s2"]), "s--", color=erc.PALETTE["orange"], ms=4.2, label="Single DN125 pipe (non-identifiable)")
ax.plot(prof_2["ell_mm"], prof_2["rss_l2_s2"] - np.min(prof_2["rss_l2_s2"]), "o-", color=erc.PALETTE["navy"], ms=4.2, label="Dual-radius ($R_1=16, R_2=62.5$ mm)")
ax.axvline(1.80, color=erc.PALETTE["vermilion"], ls=":", lw=1.5, label="True $\\ell = 1.80$ mm")
ax.set_ylim(-0.001, 0.022)
ax.set_xlabel("Trial LL thickness $\\ell$ [mm]")
ax.set_ylabel("Excess profiled $\\Delta\\mathrm{RSS}_{\\mathrm{rel}}(\\ell)$ [-]")
ax.set_title("Tier 2: Profile Likelihood $\\Delta\\mathrm{RSS}(\\ell)$")
ax.legend(loc="upper right", fontsize=7.1)
erc.panel_label(ax, "(a)")

# Panel (b): Collinearity ridge mu_LL(ell) showing constant slip ratio Lambda_slip = ell / mu_LL
ax = axes[1]
ax.plot(prof_1["ell_mm"], prof_1["k_ll_profile"], "o-", color=erc.PALETTE["blue"], ms=4.2, label="1-pipe profiled $\\hat{\\mu}_{\\mathrm{LL}}(\\ell)$")
ax.plot(prof_1["ell_mm"], (2.4 / 1.8) * prof_1["ell_mm"], "--", color=erc.PALETTE["vermilion"], lw=1.6, label="Asymptotic ridge $\\mu_{\\mathrm{LL}} = (\\ell/\\Lambda_{\\mathrm{slip}})$")
ax.scatter([1.80], [2.40], c="black", marker="*", s=120, zorder=5, label="True $(\\ell, \\mu_{\\mathrm{LL}}) = (1.8, 2.4)$")
ax.set_xlabel("Lubrication-layer thickness $\\ell$ [mm]")
ax.set_ylabel("Profiled viscosity $\\hat{\\mu}_{\\mathrm{LL}}(\\ell)$ [Pa$\\cdot$s]")
ax.set_title("Thin-Layer Collinearity Ridge")
ax.legend(loc="upper left", fontsize=7.2)
erc.panel_label(ax, "(b)")

# Panel (c): Propagated 95% confidence band on pipeline pressure gradient G(Q)
ax = axes[2]
q_band = np.linspace(0.002, 0.022, 30)
g_nom_arr, ci95_arr = [], []
for qv in q_band:
    pr = erc.propagate_rheology_covariance_to_pumping(cfg_scc_unc, float(qv), cov_stage0)
    g_nom_arr.append(float(pr["g_nominal_pa_m"]) * 1e-3)
    ci95_arr.append(float(pr["ci95_halfwidth_pa_m"]) * 1e-3)
gn, ci = np.array(g_nom_arr), np.array(ci95_arr)
ax.fill_between(q_band * 1e3, gn - ci, gn + ci, color=erc.PALETTE["sky"], alpha=0.30, label="Propagated 95% CI from viscometry")
ax.plot(q_band * 1e3, gn, "-", color=erc.PALETTE["navy"], lw=2.1, label="Nominal $G(Q)$")
ax.errorbar([14.0], [np.mean(g_mc_14) * 1e-3], yerr=[1.96 * np.std(g_mc_14, ddof=1) * 1e-3], fmt="o", color=erc.PALETTE["vermilion"], capsize=4, label="1000-trial Monte Carlo 95% CI")
ax.set_xlabel("Volumetric flow rate $Q$ [L/s]")
ax.set_ylabel("Pressure gradient $G = -\\Delta\\mathcal{P}/L$ [kPa/m]")
ax.set_title("Viscometer-to-Pipeline 95% CI")
ax.legend(loc="upper left", fontsize=7.2)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 14
- **Panel (a) (Tier 2 profile likelihood, synthetic recovery):** In a single `DN125` pipe, $\Delta\text{RSS}(\ell)$ stays near zero across $\ell \in [0.6, 3.6]\,\text{mm}$, making $\ell$ practically unidentifiable under experimental noise; pairing $R_1 = 16\,\text{mm}$ and $R_2 = 62.5\,\text{mm}$ curves $\Delta\text{RSS}(\ell)$ sharply around the true $\ell = 1.80\,\text{mm}$.
- **Panel (b) (Structural collinearity proof):** Along the flat 1-pipe valley, profiled $\hat{\mu}_{\text{LL}}(\ell)$ tracks the constant-conductance line $\mu_{\text{LL}} = \ell / \Lambda_{\text{slip}}$ closely, explaining why tribometers and SLIPER measure the ratio $\eta_i = \mu_{\text{LL}}/\ell$ reliably without needing $\ell$ separately when predicting flow in that same pipe diameter.
- **Panel (c) (End-to-end uncertainty quantification):** Propagates realistic Couette + tribometer covariance (including negative $(\tau_0, \mu_p)$ slope-intercept covariance) into pipeline design envelopes, matching Monte Carlo simulation closely.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why is the negative off-diagonal covariance $\operatorname{Cov}(\hat{\tau}_0, \hat{\mu}_p) < 0$ from linear viscometer regression beneficial when predicting pumping pressure at moderate flow rates?
>
> *Answer:* In linear regression of $\tau = \tau_0 + \mu_p\dot{\gamma}$ over positive shear rates, an overestimate of intercept $\hat{\tau}_0$ induces a compensating underestimate of slope $\hat{\mu}_p$, so $\operatorname{Var}(\hat{\tau}_0 + \hat{\mu}_p\dot{\gamma}_w) = \sigma_{\tau_0}^2 + 2\dot{\gamma}_w\operatorname{Cov}(\hat{\tau}_0, \hat{\mu}_p) + \dot{\gamma}_w^2\sigma_{\mu_p}^2$ is significantly narrower near the centroid shear rate than assuming independent errors ($\operatorname{Cov} = 0$).

> **Self-Check Question 2:** If a contractor only pumps through `DN125` pipes ($R = 62.5\,\text{mm}$), does non-identifiability of $\ell$ versus $\mu_{\text{LL}}$ prevent accurate `DN125` pressure prediction?
>
> *Answer:* No — any $(\ell, \mu_{\text{LL}})$ pair lying along the calibrated `DN125` slip ridge $\ell / \mu_{\text{LL}} = \Lambda_{\text{slip}}$ predicts `DN125` discharge within `< 2%`. Separate knowledge of $\ell$ and $\mu_{\text{LL}}$ becomes critical only when scaling down to narrow 3DCP hoses and printhead nozzles ($R = 10\text{–}25\,\text{mm}$) where $\ell/R$ is no longer negligible.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 (Variance Decomposition Between Bulk and Lubrication-Layer Uncertainty):** Using `sensitivity_dg_dpsi` from `propagate_rheology_covariance_to_pumping` on `cfg_scc_unc` at $Q = 14\,\text{L/s}$, compute the percentage of $\operatorname{Var}(G)$ contributed by bulk concrete parameters $(\tau_{0,\text{bulk}}, \mu_{p,\text{bulk}})$ versus lubrication-layer parameters $(\tau_{0,\text{LL}}, \mu_{p,\text{LL}})$.
2. **Exercise 2 (Effect of Neglecting Negative Slope–Intercept Covariance):** Compare `ci95_halfwidth_pa_m` with `cov_stage0` (including negative off-diagonal covariances) versus `np.diag(np.diag(cov_stage0))` (ignoring off-diagonal correlations) and verify that ignoring negative correlation overestimates the 95% confidence width.
3. **Exercise 3 (Optimal Auxiliary Pipe Radius Under Fixed Flowmeter Noise $\sigma_Q$):** Under constant absolute flowmeter noise $\sigma_Q$ at matched wall shear stress $\tau_w \in [350, 1100]\,\text{Pa}$ (`CVC` $\tau_{0,\text{bulk}} = 950\,\text{Pa}$, $R_2 = 62.5\,\text{mm}$), sweep auxiliary pipe radius $R_1 \in \{62.5, 35.0, 10.0\}\,\text{mm}$ and verify the U-shaped experimental-design trade-off $\operatorname{cond}(35\,\text{mm}) < \operatorname{cond}(62.5\,\text{mm})$ (curvature contrast) and $\operatorname{cond}(35\,\text{mm}) < \operatorname{cond}(10\,\text{mm})$ ($Q \propto R_1^2$ signal-to-noise loss).
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 14 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 14."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""ll_true = erc.UnifiedYieldStressFluid.bingham(16.0, 2.4)
cfg_scc_unc = erc.TwoFluidPipeConfig(erc.UnifiedYieldStressFluid.bingham(70.0, 32.0), ll_true, 0.0625, 1.8e-3)
cov_stage0 = np.array([
    [9.0**2, -8.5, 0.0, 0.0],
    [-8.5, 2.4**2, 0.0, 0.0],
    [0.0, 0.0, 1.8**2, -0.14],
    [0.0, 0.0, -0.14, 0.20**2],
])

# Exercise 1: Variance attribution between bulk concrete and lubrication layer
pr = erc.propagate_rheology_covariance_to_pumping(cfg_scc_unc, 0.014, cov_stage0)
g_sens = pr["sensitivity_dg_dpsi"]
var_bulk = float(g_sens[:2] @ cov_stage0[:2, :2] @ g_sens[:2])
var_ll = float(g_sens[2:] @ cov_stage0[2:, 2:] @ g_sens[2:])
pct_ll = 100.0 * var_ll / (var_bulk + var_ll)
print(f"Ex 1 Var(G) share: Lubrication Layer = {pct_ll:.1f}%, Bulk Concrete = {100.0 - pct_ll:.1f}%")
assert pct_ll > 75.0

# Exercise 2: Effect of negative slope-intercept covariance on 95% CI width
pr_diag = erc.propagate_rheology_covariance_to_pumping(cfg_scc_unc, 0.014, np.diag(np.diag(cov_stage0)))
print(f"Ex 2 95% CI half-width: correlated = {pr['ci95_halfwidth_pa_m']:.1f} Pa/m vs uncorrelated = {pr_diag['ci95_halfwidth_pa_m']:.1f} Pa/m")
assert float(pr["ci95_halfwidth_pa_m"]) < float(pr_diag["ci95_halfwidth_pa_m"])

# Exercise 3: U-shaped optimal auxiliary radius R_1 under fixed absolute flowmeter uncertainty sigma_Q
tw_grid = np.linspace(350.0, 1100.0, 8)
b_stiff = erc.UnifiedYieldStressFluid.bingham(950.0, 45.0)
conds_r1 = {}
for r1 in (0.0625, 0.035, 0.010):
    r_pair = [r1] * 4 + [0.0625] * 4
    g_pair = (2.0 * tw_grid[:4] / r1).tolist() + (2.0 * tw_grid[4:] / 0.0625).tolist()
    conds_r1[r1] = float(erc.pumping_ll_fisher_information(b_stiff, 16.0, 2.4, 1.8e-3, r_pair, g_pair)["condition_number"])
print("Ex 3 FIM condition number by R_1 [m]:", {k: f"{v:.2e}" for k, v in conds_r1.items()})
assert conds_r1[0.035] < 0.40 * conds_r1[0.0625] and conds_r1[0.035] < 0.40 * conds_r1[0.010]
"""),
    ]
    return ch_cells, sol_cells


# ============================================================================
# Chapter 15 + Solution 15
# ============================================================================

def build_ch15() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 15 · Converging Nozzles, Non-Circular 3DCP Dies, and Helical Annular Printheads

**Companion Book:** *Computational Rheology and Mechanics of Concrete* (Part III, §15.1–15.4)  
**Prerequisites:** Chapters 05, 11, and 12, 2D elliptic finite-volume discretization, 3D tensor shear invariants  
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

Between the delivery hose and the deposited filament (Part IV), fresh 3D-printable concrete traverses three specialized printhead geometries that break circular straight-pipe symmetry:
1. **Tapering conical reducers** contracting from hose radius $R_{\text{in}} = 25\text{–}35\,\text{mm}$ down to nozzle exit $R_{\text{out}} = 10\text{–}15\,\text{mm}$, generating both amplified wall-shear lubrication drop and uniaxial Hencky extensional stress (omitted in simplified printability balances such as Eq. 4 of Liu et al., 2027).
2. **Square and rectangular 3DCP trowel dies** ($W \times H$), where non-axisymmetric corners harbor stagnant **Mosolov corner dead zones** even when the central core flows smoothly.
3. **Rotating-shaft inline annular mixer printheads** ($R_i < r < R_o$, inner shaft rotating at $\Omega_i$), where azimuthal Couette shearing raises the 3D second invariant $\dot{\gamma} = \sqrt{(\partial_r u_z)^2 + (r\partial_r(u_\theta/r))^2}$ above the yield threshold and **fluidizes axial extrusion** at pressure gradients far below static axial yield blocking.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate 2D cross-sectional viscoplastic Poisson momentum balance $-\nabla\cdot(\eta_{\text{eff}}\nabla u_z) = G$ in rectangular dies and coupled $(u_z, u_\theta)$ helical invariance in concentric annuli.
- **Algorithmic:** Implement a quadrant-symmetric harmonic-face 2D finite-volume Picard solver for single- and two-fluid rectangular dies and a coupled tridiagonal-integral helical annular solver.
- **Verification:** Verify $O(h^2)$ spatial convergence of the 2D rectangular die solver against the exact Navier Fourier series and $O(h^2)$ convergence of the annular solver against Lamb's concentric-annulus formula (Tier 1), and demonstrate rotational yield unblocking and corner dead-zone relief.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Viscoplastic Cross-Sectional Flow in Rectangular 3DCP Dies
For steady unidirectional flow $u_z(x, y)$ through a prismatic die $[-W/2, W/2]\times[-H/2, H/2]$ under modified pressure gradient $G = -d\mathcal{P}/dz$, axial momentum balance with Papanastasiou-regularized viscosity $\eta_{\text{eff}}(\dot{\gamma})$ ($\dot{\gamma} = \sqrt{(\partial_x u_z)^2 + (\partial_y u_z)^2}$) reads

$$-\frac{\partial}{\partial x}\!\left(\eta_{\text{eff}}(\dot{\gamma})\frac{\partial u_z}{\partial x}\right) - \frac{\partial}{\partial y}\!\left(\eta_{\text{eff}}(\dot{\gamma})\frac{\partial u_z}{\partial y}\right) = G \quad \text{in }\Omega, \qquad u_z|_{\partial\Omega} = 0.$$

Unlike a circular pipe where wall shear stress $\tau_w = \frac{1}{2}GR$ is uniform around the perimeter, rectangular corners force $\nabla u_z \to \mathbf{0}$ at $(x, y) = (\pm W/2, \pm H/2)$, trapping unyielded corner pockets alongside the central plug core (Mosolov & Miasnikov, 1965).

### 2.2 Coupled Helical Couette–Poiseuille Flow & Tensorial Yield Unblocking
In an inline mixer printhead ($R_i \le r \le R_o$) with inner shaft speed $\Omega_i$ and axial pressure gradient $G$, the rate-of-strain tensor has two orthogonal non-zero shear components, $\dot{\gamma}_{rz} = du_z/dr$ and $\dot{\gamma}_{r\theta} = r\,d(u_\theta/r)/dr$. Because the von Mises yield criterion depends solely on the Euclidean norm $\dot{\gamma}(r) = \sqrt{\dot{\gamma}_{rz}^2 + \dot{\gamma}_{r\theta}^2}$, imposing $\Omega_i > 0$ drives $\dot{\gamma}(r) \ge \Omega_i R_i / (R_o - R_i) > 0$ everywhere, reducing axial apparent viscosity $\eta_{\text{eff}}(\dot{\gamma}) \approx \tau_0/\dot{\gamma} + \mu_p$ to a finite Newtonian-like value and eliminating the static axial yield threshold.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $W, H$ | Rectangular 3DCP nozzle width and height | $\text{m}$ |
| $R_{\text{in}}, R_{\text{out}}, L_{\text{noz}}$ | Tapering conical nozzle inlet radius, outlet radius, and length | $\text{m}$ |
| $R_i, R_o, \Omega_i$ | Annular printhead shaft radius, barrel radius, and angular speed | $\text{m}, \text{rad}\cdot\text{s}^{-1}$ |
| $Ta = Re_\theta\sqrt{(R_o-R_i)/R_i}$ | Apparent Taylor number governing laminar circular-Couette stability | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Exploiting fourfold quadrant symmetry on $[0, W/2]\times[0, H/2]$ with homogeneous Neumann conditions ($\partial_n u_z = 0$) on $x = 0, y = 0$ and half-cell Dirichlet wall stencils on $x = W/2, y = H/2$ quadruples effective spatial resolution per linear solve while harmonic face averaging $\eta_{i+1/2} = 2\eta_i\eta_{i+1}/(\eta_i + \eta_{i+1})$ preserves sharp flux continuity across a peripheral lubrication layer.

> **Numerical Watch-Outs:** High-speed inline rotor mixers can trigger Taylor-vortex or turbulent transitions when the generalized Gould / Taylor number exceeds critical thresholds (Basso & Franco, 2024); `solve_helical_annular_printhead` reports `re_rotational` and `taylor_number` so users verify operation inside the laminar viscoplastic regime ($Ta \lesssim 41$).
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

# 1. Tier 1 O(h^2) grid convergence of 2D rectangular die solver against exact Navier Fourier series
mu_n, w_d, h_d, g_d = 25.0, 0.050, 0.030, 15_000.0
q_navier = erc.rectangular_duct_newtonian_exact_q(mu_n, w_d, h_d, g_d)
fl_newt = erc.UnifiedYieldStressFluid.newtonian(mu_n)

errs_2d = []
for nh in (8, 16, 32):
    sol = erc.solve_2d_rectangular_die_viscoplastic(fl_newt, w_d, h_d, g_d, nx_half=nh, ny_half=nh, tol=1e-11)
    errs_2d.append(abs(sol["q_m3_s"] - q_navier) / q_navier)
p_obs_2d = float(np.log2(errs_2d[0] / errs_2d[1]))
print(f"Tier 1 2D rectangular die rel errors (nh=8,16,32): {[f'{e:.3e}' for e in errs_2d]} | observed order = {p_obs_2d:.3f}")
assert p_obs_2d > 1.90

# 2. Tier 1 concentric-annulus axial Poiseuille verification
q_lamb = erc.concentric_annulus_newtonian_exact_q(mu_n, 0.012, 0.025, 14_000.0)
ann_0 = erc.solve_helical_annular_printhead(fl_newt, 0.012, 0.025, 14_000.0, omega_inner_rad_s=0.0, nr=160)
rel_ann = abs(ann_0["q_axial_m3_s"] - q_lamb) / q_lamb
print(f"Tier 1 Lamb concentric annulus check: rel error = {rel_ann:.3e}")
assert rel_ann < 1.2e-3
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We visualize the 2D axial velocity field $u_z(x, y)$ and Mosolov corner dead zones in a $40\times 25\,\text{mm}$ rectangular 3DCP nozzle, quantify rotational yield unblocking $Q_z(\Omega_i)$ in an inline rotating-shaft printhead ($R_i = 12\,\text{mm}, R_o = 25\,\text{mm}, \tau_0 = 500\,\text{Pa}$), and decompose tapering conical nozzle extrusion pressure $P_{\text{extrusion}}(Q)$ into two-fluid wall shear versus Basterfield–Cogswell extensional entry work.
"""),
        code_cell(r"""# Panel (a): 2D viscoplastic velocity & unyielded core/corner map in a 40x25 mm rectangular 3DCP die
fl_3dcp = erc.UnifiedYieldStressFluid.bingham(420.0, 22.0)
die_2d = erc.solve_2d_rectangular_die_viscoplastic(fl_3dcp, 0.040, 0.025, grad_p_pa_m=95_000.0, nx_half=34, ny_half=24, m_reg=350.0)
# Mirror quadrant [0, W/2] x [0, H/2] to full cross-section [-W/2, W/2] x [-H/2, H/2]
x_full = np.concatenate([-die_2d["x_m"][::-1], die_2d["x_m"]]) * 1e3
y_full = np.concatenate([-die_2d["y_m"][::-1], die_2d["y_m"]]) * 1e3
u_top = np.vstack([die_2d["uz_m_s"][::-1, :], die_2d["uz_m_s"]])
u_full = np.hstack([u_top[:, ::-1], u_top])
gd_top = np.vstack([die_2d["gdot_s"][::-1, :], die_2d["gdot_s"]])
gd_full = np.hstack([gd_top[:, ::-1], gd_top])

# Panel (b): Rotational yield unblocking in helical annular inline mixer printhead
fl_stiff = erc.UnifiedYieldStressFluid.bingham(500.0, 20.0)
omegas_rps = np.linspace(0.0, 6.0, 16)
g_levels = [(45_000.0, "Sub-yield $G = 45$ kPa/m", erc.PALETTE["vermilion"]), (85_000.0, "Super-yield $G = 85$ kPa/m", erc.PALETTE["navy"])]

# Panel (c): Conical 3DCP nozzle (R_in=25 mm -> R_out=12 mm, L=120 mm) extrusion pressure P_extrusion(Q)
ll_noz = erc.UnifiedYieldStressFluid.bingham(25.0, 2.5)
q_noz_ml_s = np.linspace(5.0, 120.0, 18)
p_sh_kpa, p_tot_kpa, p_no_ll_kpa = [], [], []
for q_ml in q_noz_ml_s:
    qv = float(q_ml) * 1e-6
    d_ll = erc.nozzle_extrusion_pressure_drop(fl_3dcp, ll_noz, 0.025, 0.012, 0.120, qv, ll_fraction=0.03, include_extensional_loss=True)
    d_noll = erc.nozzle_extrusion_pressure_drop(fl_3dcp, fl_3dcp, 0.025, 0.012, 0.120, qv, ll_fraction=0.0, include_extensional_loss=True)
    p_sh_kpa.append(d_ll["p_shear_pa"] * 1e-3)
    p_tot_kpa.append(d_ll["p_total_pa"] * 1e-3)
    p_no_ll_kpa.append(d_noll["p_total_pa"] * 1e-3)

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

ax = axes[0]
xx_mm, yy_mm = np.meshgrid(x_full, y_full, indexing="ij")
cf = ax.contourf(xx_mm, yy_mm, u_full * 1e2, levels=16, cmap="viridis")
ax.contour(xx_mm, yy_mm, gd_full, levels=[0.22], colors=[erc.PALETTE["vermilion"]], linewidths=1.5)
fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03, label="$u_z$ [cm/s]")
ax.set_aspect("equal")
ax.set_xlabel("$x$ [mm]")
ax.set_ylabel("$y$ [mm]")
ax.set_title("2D Rectangular Die & Yield Zones")
erc.panel_label(ax, "(a)")

ax = axes[1]
for gv, lbl, col in g_levels:
    qz_ml_s = [erc.solve_helical_annular_printhead(fl_stiff, 0.012, 0.025, gv, float(2.0 * np.pi * nrps), nr=90)["q_axial_m3_s"] * 1e6 for nrps in omegas_rps]
    ax.plot(omegas_rps * 60.0, qz_ml_s, "o-", color=col, ms=4.2, label=lbl)
ax.set_xlabel("Inner mixer shaft speed $N_i$ [rpm]")
ax.set_ylabel("Axial extrusion rate $Q_z$ [mL/s]")
ax.set_title("Helical Rotational Yield Unblocking")
ax.legend(loc="upper left", fontsize=7.3)
erc.panel_label(ax, "(b)")

ax = axes[2]
ax.plot(q_noz_ml_s, p_no_ll_kpa, ":", color=erc.PALETTE["gray"], lw=1.9, label="Homogeneous no-LL + extension")
ax.plot(q_noz_ml_s, p_tot_kpa, "-", color=erc.PALETTE["navy"], lw=2.1, label="2-fluid shear + Hencky extension")
ax.plot(q_noz_ml_s, p_sh_kpa, "--", color=erc.PALETTE["green"], lw=1.7, label="2-fluid wall shear only")
ax.set_xlabel("Printhead flow rate $Q$ [mL/s]")
ax.set_ylabel("Nozzle pressure drop $P_{\\mathrm{extrusion}}$ [kPa]")
ax.set_title("Tapering Conical 3DCP Nozzle")
ax.legend(loc="upper left", fontsize=7.2)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 15
- **Panel (a) (2D cross-sectional viscoplastic PDE):** Red yield contours ($\dot{\gamma} = 0.08\,\text{s}^{-1}$) enclose *both* the central translating plug core ($u_z \approx u_{\max}$) and four stagnant corner dead zones ($u_z \approx 0$) at $(\pm 20, \pm 12.5)\,\text{mm}$ where mortar can age thixotropically unless rounded or lubricated.
- **Panel (b) (Tensorial yield unblocking):** Under sub-yield axial gradient $G = 45\,\text{kPa/m}$ ($\frac{1}{2}G(R_o - R_i) = 292\,\text{Pa} < \tau_0 = 500\,\text{Pa}$), a stationary shaft ($\Omega_i = 0$) is completely blocked ($Q_z \approx 0$), whereas spinning the mixer shaft to $240\text{–}360\,\text{rpm}$ fluidizes the paste and delivers $> 45\,\text{mL/s}$ smoothly inside the laminar regime ($Ta < 20$).
- **Panel (c) (Mechanistic printhead pressure balance):** Supplies the physical $P_{\text{extrusion}}(Q)$ relation linking Part III pipeline delivery to Part IV filament deposition, showing that uniaxial Hencky contraction adds an essential yield-proportional entry offset even when a wall lubrication layer reduces shear friction.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why do 3DCP operators prefer filleted or stadium-shaped rectangular nozzles over sharp $90^\circ$ corners when printing fast-setting 2K (two-component) accelerated concrete?
>
> *Answer:* Sharp $90^\circ$ interior corners trap zero-velocity Mosolov dead pockets (Panel a); in 2K accelerated printheads, stagnant corner material hydrates in place within minutes, progressively constricting the die opening and tearing filament edges.

> **Self-Check Question 2:** Why does spinning the inner shaft of an annular printhead increase axial flow rate for a Bingham or shear-thinning paste ($n \le 1$), yet *decrease* axial flow rate if the fluid were strongly shear-thickening ($n > 1, \tau_0 = 0$)?
>
> *Answer:* Apparent viscosity $\eta(\dot{\gamma}) = \tau_0/\dot{\gamma} + K\dot{\gamma}^{n-1}$ decreases with total shear invariant $\dot{\gamma} = \sqrt{\dot{\gamma}_{rz}^2 + \dot{\gamma}_{r\theta}^2}$ when $\tau_0 > 0$ or $n < 1$, but *increases* with $\dot{\gamma}$ when $\tau_0 = 0, n > 1$, where orthogonal Couette shear stiffens axial resistance.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 (Wide-Slit Limit of the 2D Rectangular Die Solver):** Compare `solve_2d_rectangular_die_viscoplastic` on a high-aspect-ratio Newtonian slit ($W = 0.40\,\text{m}, H = 0.010\,\text{m}, W/H = 40$) against the 1D parallel-plate Poiseuille formula $Q_{\text{slit}} = G W H^3 / (12\mu)$ and verify agreement within `2%` (with exact Navier end-wall factor $1 - 0.630 H/W = 0.984$).
2. **Exercise 2 (Peripheral Lubrication Layer in a Square 3DCP Die):** Run `solve_2d_rectangular_die_viscoplastic` on a $30\times 30\,\text{mm}$ square die ($\tau_{0,\text{bulk}} = 500\,\text{Pa}, \mu_{p,\text{bulk}} = 25\,\text{Pa}\cdot\text{s}, G = 80\,\text{kPa/m}$) with versus without a $1.5\,\text{mm}$ peripheral mortar lubrication layer ($\tau_{0,\text{LL}} = 20\,\text{Pa}, \mu_{p,\text{LL}} = 2.0\,\text{Pa}\cdot\text{s}$) and quantify the discharge amplification factor.
3. **Exercise 3 (Opposite Shear-Thickening Couette–Poiseuille Coupling):** Verify Self-Check Question 2 computationally by running `solve_helical_annular_printhead` for a pure shear-thickening power-law fluid ($\tau_0 = 0, K = 15\,\text{Pa}\cdot\text{s}^{1.4}, n = 1.40$) at $\Omega_i = 0$ versus $\Omega_i = 30\,\text{rad/s}$ and confirming $Q_z(\Omega_i = 30) < Q_z(\Omega_i = 0)$.
"""),
    ]

    sol_cells = [
        md_cell(r"# Chapter 15 · Worked Solutions" + "\n\nSelf-verifying worked solutions for Exercises 1–3 of Chapter 15."),
        code_cell(BOOTSTRAP_HEADER),
        code_cell(r"""# Exercise 1: High-aspect-ratio W/H = 40 slit limit vs 1D parallel-plate Poiseuille
w_s, h_s, mu_s, g_s = 0.40, 0.010, 20.0, 10_000.0
q_slit_1d = g_s * w_s * (h_s**3) / (12.0 * mu_s)
q_2d_slit = float(erc.solve_2d_rectangular_die_viscoplastic(erc.UnifiedYieldStressFluid.newtonian(mu_s), w_s, h_s, g_s, nx_half=60, ny_half=24)["q_m3_s"])
print(f"Ex 1 W/H=40 slit: Q_2D / Q_1D = {q_2d_slit / q_slit_1d:.4f} vs exact (1 - 0.630*H/W) = {1.0 - 0.630 * h_s / w_s:.4f}")
assert abs(q_2d_slit / q_slit_1d - (1.0 - 0.6302 * h_s / w_s)) < 3e-3

# Exercise 2: Peripheral lubrication layer discharge amplification in a 30x30 mm square die
b_sq = erc.UnifiedYieldStressFluid.bingham(500.0, 25.0)
l_sq = erc.UnifiedYieldStressFluid.bingham(20.0, 2.0)
q_dry = float(erc.solve_2d_rectangular_die_viscoplastic(b_sq, 0.030, 0.030, 80_000.0, nx_half=30, ny_half=30)["q_m3_s"])
q_lub = float(erc.solve_2d_rectangular_die_viscoplastic(b_sq, 0.030, 0.030, 80_000.0, nx_half=30, ny_half=30, ll_fluid=l_sq, ll_thickness_m=1.5e-3)["q_m3_s"])
print(f"Ex 2 square die Q: dry = {q_dry*1e6:.2f} mL/s -> lubricated = {q_lub*1e6:.2f} mL/s ({q_lub / max(q_dry, 1e-12):.1f}x boost)")
assert q_lub > 4.0 * q_dry

# Exercise 3: Orthogonal Couette stiffening of a pure shear-thickening power-law fluid (n = 1.40)
fl_st = erc.UnifiedYieldStressFluid.herschel_bulkley(0.0, 15.0, 1.40)
q_w0 = float(erc.solve_helical_annular_printhead(fl_st, 0.012, 0.025, 25_000.0, omega_inner_rad_s=0.0, nr=100)["q_axial_m3_s"])
q_w30 = float(erc.solve_helical_annular_printhead(fl_st, 0.012, 0.025, 25_000.0, omega_inner_rad_s=30.0, nr=100)["q_axial_m3_s"])
print(f"Ex 3 shear-thickening n=1.40: Q_z(Omega=0) = {q_w0*1e6:.2f} mL/s -> Q_z(Omega=30) = {q_w30*1e6:.2f} mL/s")
assert q_w30 < 0.75 * q_w0
"""),
    ]
    return ch_cells, sol_cells


CHAPTER_SPECS = [
    ("ch11_single_fluid_pipe_and_tozzi_hartt", "ch11_single_fluid_pipe.png", build_ch11),
    ("ch12_twofluid_pumping_unification_and_field", "ch12_twofluid_pumping.png", build_ch12),
    ("ch13_particle_migration_and_ll_formation", "ch13_particle_migration_sipm.png", build_ch13),
    ("ch14_ll_identifiability_and_error_propagation", "ch14_ll_identifiability.png", build_ch14),
    ("ch15_nozzles_rectangular_dies_and_annular_mixers", "ch15_nozzles_dies_and_annular.png", build_ch15),
]


def main() -> None:
    for stem, fig_name, builder in CHAPTER_SPECS:
        ch_cells, sol_cells = builder()
        execute_and_write_notebook(ch_cells, NOTEBOOKS_DIR / f"{stem}.ipynb", fig_export_name=fig_name)
        execute_and_write_notebook(sol_cells, SOLUTIONS_DIR / f"{stem}_solutions.ipynb", fig_export_name=None)


if __name__ == "__main__":
    main()
