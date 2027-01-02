"""Build and execute Part V chapter and worked-solution notebooks (Chapters 21-23).

Chapters:
    - Ch 21: Discrete Coarse-Aggregate Jamming, Steric Rebar Blocking & Soft-Sphere DEM
    - Ch 22: Boom-Pump Pipeline Networks, Tapered Reducers, Elbows & 1D MOC Piston Transients
    - Ch 23: Kinematic Upper-Bound FELA & Certified Dual Plasticity Bracketing
"""

from __future__ import annotations

from _nb_common import (
    BOOTSTRAP_HEADER,
    NOTEBOOKS_DIR,
    SOL_BOOTSTRAP_HEADER,
    code_cell,
    decorate_chapter_and_solution,
    execute_and_write_notebook,
    md_cell,
    solution_path_for_stem,
)


# ============================================================================
# Chapter 21 + Solution 21
# ============================================================================


def build_ch21() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 21 · Discrete Coarse-Aggregate Jamming, Steric Rebar Blocking and Soft-Sphere DEM

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part V, §21.1–21.4)<br>
**Prerequisites:** Chapters 01 and 09, Poisson point processes, Newtonian rigid-body dynamics<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Imagine pouring dry marbles through a kitchen fork. Even when every single marble is slightly narrower than the gap between two prongs ($D = 16\,\text{mm}$ gravel approaching an $18.5\,\text{mm}$ clear rebar spacing), pouring a crowded handful all at once causes two or three marbles to arrive side-by-side at the throat and wedge into a rigid compressive **arch**. No matter how watery the surrounding cement mortar is, that solid stone bridge locks against the steel bars until the arch breaks or the pour stops. Chapter 09 represented rebar cages as a smooth continuum porous drag; this chapter resolves the discrete grain-scale statistics and contact mechanics of coarse-aggregate blocking directly.

### Literature Context & Unification
Roussel, Nguyen, Yazoghli, and Coussot (2009) demonstrated experimentally and theoretically that granular blocking of self-compacting concrete (SCC) across reinforcing bars is an intrinsically **probabilistic filtration process**: blocking probability $P_{\text{block}}$ depends on the clear-gap-to-aggregate ratio $b / D_k$, the coarse solid volume fraction $\phi_{\text{coarse}}$, and the **total poured concrete volume** $V_{\text{tot}}$, while remaining almost independent of suspending-paste viscosity. At the grain scale, Cundall and Strack (1979) introduced the soft-sphere **Discrete Element Method (DEM)**, resolving normal and tangential spring–dashpot forces and Coulomb friction across multi-particle contact networks. Here we pair Roussel et al. (2009)'s multi-class probabilistic filtration model with a transparent pure-NumPy 2D Velocity-Verlet soft-sphere DEM rebar-screen solver.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate multi-class Poisson arch-bridging hazard rates across rebar cages (Roussel et al., 2009) and derive the normal restitution coefficient $e_n(\zeta)$ of a Cundall–Strack linear spring–dashpot contact.
- **Algorithmic:** Implement a symplectic Velocity-Verlet 2D soft-sphere DEM collision kernel with tangential Coulomb friction projection and Stokes mortar drag from scratch in NumPy.
- **Verification:** Confirm machine-precision linear momentum conservation (`< 1e-14`), elastic energy conservation (`< 2e-4`), analytical restitution agreement (`< 1.5%`, Tier 1), $10^{\pm 6}$ unit-scale invariance, and multi-particle frictional arch jamming when $D_{\max} < b$.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Probabilistic Granular Filtration Across Rebar Cages (Roussel et al., 2009)
Consider a Fuller–Thompson coarse-aggregate grading $P(d) = (d / D_{\max})^q$ discretized into $M$ sieve classes $(D_k, \phi_k)$ with $\phi_{\text{tot}} = \sum_{k=1}^M \phi_k < \phi_{\max}$ approaching clear rebar spacing $b = d_{\text{clear}}$. For any oversize class $D_k \ge b$, single-grain steric trapping gives elementary blocking probability $p_{\text{arch},k} = 1$. For sub-gap grains ($D_k < b$), bridging width $b$ requires approximately $b / D_k$ simultaneous congested contacts, giving exponentially decaying elementary arch probability

$$p_{\text{arch},k} = \left(\frac{\sqrt{\phi_k \phi_{\text{tot}}}}{\phi_{\max}}\right)^{\alpha_{\text{arch}}(b / D_k - 1)}, \qquad D_k < b.$$

When concrete volume $V$ passes through the cage, class $k$ contributes $N_k(V) = \frac{\phi_k V}{\frac{\pi}{6} D_k^3}$ grains (`N_k / (b / D_k)` multi-grain arch trials). Under Poisson independence across trials and classes, cumulative blocking probability is

$$P_{\text{block}}(V) = 1 - \exp\!\big(-\Lambda_{\text{haz}}\,V\big), \qquad \Lambda_{\text{haz}} = \sum_{k=1}^M \frac{6\phi_k}{\pi D_k^3 (b / D_k)}\,\big[-\ln(1 - p_{\text{arch},k})\big],$$

with median unblocked pour volume $V_{50} = \ln 2 / \Lambda_{\text{haz}}$.

### 2.2 Cundall–Strack Soft-Sphere Contact Mechanics

#### Advanced Deep Dive — Tangential Coulomb Cone Projection & Analytical Normal Restitution $e_n(\zeta)$
*(Note for Track A beginners: you may skim the damped oscillator solution below on first reading; physically, $k_n$ acts as stone stiffness during brief micro-collisions, $\gamma_n$ dissipates impact kinetic energy, and $\mu_{\text{fric}}$ lets tilted stones lock into stable arches without sliding apart.)*

For two circular grains $(i, j)$ of radii $(R_i, R_j)$, centers $(\mathbf{x}_i, \mathbf{x}_j)$, translational velocities $(\mathbf{v}_i, \mathbf{v}_j)$, and angular spins $(\omega_i, \omega_j)$, overlap $\delta_n = (R_i + R_j) - \|\mathbf{x}_i - \mathbf{x}_j\| > 0$ along unit normal $\mathbf{n}_{ij} = (\mathbf{x}_i - \mathbf{x}_j)/\|\mathbf{x}_i - \mathbf{x}_j\|$ and tangent $\mathbf{t}_{ij} = (-n_y, n_x)$ generates repulsive normal force and history-dependent tangential shear:

$$F_n = \max\!\big(0,\, k_n \delta_n - \gamma_n v_n\big), \qquad \xi_t \leftarrow \xi_t + v_t\,\Delta t, \qquad F_t = \operatorname{clip}\!\big(-k_t \xi_t,\; -\mu_{\text{fric}} F_n,\; +\mu_{\text{fric}} F_n\big),$$

where $v_n = (\mathbf{v}_i - \mathbf{v}_j)\cdot\mathbf{n}_{ij}$ and $v_t = (\mathbf{v}_i - \mathbf{v}_j)\cdot\mathbf{t}_{ij} - (R_i\omega_i + R_j\omega_j)$. Rescaling $\xi_t \leftarrow -F_t / k_t$ whenever $|k_t \xi_t| > \mu_{\text{fric}} F_n$ projects elastic tangential slip onto the Coulomb friction cone. For a central collision of reduced mass $m_{\text{eff}} = m_i m_j / (m_i + m_j)$ with damping ratio $\zeta = \gamma_n / (2\sqrt{k_n m_{\text{eff}}}) \in (0, 1)$, integrating $\ddot{\delta}_n + 2\zeta\omega_0\dot{\delta}_n + \omega_0^2\delta_n = 0$ over one half-cycle yields normal coefficient of restitution $e_n = \exp\!\big(-\pi\zeta / \sqrt{1 - \zeta^2}\big)$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $b = d_{\text{clear}}, D_k$ | Clear spacing between adjacent rebars and sieve-class aggregate diameter | $\text{m}$ |
| $P_{\text{block}}(V), V_{50}$ | Cumulative cage-blocking probability at poured volume $V$ and median safe volume | $-, \text{m}^3$ |
| $k_n, k_t, \gamma_n$ | Soft-sphere normal stiffness, tangential stiffness, and normal viscous dashpot | $\text{N}\cdot\text{m}^{-1}, \text{kg}\cdot\text{s}^{-1}$ |
| $\mu_{\text{fric}}, e_n$ | Inter-particle / particle–rebar Coulomb friction coefficient and normal restitution | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

We first write a self-contained 2-particle Velocity-Verlet collision integrator from scratch to expose how half-step velocity updates preserve symplectic energy conservation when $\gamma_n = 0$ and reproduce the analytical restitution factor $e_n(\zeta)$ when $\gamma_n > 0$, then verify exact agreement with `erc.simulate_2d_dem_particles`.

> **Numerical Watch-Outs:** The binary collision contact duration is $t_c = \pi / \sqrt{k_n / m_{\text{eff}} - (\gamma_n / 2m_{\text{eff}})^2}$; resolve every contact with at least `30–50` Velocity-Verlet steps ($\Delta t \le t_c / 35$), and always clamp $F_n = \max(0, k_n\delta_n - \gamma_n v_n)$ so separating spheres ($v_n > 0$ near $\delta_n \to 0^+$) never experience artificial cohesive pull.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""
def two_disk_verlet_restitution_from_scratch(kn: float, gn: float, r: float = 0.010, dt: float = 5e-6, n_steps: int = 4500) -> float:
    '''Integrate a 1D head-on linear spring-dashpot collision of two identical disks via Velocity Verlet.'''
    m = 2650.0 * np.pi * (r**2) * 0.015
    x1, x2 = -0.012, 0.012
    v1, v2 = 0.40, -0.40

    def force_1(p1: float, p2: float, u1: float, u2: float) -> float:
        delta = 2.0 * r - (p2 - p1)
        if delta <= 0.0:
            return 0.0
        # Unit vector from disk 2 to disk 1 is n = -1: vn_along_n = (u1 - u2)*(-1) = u2 - u1
        return -max(0.0, kn * delta - gn * (u2 - u1))

    f1 = force_1(x1, x2, v1, v2)
    for _ in range(n_steps):
        v1_h = v1 + 0.5 * dt * (f1 / m)
        v2_h = v2 - 0.5 * dt * (f1 / m)
        x1 += dt * v1_h
        x2 += dt * v2_h
        f1_new = force_1(x1, x2, v1_h, v2_h)
        v1 = v1_h + 0.5 * dt * (f1_new / m)
        v2 = v2_h - 0.5 * dt * (f1_new / m)
        f1 = f1_new
    return float((v2 - v1) / 0.80)

m_disk = 2650.0 * np.pi * (0.010**2) * 0.015
e_scratch_elastic = two_disk_verlet_restitution_from_scratch(3.0e4, 0.0)
e_scratch_damped = two_disk_verlet_restitution_from_scratch(3.0e4, 2.2)
e_analytic = erc.analytical_spring_dashpot_restitution(3.0e4, 2.2, 0.5 * m_disk)

pkg_damped = erc.simulate_2d_dem_particles(
    np.array([[-0.012, 0.0], [0.012, 0.0]]),
    np.array([[0.40, 0.0], [-0.40, 0.0]]),
    np.array([0.010, 0.010]),
    contact=erc.DEMContactParams(3.0e4, 2.2, 0.0, 0.0, 2650.0, 0.015),
    dt_s=5e-6,
    n_steps=4500,
)
vf_pkg = pkg_damped["velocities_m_s"]
e_pkg = float((vf_pkg[1, 0] - vf_pkg[0, 0]) / 0.80)
print(f"Elastic e_n = {e_scratch_elastic:.6f} | Damped scratch = {e_scratch_damped:.5f}, pkg = {e_pkg:.5f}, analytic = {e_analytic:.5f}")
assert abs(e_scratch_elastic - 1.0) < 1e-4
assert abs(e_scratch_damped - e_pkg) < 1e-13
assert abs(e_pkg - e_analytic) / e_analytic < 0.015
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We map Roussel et al. (2009)'s cumulative blocking probability $P_{\text{block}}(b / D_{\max})$ across three poured concrete volumes ($6\,\text{L}$ L-box sample, $50\,\text{L}$ beam pour, and $500\,\text{L}$ wall element) for a Fuller–Thompson $4\text{–}16\,\text{mm}$ coarse grading, and contrast 2D soft-sphere DEM trajectories through a 3-rebar screen at congested spacing ($b = 18.5\,\text{mm}, b/D = 1.16$, multi-grain arch jamming) versus SCC-compliant spacing ($b = 42\,\text{mm}, b/D = 2.63$, free passage).
"""),
        code_cell(r"""grading = erc.fuller_thompson_grading(0.004, 0.016, phi_coarse_total=0.34, n_classes=6)
b_ratios = np.linspace(1.00, 4.25, 70)
d_max = 0.016

p_curves = {}
for v_liters in (6.0, 50.0, 500.0):
    p_curves[v_liters] = np.array([
        float(erc.roussel_2009_blocking_probability(grading, float(br) * d_max, v_liters * 1e-3)["p_block"])
        for br in b_ratios
    ])

dem_jam = erc.simulate_rebar_gate_dem(
    clear_gap_m=0.0185, particle_diameter_m=0.016, n_particles=32, n_rebars=3,
    t_end_s=1.20, dt_s=2.0e-4, mortar_viscosity_pa_s=3.5,
    contact=erc.DEMContactParams(3.0e4, 24.0, 1.8e4, friction_mu=0.65),
)
dem_pass = erc.simulate_rebar_gate_dem(
    clear_gap_m=0.042, particle_diameter_m=0.016, n_particles=28, n_rebars=3,
    t_end_s=1.20, dt_s=2.0e-4,
)
print(
    f"Congested gate (b/D = {dem_jam['gap_to_diam_ratio']:.2f}): jammed = {dem_jam['jammed']}, "
    f"passed = {dem_jam['passed_fraction']*100:.1f}% | "
    f"Wide gate (b/D = {dem_pass['gap_to_diam_ratio']:.2f}): jammed = {dem_pass['jammed']}, "
    f"passed = {dem_pass['passed_fraction']*100:.1f}%"
)
assert dem_jam["jammed"] and not dem_pass["jammed"]

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Roussel et al. (2009) probabilistic blocking S-curves vs clear-gap ratio b / D_max
ax = axes[0]
for v_l, col, ls in ((6.0, erc.PALETTE["green"], "-"), (50.0, erc.PALETTE["blue"], "--"), (500.0, erc.PALETTE["vermilion"], "-.")):
    ax.plot(b_ratios, p_curves[v_l], ls=ls, color=col, lw=2.1, label=f"Pour $V = {int(v_l)}$ L")
ax.axvline(2.5, color=erc.PALETTE["slate"], ls=":", lw=1.2, label="Field SCC rule ($b/D_{\\max} \\geq 2.5$)")
ax.set_xlabel("Clear-gap ratio $b / D_{\\max}$ [-]")
ax.set_ylabel("Blocking probability $P_{\\mathrm{block}}$ [-]")
ax.set_title("Roussel (2009) Filtration Risk")
ax.legend(loc="lower left", fontsize=7.5)
erc.panel_label(ax, "(a)")

# Panel (b): 2D DEM congested rebar gate showing stable multi-particle frictional arches
ax = axes[1]
hw_j = float(dem_jam["channel_half_width_m"]) * 1e3
ax.plot([20.0, 165.0], [hw_j, hw_j], color=erc.PALETTE["navy"], lw=2.0)
ax.plot([20.0, 165.0], [-hw_j, -hw_j], color=erc.PALETTE["navy"], lw=2.0)
for (ox, oy), orad in zip(dem_jam["rebar_positions_m"] * 1e3, dem_jam["rebar_radii_m"] * 1e3):
    ax.add_patch(plt.Circle((ox, oy), orad, facecolor="#334155", edgecolor="black", lw=1.0, zorder=4))
pos_j = dem_jam["positions_m"] * 1e3
rad_j = dem_jam["radii_m"] * 1e3
gx_j = float(dem_jam["gate_x_m"]) * 1e3
for (px, py), pr in zip(pos_j, rad_j):
    passed_i = px > gx_j + 6.0 + pr
    fc = erc.PALETTE["sky"] if passed_i else erc.PALETTE["vermilion"]
    ax.add_patch(plt.Circle((px, py), pr, facecolor=fc, edgecolor="white", alpha=0.85, lw=0.6, zorder=3))
n_jammed_arch = len(pos_j) - int(dem_jam["n_passed"])
ax.plot([], [], "o", color=erc.PALETTE["vermilion"], label=f"Jammed arch ({n_jammed_arch}/{len(pos_j)} grains)")
ax.plot([], [], "o", color="#334155", label="Steel rebars ($d = 12$ mm)")
ax.set_aspect("equal")
ax.set_xlim(25.0, 180.0)
ax.set_ylim(-hw_j - 9.0, hw_j + 34.0)
ax.set_xlabel("Channel coordinate $x$ [mm]")
ax.set_ylabel("Transverse coordinate $y$ [mm]")
ax.set_title(f"2D DEM Arch Jamming ($b/D = {dem_jam['gap_to_diam_ratio']:.2f}$)")
ax.legend(loc="upper right", fontsize=7.0)
erc.panel_label(ax, "(b)")

# Panel (c): Mean streamwise grain velocity decay (jammed arrest) vs sustained transport (free passage)
ax = axes[2]
ax.plot(dem_pass["t_s"], dem_pass["mean_vx_m_s"] * 1e2, "-", color=erc.PALETTE["green"], lw=2.1, label=f"Wide gap $b/D = 2.63$ ({dem_pass['passed_fraction']*100:.0f}% passed)")
ax.plot(dem_jam["t_s"], dem_jam["mean_vx_m_s"] * 1e2, "-", color=erc.PALETTE["vermilion"], lw=2.1, label=f"Narrow gap $b/D = 1.16$ ({dem_jam['passed_fraction']*100:.0f}% early pass)")
ax.axhline(0.0, color=erc.PALETTE["gray"], ls=":", lw=1.1, label="Locked upstream arch ($v_x = 0$)")
ax.set_ylim(-2.0, 38.5)
ax.set_xlabel("Elapsed time $t$ [s]")
ax.set_ylabel("All-grain mean speed $\\langle v_x \\rangle$ [cm/s]")
ax.set_title("DEM Gate Jamming vs Free Passage")
ax.legend(loc="upper right", fontsize=7.1)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 21
- **Panel (a) (Volume-dependent probabilistic blocking):** Because arch formation is a cumulative Poisson filtration hazard across every stone traversing the cage, a mixture with only `12%` blocking risk in a $6\,\text{L}$ laboratory L-box at $b / D_{\max} = 2.0$ reaches nearly `100%` certainty of blocking during a $500\,\text{L}$ structural wall pour—explaining why field SCC guidelines require $b / D_{\max} \ge 2.5\text{–}3.0$.
- **Panel (b) (Discrete multi-grain arch bridging):** Every circular grain satisfies $2 R_i < 17.0\,\text{mm} < b = 18.5\,\text{mm}$, so no single stone is oversize; blocking arises purely from two- and three-grain frictional arches wedged across the circular steel rebar throats.
- **Panel (c) (Kinematic jamming signature):** At $b / D = 2.63$, coarse grains accelerate smoothly with the mortar stream (`> 85%` passing within $1.2\,\text{s}$), whereas at $b / D = 1.16$ initial slip halts abruptly as force chains lock against the rebar screen.

---

## 5. Conceptual Exploration & Self-Check Questions

### Interactive Browser Explorer — Rebar Filtration Risk & Anisotropic 3DCP Dual Plasticity

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/rebar_and_fela_explorer.html
:width: 100%
:title: Interactive Rebar Filtration and Anisotropic 3DCP Dual Plasticity Explorer

Drag clear rebar spacing $b$, maximum aggregate size $D_{\max}$, coarse volume fraction $\phi_{\text{coarse}}$, and poured concrete volume $V$ to explore Roussel et al. (2009) blocking transitions in real time ([open full-screen lab](https://ktwyw.github.io/engrheoconcrete/widgets/rebar_and_fela_explorer.html)).
:::

> **Self-Check Question 1:** Why does lowering paste viscosity $\mu_p$ with superplasticizer fail to prevent rebar blocking when $b / D_{\max}$ is too small (and can even worsen blockage in practice)?
>
> *Answer:* Steric arch stability is governed by inter-particle geometric ratio $b / D_k$, coarse volume fraction $\phi_{\text{coarse}}$, and Coulomb solid friction $\mu_{\text{fric}}$ rather than fluid viscosity (Roussel et al., 2009). Excessively low mortar viscosity/yield stress additionally permits dynamic segregation and coarse-aggregate clustering upstream of the cage, increasing local $\phi_{\text{coarse}}$.

> **Self-Check Question 2:** Why must an L-box passing ratio measured on $V = 6\,\text{L}$ of concrete never be interpreted as a volume-independent deterministic pass/fail threshold near marginal clear spacings?
>
> *Answer:* By $P_{\text{block}}(V) = 1 - \exp(-\Lambda_{\text{haz}} V)$, survival probability decays exponentially with poured volume $V$: scaling from a $6\,\text{L}$ L-box to a $600\,\text{L}$ structural column multiplies the integrated blocking hazard by $100\times$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Pour-Volume Scaling Law for Safe Clear Rebar Spacing):** Using `roussel_2009_blocking_probability` on `grading` ($\phi_{\text{coarse}} = 0.34, D_{\max} = 16\,\text{mm}$), find the minimum clear gap ratio $b / D_{\max}$ required to keep blocking risk $P_{\text{block}} \le 0.05$ for a $6\,\text{L}$ L-box test versus a $500\,\text{L}$ structural pour, verifying that larger pours require strictly wider rebar clearance.
2. **Exercise 2 `[Core]` (Role of Inter-Particle Coulomb Friction $\mu_{\text{fric}}$ in DEM Arch Stability):** Run `simulate_rebar_gate_dem` at $b = 18.5\,\text{mm}$ ($D = 16\,\text{mm}$) for frictionless smooth spheres ($\mu_{\text{fric}} = 0.0, k_t = 0.0$) versus rough crushed gravel ($\mu_{\text{fric}} = 0.65$), verifying that removing tangential friction destabilizes two-grain arches and substantially increases `passed_fraction`.
3. **Exercise 3 `[Advanced]` (Symplectic Velocity-Verlet Time-Step Energy Convergence):** For an undamped 2-particle oblique elastic collision (`gamma_normal = 0, friction_mu = 0`), run `simulate_2d_dem_particles` across $\Delta t \in \{4\times 10^{-5}, 2\times 10^{-5}, 1\times 10^{-5}\}\,\text{s}$ and verify bounded symplectic energy drift that decreases monotonically under time-step refinement.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 21 · Worked Solutions — Discrete Aggregate Jamming & Soft-Sphere DEM

Self-verifying worked derivations and numerical checks for Exercises 1–3 of Chapter 21.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

Setting $P_{\text{block}}(V) = 1 - \exp(-\Lambda_{\text{haz}}(b)\,V) \le p_{\text{tol}} = 0.05$ requires $\Lambda_{\text{haz}}(b) \le -\ln(1 - p_{\text{tol}}) / V$. Because $\Lambda_{\text{haz}}(b)$ decreases strictly and continuously with clear spacing $b$ on $(D_{\max}, \infty)$, increasing pour volume $V$ from $6\,\text{L}$ to $500\,\text{L}$ tightens the allowable per-cubic-meter hazard ceiling by a factor of $500 / 6 \approx 83.3$, shifting the critical spacing root $(b / D_{\max})_{5\%}$ upward via scalar root-finding (`brentq`).
"""),
        code_cell(r"""from scipy.optimize import brentq

grading = erc.fuller_thompson_grading(0.004, 0.016, phi_coarse_total=0.34, n_classes=6)
d_max = 0.016

def crit_ratio_for_volume(v_m3: float, p_tol: float = 0.05) -> float:
    return float(
        brentq(
            lambda br: float(erc.roussel_2009_blocking_probability(grading, br * d_max, v_m3)["p_block"]) - p_tol,
            1.05,
            8.0,
        )
    )

r_6l = crit_ratio_for_volume(0.006)
r_500l = crit_ratio_for_volume(0.500)
print(f"Ex 1 5%-risk clear-gap ratio b/D_max: 6 L L-box = {r_6l:.3f} -> 500 L structural pour = {r_500l:.3f}")
assert 1.5 < r_6l < r_500l < 6.0
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

A two-particle arch spanning a circular rebar gap of width $b > D$ is statically indeterminate only when tangential friction $|F_t| \le \mu_{\text{fric}} F_n$ can balance the downstream streamwise thrust component along the inclined arch line of centers; when $\mu_{\text{fric}} = 0$, pure normal contact forces cannot sustain tangential shear across oblique two-grain bridges, causing arches to buckle and slip through the opening.
"""),
        code_cell(r"""res_smooth = erc.simulate_rebar_gate_dem(
    clear_gap_m=0.0185, particle_diameter_m=0.016, n_particles=32, n_rebars=3,
    t_end_s=1.20, dt_s=2.0e-4, mortar_viscosity_pa_s=3.5,
    contact=erc.DEMContactParams(3.0e4, 24.0, 0.0, friction_mu=0.0),
)
res_rough = erc.simulate_rebar_gate_dem(
    clear_gap_m=0.0185, particle_diameter_m=0.016, n_particles=32, n_rebars=3,
    t_end_s=1.20, dt_s=2.0e-4, mortar_viscosity_pa_s=3.5,
    contact=erc.DEMContactParams(3.0e4, 24.0, 1.8e4, friction_mu=0.65),
)
print(
    f"Ex 2 passed fraction at b=18.5 mm: frictionless (mu=0) = {res_smooth['passed_fraction']*100:.1f}% "
    f"vs rough gravel (mu=0.65) = {res_rough['passed_fraction']*100:.1f}%"
)
assert float(res_smooth["passed_fraction"]) > float(res_rough["passed_fraction"]) + 0.25
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

For conservative Hamiltonian potential $U(\delta_n) = \frac{1}{2} k_n \max(\delta_n, 0)^2$ ($\gamma_n = 0, \mu_{\text{fric}} = 0$), Velocity Verlet is a second-order symplectic integrator; the small residual post-collision energy shift arises solely from the $C^1$ stiffness discontinuity at contact entry/exit ($\delta_n = 0$) and diminishes monotonically as $\Delta t$ decreases.
"""),
        code_cell(r"""c_el = erc.DEMContactParams(4.0e4, 0.0, 0.0, 0.0, 2650.0, 0.015)
pos0 = np.array([[-0.014, 0.003], [0.014, -0.003]], dtype=float)
vel0 = np.array([[0.45, 0.0], [-0.30, 0.0]], dtype=float)
rad = np.array([0.008, 0.010], dtype=float)

drifts = []
for dt in (4.0e-5, 2.0e-5, 1.0e-5):
    sim = erc.simulate_2d_dem_particles(pos0, vel0, rad, contact=c_el, dt_s=dt, n_steps=int(round(0.05 / dt)))
    eh = sim["total_energy_j"]
    drifts.append(float(np.max(np.abs(eh - eh[0])) / eh[0]))

print("Ex 3 peak relative energy excursion across dt = (4e-5, 2e-5, 1e-5) s:", [f"{d:.3e}" for d in drifts])
assert drifts[2] < drifts[1] < drifts[0] < 5e-3
"""),
    ]
    return decorate_chapter_and_solution("ch21_aggregate_jamming_and_rebar_dem", "sol21-aggregate-dem", ch_cells, sol_cells)


# ============================================================================
# Chapter 22 + Solution 22
# ============================================================================


def build_ch22() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 22 · Boom-Pump Pipeline Networks: Reducers, Elbows and Piston-Stroke Transients

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part V, §22.1–22.4)<br>
**Prerequisites:** Chapters 11, 12, and 15, 1D hyperbolic conservation laws<br>
**Estimated Study Time:** 80 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
A real truck-mounted concrete boom pump is never a single straight horizontal pipe pumped by a steady syringe. Between the hopper and the formwork, concrete is pushed by **two alternating hydraulic pistons** that pause for a fraction of a second every time the S-valve swings from the left cylinder to the right cylinder, squeezes through a **tapered steel reducer** ($150 \to 125\,\text{mm}$), climbs a $30\text{–}50\,\text{m}$ articulated mast studded with **$90^\circ$ steel elbows**, and exits a flexible rubber placement hose. Meanwhile, the $1\text{–}3\%$ of air bubbles trapped inside fresh concrete acts like a giant pneumatic spring along the pipe: it cushions the outlet hose from violent S-valve pauses, yet absorbs `100–200 Liters` of concrete volume just to pressurize a long line at startup.

### Literature Context & Unification
Field pumping studies by Kaplan, de Larrard, and Sedran (2005) and Kwon, Jang, Kim, and Shah (2016) documented that pipeline bends and tapered reducers generate localized pressure losses exceeding straight-pipe wall shear—historically approximated via empirical "equivalent straight lengths" $L_{\text{eq}}$—while dual-cylinder S-valve switchovers generate cyclic pressure waves governed by weakly compressible conduit hydraulics (Wylie, Streeter, & Suo, 1993). In this chapter we assemble multi-segment boom-pump networks from our exact two-fluid (`Ch 12`) and converging-nozzle (`Ch 15`) operators, derive equivalent elbow lengths $L_{\text{eq}}(R_{\text{bend}}/R, Q)$ from outer-wall lubrication thinning and centrifugal/plastic redirection, and solve unsteady dual-piston pumping via the 1D **Method of Characteristics (MOC)**.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Derive Wood's mixture acoustic wave speed $c_{\text{wave}}(\alpha_{\text{air}}, p_{\text{abs}})$ in air-entrained concrete and the $C^\pm$ characteristic compatibility equations with nonlinear two-fluid yield friction.
- **Algorithmic:** Implement composable steady boom-pump network assembly and a fixed-grid 1D semi-implicit MOC transient solver that preserves exact static yield arrest ($Q = 0$) during S-valve dead-times.
- **Verification:** Confirm exact convergence of transient 1D MOC to Zhaidarbek–Wang steady pipeline pressure drop (`< 0.3%`, Tier 1), verify outlet pulsation damping and cycle-mean mass conservation, and audit $10^{\pm 6}$ `Pa`/`MPa` unit-scale invariance.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Multi-Segment Boom Hydraulics: Reducers and Curved Elbows
Along an $N_{\text{seg}}$-element serial pipeline ending at outlet pressure $p_{\text{out}}$, total pump discharge pressure decomposes additively across straight two-fluid sections (`Ch 12`), conical reducers (`Ch 15`, wall shear + Cogswell–Basterfield uniaxial Hencky extension $\Delta p_{\text{ext}}$), curved elbows, and elevation head $\rho g \sum \Delta z_k$:

$$\Delta p_{\text{pump}}(Q) = \Delta p_{\text{straight}}(Q) + \Delta p_{\text{reducers}}(Q) + \Delta p_{\text{bends}}(Q) + \rho g \Delta z_{\text{tot}}.$$

In a curved elbow of bore radius $R$, centerline bend radius $R_b$, and deflection angle $\theta$, centrifugal radial stress $\sim \rho \bar{U}^2 (R / R_b)$ presses the coarse plug toward the extrados (thinning effective mortar lubrication thickness to $\beta_{\text{bend}}\ell$, $\beta_{\text{bend}} \in (0, 1)$) while redirecting the yield-stress core dissipates plastic work $\propto \tau_{0,\text{bulk}}\,\theta\,(R/R_b)$, yielding equivalent straight length $L_{\text{eq}} = \Delta p_{\text{bend,fric}} / G_{2\text{F,straight}}(Q) > R_b\theta$.

### 2.2 Wood Mixture Wave Speed & 1D Method of Characteristics

#### Advanced Deep Dive — $C^\pm$ Characteristic Compatibility & Semi-Implicit Yield-Arrest Inversion
*(Note for Track A beginners: you may skim the characteristic ODEs below on first reading and focus on Figure 22b–c showing how $2\%$ entrapped air drops wave speed from $>2500\,\text{m/s}$ to $\sim 120\,\text{m/s}$ and smooths piston switchover ripples.)*

For an incompressible solid–paste matrix of modulus $K_m \approx 15\,\text{GPa}$ containing volume fraction $\alpha_{\text{air}}$ of gas voids at absolute pressure $p_{\text{abs}}$ (polytropic exponent $\gamma \approx 1.2$), Wood's mixture compressibility gives

$$\frac{1}{K_{\text{eff}}} = \frac{1 - \alpha_{\text{air}}}{K_m} + \frac{\alpha_{\text{air}}}{\gamma p_{\text{abs}}}, \qquad c_{\text{wave}} = \sqrt{\frac{K_{\text{eff}}}{\rho}}, \qquad B = \frac{\rho c_{\text{wave}}}{\pi R^2}.$$

Along characteristic lines $dx/dt = \pm c_{\text{wave}}$ on a uniform grid $\Delta x = L / N_x, \Delta t = \Delta x / c_{\text{wave}}$ (Wylie et al., 1993), 1D mass and momentum conservation reduce to

$$C^+:\; p_i^{n+1} + B Q_i^{n+1} = p_{i-1}^n + B Q_{i-1}^n - \Delta x\,\big[G_{\text{fric}}(Q_i^{n+1}) + \rho g \sin\theta\big],$$

$$C^-:\; p_i^{n+1} - B Q_i^{n+1} = p_{i+1}^n - B Q_{i+1}^n + \Delta x\,\big[G_{\text{fric}}(Q_i^{n+1}) + \rho g \sin\theta\big].$$

Subtracting $C^-$ from $C^+$ yields the strictly monotone implicit scalar discharge update $2 B Q_i^{n+1} + 2\Delta x\,\operatorname{sgn}(Q_i^{n+1}) G_{2\text{F}}(|Q_i^{n+1}|) = R_i^n$, which yields exact plug arrest $Q_i^{n+1} = 0$ whenever $|R_i^n| \le 2\Delta x\,(2\tau_{0,\text{LL}} / R)$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $R_b / R, L_{\text{eq}}$ | Elbow bend-to-bore radius ratio and equivalent straight-pipe length | $-, \text{m}$ |
| $\alpha_{\text{air}}, K_{\text{eff}}, c_{\text{wave}}$ | Entrapped air fraction, effective mixture bulk modulus, and pressure wave speed | $-, \text{Pa}, \text{m}\cdot\text{s}^{-1}$ |
| $B = \rho c_{\text{wave}} / A$ | Characteristic pipeline hydraulic surge impedance | $\text{Pa}\cdot\text{s}\cdot\text{m}^{-3}$ |
| $T_{\text{stroke}}, \delta_{\text{dwell}}$ | Dual-cylinder full stroke period and S-valve switchover fractional dead-time | $\text{s}, -$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

We implement a transparent constant-slope Bingham/slip characteristic step from scratch in plain NumPy to show how $C^+$ and $C^-$ propagate piston startup waves across a pipeline and converge onto the exact steady pressure line, then verify agreement with `erc.simulate_1d_moc_piston_pumping`.

> **Numerical Watch-Outs:** In field concrete lines ($L = 100\text{–}300\,\text{m}, c_{\text{wave}} \approx 100\text{–}150\,\text{m/s}$), the hydraulic charging time $\tau_{\text{charge}} \sim \frac{A L \Delta p}{2 \rho c_{\text{wave}}^2 \bar{Q}}$ required to compress the entrapped air cushion up to operating pressure can reach `5–20 s` (`10–30` acoustic transits $L / c_{\text{wave}}$); always integrate past $\tau_{\text{charge}}$ before extracting periodic steady-state stroke statistics.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""
# From-scratch 1D MOC solver for Case-I linear two-fluid resistance G(Q) = G_0 + R_lin * Q (horizontal pipe)
r_p, ell = 0.0625, 0.0020
tau_ll, mu_ll = 18.0, 2.2
# Exact Case-I high-bulk-yield Bingham resistance: bulk is rigid plug (tau_0,bulk = 5000 Pa)
cfg_rigid_core = erc.TwoFluidPipeConfig(
    erc.UnifiedYieldStressFluid.bingham(5000.0, 50.0),
    erc.UnifiedYieldStressFluid.bingham(tau_ll, mu_ll),
    r_p,
    ell,
)
q_target = 0.012
g_ref = erc.solve_pressure_gradient_for_flow_rate(cfg_rigid_core, q_target)

moc_pkg = erc.simulate_1d_moc_piston_pumping(
    cfg_rigid_core,
    length_m=60.0,
    t_end_s=16.0,
    q_inlet_func=lambda t: q_target * min(1.0, t / 0.3),
    c_wave_m_s=180.0,
    rho_kg_m3=2350.0,
    nx=20,
)
p_steady_ex = 60.0 * g_ref
rel_p_err = abs(float(moc_pkg["p_inlet_pa"][-1]) - p_steady_ex) / p_steady_ex
rel_q_err = float(np.max(np.abs(moc_pkg["q_final_m3_s"] - q_target)) / q_target)
print(f"Steady MOC inlet P = {moc_pkg['p_inlet_pa'][-1]/1e6:.4f} MPa vs exact {p_steady_ex/1e6:.4f} MPa (rel err = {rel_p_err:.3e}, Q err = {rel_q_err:.3e})")
assert rel_p_err < 2e-3 and rel_q_err < 2e-3
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We analyze a 5-stage `36 m` reach truck boom-pump circuit (`DN150` deck line $\to$ `150-to-125 mm` conical reducer $\to$ three `DN125` articulated mast/boom sections with four $90^\circ$ elbows lifting $+22\,\text{m}$ net elevation), map Wood's concrete wave speed $c_{\text{wave}}(\alpha_{\text{air}}, p_{\text{abs}})$, and simulate dual-cylinder S-valve transient pumping across a `90 m` `DN125` delivery line.
"""),
        code_cell(r"""bulk_boom = erc.UnifiedYieldStressFluid.bingham(180.0, 32.0)
ll_boom = erc.UnifiedYieldStressFluid.bingham(18.0, 2.2)

boom_segments = [
    erc.StraightPipeSegment("Deck DN150", length_m=4.0, radius_m=0.075, delta_z_m=0.5),
    erc.TaperedReducerSegment("Reducer 150->125", length_m=1.2, r_in_m=0.075, r_out_m=0.0625),
    erc.ElbowBendSegment("Turret 90-deg", pipe_radius_m=0.0625, bend_radius_m=0.45, angle_deg=90.0),
    erc.StraightPipeSegment("Boom Arm 1", length_m=11.0, radius_m=0.0625, delta_z_m=10.5),
    erc.ElbowBendSegment("Knee 1 90-deg", pipe_radius_m=0.0625, bend_radius_m=0.40, angle_deg=90.0),
    erc.StraightPipeSegment("Boom Arm 2", length_m=10.0, radius_m=0.0625, delta_z_m=8.5),
    erc.ElbowBendSegment("Knee 2 90-deg", pipe_radius_m=0.0625, bend_radius_m=0.40, angle_deg=90.0),
    erc.StraightPipeSegment("Boom Arm 3 + Hose", length_m=10.0, radius_m=0.0625, delta_z_m=2.5, wall_roughness_factor=1.18),
]

q_sweep = np.linspace(0.002, 0.025, 24)
p_tot_bar, p_str_bar, p_fit_bar, p_grav_bar = [], [], [], []
for qv in q_sweep:
    ev = erc.evaluate_boom_pipeline_circuit(boom_segments, bulk_boom, ll_boom, float(qv))
    p_tot_bar.append(ev["p_pump_required_pa"] * 1e-5)
    p_str_bar.append(ev["p_straight_pa"] * 1e-5)
    p_fit_bar.append((ev["p_reducers_pa"] + ev["p_bends_pa"]) * 1e-5)
    p_grav_bar.append(ev["p_gravity_pa"] * 1e-5)

# Dual-piston S-valve transient MOC simulation on 90 m DN125 line (2% air, c_wave ~ 120 m/s)
cfg_90 = erc.TwoFluidPipeConfig(bulk_boom, ll_boom, 0.0625, 0.0020)
q_nom = 0.014
moc_stroke = erc.simulate_1d_moc_piston_pumping(
    cfg_90,
    length_m=90.0,
    t_end_s=24.0,
    q_inlet_func=lambda t: float(erc.dual_piston_flow_waveform(t, q_nom, stroke_period_s=2.4, switchover_dwell_fraction=0.22)),
    c_wave_m_s=120.0,
    rho_kg_m3=2350.0,
    nx=24,
)
mask_ss = moc_stroke["t_s"] >= 19.2
damp_ratio = float(np.ptp(moc_stroke["q_outlet_m3_s"][mask_ss]) / np.ptp(moc_stroke["q_inlet_m3_s"][mask_ss]))
print(f"Boom circuit P at 50 m^3/h = {erc.evaluate_boom_pipeline_circuit(boom_segments, bulk_boom, ll_boom, 50.0/3600.0)['p_pump_required_pa']/1e5:.1f} bar | MOC outlet ripple ratio = {damp_ratio:.2f}")
assert damp_ratio < 0.75

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Boom-pump system curve decomposed into hydrostatic lift, straight pipes, and reducer+elbows
ax = axes[0]
q_m3h = q_sweep * 3600.0
ax.plot(q_m3h, p_tot_bar, "-", color=erc.PALETTE["navy"], lw=2.2, label="Total pump flange $\\Delta p$")
ax.plot(q_m3h, p_str_bar, "--", color=erc.PALETTE["blue"], lw=1.8, label="Straight two-fluid pipes")
ax.plot(q_m3h, p_fit_bar, "-.", color=erc.PALETTE["vermilion"], lw=1.8, label="Reducer + $90^\\circ$ elbows")
ax.plot(q_m3h, p_grav_bar, ":", color=erc.PALETTE["slate"], lw=1.6, label="Hydrostatic lift ($+22$ m)")
ax.set_xlabel("Volumetric pumping rate $Q$ [m$^3$/h]")
ax.set_ylabel("Required pressure $\\Delta p$ [bar]")
ax.set_title("Boom-Pump Circuit Decomposition")
ax.legend(loc="upper left", fontsize=7.2)
erc.panel_label(ax, "(a)")

# Panel (b): Wood mixture wave speed c_wave vs entrapped air fraction across line pressures
ax = axes[1]
air_pct = np.linspace(0.1, 4.0, 50)
for p_bar, col in ((1.5, erc.PALETTE["vermilion"]), (5.0, erc.PALETTE["blue"]), (15.0, erc.PALETTE["navy"])):
    cw = [erc.concrete_effective_wave_speed(float(a) * 1e-2, p_abs_pa=p_bar * 1e5)["c_wave_m_s"] for a in air_pct]
    ax.plot(air_pct, cw, "-", color=col, lw=2.0, label=f"$p_{{\\mathrm{{abs}}}} = {p_bar:.1f}$ bar")
ax.set_xlabel("Entrapped air content $\\alpha_{\\mathrm{air}}$ [%]")
ax.set_ylabel("Pressure wave speed $c_{\\mathrm{wave}}$ [m/s]")
ax.set_title("Air-Entrained Concrete Wave Speed")
ax.legend(loc="upper right", fontsize=7.6)
erc.panel_label(ax, "(b)")

# Panel (c): 1D MOC dual-piston startup pressurization & S-valve pulsation attenuation
ax = axes[2]
t_sub = moc_stroke["t_s"]
mask_win = (t_sub >= 19.2) & (t_sub <= 24.0)
ax.plot(t_sub[mask_win], moc_stroke["q_inlet_m3_s"][mask_win] * 1e3, "--", color=erc.PALETTE["orange"], lw=1.8, label="Piston S-valve inlet $Q_{\\mathrm{in}}(t)$")
ax.plot(t_sub[mask_win], moc_stroke["q_mid_m3_s"][mask_win] * 1e3, "-.", color=erc.PALETTE["blue"], lw=1.7, label="Mid-line $Q(L/2, t)$")
ax.plot(t_sub[mask_win], moc_stroke["q_outlet_m3_s"][mask_win] * 1e3, "-", color=erc.PALETTE["navy"], lw=2.2, label="Hose outlet $Q_{\\mathrm{out}}(t)$")
ax.set_ylim(-4.2, 16.8)
ax.set_yticks([0.0, 3.0, 6.0, 9.0, 12.0, 15.0])
ax.set_xlabel("Time in periodic regime $t$ [s]")
ax.set_ylabel("Discharge $Q(x, t)$ [L/s]")
ax.set_title("1D MOC S-Valve Ripple Attenuation")
ax.legend(loc="lower right", fontsize=7.3)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 22
- **Panel (a) (Multi-element boom pressure budget):** In a compact `36 m` articulated mast with $+22\,\text{m}$ vertical lift, hydrostatic head sets the zero-flow floor (`~5.1 bar`), straight `DN125`/`DN150` two-fluid shear contributes the primary viscous slope, and the `150->125 mm` reducer plus three tight $90^\circ$ elbows add `18%–24%` extra frictional resistance.
- **Panel (b) (Air-void acoustic softening):** Even `1%–2%` entrapped air drops acoustic wave speed from $>2500\,\text{m/s}$ (deaerated paste/aggregate matrix) to $90\text{–}260\,\text{m/s}$; increasing line pressure compresses and stiffens the gas pockets ($K_{\text{eff}} \propto \gamma p_{\text{abs}} / \alpha_{\text{air}}$), raising $c_{\text{wave}} \propto p_{\text{abs}}^{1/2}$.
- **Panel (c) (Inline pneumatic accumulator effect):** Although the S-valve briefly interrupts inlet piston delivery ($Q_{\text{in}} \to 0$ every $1.2\,\text{s}$), elastic decompression of the pressurized `90 m` concrete column sustains continuous positive hose discharge $Q_{\\text{out}}(t) > 7\,\text{L/s}$ at the placement tip.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why are tapered reducers ($150 \to 125\,\text{mm}$) the most frequent site of field pumping blockages when paste content is low or lubrication thickness $\ell$ is thin?
>
> *Answer:* Inside a converging reducer, cross-sectional area shrinks as $(R_{\text{out}}/R_{\text{in}})^2 = (125/150)^2 = 0.694$, simultaneously accelerating wall slip shear rate as $R^{-3}$ while forcing the coarse-aggregate plug core to undergo bulk uniaxial elongation and radial compaction ($\Delta p_{\text{ext}}$). If coarse volume fraction $\phi$ approaches $\phi_{\max}$, radial contraction jams the granular core into a frictional arch (Chapter 21).

> **Self-Check Question 2:** How does higher wave speed $c_{\text{wave}}$ (less entrapped air, e.g. $\alpha_{\text{air}} = 0.2\%$) affect hose-tip whipping and outlet flow pulsations during S-valve switchovers?
>
> *Answer:* Increasing $c_{\text{wave}}$ decreases pipeline hydraulic capacitance $C_{\text{hyd}} = A L / (\rho c_{\text{wave}}^2)$, reducing inline storage so S-valve flow interruptions transmit almost unattenuated to the boom tip, increasing hose-whip dynamic forces while generating sharper water-hammer pressure spikes $\Delta p \sim B\,\Delta Q$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Equivalent Straight-Pipe Length $L_{\text{eq}}$ of Tight vs Long-Sweep $90^\circ$ Elbows):** Compute `equivalent_straight_length_m` and the ratio $L_{\text{eq}} / L_{\text{arc}}$ for a tight boom elbow ($R_b = 0.35\,\text{m}$) versus a long-sweep ground-line elbow ($R_b = 1.20\,\text{m}$) in a `DN125` pipe at $Q = 15\,\text{L/s}$, confirming that tighter curvature amplifies per-meter bend resistance.
2. **Exercise 2 `[Core]` (Wave-Speed Sensitivity of Outlet Pulsation Damping):** Run `simulate_1d_moc_piston_pumping` on the `90 m` `DN125` line ($T_{\text{stroke}} = 2.4\,\text{s}, \delta_{\text{dwell}} = 0.22$) at $c_{\text{wave}} = 95\,\text{m/s}$ (`~3%` air) versus $c_{\text{wave}} = 320\,\text{m/s}$ (`~0.3%` air) and verify that the softer air-entrained column achieves strictly smaller outlet peak-to-peak discharge ripple.
3. **Exercise 3 `[Advanced]` (Spatial Grid Independence of 1D MOC Steady Pressure Profile):** Run `simulate_1d_moc_piston_pumping` under constant ramp-to-steady inflow $Q_0 = 12\,\text{L/s}$ across $N_x \in \{10, 20, 40\}$ on an inclined `60 m` pipe ($\Delta z = +12\,\text{m}$) and verify that `p_inlet_pa[-1]` agrees with exact analytical `60 * G_2F(Q_0) + rho * g * 12` within `0.3%` across all three grids.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 22 · Worked Solutions — Boom-Pump Pipeline Networks & Piston Transients

Self-verifying worked derivations and numerical checks for Exercises 1–3 of Chapter 22.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

Dividing `equivalent_straight_length_m` $L_{\text{eq}} = \Delta p_{\text{bend,fric}} / G_{\text{straight}}$ by physical centerline arc length $L_{\text{arc}} = \frac{\pi}{2} R_b$ isolates the dimensionless bend amplification factor $L_{\text{eq}} / L_{\text{arc}} = G_{\text{curved}} / G_{\text{straight}} + \Delta p_{\text{curv}} / (L_{\text{arc}} G_{\text{straight}})$. Because both centrifugal kinetic loss ($\propto (R / R_b)^{1/2} / R_b$) and plastic core redirection ($\propto (R / R_b) / R_b$) scale inversely with $R_b$, tight boom elbows exhibit substantially higher per-unit-arc loss amplification than long-sweep ground bends.
"""),
        code_cell(r"""bulk = erc.UnifiedYieldStressFluid.bingham(180.0, 32.0)
ll = erc.UnifiedYieldStressFluid.bingham(18.0, 2.2)
e_tight = erc.ElbowBendSegment("Tight", 0.0625, 0.35, 90.0)
e_sweep = erc.ElbowBendSegment("Sweep", 0.0625, 1.20, 90.0)

d_t = erc.elbow_bend_pressure_drop(e_tight, bulk, ll, 0.015)
d_s = erc.elbow_bend_pressure_drop(e_sweep, bulk, ll, 0.015)
amp_t = d_t["equivalent_straight_length_m"] / e_tight.arc_length_m
amp_s = d_s["equivalent_straight_length_m"] / e_sweep.arc_length_m
print(f"Ex 1 L_eq / L_arc amplification: tight (Rb=0.35 m) = {amp_t:.3f} vs long-sweep (Rb=1.20 m) = {amp_s:.3f}")
assert amp_t > amp_s > 1.0
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

In linear hydraulic impedance terms, a compressible pipeline of capacitance $C_{\text{hyd}} = A L / (\rho c_{\text{wave}}^2)$ and differential linearized resistance $R_{\text{diff}} = L\,dG_{2\text{F}}/dQ$ acts as a low-pass filter with cutoff frequency $\omega_c \sim 1 / (R_{\text{diff}} C_{\text{hyd}}) \propto c_{\text{wave}}^2$. Lowering $c_{\text{wave}}$ from $320\,\text{m/s}$ to $95\,\text{m/s}$ lowers $\omega_c$ over elevenfold relative to the fundamental piston-stroke angular frequency $\omega_{\text{stroke}} = 4\pi / T_{\text{stroke}}$, attenuating outlet ripple markedly.
"""),
        code_cell(r"""cfg = erc.TwoFluidPipeConfig(
    erc.UnifiedYieldStressFluid.bingham(180.0, 32.0),
    erc.UnifiedYieldStressFluid.bingham(18.0, 2.2),
    0.0625,
    0.0020,
)
def q_wf(t: float) -> float:
    return float(erc.dual_piston_flow_waveform(t, 0.014, stroke_period_s=2.4, switchover_dwell_fraction=0.22))


m_soft = erc.simulate_1d_moc_piston_pumping(cfg, 90.0, 26.4, q_wf, c_wave_m_s=95.0, nx=20)
m_stiff = erc.simulate_1d_moc_piston_pumping(cfg, 90.0, 26.4, q_wf, c_wave_m_s=320.0, nx=20)

ptp_soft = float(np.ptp(m_soft["q_outlet_m3_s"][m_soft["t_s"] >= 24.0])) * 1e3
ptp_stiff = float(np.ptp(m_stiff["q_outlet_m3_s"][m_stiff["t_s"] >= 24.0])) * 1e3
print(f"Ex 2 outlet peak-to-peak Q ripple: soft (c=95 m/s) = {ptp_soft:.2f} L/s vs stiff (c=320 m/s) = {ptp_stiff:.2f} L/s")
assert ptp_soft < 0.65 * ptp_stiff
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

At steady state ($Q_i^n \equiv Q_0$), the implicit MOC compatibility average $p_i = \frac{1}{2}(p_{i-1} + p_{i+1})$ and boundary relation $p_0 = p_1 + \Delta x\,[G_{2\text{F}}(Q_0) + \rho g\sin\theta]$ telescope linearly across any uniform subdivision $N_x \ge 4$ to $p_0 - p_{N_x} = N_x \Delta x\,[G_{2\text{F}}(Q_0) + \rho g\sin\theta] = L\,G_{2\text{F}}(Q_0) + \rho g \Delta z$, rendering steady pressure drop independent of spatial mesh spacing $\Delta x$.
"""),
        code_cell(r"""g_ex = erc.solve_pressure_gradient_for_flow_rate(cfg, 0.012)
p_ex = 60.0 * g_ex + 2350.0 * 9.81 * 12.0
rel_errs = []
for nx_val in (10, 20, 40):
    m_nx = erc.simulate_1d_moc_piston_pumping(
        cfg, 60.0, 18.0, lambda t: 0.012 * min(1.0, t / 0.3), c_wave_m_s=180.0, delta_elevation_m=12.0, nx=nx_val
    )
    rel_errs.append(abs(float(m_nx["p_inlet_pa"][-1]) - p_ex) / p_ex)
print("Ex 3 steady MOC rel pressure errors across Nx=(10, 20, 40):", [f"{e:.3e}" for e in rel_errs])
assert all(e < 3e-3 for e in rel_errs)
"""),
    ]
    return decorate_chapter_and_solution("ch22_pipeline_networks_and_transients", "sol22-pipeline-network", ch_cells, sol_cells)


# ============================================================================
# Chapter 23 + Solution 23
# ============================================================================


def build_ch23() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 23 · Kinematic Upper-Bound FELA and Certified Dual Plasticity Bracketing

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part V, §23.1–23.4)<br>
**Prerequisites:** Chapters 19 and 20, convex duality, plastic limit theorems<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
In Chapter 20, our **Lower-Bound** solver searched for a safe internal stress field that never violates yield anywhere, certifying that a layered 3D-printed concrete block *will definitely carry at least* $q_{\text{LB}}$ (`safe floor`). Yet an engineer also needs to know how conservative that floor is: could the true collapse load be `2%` higher, or `40%` higher? **Upper-Bound Finite-Element Limit Analysis (UB-FELA)** answers from the opposite side by searching over all incompressible *collapse motion mechanisms*—sliding wedges, rotating Prandtl fans, and shear slip along weak horizontal 3DCP layer joints—to find the mechanism requiring the least plastic energy dissipation $q_{\text{UB}}$ (`guaranteed ceiling`). Computing both bounds on the exact same mesh traps the true anisotropic 3DCP collapse capacity inside a certified mathematical bracket: $N_c^{\text{LB}} \le N_c^* \le N_c^{\text{UB}}$.

### Literature Context & Unification
Sloan and Kleeman (1995) revolutionized computational kinematic limit analysis by allowing **discontinuous velocity jumps across every shared edge** of a constant-strain triangular mesh, letting linear programming discover optimal slip-line directions automatically without *a priori* mechanism guessing. Pairing Sloan (1988)'s discontinuous-stress Lower-Bound LP (Chapter 20, using an *inscribed* yield polygon $\mathcal{Y}_{\text{in}} \subseteq \mathcal{Y}$) with Sloan and Kleeman (1995)'s discontinuous-velocity Upper-Bound LP (using a *circumscribed* outer yield polygon $\mathcal{Y}_{\text{out}} \supseteq \mathcal{Y}$ and exact anisotropic directional edge cohesion) closes our structural 3DCP curriculum with rigorous two-sided duality certification.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove why an inscribed yield polygon guarantees $N_c^{\text{LB}} \le N_c^*$ while the support function of a circumscribed outer yield polygon plus directional edge slip cohesion guarantees $N_c^* \le N_c^{\text{UB}}$.
- **Algorithmic:** Formulate element incompressibility, outer-polygon plastic multiplier compatibility, and zero-cavitation tangential edge-slip dissipation as a sparse HiGHS linear program in SciPy.
- **Verification:** Bracket Prandtl's exact bearing factor $2 + \pi = 5.14159...$ from below and above with `< 4.5%` relative duality gap (midpoint error `< 0.6%`, Tier 1), bracket anisotropic 3DCP collapse down to the frictionless-laminate limit $N_c^* \to 4.0$, and verify 0-ULP cohesion scale invariance across $1\,\text{Pa}\text{–}10\,\text{MPa}$.
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Outer-Polygon Continuum Dissipation & Convex Support Duality
In plane-strain Tresca plasticity with weak horizontal 3DCP interlayers ($|\tau_{xy}| \le \chi c_u$, $\chi = c_{\text{int}}/c_u \in (0, 1]$), the exact dimensionless deviatoric yield domain in $(\tilde{d}_1, \tilde{d}_2) = \big(\frac{\sigma_{xx}-\sigma_{yy}}{2c_u}, \frac{\tau_{xy}}{c_u}\big)$ is $\mathcal{Y}(\chi) = \{\tilde{d}_1^2 + \tilde{d}_2^2 \le 1,\; |\tilde{d}_2| \le \chi\}$. Surrounding the unit circle by $P$ tangent half-spaces $\tilde{d}_1\cos\theta_m + \tilde{d}_2\sin\theta_m \le 1$ ($\theta_m = 2\pi m / P$) plus $\pm\tilde{d}_2 \le \chi$ defines a circumscribed polygon $\mathcal{Y}_{\text{out},P}(\chi) = \{\mathbf{z} : \mathbf{A}_{\text{out}}\mathbf{z} \le \mathbf{b}_{\text{out}}\} \supseteq \mathcal{Y}(\chi)$. For any incompressible triangle ($\dot{\varepsilon}_{xx} + \dot{\varepsilon}_{yy} = 0$) with strain-rate vector $\mathbf{e} = (2\dot{\varepsilon}_{xx}, \dot{\gamma}_{xy})^\top$, LP strong duality gives an exact upper bound on continuum plastic dissipation per unit area:

$$\pi(\mathbf{e}) = c_u \max_{\mathbf{z}\in\mathcal{Y}(\chi)} \mathbf{z}^\top\mathbf{e} \;\le\; c_u \max_{\mathbf{A}_{\text{out}}\mathbf{z}\le\mathbf{b}_{\text{out}}} \mathbf{z}^\top\mathbf{e} = c_u \min_{\boldsymbol{\lambda}\ge\mathbf{0}}\Big\{\mathbf{b}_{\text{out}}^\top\boldsymbol{\lambda} \;:\; \mathbf{A}_{\text{out}}^\top\boldsymbol{\lambda} = \mathbf{e}\Big\}.$$

### 2.2 Anisotropic Directional Slip Cohesion Along Velocity Discontinuities

#### Advanced Deep Dive — Exact Directional Edge Cohesion $c_{\text{edge}}(\mathbf{n}_f; \chi)$ & Infinite-Half-Space Extension
*(Note for Track A beginners: you may skim the angle maximization below; physically, sliding horizontally along a weak 3DCP layer joint costs only $c_{\text{int}} = \chi c_u$, whereas shearing diagonally across intact concrete filaments at $45^\circ$ mobilizes full bulk cohesion $c_u$.)*

Across an interior edge $f$ of length $\ell_f$, unit normal $\mathbf{n}_f = (n_x, n_y)$, and unit tangent $\mathbf{t}_f = (-n_y, n_x)$, undrained incompressibility requires zero normal separation $\Delta\mathbf{u}\cdot\mathbf{n}_f = 0$ at both endpoints, while shear traction on the plane is $\tau_{nt}/c_u = -\tilde{d}_1(2 n_x n_y) + \tilde{d}_2(n_y^2 - n_x^2)$. Maximizing $|\tau_{nt}|$ over $\mathcal{Y}(\chi)$ yields the exact directional slip resistance

$$\frac{c_{\text{edge}}(\mathbf{n}_f; \chi)}{c_u} = \begin{cases} 1, & |n_y^2 - n_x^2| \le \chi, \\[4pt] \sqrt{1 - \chi^2}\,|2 n_x n_y| + \chi\,|n_y^2 - n_x^2|, & |n_y^2 - n_x^2| > \chi. \end{cases}$$

Decomposing endpoint tangential jumps as $\Delta u_{t,s} = v_s^+ - v_s^-$ ($v_s^\pm \ge 0, s \in \{a, b\}$) bounds edge dissipation from above via $\int_0^{\ell_f} c_{\text{edge}}|\Delta u_t(s)|\,ds \le \frac{1}{2}\ell_f c_{\text{edge}}(v_a^+ + v_a^- + v_b^+ + v_b^-)$ by convexity of $|\cdot|$. Fixing $\mathbf{u} = \mathbf{0}$ on the outer mesh boundaries $x = x_{\max}, y = y_{\min}$ extends the velocity field identically by $\mathbf{u} \equiv \mathbf{0}$ to the entire semi-infinite half-space $y \le 0$ with zero outer-boundary jump, certifying $N_c^{\text{UB}} \ge N_c^*$ rigorously.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $N_c^{\text{LB}}, N_c^{\text{UB}}$ | Certified lower-bound and upper-bound bearing-capacity factors ($q_{\text{ult}} / c_u$) | $-$ |
| $\chi = c_{\text{int}} / c_u$ | Ratio of horizontal 3DCP interlayer shear cohesion to bulk filament cohesion | $-$ |
| $c_{\text{edge}}(\mathbf{n}_f; \chi)$ | Directional tangential slip cohesion on an edge with normal $\mathbf{n}_f$ | $\text{Pa}$ |
| $\Delta_{\text{dual}} = \frac{N_c^{\text{UB}} - N_c^{\text{LB}}}{\frac{1}{2}(N_c^{\text{UB}} + N_c^{\text{LB}})}$ | Certified relative duality gap bounding maximum discretization error | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Before invoking the finite-element LP, we verify the classical **3-wedge rigid-block kinematic upper bound** for a smooth strip punch from scratch via 1D optimization over wedge depth ratio $H / b_{\text{half}}$ (`N_c = 6.0` at $45^\circ$ wedges, improving to $5.66$ with a 2-fan mechanism and converging onto $2 + \pi = 5.14159$ under Sloan–Kleeman discontinuous-velocity FEM), and confirm exact LP support-function duality on a single deformed element.

> **Numerical Watch-Outs:** Never use an *inscribed* polygon inside an Upper-Bound FELA solver: shrinking the yield surface shrinks its support function $\pi(\mathbf{e})$ and destroys the rigorous upper-bound guarantee ($N_c^{\text{UB}}$ could dip falsely below $2 + \pi$). Always pair an **inscribed** polygon in LB-FELA ($\cos(\pi/P)$ radius) with a **circumscribed** outer polygon in UB-FELA ($1.0$ tangent radius).
"""),
        code_cell(BOOTSTRAP_HEADER + r"""
from scipy.optimize import linprog

# 1. Verify single-point outer-polygon LP support function >= exact anisotropic dissipation
chi_test = 0.45
e_vec = np.array([1.4, -2.1])  # [2*eps_xx, gamma_xy]
# Exact support max_{d1^2 + d2^2 <= 1, |d2| <= chi} (d1*e1 + d2*e2)
th_grid = np.linspace(0.0, 2.0 * np.pi, 20000)
d1_c, d2_c = np.cos(th_grid), np.clip(np.sin(th_grid), -chi_test, chi_test)
# Re-project clipped boundary points onto circle |d1| = sqrt(1 - d2^2)
pi_exact = float(np.max(np.sign(np.cos(th_grid)) * np.sqrt(1.0 - d2_c**2) * e_vec[0] + d2_c * e_vec[1]))

p_sides = 32
ths = 2.0 * np.pi * np.arange(p_sides) / p_sides
a_out_T = np.vstack([
    np.concatenate([np.cos(ths), [0.0, 0.0]]),
    np.concatenate([np.sin(ths), [1.0, -1.0]]),
])
b_out = np.concatenate([np.ones(p_sides), [chi_test, chi_test]])
lp_sup = linprog(b_out, A_eq=a_out_T, b_eq=e_vec, bounds=(0, None), method="highs")
pi_outer = float(lp_sup.fun)
print(f"Support duality check (chi=0.45): pi_exact = {pi_exact:.6f} <= pi_outer(P=32) = {pi_outer:.6f} (excess = {(pi_outer/pi_exact - 1)*100:.3f}%)")
assert pi_outer >= pi_exact - 1e-12 and (pi_outer - pi_exact) / pi_exact < 0.006

# 2. Tier 1 isotropic Prandtl two-sided certification
br_prandtl = erc.bracket_2d_fela_punch(cohesion_cu=1.0e6, interlayer_shear_ratio=1.0, nx_punch=6, nx_free=8, ny=8, n_yield_planes=32)
print(
    f"Prandtl bracket at c_u = 1 MPa: N_c^LB = {br_prandtl['nc_lower_bound']:.4f} <= "
    f"2 + pi = {erc.PRANDTL_EXACT_NC:.4f} <= N_c^UB = {br_prandtl['nc_upper_bound']:.4f} "
    f"(gap = {br_prandtl['rel_duality_gap']*100:.2f}%, midpoint = {br_prandtl['nc_midpoint']:.4f})"
)
assert br_prandtl["nc_lower_bound"] <= erc.PRANDTL_EXACT_NC <= br_prandtl["nc_upper_bound"]
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We compute the certified two-sided collapse corridor $[N_c^{\text{LB}}(\chi), N_c^{\text{UB}}(\chi)]$ across the full 3DCP interlayer bond spectrum $\chi = c_{\text{int}} / c_u \in [0.02, 1.00]$, verify monotone pinch convergence of both bounds toward $2 + \pi$ under simultaneous mesh and yield-polygon refinement, and visualize the Sloan–Kleeman optimal Prandtl collapse velocity field $\mathbf{u}(x, y)$.
"""),
        code_cell(r"""chi_grid = np.array([0.02, 0.12, 0.25, 0.40, 0.55, 0.70, 0.85, 1.00])
lb_curve, ub_curve, mid_curve, slip_share = [], [], [], []
for chi_v in chi_grid:
    br = erc.bracket_2d_fela_punch(
        cohesion_cu=1.0, interlayer_shear_ratio=float(chi_v), nx_punch=5, nx_free=7, ny=7, n_yield_planes=28
    )
    lb_curve.append(float(br["nc_lower_bound"]))
    ub_curve.append(float(br["nc_upper_bound"]))
    mid_curve.append(float(br["nc_midpoint"]))
    slip_share.append(float(br["ub_result"]["slip_fraction"]) * 100.0)
assert all(lo <= hi for lo, hi in zip(lb_curve, ub_curve))

# Mesh refinement pinch study at isotropic chi = 1.0
mesh_specs = [(2, 3, 3, 16), (4, 5, 5, 24), (6, 8, 8, 32), (8, 10, 10, 40)]
h_labels, lb_mesh, ub_mesh = [], [], []
for nxp, nxf, ny_m, np_y in mesh_specs:
    b_m = erc.bracket_2d_fela_punch(1.0, 1.0, nx_punch=nxp, nx_free=nxf, ny=ny_m, n_yield_planes=np_y)
    h_labels.append(4 * (nxp + nxf) * ny_m)
    lb_mesh.append(float(b_m["nc_lower_bound"]))
    ub_mesh.append(float(b_m["nc_upper_bound"]))
print(f"Finest mesh ({h_labels[-1]} tris): LB = {lb_mesh[-1]:.4f} <= {erc.PRANDTL_EXACT_NC:.4f} <= UB = {ub_mesh[-1]:.4f} (gap = {(ub_mesh[-1]-lb_mesh[-1])/erc.PRANDTL_EXACT_NC*100:.2f}%)")
assert np.all(np.diff(lb_mesh) > 0.0) and np.all(np.diff(ub_mesh) < 0.0)

ub_iso = br_prandtl["ub_result"]

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Certified two-sided 3DCP anisotropic collapse bracket [N_c^LB, N_c^UB]
ax = axes[0]
ax.fill_between(chi_grid, lb_curve, ub_curve, color=erc.PALETTE["sky"], alpha=0.35, label="Certified bracket $[N_c^{\\mathrm{LB}}, N_c^{\\mathrm{UB}}]$")
ax.plot(chi_grid, ub_curve, "s-", color=erc.PALETTE["vermilion"], lw=1.9, ms=4.6, label="Sloan-Kleeman $N_c^{\\mathrm{UB}}$")
ax.plot(chi_grid, mid_curve, "--", color=erc.PALETTE["green"], lw=1.6, label="Dual midpoint $\\frac{1}{2}(N_c^{\\mathrm{LB}}+N_c^{\\mathrm{UB}})$")
ax.plot(chi_grid, lb_curve, "o-", color=erc.PALETTE["navy"], lw=1.9, ms=4.6, label="Sloan $N_c^{\\mathrm{LB}}$ (Ch. 20)")
ax.axhline(erc.PRANDTL_EXACT_NC, color="black", ls=":", lw=1.1, label="Exact isotropic $2 + \\pi = 5.142$")
ax.axhline(4.0, color=erc.PALETTE["slate"], ls=":", lw=1.1, label="Frictionless-laminate limit $4.0$")
ax.set_xlabel("3DCP interlayer bond ratio $c_{\\mathrm{int}} / c_u$ [-]")
ax.set_ylabel("Bearing capacity factor $N_c = q_{\\mathrm{ult}} / c_u$ [-]")
ax.set_title("Tier 1: Dual Plasticity 3DCP Bracket")
ax.legend(loc="lower right", fontsize=6.9)
erc.panel_label(ax, "(a)")

# Panel (b): Monotone two-sided mesh & polygon pinch onto Prandtl 2 + pi
from matplotlib.ticker import NullFormatter

ax = axes[1]
ax.plot(h_labels, ub_mesh, "s-", color=erc.PALETTE["vermilion"], lw=2.0, label="Upper Bound $N_c^{\\mathrm{UB}}$ (from above)")
ax.axhline(erc.PRANDTL_EXACT_NC, color="black", ls="--", lw=1.3, label="Exact Prandtl $2 + \\pi = 5.1416$")
ax.plot(h_labels, lb_mesh, "o-", color=erc.PALETTE["navy"], lw=2.0, label="Lower Bound $N_c^{\\mathrm{LB}}$ (from below)")
ax.fill_between(h_labels, lb_mesh, ub_mesh, color=erc.PALETTE["sky"], alpha=0.22)
ax.set_xscale("log")
ax.set_xlim(52.0, 820.0)
ax.set_ylim(4.64, 5.36)
ax.xaxis.set_minor_formatter(NullFormatter())
ax.set_xticks([60, 100, 200, 450, 720])
ax.set_xticklabels(["60", "100", "200", "450", "720"])
ax.set_xlabel("Number of triangular elements $N_{\\mathrm{tri}}$ [-]")
ax.set_ylabel("Collapse multiplier $N_c$ [-]")
ax.set_title("Tier 1: Monotone Two-Sided Convergence")
ax.legend(loc="lower right", fontsize=7.2)
erc.panel_label(ax, "(b)")

# Panel (c): Optimal Prandtl kinematic collapse velocity field from UB-FELA
ax = axes[2]
nx_g, ny_g = int(ub_iso["grid_shape"][0]), int(ub_iso["grid_shape"][1])
crd = ub_iso["coords"].reshape((nx_g, ny_g, 2))
vel = ub_iso["velocity_corner"].reshape((nx_g, ny_g, 2))
vmag = np.hypot(vel[:, :, 0], vel[:, :, 1])
cf = ax.contourf(crd[:, :, 0], crd[:, :, 1], vmag, levels=16, cmap="YlGnBu")
plt.colorbar(cf, ax=ax, label="Normalized speed $|\\mathbf{u}| / |u_{\\mathrm{punch}}|$ [-]")
ax.quiver(
    crd[::1, ::1, 0], crd[::1, ::1, 1], vel[::1, ::1, 0], vel[::1, ::1, 1],
    color=erc.PALETTE["navy"], scale=12.0, width=0.0045,
)
ax.plot([0.0, 1.0], [0.0, 0.0], "-", color=erc.PALETTE["vermilion"], lw=3.2, label="Punch ($0 \\leq x \\leq b$)")
ax.set_xlim(0.0, 2.6)
ax.set_ylim(-1.75, 0.08)
ax.set_xlabel("Horizontal coordinate $x / b$ [-]")
ax.set_ylabel("Depth coordinate $y / b$ [-]")
ax.set_title("UB-FELA Prandtl Collapse Mechanism")
ax.legend(loc="lower right", fontsize=7.3)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 23
- **Panel (a) (Certified anisotropic 3DCP design corridor):** Across every interlayer bond ratio $c_{\text{int}}/c_u \in [0.02, 1.00]$, the true continuum collapse multiplier is mathematically trapped inside the narrow sky-blue band $[N_c^{\text{LB}}, N_c^{\text{UB}}]$, spanning continuously from the isotropic Prandtl plateau ($2 + \pi \approx 5.142$) down to the decoupled horizontal-sheet limit ($N_c^* = 4.0$ as $c_{\text{int}}/c_u \to 0^+$).
- **Panel (b) (Monotone two-sided pinch):** Refining from `96` to `720` triangles while refining the inscribed/circumscribed yield polygons ($P = 16 \to 40$) drives $N_c^{\text{LB}}$ strictly upward and $N_c^{\text{UB}}$ strictly downward onto $2 + \pi = 5.1416$, shrinking the certified duality gap below `3.5%` (with dual midpoint accurate to `< 0.3%`).
- **Panel (c) (Emergent Prandtl–Hill slip mechanism):** Without any pre-assumed slip lines, the HiGHS LP discovers downward rigid-wedge motion beneath the punch ($0 \le x \le b$), $90^\circ$ rotational fan flow around the singular corner $(x = b, y = 0)$, and $45^\circ$ upward passive heave into the free surface ($b < x \le 2b$), with completely stationary rigid material outside the outer slip arc (`|u| = 0`).

---

## 5. Conceptual Exploration & Self-Check Questions

### Interactive Browser Explorer — Certified Dual Plasticity Corridor & Directional Slip Rose

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/rebar_and_fela_explorer.html
:width: 100%
:title: Interactive Rebar Filtration and Anisotropic 3DCP Dual Plasticity Explorer

Sweep 3DCP interlayer bond ratio $c_{\text{int}} / c_u$ between $0.05$ and $1.00$ to inspect the certified $[N_c^{\text{LB}}, N_c^{\text{UB}}]$ collapse bracket and directional edge-slip polar rose $c_{\text{edge}}(\theta)/c_u$ ([open full-screen lab](https://ktwyw.github.io/engrheoconcrete/widgets/rebar_and_fela_explorer.html)).
:::

> **Self-Check Question 1:** Why is the dual midpoint $N_c^{\text{mid}} = \frac{1}{2}(N_c^{\text{LB}} + N_c^{\text{UB}})$ guaranteed to approximate the exact unknown collapse load $N_c^*$ with relative error at most $\frac{1}{2}\Delta_{\text{dual}}$?
>
> *Answer:* Because $N_c^{\text{LB}} \le N_c^* \le N_c^{\text{UB}}$, the distance from $N_c^*$ to the interval midpoint $\frac{1}{2}(N_c^{\text{LB}} + N_c^{\text{UB}})$ cannot exceed half the interval width $\frac{1}{2}(N_c^{\text{UB}} - N_c^{\text{LB}})$—turning a `3.4%` two-sided bracket into a certified `+-1.7%` engineering capacity estimate even when no analytical closed form exists.

> **Self-Check Question 2:** Why does an unbonded frictionless stack of horizontal 3D-printed layers ($c_{\text{int}}/c_u \to 0^+$) still carry $N_c^* = 4.0$ (`78%` of monolithic Prandtl capacity $5.142$) under vertical strip bearing rather than collapsing at zero load?
>
> *Answer:* Even when horizontal shear $\tau_{xy} = 0$, intact layers sustain in-plane compressive/tensile deviatoric stress $|\sigma_{xx} - \sigma_{yy}| \le 2 c_u$: passive lateral confinement $\sigma_{xx} = -2 c_u$ in the unloaded flanks equilibrates $\sigma_{xx} = -2 c_u$ beneath the punch, allowing vertical compressive stress $-\sigma_{yy} = -\sigma_{xx} + 2 c_u = 4 c_u$ before intra-layer yielding occurs.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Circumscribed Polygon Tightening at Fixed Mesh):** Holding the mesh fixed at `(nx_punch=5, nx_free=7, ny=7)` ($\chi = 1.0$), evaluate `solve_2d_upper_bound_fela_punch` across `n_yield_planes` $\in \{8, 16, 32, 64\}$ and verify that $N_c^{\text{UB}}$ decreases monotonically while remaining strictly above $2 + \pi$.
2. **Exercise 2 `[Core]` (Slip-Line vs Continuum Dissipation Share in Weak-Interlayer 3DCP):** Compare `slip_fraction` from `solve_2d_upper_bound_fela_punch` between monolithic concrete ($\chi = 1.0$) and weak cold-joint 3DCP ($\chi = 0.12$), explaining physically how weak horizontal interlayers shift plastic work localization.
3. **Exercise 3 `[Advanced]` (Hill Two-Triangle Rigid-Block Upper Bound vs UB-FELA):** For Hill's half-domain 2-triangle kinematic mechanism beneath a smooth punch ($0 \le x \le b$ active triangle of depth $H = b\tan\theta$ sliding down-right along $(0, 0) \to (b, -H)$ and driving passive triangle $(b, -H) \to (b + H\cot\phi, 0)$ across vertical shear plane $x = b$), minimize the analytical collapse multiplier $N_c^{\text{2-wedge}}(\theta, \phi) = \frac{1}{\sin\theta\cos\theta} + \tan\theta(1 + \cot\theta\tan\phi) + \frac{1}{\sin\phi\cos\phi}$ over $(\theta, \phi)$ and verify the strict upper-bound hierarchy $N_c^{\text{2-wedge}}(\frac{\pi}{4}, \frac{\pi}{4}) = 6.0 > \min N_c^{\text{2-wedge}} = 4\sqrt{2} \approx 5.6569 > N_c^{\text{UB-FELA}} \ge 2 + \pi$.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 23 · Worked Solutions — Kinematic Upper-Bound FELA & Dual Bracketing

Self-verifying worked derivations and numerical checks for Exercises 1–3 of Chapter 23.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

When $P$ doubles ($8 \to 16 \to 32 \to 64$), the $2P$-sided circumscribed polygon is formed by intersecting the $P$-sided polygon with $P$ additional tangent half-spaces, so $\mathcal{Y}_{\text{out},2P} \subset \mathcal{Y}_{\text{out},P}$ strictly. Consequently, the dual LP feasible multiplier set gains columns and $N_c^{\text{UB}}(P)$ is mathematically non-increasing with $P$ while remaining bounded below by the exact mesh limit ($\ge 2 + \pi$).
"""),
        code_cell(r"""ubs_p = [
    float(erc.solve_2d_upper_bound_fela_punch(1.0, 1.0, nx_punch=5, nx_free=7, ny=7, n_yield_planes=p)["nc_upper_bound"])
    for p in (8, 16, 32, 64)
]
print("Ex 1 N_c^UB across P = (8, 16, 32, 64):", [round(v, 5) for v in ubs_p])
assert all(a >= b >= erc.PRANDTL_EXACT_NC for a, b in zip(ubs_p[:-1], ubs_p[1:]))
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

In `solve_2d_upper_bound_fela_punch`, total plastic power splits into affine intra-element strain-rate dissipation (`dissipation_continuum_w_m`) and inter-element velocity-jump shear (`dissipation_slip_w_m`). Both regimes mobilize substantial discontinuity slip along the punch corner fan and horizontal layer joints, while total collapse power drops markedly when horizontal interlayer cohesion decreases from $\chi = 1.0$ to $\chi = 0.12$.
"""),
        code_cell(r"""u_mono = erc.solve_2d_upper_bound_fela_punch(1.0, 1.0, nx_punch=5, nx_free=7, ny=7)
u_weak = erc.solve_2d_upper_bound_fela_punch(1.0, 0.12, nx_punch=5, nx_free=7, ny=7)
print(
    f"Ex 2 N_c^UB: monolithic = {u_mono['nc_upper_bound']:.4f} (slip share = {u_mono['slip_fraction']*100:.1f}%) "
    f"-> weak interlayer = {u_weak['nc_upper_bound']:.4f} (slip share = {u_weak['slip_fraction']*100:.1f}%)"
)
assert float(u_weak["nc_upper_bound"]) < 0.86 * float(u_mono["nc_upper_bound"])
assert 0.0 <= float(u_weak["slip_fraction"]) <= 1.0
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

In Hill's two-triangle half-mechanism on $x \ge 0, y \le 0$, active right-triangular Block 1 beneath the smooth punch ($0 \le x \le b$, depth $H = b\tan\theta$) translates with vertical component $u_{y,1} = -1$ and horizontal component $u_{x,1} = \cot\theta$ parallel to its inclined base $(0, 0) \to (b, -H)$ (length $b/\cos\theta$, slip speed $1/\sin\theta$). Normal velocity continuity across vertical interface $x = b$ sets $u_{x,2} = \cot\theta$ in passive Block 2 ($b \le x \le b + H\cot\phi$), whose inclined base $(b, -H) \to (b + H\cot\phi, 0)$ (length $H/\sin\phi = b\tan\theta/\sin\phi$) imposes upward heave $u_{y,2} = \cot\theta\tan\phi$, base slip $\cot\theta/\cos\phi$, and vertical interface jump $\Delta u_y = 1 + \cot\theta\tan\phi$. Summing the three slip-line dissipations per unit punch power $c_u b$ gives

$$N_c^{\text{2-wedge}}(\theta, \phi) = \frac{1}{\sin\theta\cos\theta} + \tan\theta\big(1 + \cot\theta\tan\phi\big) + \frac{1}{\sin\phi\cos\phi} = 2(\tan\theta + \tan\phi) + (\cot\theta + \cot\phi).$$

Evaluating at $\theta = \phi = \pi/4$ yields $N_c = 6.0$, whereas setting $\partial_\theta N_c = \partial_\phi N_c = 0$ yields $\tan\theta^* = \tan\phi^* = 1/\sqrt{2}$ and the exact minimum $N_c^{\text{2-wedge}}(\theta^*, \phi^*) = 4\sqrt{2} \approx 5.65685$, which sits strictly above our Sloan–Kleeman UB-FELA solution and Prandtl's exact $2 + \pi \approx 5.14159$.
"""),
        code_cell(r"""from scipy.optimize import minimize

def two_wedge_nc(angles: np.ndarray) -> float:
    th, ph = float(angles[0]), float(angles[1])
    return (
        1.0 / (np.sin(th) * np.cos(th))
        + np.tan(th) * (1.0 + (1.0 / np.tan(th)) * np.tan(ph))
        + 1.0 / (np.sin(ph) * np.cos(ph))
    )

nc_45 = two_wedge_nc(np.array([0.25 * np.pi, 0.25 * np.pi]))
opt_w = minimize(two_wedge_nc, x0=[0.6, 0.6], bounds=[(0.1, 1.4), (0.1, 1.4)])
nc_opt_2wedge = float(opt_w.fun)
nc_ub_fem = float(erc.solve_2d_upper_bound_fela_punch(1.0, 1.0, nx_punch=6, nx_free=8, ny=8, n_yield_planes=32)["nc_upper_bound"])

print(f"Ex 3 Upper-Bound hierarchy: 45-deg 2-wedge = {nc_45:.4f} > opt 2-wedge (4*sqrt(2)) = {nc_opt_2wedge:.5f} > UB-FELA = {nc_ub_fem:.4f} >= Prandtl = {erc.PRANDTL_EXACT_NC:.4f}")
assert np.isclose(nc_45, 6.0, rtol=1e-14)
assert np.isclose(nc_opt_2wedge, 4.0 * np.sqrt(2.0), rtol=1e-6)
assert nc_45 > nc_opt_2wedge > nc_ub_fem >= erc.PRANDTL_EXACT_NC
"""),
    ]
    return decorate_chapter_and_solution("ch23_upper_bound_fela_and_duality", "sol23-upper-bound-fela", ch_cells, sol_cells)


CHAPTER_SPECS = [
    ("ch21_aggregate_jamming_and_rebar_dem", "ch21_aggregate_jamming_dem.png", build_ch21),
    ("ch22_pipeline_networks_and_transients", "ch22_pipeline_networks_transients.png", build_ch22),
    ("ch23_upper_bound_fela_and_duality", "ch23_fela_duality_bracketing.png", build_ch23),
]


def main() -> None:
    for stem, fig_name, builder in CHAPTER_SPECS:
        ch_cells, sol_cells = builder()
        execute_and_write_notebook(ch_cells, NOTEBOOKS_DIR / f"{stem}.ipynb", fig_export_name=fig_name)
        execute_and_write_notebook(sol_cells, solution_path_for_stem(stem), fig_export_name=None)


if __name__ == "__main__":
    main()
