"""Deterministic builder and executor for Part IV (Chapters 16-20) notebooks and solutions.

Generates standalone Google-Colab-compatible Jupyter notebooks (.ipynb, nbformat 4.5)
for Part IV (3D Concrete Printing & Hardened Mechanics) in ``notebooks/`` and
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
# Chapter 16 + Solution 16
# ============================================================================

def build_ch16() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 16 · Viscoelastic and Pseudoplastic Extrudate Swell at the Nozzle Exit

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part IV, §16.1–16.4)<br>
**Prerequisites:** Chapters 01, 02, and 15, mixed finite elements (`Q2-Q1`), upper-convected tensor transport<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Stuff a rolled-up memory-foam pillow through a tight cardboard mailing tube: the moment the foam clears the end of the tube, it puffs back outward wider than the tube opening. Polymer-rich viscoelastic fluids do the exact same thing leaving a nozzle (**extrudate swell**, $S_r = D_{\text{extr}} / D_{\text{die}} > 1$): intense wall shearing stretches polymer chains lengthwise inside the die, and once the die wall disappears into open air those stretched chains snap shorter lengthwise and bulge sideways (`S_r ~ 1.45` at Weissenberg number $Wi = 2$). By contrast, a stiff yield-stress 3DCP mortar (`tau_0 = 800 Pa`) slides through the nozzle mostly as an unyielded solid plug (`"infinite-brick"` regime), storing almost zero elastic stretch and exiting cleanly at $S_r \approx 1.00$.

### Free-Surface Nozzle Exit Mechanics
As freshly pumped mortar or polymer-modified 3DCP paste exits a printhead nozzle (Chapter 15) into ambient air, the abrupt transition from no-slip wall shear to a traction-free meniscus triggers velocity-profile rearrangement and elastic normal-stress recovery — expanding (or contracting) the free jet width by the **extrudate swell ratio** $S_r = D_{\text{extr}} / D_{\text{die}}$ (Comminal, Pimenta, Hattel, Alves & Spangenberg, 2018; Roussel, 2018). Accurate control of $S_r$ governs geometric tolerance, corner sharpness, and bead overlap in free-flowing and infinite-brick 3DCP regimes.

In this chapter we combine Roussel (2018)'s dimensionless gravity-to-yield extrusion classification with a 2D body-fitted Taylor–Hood (`Q2-Q1`) creeping-flow finite element solver coupled to kinematic streamline free-surface iteration and **unconditionally Symmetric-Positive-Definite (`SPD`)-preserving Lie-group / Duhamel conformation transport** for Carreau pseudoplastic, Oldroyd-B, and Giesekus viscoelastic fluids.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Distinguish Roussel (2018)'s `"infinite-brick"` and `"free-flow"` extrusion regimes and explain why shear thinning ($n < 1$) suppresses Newtonian die swell ($S_r \approx 1.19 \to 0.99$) whereas first normal stress differences $N_1 > 0$ amplify viscoelastic swell.
- **Algorithmic:** Implement log-conformation spectral mappings ($\boldsymbol{\psi} = \mathbf{R}(\ln\boldsymbol{\Lambda})\mathbf{R}^\top \leftrightarrow \mathbf{c} = \mathbf{R}\exp(\boldsymbol{\Lambda})\mathbf{R}^\top$), Lie-group exponential updates, and cancellation-free Giesekus viscometric functions guaranteeing $\det\mathbf{c} > 0$ at every node.
- **Verification:** Verify exact signed odd/even viscometric parity, Oldroyd-B ($\alpha = 0$) analytical limits, pointwise SPD determinant positivity $\det\mathbf{c} > 0$, outlet mass-flux conservation (`< 2%`, Tier 1), and quantitative agreement with Comminal et al. (2018, Tables 3–5) across Carreau, Oldroyd-B, and Giesekus benchmarks (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Inf-Sup Stable `Q2-Q1` Stokes Balance & Kinematic Free Surface
On the upper half-domain $(x, y) \in [-L_{\text{die}}, L_{\text{ext}}]\times[0, \delta(x)]$ ($\delta(x) \equiv 1$ inside the die $x \le 0$), steady creeping momentum and mass conservation read $-\nabla p + \nabla\cdot(2\beta\eta_0\mathbf{D} + \boldsymbol{\tau}_p) = \mathbf{0}$ and $\nabla\cdot\mathbf{u} = 0$, paired with traction-free kinematic streamline tangency on the free jet meniscus $x > 0$:

$$\frac{d\delta(x)}{dx} = \frac{u_y(x, \delta(x))}{u_x(x, \delta(x))}, \qquad \delta(0) = 1.$$

### 2.2 Giesekus Conformation Tensor & Lie-Group / Log-Conformation SPD Preservation

#### Advanced Deep Dive — Fattal–Kupferman Log-Conformation & Lie-Group Riccati SPD Integration
*(Note for Track C computational mechanics readers; Track A & B readers may skim the tensor transport PDE below on first reading and focus on Figure 16a–c comparing shear-thinning swell suppression against viscoelastic swell amplification.)*

In the Giesekus (1982) constitutive model ($\boldsymbol{\tau}_p = G_e(\mathbf{c} - \mathbf{I})$, mobility factor $\alpha \in [0, 1)$, Weissenberg number $Wi = 3\lambda U / h$), the dimensionless conformation tensor $\mathbf{c} \succ \mathbf{0}$ obeys

$$\mathbf{u}\cdot\nabla\mathbf{c} - (\nabla\mathbf{u})\mathbf{c} - \mathbf{c}(\nabla\mathbf{u})^\top = -\frac{1}{\lambda}\left[(\mathbf{c} - \mathbf{I}) + \alpha(\mathbf{c} - \mathbf{I})^2\right].$$

Representing $\mathbf{c} = \mathbf{R}\boldsymbol{\Lambda}\mathbf{R}^\top$ via its logarithmic image $\boldsymbol{\psi} = \ln\mathbf{c} = \mathbf{R}(\ln\boldsymbol{\Lambda})\mathbf{R}^\top$ (Fattal & Kupferman, 2004) or updating advection-stretching via the Lie-group congruence $\mathbf{c}^* = \mathbf{F}\mathbf{c}_0\mathbf{F}^\top$ ($\mathbf{F} = \exp(\Delta t\,\mathbf{L})$, $\det\mathbf{F} > 0$) followed by exact Riccati eigen-relaxation $\lambda_k^{\text{new}} = 1 + \frac{e^{-\Delta t/\lambda}(\lambda_k - 1)}{1 + \alpha(1 - e^{-\Delta t/\lambda})(\lambda_k - 1)}$ preserves $\mathbf{c} \succ \mathbf{0}$ unconditionally without high-$Wi$ numerical breakdown.

| Symbol | Physical Meaning | SI Unit / Scale |
| :--- | :--- | :--- |
| $S_r = \delta(L_{\text{ext}})$ | Planar extrudate swell ratio ($D_{\text{extr}} / D_{\text{die}}$) | $-$ |
| $Wi = \lambda\dot{\gamma}_w = 3\lambda U/h$ | Channel wall Weissenberg number | $-$ |
| $\alpha, \beta = \eta_s/\eta_0$ | Giesekus anisotropy mobility and solvent viscosity ratio ($1/9$) | $-$ |
| $N_{\text{grav}} = \rho g h / (\sqrt{3}\tau_0)$ | Roussel (2018) gravity-to-yield 3DCP extrusion number | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Naive forward-Euler stepping $\mathbf{c}_{n+1}^{\text{FE}} = \mathbf{c}_n + \Delta t[\mathbf{L}\mathbf{c}_n + \mathbf{c}_n\mathbf{L}^\top - (\mathbf{c}_n - \mathbf{I})/\lambda]$ loses positive definiteness ($\det\mathbf{c}_{n+1}^{\text{FE}} < 0$) whenever $Wi\,\Delta t \gtrsim 1$. Below we implement the transparent $2\times 2$ spectral log-conformation bijection $\boldsymbol{\psi} = \mathbf{R}(\ln\boldsymbol{\Lambda})\mathbf{R}^\top \leftrightarrow \mathbf{c} = \mathbf{R}\exp(\boldsymbol{\Lambda})\mathbf{R}^\top$ alongside the exact Oldroyd-B Duhamel exponential congruence update under combined planar shear and extension:

$$\mathbf{c}_{n+1} = e^{-\Delta t/\lambda}\mathbf{F}\mathbf{c}_n\mathbf{F}^\top + \int_0^{\Delta t} \frac{e^{-s/\lambda}}{\lambda}\exp(s\mathbf{L})\exp(s\mathbf{L})^\top\,ds, \qquad \mathbf{F} = \exp(\Delta t\,\mathbf{L}),$$

and verify `giesekus_shear_functions` against the exact Oldroyd-B ($\alpha = 0$) limits $\eta_p = \eta_{p0} = (1 - \beta)\eta_0$ and $\Psi_1 = 2\eta_{p0}\lambda$.

> **Numerical Watch-Outs:** At the sharp die lip $(x, y) = (0, 1)$, the Stokes velocity gradient jumps from no-slip upstream wall shear to traction-free jet relaxation. Preserving the one-sided upstream die-wall shear stress while integrating continuous `DEVSS-G` projected gradients prevents spurious lip loss of normal stress without corrupting outlet mass conservation.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def spd_log_exp_roundtrip_and_duhamel_2x2(
    c_n: np.ndarray, vel_grad: np.ndarray, dt: float, lam: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    '''From-scratch 2x2 log-conformation spectral map and SPD Duhamel exponential step.'''
    eig_vals, eig_vecs = np.linalg.eigh(c_n)
    psi_log = eig_vecs @ np.diag(np.log(eig_vals)) @ eig_vecs.T
    psi_vals, psi_vecs = np.linalg.eigh(psi_log)
    c_reconstructed = psi_vecs @ np.diag(np.exp(psi_vals)) @ psi_vecs.T

    def mat_exp_2x2(mat: np.ndarray) -> np.ndarray:
        scaled = mat / 32.0
        step = np.eye(2) + scaled + 0.5 * (scaled @ scaled) + (scaled @ scaled @ scaled) / 6.0
        for _ in range(5):
            step = step @ step
        return step

    f_tot = mat_exp_2x2(dt * vel_grad)
    gl_s, gl_w = np.polynomial.legendre.leggauss(8)
    s_pts, w_pts = 0.5 * dt * (gl_s + 1.0), 0.5 * dt * gl_w
    source_int = np.zeros((2, 2), dtype=float)
    for s_val, w_val in zip(s_pts, w_pts):
        f_s = mat_exp_2x2(float(s_val) * vel_grad)
        source_int += float(w_val) * (np.exp(-float(s_val) / lam) / lam) * (f_s @ f_s.T)
    c_duhamel = np.exp(-dt / lam) * (f_tot @ c_n @ f_tot.T) + source_int
    c_euler = c_n + dt * (vel_grad @ c_n + c_n @ vel_grad.T - (c_n - np.eye(2)) / lam)
    return c_reconstructed, c_duhamel, c_euler

c0 = np.array([[2.4, 0.7], [0.7, 0.85]], dtype=float)
l_planar = np.array([[0.40, 3.50], [0.0, -0.40]], dtype=float)
c_rec, c_spd, c_fe = spd_log_exp_roundtrip_and_duhamel_2x2(c0, l_planar, dt=1.25, lam=1.0)
print(f"Log-conformation roundtrip error = {np.linalg.norm(c_rec - c0):.2e}")
print(f"Large Wi*dt step: det(c_Duhamel) = {np.linalg.det(c_spd):.4f} > 0 vs det(c_ForwardEuler) = {np.linalg.det(c_fe):.4f} < 0")
assert np.allclose(c_rec, c0, rtol=1e-14, atol=1e-14)
assert np.linalg.det(c_spd) > 0.0 and np.linalg.det(c_fe) < 0.0

# Exact Oldroyd-B (alpha = 0) viscometric limit: eta_p = eta_p0 = (1 - beta)*eta_0, Psi_1 = 2*eta_p0*lam
beta_ref = 1.0 / 9.0
rates = np.array([-4.0, -1e-9, 0.0, 1e-9, 4.0])
eta_ob, psi1_ob, cxx_ob, cyy_ob, cxy_ob = erc.giesekus_shear_functions(rates, alpha=0.0, beta=beta_ref)
assert np.allclose(eta_ob, 1.0, rtol=1e-14) and np.allclose(psi1_ob, 1.0 - beta_ref, rtol=1e-14)
assert np.allclose(cxx_ob - cyy_ob, 2.0 * (rates**2), rtol=1e-14) and np.allclose(cxy_ob, rates, rtol=1e-14)

eta_n, psi1_n, cxx, cyy, cxy = erc.giesekus_shear_functions(rates, alpha=0.2, beta=beta_ref)
det_c = cxx * cyy - cxy**2
print("Giesekus (alpha=0.2) eta/eta_0 at [-4, 0, +4]:", [round(float(eta_n[i]), 5) for i in (0, 2, 4)])
assert np.isclose(eta_n[0], eta_n[4], rtol=1e-14) and np.isclose(psi1_n[0], psi1_n[4], rtol=1e-14)
assert np.isclose(cxy[0], -cxy[4], rtol=1e-14) and np.all(det_c > 0.0)

reg_stiff = erc.roussel_3dcp_extrusion_regime(tau_0_pa=800.0, rho_kg_m3=2150.0, layer_h_m=0.015)
reg_scc = erc.roussel_3dcp_extrusion_regime(tau_0_pa=45.0, rho_kg_m3=2350.0, layer_h_m=0.015)
print(f"Roussel regimes: tau_0=800 Pa -> {reg_stiff['regime']} | tau_0=45 Pa -> {reg_scc['regime']}")
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We compute `Q2-Q1` free-surface swell across Carreau shear-thinning exponents $n \in [0.2, 1.0]$ and Oldroyd-B / Giesekus Weissenberg numbers, verifying outlet mass conservation $|Q_{\text{out}} - 1| < 0.02$ across both pseudoplastic and viscoelastic solves, comparing directly against Comminal et al. (2018, Tables 3–5) (`CCU` and `RheoTool` finite-volume benchmarks), and visualizing the 2D free-surface jet profile and dimensionless axial velocity field $u_x(x, y) / U$ as parabolic channel flow rearranges into a swollen plug jet at $Wi = 2.0$.
"""),
        code_cell(r"""grid_sw = erc.build_swell_grid(nx_die=12, nx_ext=20, ny=8)

n_carreau = [1.0, 0.8, 0.6, 0.4, 0.2]
sr_carreau = []
for nv in n_carreau:
    rc = erc.solve_carreau_swell(nv, grid=grid_sw)
    assert abs(rc.mass_flux_out - 1.0) < 0.015
    sr_carreau.append(rc.swell_ratio)

wi_ob = [0.0, 0.5, 1.0, 1.5, 2.0]
sr_ob = []
prev_delta = None
res_ob2: erc.PlanarSwellResult | None = None
for wv in wi_ob:
    ob_res = erc.solve_viscoelastic_swell(wv, alpha=0.0, grid=grid_sw, max_iter=30, init_delta_x=prev_delta)
    assert ob_res.min_det_conformation > 0.0
    assert abs(ob_res.mass_flux_out - 1.0) < 0.02
    sr_ob.append(ob_res.swell_ratio)
    if wv > 0.0:
        prev_delta = np.concatenate([np.ones(grid_sw.lip_col), ob_res.y_free])
    if wv == 2.0:
        res_ob2 = ob_res

wi_gk = [1.0, 2.0, 3.0, 4.0]
sr_gk02 = []
for wv in wi_gk:
    gk_res = erc.solve_viscoelastic_swell(wv, alpha=0.2, grid=grid_sw, max_iter=26)
    assert gk_res.min_det_conformation > 0.0 and abs(gk_res.mass_flux_out - 1.0) < 0.02
    sr_gk02.append(gk_res.swell_ratio)

ref_car = [erc.COMMINAL_2018_TABLE3_CARREAU[nv][0] for nv in n_carreau]
ref_ob = [erc.COMMINAL_2018_TABLE4_OLDROYDB[wv][0] for wv in wi_ob]
car_mae = float(np.mean(np.abs(np.array(sr_carreau) - np.array(ref_car))))
ob_mae = float(np.mean(np.abs(np.array(sr_ob) - np.array(ref_ob))))
print(f"Carreau MAE vs Comminal Table 3 = {car_mae:.4f} | Oldroyd-B MAE vs Table 4 = {ob_mae:.4f}")
assert car_mae < 0.015 and ob_mae < 0.015

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Carreau pseudoplastic swell suppression vs Comminal et al. (2018 Table 3)
ax = axes[0]
n_all_ref = sorted(erc.COMMINAL_2018_TABLE3_CARREAU.keys())
ax.plot(n_all_ref, [erc.COMMINAL_2018_TABLE3_CARREAU[k][0] for k in n_all_ref], "s--", color=erc.PALETTE["gray"], ms=4.5, label="Comminal (2018) CCU M3")
ax.plot(n_carreau, sr_carreau, "o-", color=erc.PALETTE["navy"], ms=5.2, label="Q2-Q1 Stokes FEM")
ax.axhline(1.0, color="black", ls=":", lw=1.0)
ax.set_xlabel("Carreau power-law index $n$ [-]")
ax.set_ylabel("Planar swell ratio $S_r = D_{\\mathrm{extr}} / D_{\\mathrm{die}}$ [-]")
ax.set_title("Pseudoplastic Swell Suppression")
ax.legend(loc="upper left", fontsize=7.4)
erc.panel_label(ax, "(a)")

# Panel (b): Oldroyd-B & Giesekus viscoelastic swell vs Wi and Tanner analytical baseline
ax = axes[1]
wi_dense = np.linspace(0.0, 4.0, 100)
ax.plot(wi_dense, erc.tanner_planar_swell(wi_dense), ":", color=erc.PALETTE["gray"], lw=1.6, label="Tanner analytical Eq. (41)")
ax.plot(wi_ob, ref_ob, "s", color=erc.PALETTE["vermilion"], mfc="white", mew=1.4, label="Comminal (2018) Oldroyd-B")
ax.plot(wi_ob, sr_ob, "-", color=erc.PALETTE["vermilion"], lw=2.0, label="Q2-Q1 Duhamel Oldroyd-B")
ax.plot(wi_gk, [erc.COMMINAL_2018_TABLE5_GIESEKUS[0.2][w][0] for w in wi_gk], "^", color=erc.PALETTE["green"], mfc="white", mew=1.4, label="Comminal (2018) Giesekus ($\\alpha=0.2$)")
ax.plot(wi_gk, sr_gk02, "-", color=erc.PALETTE["green"], lw=2.0, label="Q2-Q1 Giesekus ($\\alpha=0.2$)")
ax.set_xlabel("Weissenberg number $Wi = 3\\lambda U / h$ [-]")
ax.set_ylabel("Planar swell ratio $S_r$ [-]")
ax.set_title("Viscoelastic Normal-Stress Swell")
ax.legend(loc="upper left", fontsize=6.9)
erc.panel_label(ax, "(b)")

# Panel (c): 2D free-surface shape & axial velocity field ux(x, y)/U for Oldroyd-B at Wi = 2.0
ax = axes[2]
assert res_ob2 is not None
cf = ax.contourf(res_ob2.x_grid, res_ob2.y_grid, res_ob2.ux_grid, levels=16, cmap="viridis")
ax.contourf(res_ob2.x_grid, -res_ob2.y_grid, res_ob2.ux_grid, levels=16, cmap="viridis")
ax.plot(res_ob2.x_free, res_ob2.y_free, "-", color=erc.PALETTE["vermilion"], lw=2.2, label=f"Free meniscus ($S_r={res_ob2.swell_ratio:.2f}$)")
ax.plot(res_ob2.x_free, -res_ob2.y_free, "-", color=erc.PALETTE["vermilion"], lw=2.2)
ax.plot([-3.5, 0.0], [1.0, 1.0], "k-", lw=2.4, label="No-slip die wall")
ax.plot([-3.5, 0.0], [-1.0, -1.0], "k-", lw=2.4)
fig.colorbar(cf, ax=ax, fraction=0.046, pad=0.03, label="$u_x / U$ [-]")
ax.set_xlim(-2.0, 5.5)
ax.set_ylim(-2.18, 1.82)
ax.set_xlabel("Axial coordinate $x / h$ [-]")
ax.set_ylabel("Transverse coordinate $y / h$ [-]")
ax.set_title("2D Free-Surface Jet ($Wi = 2.0$)")
ax.legend(loc="lower right", fontsize=7.0)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 16
- **Panel (a) (Pseudoplastic Carreau FEM vs Table 3):** A Newtonian creeping jet swells by `~19%` ($S_r \approx 1.19$) as its parabolic Poiseuille velocity profile rearranges into a uniform plug; strong shear thinning ($n \le 0.3$, approaching a plug-core concrete paste) flattens the in-die profile and eliminates die swell ($S_r \to 0.99\text{–}1.00$).
- **Panel (b) (Viscoelastic normal-stress recovery vs Tables 4–5):** Polymeric VMA / PCE admixtures with $Wi > 0.5$ store axial tension $\tau_{p,xx} > 0$ along die walls that contracts axially and expands transversely upon exit ($S_r \approx 1.45$ at $Wi = 2.0$); Giesekus mobility $\alpha = 0.2$ shear-thins normal stresses and moderates runaway Oldroyd-B swell.
- **Panel (c) (Body-fitted `Q2-Q1` axial velocity field $u_x / U$):** Shows the smooth transition from parabolic wall-bounded channel flow ($u_x(0) \approx 1.5 U$ for $x < 0$) across the sharp lip detachment point $(0, \pm 1)$ into the swollen, mass-conserving uniform-velocity free jet ($u_x / U \to 1 / S_r \approx 0.69$ for $x > 2$).

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why do stiff yield-stress 3DCP mortars extruded in Roussel (2018)'s `"infinite-brick"` regime exhibit almost zero die swell ($S_r \approx 1.00$) despite having finite elastic shear modulus $G \sim 10^5\,\text{Pa}$?
>
> *Answer:* Inside the nozzle, shear is confined to a thin lubrication layer while `> 90%` of the filament cross-section translates as an unyielded plug (Chapters 12 and 17) with nearly uniform axial velocity and negligible stored deviatoric normal stress $N_1 \ll \tau_0$.

> **Self-Check Question 2:** Why does Oldroyd-B planar extensional viscosity $\eta_E(\dot{\varepsilon})$ diverge at $\lambda\dot{\varepsilon} = 1/2$, whereas Giesekus ($\alpha > 0$) remains finite for all extension rates?
>
> *Answer:* Oldroyd-B models Hookean dumbbells capable of infinite stretch once extensional drag rate $2\dot{\varepsilon}$ reaches relaxation rate $1/\lambda$; quadratic Giesekus anisotropic drag $-\frac{\alpha}{\lambda}(\mathbf{c} - \mathbf{I})^2$ saturates $\tau_{p,xx}$ linearly at $\eta_E / (4\eta_0) \to \beta + (1 - \beta)/(2\alpha)$.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Core]` (Asymptotic High-Rate Giesekus Planar Extensional Plateau):** Prove analytically from the quadratic Giesekus extensional root that $\lim_{\lambda\dot{\varepsilon}\to\infty} \frac{\eta_E}{4\eta_0} = \beta + \frac{1 - \beta}{2\alpha}$, and verify numerically with `giesekus_planar_extensional_viscosity` at $\lambda\dot{\varepsilon} = 500$ across $\alpha \in \{0.1, 0.2, 0.5\}$.
2. **Exercise 2 `[Advanced]` (Mesh Refinement & Volume-Flux Conservation of `Q2-Q1` Newtonian Swell):** Evaluate `solve_carreau_swell(1.0)` across two meshes `(nx_die, nx_ext, ny)` $\in \{(8, 14, 6), (14, 24, 9)\}$ and verify that outlet mass flux error $|Q_{\text{out}} - 1|$ decreases with refinement and $S_r$ stays within `1.5%` of `1.192`.
3. **Exercise 3 `[Warm-Up]` (Fully-Developed Channel Inlet Power-Law Limit):** Using `solve_fully_developed_inlet` for a power-law viscosity $\eta(\dot{\gamma}) = \dot{\gamma}^{n-1}$ ($n = 0.5$), verify that centerline velocity $u_x(0)$ matches the analytical planar-slit formula $\frac{2n + 1}{n + 1} U = \frac{4}{3}$ within `1e-3`.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 16 · Worked Solutions — Viscoelastic and Pseudoplastic Extrudate Swell

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 16.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

In steady planar extension $\mathbf{L} = \operatorname{diag}(\dot{\varepsilon}, -\dot{\varepsilon})$, the axial Giesekus conformation component $c_{xx}$ satisfies $\alpha c_{xx}^2 + (1 - 2\alpha - 2\lambda\dot{\varepsilon})c_{xx} + (\alpha - 1) = 0$. As $\lambda\dot{\varepsilon} \to \infty$, balancing the leading quadratic term against convective stretching yields $c_{xx} \sim 2\lambda\dot{\varepsilon}/\alpha$ while transverse $c_{yy} \to 0$. Substituting $c_{xx} - c_{yy} \sim 2\lambda\dot{\varepsilon}/\alpha$ into $\eta_E / (4\eta_0) = \beta + (1 - \beta)(c_{xx} - c_{yy})/(4\lambda\dot{\varepsilon})$ produces the finite asymptotic plateau $\beta + (1 - \beta)/(2\alpha)$.
"""),
        code_cell(r"""beta = 1.0 / 9.0
for alp in (0.1, 0.2, 0.5):
    plat_exact = beta + (1.0 - beta) / (2.0 * alp)
    plat_num = float(erc.giesekus_planar_extensional_viscosity(np.array([500.0]), alpha=alp, beta=beta)[0])
    print(f"Ex 1 alpha={alp}: num={plat_num:.5f} vs exact={plat_exact:.5f}")
    assert np.isclose(plat_num, plat_exact, rtol=2e-3)
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

On the steady free-surface half-domain $y \in [0, \delta(x)]$, integrating $\nabla\cdot\mathbf{u} = 0$ with symmetry $u_y(x, 0) = 0$, wall impermeability $u_y(x, 1) = 0$ for $x \le 0$, and kinematic tangency $u_y = u_x\,d\delta/dx$ on $y = \delta(x)$ guarantees exact conservation of volumetric discharge $Q_{\text{out}} = \int_0^{\delta(L_{\text{ext}})} u_x(L_{\text{ext}}, y)\,dy = 1$. Refining the body-fitted `Q2-Q1` mesh reduces weak-incompressibility discretization residuals while converging $S_r = \delta(L_{\text{ext}})$ toward the Newtonian creeping-jet benchmark `1.192` (Comminal et al., 2018, Table 3).
"""),
        code_cell(r"""r_c = erc.solve_carreau_swell(1.0, grid=erc.build_swell_grid(8, 14, 6))
r_f = erc.solve_carreau_swell(1.0, grid=erc.build_swell_grid(14, 24, 9))
print(
    f"Ex 2 coarse flux err={abs(r_c.mass_flux_out - 1.0):.3e} (Sr={r_c.swell_ratio:.4f}) -> "
    f"fine flux err={abs(r_f.mass_flux_out - 1.0):.3e} (Sr={r_f.swell_ratio:.4f})"
)
assert abs(r_f.mass_flux_out - 1.0) <= abs(r_c.mass_flux_out - 1.0) + 1e-4
assert abs(r_f.swell_ratio - 1.192) / 1.192 < 0.015
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

In a planar half-slit $y \in [0, 1]$ with unit mean velocity $U = 1$ and power-law viscosity $\eta(\dot{\gamma}) = \dot{\gamma}^{n-1}$, axial momentum balance $-du_x/dy = (G_p y)^{1/n}$ integrates with no-slip $u_x(1) = 0$ to $u_x(y) = \frac{n}{n + 1} G_p^{1/n}(1 - y^{(n+1)/n})$. Enforcing unit half-channel flux $\int_0^1 u_x(y)\,dy = 1$ fixes the centerline-to-mean velocity ratio $u_x(0)/U = (2n + 1)/(n + 1)$, which equals $4/3$ at $n = 0.5$.
"""),
        code_cell(r"""def power_law_half_visc(gd: np.ndarray) -> np.ndarray:
    return np.maximum(gd, 1e-12) ** (-0.5)

y_n = np.linspace(0.0, 1.0, 101)
u_in, _ = erc.solve_fully_developed_inlet(y_n, power_law_half_visc)
print(f"Ex 3 power-law n=0.5 centerline u_x(0) = {u_in[0]:.6f} vs exact 4/3 = {4.0 / 3.0:.6f}")
assert np.isclose(u_in[0], 4.0 / 3.0, rtol=1e-3)
"""),
    ]
    return decorate_chapter_and_solution("ch16_viscoelastic_extrudate_swell", "sol16-extrudate-swell", ch_cells, sol_cells)


# ============================================================================
# Chapter 17 + Solution 17
# ============================================================================

def build_ch17() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 17 · Multi-Layer EVP Deposition, Filament Tearing, and Core–Shell Pumping-Memory Printability

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part IV, §17.1–17.4)<br>
**Prerequisites:** Chapters 00, 02, 10, and 12<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Imagine piping thick icing onto a three-tier cake — or coiling soft clay ropes by hand to build a ceramic pot:
1. **Why the nozzle squashes the layer right underneath it:** A single $12.5\,\text{mm}$ layer of mortar weighs only $\rho g h \approx 260\,\text{Pa}$ — well below its `630 Pa` yield stress — yet pressing a round $25\,\text{mm}$ bead flat down into a $12.5\,\text{mm}$ gap generates `~1800–2000 Pa` of downward squeeze pressure (just like the burger press of Chapter 10). That active nozzle push **re-yields the top of Layer 2** to weld a wide, void-free bond while leaving Layer 1 at the bottom stiff and elastic.
2. **Why a pumped bead has a firm core and a soft skin (`core–shell memory`):** Remember from Chapter 12 that concrete travels down the hose with an unyielded solid plug in the middle and a sheared shell near the wall — so each extruded filament lands on the print bed like a **warm chocolate truffle with a firm rested core ($\tau_s$) wrapped in a freshly sheared outer coat ($\tau_d + A_{\text{thix}} t$)**.

### Coupled Deposition & Pumping-Memory Physics
Once concrete leaves the nozzle and lands onto a previously printed filament, two coupled physical processes govern cross-sectional geometry and early-age printability:
1. **Multi-layer Elasto-Visco-Plastic (`EVP`) squeeze-and-build mechanics** (Spangenberg, Leal da Silva, Comminal, Mollah, Andersen & Stang, 2021, *RILEM Tech. Lett.* 6, 119–123): pressing a circular $D = 25\,\text{mm}$ strand down to layer height $h = 12.5\,\text{mm}$ exerts normal squeeze stresses $P + E_{zz} > \tau_0$ (Chapter 10) that form lateral interlayer grooves and **partially re-yield the immediately underlying layer** while deeper layers remain unyielded.
2. **Coaxial Core–Shell Pumping-Memory Printability** (coupling Chapter 12 with Roussel, 2018; Perrot et al., 2016; and Haghighat, Montazerian, Spangenberg & Jacobsen, 2027): a pumped filament does *not* exit the nozzle homogeneously destructured. Material inside the unyielded pipe plug core ($r \le r_{\text{plug}} = 2\tau_d / G$, area fraction $\xi_{\text{plug}}^2$) retains its rested static yield stress $\tau_s$, whereas the sheared outer shell exits at dynamic yield stress $\tau_d$ and rebuilds via $\tau_d + A_{\text{thix}} t$.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate Updated-Lagrangian `B-bar Q1` Perzyna radial-return plasticity and derive the coaxial core–shell composite yield-stress law $\tau_{\text{comp}}(t; Q) = \xi_{\text{plug}}^2\max(\tau_s, \tau_d + A_{\text{thix}} t) + (1 - \xi_{\text{plug}}^2)(\tau_d + A_{\text{thix}} t)$.
- **Algorithmic:** Implement 3D deviatoric Perzyna overstress radial return in pure NumPy and prevent volumetric locking in nearly incompressible EVP mortar via 1-point centroid `B-bar` dilatation coupled with 4-point Gauss deviatoric quadrature.
- **Verification:** Verify exact elastic return below yield and rate-independent von Mises cylinder projection as $\Delta t / \tau_{\text{vp}} \to \infty$ (Tier 1), reproduce Spangenberg et al. (2021, Figs. 4–6) 3-layer plastification maps and physical reaction nozzle loads $P + E_{zz} > \tau_0$ (Tier 3), and evaluate synthetic core–shell mortar printability curves (Tier 2) alongside Haghighat et al. (2027) paste benchmarks (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Implicit Perzyna / Bingham–Maxwell Radial-Return Update
Decomposing Cauchy stress into compressive mean pressure $p = -\frac{1}{3}\operatorname{tr}\boldsymbol{\sigma}$ and deviatoric stress $\mathbf{s}$ with von Mises shear invariant $\tau_{II} = \sqrt{\frac{1}{2}\mathbf{s}:\mathbf{s}}$ (or equivalent uniaxial stress $\sigma_{\text{eq}} = \sqrt{\frac{3}{2}\mathbf{s}:\mathbf{s}} = \sqrt{3}\tau_{II}$ against $\sigma_y = \sqrt{3}\tau_0$), an Updated-Lagrangian strain-rate increment $\dot{\mathbf{e}}_{\text{dev}}\,\Delta t$ forms the elastic trial deviator $\mathbf{s}^{\text{tr}} = \mathbf{s}_n + 2 G\,\Delta t\,\dot{\mathbf{e}}_{\text{dev}}$. Backward-Euler Perzyna (1966) viscoplastic relaxation with relaxation time $\tau_{\text{vp}} = \mu_p / G$ ($\alpha_{\text{vp}} = \Delta t / \tau_{\text{vp}} = G\Delta t / \mu_p$) yields the exact collinear radial return:

$$\sigma_{\text{eq},n+1} = \begin{cases} \sigma_{\text{eq}}^{\text{tr}}, & \sigma_{\text{eq}}^{\text{tr}} \le \sigma_y, \\[4pt] \dfrac{\sigma_{\text{eq}}^{\text{tr}} + (\Delta t / \tau_{\text{vp}})\sigma_y}{1 + \Delta t / \tau_{\text{vp}}}, & \sigma_{\text{eq}}^{\text{tr}} > \sigma_y, \end{cases} \qquad \mathbf{s}_{n+1} = \frac{\sigma_{\text{eq},n+1}}{\sigma_{\text{eq}}^{\text{tr}}}\mathbf{s}^{\text{tr}}.$$

### 2.2 Core–Shell Pumping Memory & Extrusion-to-Print Speed Ratio $U / V$
Conservation of mass between a circular nozzle of diameter $D$ extruding at mean velocity $U$ and a gantry translating at speed $V$ with layer height $h$ enforces filament cross-sectional area $A_{\text{bead}} = \frac{\pi D^2}{4}\frac{U}{V}$ and mean width $W_{\text{eq}} = A_{\text{bead}} / h$. Simultaneously, solving Chapter 12's two-fluid pressure gradient $G(Q)$ ($Q = \frac{\pi D^2}{4} U$) determines the intact plug-core area fraction $f_{\text{core}} = [2\tau_d / (G(R - \ell))]^2 \in [0, 1]$ exiting the nozzle unyielded at $\tau_s$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $G, K, \tau_0, \mu_p$ | Shear modulus, bulk modulus, shear yield stress, plastic viscosity | $\text{Pa}, \text{Pa}\cdot\text{s}$ |
| $P, E_{zz}, P + E_{zz}$ | Nozzle-outlet hydrostatic, deviatoric, and total vertical reaction stress | $\text{Pa}$ |
| $\xi_{\text{plug}} = r_{\text{plug}} / (R - \ell)$ | Unyielded pumped plug-core radius fraction inside nozzle | $-$ |
| $\tau_s, \tau_d, A_{\text{thix}}$ | Static yield stress, dynamic yield stress, and structuration rate | $\text{Pa}, \text{Pa}\cdot\text{s}^{-1}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

#### Advanced Deep Dive — `B-bar` Selective-Reduced Dilatation & 3D Deviatoric Perzyna Radial Return
*(Note for Track A beginners: you may skim the 3D tensor radial-return update below on first reading; physically, each small quadrilateral block responds like an incompressible spring below $\tau_0$ and flows plastically toward the $\tau_0$ yield surface above $\tau_0$.)*

Standard 4-Gauss-point `Q1` bilinear quadrilaterals suffer severe **volumetric locking** when $K / G \gg 1$ (nearly incompressible fresh mortar) because four independent dilatation constraints per element over-constrain nodal displacements. Evaluating volumetric strain $\nabla\cdot\Delta\mathbf{u}$ solely at the element centroid ($\mathbf{b}_{\text{vol}}$) while applying the 3D deviatoric Perzyna radial-return operator below at all four Gauss points (`B-bar` selective reduced integration) eliminates locking cleanly. Notice how $\mathbf{s}_{n+1}$ returns elastically unchanged whenever $\sigma_{\text{eq}}^{\text{tr}} \le \sigma_y$, and relaxes smoothly onto the rate-independent von Mises cylinder $\sigma_{\text{eq}}(\mathbf{s}_{n+1}) \to \sigma_y$ ($\tau_{II} \to \tau_0$) as $\Delta t / \tau_{\text{vp}} \to \infty$.

> **Numerical Watch-Outs:** Beneath a circular 3DCP nozzle of radius $R_{\text{noz}} = D/2$, squeeze stress spreads three-dimensionally along the longitudinal printing direction $X$ as well as transversely in $(Y, Z)$; ignoring 3D longitudinal shear transfer in a pure 2D plane-strain cross-section would artificially crush all lower layers uniformly regardless of depth.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def perzyna_radial_return_3d(
    s_n: np.ndarray, e_dev_rate: np.ndarray, g_mod: float, tau_0: float, mu_p: float, dt: float
) -> tuple[np.ndarray, float, float]:
    '''From-scratch 3D deviatoric Perzyna overstress radial-return update.'''
    sigma_y = np.sqrt(3.0) * tau_0
    tau_vp = mu_p / g_mod
    s_trial = s_n + 2.0 * g_mod * dt * e_dev_rate
    sig_eq_tr = float(np.sqrt(1.5 * np.sum(s_trial * s_trial)))
    if sig_eq_tr <= sigma_y:
        return s_trial.copy(), sig_eq_tr, sig_eq_tr
    alpha_vp = dt / tau_vp
    sig_eq_new = (sig_eq_tr + alpha_vp * sigma_y) / (1.0 + alpha_vp)
    s_next = (sig_eq_new / sig_eq_tr) * s_trial
    return s_next, sig_eq_tr, sig_eq_new

g_m, tau0_m = 1.0e5, 630.0
sig_y_m = np.sqrt(3.0) * tau0_m
s_init = np.diag([120.0, -80.0, -40.0])
edot_sub = np.array([[2.0e-4, 0.8e-4, 0.0], [0.8e-4, -1.2e-4, 0.0], [0.0, 0.0, -0.8e-4]])

# 1. Sub-yield elastic increment (dt = 0.01 s): exact elastic return s_{n+1} == s_trial
s_el, eq_tr_el, eq_el = perzyna_radial_return_3d(s_init, edot_sub, g_m, tau0_m, mu_p=7.5, dt=0.01)
assert eq_el == eq_tr_el < sig_y_m and np.allclose(s_el, s_init + 2.0 * g_m * 0.01 * edot_sub, rtol=1e-15)

# 2. Overstress relaxation from fixed trial state toward von Mises cylinder as dt / tau_vp = G*dt/mu_p -> inf
edot_over = 1500.0 * edot_sub
eq_rates = [
    perzyna_radial_return_3d(s_init, edot_over, g_m, tau0_m, mu_p=mup_v, dt=0.01)[2]
    for mup_v in (1.0e4, 1.0e3, 1.0e2, 1.0e-2)
]
print(f"Von Mises yield cylinder sigma_y = {sig_y_m:.2f} Pa | Perzyna sigma_eq as dt/tau_vp -> inf: {[round(v, 2) for v in eq_rates]} Pa")
assert eq_rates[0] > eq_rates[1] > eq_rates[2] > eq_rates[3] >= sig_y_m
assert np.isclose(eq_rates[-1], sig_y_m, rtol=2e-5)
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We simulate 3-layer sequential `B-bar` EVP filament deposition, plot the 3-layer deformed cross-section and yielded-versus-unyielded von Mises plastification map ($\tau_{II} > \tau_0$ vs $\tau_{II} \le \tau_0$) during 3rd-layer nozzle squeezing (reproducing Spangenberg et al., 2021, Figs. 4–5), decompose physical vertical nozzle reaction stress into hydrostatic $P$ and deviatoric $E_{zz}$ components (Fig. 6), and evaluate immediate core–shell composite yield strength across five synthetic admixture-modified mortar prototypes (`SYNTHETIC_CORESHELL_MORTARS`, Tier 2) alongside Haghighat et al. (2027)'s printable limestone-filler paste benchmarks (`HAGHIGHAT_2027_PRINTABLE_PASTES`, Tier 3).
"""),
        code_cell(r"""snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, nx_l=18, nz_l=5, n_weld=13)
s1, s2, s3 = snaps[0], snaps[1], snaps[2]

y_l1 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 1])) * 100.0
y_l2 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 2])) * 100.0
y_l3 = float(np.mean(s3.yielded_squeeze[s3.elem_layer_id == 3])) * 100.0
print(f"Layer 1 width evolution: L1={s1.layer_widths_mm[0]:.2f} -> L2={s2.layer_widths_mm[0]:.2f} -> L3={s3.layer_widths_mm[0]:.2f} mm")
print(f"3rd-layer squeeze yielded fractions: Layer 1 = {y_l1:.1f}%, Layer 2 = {y_l2:.1f}%, Layer 3 = {y_l3:.1f}%")
print(f"Nozzle vertical reaction load (Layers 1..3): {[round(s.nozzle_total_load_pa, 1) for s in snaps]} Pa (tau_0 = 630 Pa)")
assert y_l1 < 10.0 and y_l2 > 20.0 and y_l3 > 50.0
assert all(s.nozzle_total_load_pa > 630.0 for s in snaps)

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): 3-layer deformed cross-section & von Mises plastification map during Layer 3 squeeze
ax = axes[0]
c_sq = s3.coords_squeeze * 1e3
for eid, el in enumerate(s3.elems):
    poly_r = c_sq[el]
    poly_l = poly_r.copy()
    poly_l[:, 0] *= -1.0
    col = erc.PALETTE["vermilion"] if s3.yielded_squeeze[eid] else erc.PALETTE["sky"]
    alp = 0.78 if s3.yielded_squeeze[eid] else 0.45
    ax.fill(poly_r[:, 0], poly_r[:, 1], color=col, alpha=alp, edgecolor="white", lw=0.25)
    ax.fill(poly_l[:, 0], poly_l[:, 1], color=col, alpha=alp, edgecolor="white", lw=0.25)
ax.plot(s3.outer_contour_mm[:, 0], s3.outer_contour_mm[:, 1], "k-", lw=1.4, label="Relaxed 3-layer contour")
ax.fill([], [], color=erc.PALETTE["vermilion"], alpha=0.78, label="Yielded ($\\tau_{II} > \\tau_0$)")
ax.fill([], [], color=erc.PALETTE["sky"], alpha=0.45, label="Unyielded ($\\tau_{II} \\leq \\tau_0$)")
ax.set_aspect("equal")
ax.set_xlim(-25.5, 25.5)
ax.set_ylim(0.0, 51.0)
ax.set_xlabel("Transverse coordinate $Y$ [mm]")
ax.set_ylim(0.0, 54.5)
ax.set_ylabel("Vertical height $Z$ [mm]")
ax.set_title("3-Layer EVP Plastification Map")
ax.legend(loc="upper center", fontsize=6.8)
erc.panel_label(ax, "(a)")

# Panel (b): Nozzle-outlet stress components P, E_zz, and total reaction load across Layers 1-3
ax = axes[1]
layers_idx = np.array([1, 2, 3])
p_vals = [s.nozzle_pressure_pa for s in snaps]
e_vals = [s.nozzle_ezz_pa for s in snaps]
t_vals = [s.nozzle_total_load_pa for s in snaps]
w_bar = 0.25
ax.bar(layers_idx - w_bar, p_vals, width=w_bar, color=erc.PALETTE["blue"], label="Hydrostatic $P$")
ax.bar(layers_idx, e_vals, width=w_bar, color=erc.PALETTE["green"], label="Deviatoric $E_{zz}$")
ax.bar(layers_idx + w_bar, t_vals, width=w_bar, color=erc.PALETTE["navy"], label="Total reaction $P + E_{zz}$")
ax.axhline(630.0, color=erc.PALETTE["vermilion"], ls="--", lw=1.5, label="Yield stress $\\tau_0 = 630$ Pa")
ax.set_xticks(layers_idx)
ax.set_xticklabels(["Layer 1", "Layer 2", "Layer 3"])
ax.set_ylim(0.0, 1.32 * max(t_vals))
ax.set_ylabel("Nozzle outlet vertical stress [Pa]")
ax.set_title("Nozzle Extrusion Squeeze Load")
ax.legend(loc="upper right", ncol=2, fontsize=6.8)
erc.panel_label(ax, "(b)")

# Panel (c): Tier 2 synthetic core-shell pumping-memory composite yield stress vs extrusion rate
ax = axes[2]
q_ml_grid = np.linspace(4.0, 120.0, 24)
cols_p = [erc.PALETTE["navy"], erc.PALETTE["orange"], erc.PALETTE["vermilion"], erc.PALETTE["blue"], erc.PALETTE["green"]]
for paste, col in zip(erc.SYNTHETIC_CORESHELL_MORTARS, cols_p):
    tau_c_t5 = [
        float(
            erc.coreshell_pumping_memory_yield_stress(
                float(paste["tau_s_pa"]),
                float(paste["tau_d_pa"]),
                float(paste["mu_p_pa_s"]),
                20.0,
                2.0,
                0.0125,
                0.0008,
                float(qml) * 1e-6,
                float(paste["a_thix_pa_s"]),
                rest_time_s=5.0,
            )["tau_composite_pa"]
        )
        for qml in q_ml_grid
    ]
    ax.plot(q_ml_grid, tau_c_t5, "-", color=col, lw=1.9, label=str(paste["id"]))
ax.axhline(450.0, color="black", ls=":", lw=1.2, label="3-layer buildability floor")
ax.set_ylim(100.0, 1980.0)
ax.set_xlabel("Printhead flow rate $Q$ [mL/s]")
ax.set_ylabel("Deposited yield strength $\\tau_{\\mathrm{comp}}(t=5\\,\\mathrm{s})$ [Pa]")
ax.set_title("Core-Shell Pumping-Memory Strength")
ax.legend(loc="upper right", ncol=2, fontsize=6.7)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 17
- **Panel (a) (Updated-Lagrangian `B-bar` von Mises plastification map):** Maps yielded ($\tau_{II} > \tau_0$, vermilion) versus unyielded ($\tau_{II} \le \tau_0$, sky blue) elements during Layer-3 nozzle squeezing alongside the relaxed 3-layer outer groove contour, showing that squeezing Layer 3 (`70%` yielded) selectively re-yields the upper crown of Layer 2 (`43%` yielded) while Layer 1 at the base remains almost completely elastic (`2.2%` yielded).
- **Panel (b) (Physical vertical nozzle reaction decomposition):** Total vertical nozzle squeeze reaction $P + E_{zz} \approx 1.78\text{–}1.98\,\text{kPa}$ (decomposed into centroid hydrostatic pressure $P \approx 1.12\text{–}1.29\,\text{kPa}$ and deviatoric normal resistance $E_{zz} \approx 610\text{–}620\,\text{Pa}$) exceeds $\tau_0 = 630\,\text{Pa}$ consistent with Chapter 10's squeeze-flow amplification ($R / h = 1.0$), explaining why active extrusion pressure rather than single-layer self-weight $\rho g h \approx 258\,\text{Pa}$ drives Layer-2 re-yielding.
- **Panel (c) (Tier 2 synthetic core–shell synthesis of Chapters 02 & 12):** Increasing flow rate $Q$ raises pressure gradient $G$, eroding the unyielded static plug core ($\xi_{\text{plug}}^2 \downarrow$) and lowering post-deposition yield strength; `SP+NC-Hybrid` combines low pumping viscosity ($\mu_p = 8.5\,\text{Pa}\cdot\text{s}$) with high static/thixotropic recovery ($\tau_s = 1150\,\text{Pa}, A_{\text{thix}} = 5.4\,\text{Pa/s}$), paralleling the dispersion-versus-packing balance documented experimentally in manufactured-filler pastes by Haghighat et al. (2027).

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why is pressing the nozzle down to $h = 0.5 D$ beneficial for hardened interlayer tensile bond strength (Chapter 19), yet risky for fresh geometric stability?
>
> *Answer:* Squeezing $h / D = 0.5$ widens the flat welded interlayer contact shelf and forces intimate mechanical interlocking ($P + E_{zz} > \tau_0$), eliminating cold-joint voids; however, excessive squeeze load re-yields underlying layers and widens the wall base.

> **Self-Check Question 2:** What happens to filament geometry if gantry speed $V$ is increased to $2.5 U$ at fixed layer height $h = 0.5 D$?
>
> *Answer:* By `filament_speed_ratio_diagnostics`, $W_{\text{eq}}/D = \frac{\pi}{4 (h/D)}(U/V) = \frac{\pi}{2}\times 0.4 = 0.628 < 0.72$, placing the bead in tensile necking / discontinuous tearing under-extrusion.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Advanced]` (Exact `B-bar` Cross-Sectional Area Conservation per Layer):** Verify from `simulate_multilayer_3dcp` that the relaxed 1-layer, 2-layer, and 3-layer mesh areas match $N_L \times \frac{\pi D^2}{4}\frac{U}{V}$ within `3.5%` thanks to `B-bar` volumetric incompressibility ($K / G = 8$).
2. **Exercise 2 `[Warm-Up]` (Extrusion-to-Print Speed Window $[U_{\min}/V, U_{\max}/V]$):** Sweep $U / V \in [0.30, 1.80]$ in `filament_speed_ratio_diagnostics` ($D = 25\,\text{mm}, h = 12.5\,\text{mm}$) and determine the exact speed-ratio interval yielding `"continuous stable bead"`.
3. **Exercise 3 `[Core]` (Rest-Time Crossover Where Sheared Shell Catches Static Core):** From `coreshell_pumping_memory_yield_stress`, prove analytically that $\tau_{\text{shell}}(t^*) = \tau_s$ occurs at $t^* = (\tau_s - \tau_d) / A_{\text{thix}}$, and verify numerically that for $t \ge t^*$ `tau_composite_pa` becomes completely independent of pumping flow rate $Q$.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 17 · Worked Solutions — Multi-Layer EVP Deposition & Core–Shell Printability

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 17.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

By global mass conservation during steady deposition at extrusion speed $U$ and gantry translation speed $V$, each printed layer contributes cross-sectional area $A_1 = \frac{\pi D^2}{4}\frac{U}{V}$. In Updated-Lagrangian `B-bar Q1` EVP mechanics with $K / G = 8$, evaluating volumetric dilatation solely at element centroids prevents shear-induced volumetric locking while constraining plastic squeeze deformation to remain nearly isochoric, so the shoelace polygon area of the relaxed $N_L$-layer outer contour closely tracks $N_L A_1$.
"""),
        code_cell(r"""prm = erc.MortarEVPParams()
snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, params=prm, nx_l=16, nz_l=5, n_weld=12)
for k, sn in enumerate(snaps, start=1):
    poly = sn.outer_contour_mm * 1e-3
    area_poly = 0.5 * abs(float(np.sum(poly[:-1, 0] * poly[1:, 1] - poly[1:, 0] * poly[:-1, 1])))
    area_exact = k * prm.strand_area_m2
    rel_err = abs(area_poly - area_exact) / area_exact
    print(f"Ex 1 Layer {k}: poly area = {area_poly * 1e6:.1f} mm^2 vs exact = {area_exact * 1e6:.1f} mm^2 (rel err = {rel_err:.4f})")
    assert rel_err < 0.035
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

Equating volumetric nozzle discharge $\frac{\pi D^2}{4}U$ to rectangular equivalent bead flux $W_{\text{eq}} h V$ gives dimensionless bead width $W_{\text{eq}} / D = \frac{\pi}{4(h/D)}(U/V)$. At $h / D = 0.5$, the kinematic printability window $0.72 \le W_{\text{eq}}/D \le 1.65$ maps analytically to speed ratios $U / V \in [0.72\times 2/\pi, 1.65\times 2/\pi] = [0.458, 1.050]$, separating tensile tearing below `0.46` from lateral over-extrusion coiling above `1.05`.
"""),
        code_cell(r"""uv_grid = np.linspace(0.30, 1.80, 151)
stable_uv = [
    float(uv)
    for uv in uv_grid
    if erc.filament_speed_ratio_diagnostics(float(uv) * 0.03, 0.03, 0.025, 0.0125)["regime"] == "continuous stable bead"
]
print(f"Ex 2 continuous stable bead U/V window: [{min(stable_uv):.2f}, {max(stable_uv):.2f}]")
assert 0.44 < min(stable_uv) < 0.48 and 1.03 < max(stable_uv) < 1.07
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

In the coaxial core–shell pumping-memory law $\tau_{\text{comp}}(t; Q) = f_{\text{core}}(Q)\max(\tau_s, \tau_{\text{shell}}(t)) + (1 - f_{\text{core}}(Q))\tau_{\text{shell}}(t)$ with $\tau_{\text{shell}}(t) = \tau_d + A_{\text{thix}} t$, pumping discharge $Q$ enters solely through the unyielded core area fraction $f_{\text{core}}(Q) = \xi_{\text{plug}}(Q)^2$. Once rest time exceeds the thixotropic healing crossover $t^* = (\tau_s - \tau_d)/A_{\text{thix}}$, $\tau_{\text{shell}}(t) \ge \tau_s$ so $\max(\tau_s, \tau_{\text{shell}}(t)) = \tau_{\text{shell}}(t)$ and the $f_{\text{core}}(Q)$ weights sum identically to $\tau_{\text{comp}}(t; Q) \equiv \tau_d + A_{\text{thix}} t$ independent of $Q$.
"""),
        code_cell(r"""ts, td, ath = 1150.0, 280.0, 5.4
t_star = (ts - td) / ath
c_low = erc.coreshell_pumping_memory_yield_stress(ts, td, 8.5, 20.0, 2.0, 0.0125, 0.0008, 10e-6, ath, t_star + 2.0)
c_high = erc.coreshell_pumping_memory_yield_stress(ts, td, 8.5, 20.0, 2.0, 0.0125, 0.0008, 150e-6, ath, t_star + 2.0)
print(
    f"Ex 3 at t = {t_star + 2.0:.1f}s > t* = {t_star:.1f}s: "
    f"tau_comp(low Q) = {c_low['tau_composite_pa']:.2f} == tau_comp(high Q) = {c_high['tau_composite_pa']:.2f} Pa"
)
assert np.isclose(float(c_low["tau_composite_pa"]), float(c_high["tau_composite_pa"]), rtol=1e-14)
"""),
    ]
    return decorate_chapter_and_solution("ch17_multilayer_evp_and_coreshell_printability", "sol17-multilayer-evp-3dcp", ch_cells, sol_cells)


# ============================================================================
# Chapter 18 + Solution 18
# ============================================================================

def build_ch18() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 18 · Curing Kinetics, Off-Earth Regolith Printing, and Wall Stability (Buckling vs Collapse)

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part IV, §18.1–18.4)<br>
**Prerequisites:** Chapters 00, 02, and 17<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
A freshly 3D-printed concrete wall can collapse in **two completely different ways**, easily pictured on your desk:
1. **Stacking soft butter blocks (`plastic yield collapse`):** Each block is wide and squat, so nothing tips sideways — instead, once the stack gets heavy enough ($\rho g H > \sqrt{3}\tau_0$), the bottom block squashes outward like an over-loaded slump cone.
2. **Standing a thin flexible plastic ruler upright (`self-weight elastic buckling`):** Nothing at the base of the ruler crushes or yields, yet above a critical height the ruler suddenly bows sideways and topples under its own weight because its bending stiffness $E I \propto E w^3$ is too slender.

Now take that 3D printer to the **Moon** ($g_{\text{Moon}} = 1.62\,\text{m/s}^2 \approx g_{\text{Earth}}/6$): lower gravity helps butter-block crushing by a full factor of **$6\times$** ($H_{\text{plastic}} \propto g^{-1}$), yet it only helps ruler-like buckling by **$6^{1/3} \approx 1.82\times$** ($H_{\text{buckle}} \propto g^{-1/3}$) — which is why tall lunar habitat walls switch unexpectedly from crushing-limited on Earth to **buckling-limited on the Moon**.

### Competing Stability & Planetary Curing Regimes
Structural failure during 3D printing of tall concrete or planetary-regolith walls occurs through **two competing instabilities** (Suiker, 2018; Roussel, 2018; Wolfs, Bos & Salet, 2018) across terrestrial and extraterrestrial gravities (Mollah, Šeta & Spangenberg, 2026, *Acta Astronautica* 244, 524–538):
1. **Plastic Yield Collapse (Material Failure):** Bottom-layer gravitational shear stress $\rho g H / \sqrt{3}$ exceeds age-hardened yield strength $\tau_B(t) = \tau_0 + \alpha_{\text{cure}} t$, causing barrel slumping ($D_B > 20\%$).
2. **Self-Weight Elastic Wall Buckling (Geometric Instability):** Slender walls ($H / w \gg 1$) lose lateral bending stability when compressive overburden $N(z) = \rho g w (H - z)$ overcomes age-graded flexural rigidity $E(z) I$.

In this chapter we implement a $C^1$ Hermite cubic beam FEM generalized eigenvalue solver $\mathbf{K}_{\text{bend}}(H)\,\boldsymbol{\phi} = \lambda_{\text{cr}}\,\mathbf{K}_{\text{geom}}(H)\,\boldsymbol{\phi}$ verified against Greenhill (1881)'s exact Bessel-zero critical height $H_{\text{cr}} = (7.8373474\,E I / (\rho g A))^{1/3}$, map the Suiker buckling-versus-collapse phase boundary, and simulate lunar (`1.62 m/s^2`), Martian (`3.71 m/s^2`), and terrestrial (`9.81 m/s^2`) regolith printing with curing kinetics.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate the competing scaling laws of self-weight elastic buckling ($H_{\text{buckle}} \propto (E w^2 / (\rho g))^{1/3}$) versus plastic collapse ($H_{\text{plastic}} \propto \tau_0 / (\rho g)$) across planetary gravities $g$.
- **Algorithmic:** Assemble 4-DOF $C^1$ Hermite bending and variable-overburden geometric stiffness matrices in pure NumPy/SciPy to solve the generalized buckling eigenproblem, and couple age-dependent yield hardening $\tau_B(T_c) = \tau_0 + \alpha T_c$ into `B-bar` bi-viscous Stokes printing.
- **Verification:** Verify $O(N_e^{-4})$ superconvergence of the Hermite buckling solver to Greenhill's exact Bessel $J_{-1/3}$ constant `7.8373474` (`< 1e-6` at 16 elements, Tier 1), and reproduce Mollah et al. (2026) LMS-1 geopolymer and lunar JSC-1A gravity/curing benchmarks (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Suiker / Greenhill Self-Weight Elastic Buckling Eigenvalue Problem
For a vertical printed wall of thickness $w$ ($I = w^3/12, A = w$ per unit wall length) and current height $H$ built at vertical rise speed $\dot{H}$, material at elevation $z \in [0, H]$ has age $t_{\text{age}}(z) = (H - z)/\dot{H}$, Young's modulus $E(z) = E_0 + \dot{E}\,t_{\text{age}}(z)$, and axial overburden force $N(z) = \rho g w (H - z)$. Second variation of total potential energy yields

$$\delta^2\Pi = \frac{1}{2}\int_0^H E(z) I \left(u''(z)\right)^2 dz - \frac{\lambda}{2}\int_0^H N(z)\left(u'(z)\right)^2 dz = 0, \qquad u(0) = u'(0) = 0.$$

When $\dot{E} = 0$ ($E(z) \equiv E_0$), Airy / Bessel $J_{-1/3}$ transformation gives Greenhill's exact critical height $H_{\text{cr}} = \left(\frac{7.8373474\,E_0 w^2}{12\rho g}\right)^{1/3}$, scaling with gravity as $g^{-1/3}$ — far weaker than plastic yield collapse $H_{\text{plastic}} = \frac{\sqrt{3}\tau_0}{\rho g - \sqrt{3}A_{\text{thix}}/\dot{H}} \propto g^{-1}$ at $\dot{E} = A_{\text{thix}} = 0$. Consequently, **reduced lunar gravity ($g_{\text{Moon}} \approx g_{\text{Earth}}/6$) expands plastic collapse height $6\times$ while expanding elastic buckling height only $6^{1/3} \approx 1.82\times$, shifting tall lunar prints toward slender buckling governance**.

### 2.2 Bi-Viscous Curing Regolith Rheology
Following Mollah et al. (2026, Eqs. 3–6), age-hardening lunar regolith slurry obeys $\tau_B(T_c) = \tau_0 + \alpha T_c$ and apparent viscosity $\mu_{\text{app}}(\dot{\gamma}, T_c) = \eta_p + \tau_B(T_c)/\max(\dot{\gamma}, \dot{\gamma}_c)$, quantified via bottom-layer lateral spreading $D_B(t) = [W_B(t) - W_{B,1}]/W_{B,1} \times 100\%$.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $H_{\text{buckle}}, H_{\text{plastic}}$ | Critical self-weight elastic buckling and plastic collapse heights | $\text{m}$ |
| $E_0, \dot{E}$ | Initial green Young's modulus and linear modulus curing rate | $\text{Pa}, \text{Pa}\cdot\text{s}^{-1}$ |
| $\alpha, T_c$ | Yield-stress curing rate and layer age since extrusion | $\text{Pa}\cdot\text{s}^{-1}, \text{s}$ |
| $D_B$ | Percentage lateral widening of bottom layer relative to Layer 1 | $\%$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

#### Advanced Deep Dive — 4-DOF $C^1$ Cubic Hermite Bending & Variable-Overburden Geometric Stiffness FEM
*(Note for Track A beginners: you may skim the Hermite shape-function matrices $\mathbf{B}_1, \mathbf{B}_2$ below on first reading and focus on Figure 18a–c comparing $H_{\text{buckle}}$ vs $H_{\text{plastic}}$ across Earth and Lunar gravities.)*

Using 4-DOF $C^1$ cubic Hermite beam elements ($[u_e, \theta_e, u_{e+1}, \theta_{e+1}]$ on local coordinate $s = (z - z_e)/\ell_e \in [0, 1]$) enforces exact continuity of lateral deflection $u(z)$ and slope $\theta(z) = u'(z)$ across inter-element joints. Assembling element bending stiffness $\mathbf{K}_b^{(e)} = \int_0^1 E I\,\mathbf{B}_2(s)^\top\mathbf{B}_2(s)\,\ell_e\,ds$ and variable-overburden geometric stiffness $\mathbf{K}_g^{(e)} = \int_0^1 \rho g A (H - z(s))\,\mathbf{B}_1(s)^\top\mathbf{B}_1(s)\,\ell_e\,ds$ via 3-point Gauss–Legendre quadrature integrates the cubic-polynomial overburden product $N(z)(u'(z))^2$ exactly, yielding $O(N_e^{-4})$ superconvergence to Greenhill's Bessel eigenvalue `7.8373474`.

> **Numerical Watch-Outs:** Because $N(z) = \rho g w (H - z)$ and $E(z) = E_0 + \dot{E}(H - z)/\dot{H}$ depend on trial height $H$ both through the integration domain $[0, H]$ and through layer age $(H - z)/\dot{H}$, $H_{\text{buckle}}$ cannot be obtained by a single fixed-height eigenvalue scaling when $\dot{E} > 0$; `solve_suiker_wall_stability` solves the nonlinear scalar root equation $\lambda_{\text{cr}}(H) = 1$ via `brentq`.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""
from scipy.linalg import eigh

def hermite_self_weight_eigenvalue_from_scratch(n_elem: int) -> float:
    '''Assemble dimensionless C^1 Hermite K_b and self-weight K_g (EI=1, rho*g*A=1, H=1).'''
    le = 1.0 / n_elem
    xi_q = 0.5 * (np.array([-np.sqrt(0.6), 0.0, np.sqrt(0.6)]) + 1.0)
    w_q = 0.5 * np.array([5.0 / 9.0, 8.0 / 9.0, 5.0 / 9.0])
    b1 = np.column_stack([(-6.0 * xi_q + 6.0 * xi_q**2) / le, 1.0 - 4.0 * xi_q + 3.0 * xi_q**2,
                          (6.0 * xi_q - 6.0 * xi_q**2) / le, -2.0 * xi_q + 3.0 * xi_q**2])
    b2 = np.column_stack([(-6.0 + 12.0 * xi_q) / (le**2), (-4.0 + 6.0 * xi_q) / le,
                          (6.0 - 12.0 * xi_q) / (le**2), (-2.0 + 6.0 * xi_q) / le])
    n_dof = 2 * (n_elem + 1)
    k_b, k_g = np.zeros((n_dof, n_dof)), np.zeros((n_dof, n_dof))
    for elem_idx in range(n_elem):
        z_q = (elem_idx + xi_q) * le
        idx = slice(2 * elem_idx, 2 * elem_idx + 4)
        for q in range(3):
            k_b[idx, idx] += (w_q[q] * le) * np.outer(b2[q], b2[q])
            k_g[idx, idx] += (w_q[q] * le) * (1.0 - z_q[q]) * np.outer(b1[q], b1[q])
    return float(eigh(k_b[2:, 2:], k_g[2:, 2:], eigvals_only=True, subset_by_index=[0, 0])[0])

lam_ne2 = hermite_self_weight_eigenvalue_from_scratch(2)
lam_ne8 = hermite_self_weight_eigenvalue_from_scratch(8)
print(f"Scratch Hermite eigenvalue: Ne=2 -> {lam_ne2:.6f}, Ne=8 -> {lam_ne8:.7f} vs exact Bessel = {erc.GREENHILL_SELF_WEIGHT_FACTOR:.7f}")
assert abs(lam_ne8 - erc.GREENHILL_SELF_WEIGHT_FACTOR) < 1.5e-4

# Tier 1 fourth-order convergence & exact match against solve_suiker_wall_stability
e0, w_w, rho_w, g_e = 2.4e5, 0.045, 2150.0, 9.81
h_gr_exact = erc.greenhill_uniform_wall_critical_height(e0, w_w, rho_w, g_e)
res_ne8 = erc.solve_suiker_wall_stability(w_w, rho_w, e0, tau0_pa=1e5, e_rate_pa_s=0.0, g_m_s2=g_e, n_elem=8)
h_from_scratch_ne8 = float(((lam_ne8 * e0 * (w_w**2) / 12.0) / (rho_w * g_e)) ** (1.0 / 3.0))
assert np.isclose(float(res_ne8["h_buckling_m"]), h_from_scratch_ne8, rtol=1e-11)

errs_ne = [
    abs(float(erc.solve_suiker_wall_stability(w_w, rho_w, e0, tau0_pa=1e5, e_rate_pa_s=0.0, g_m_s2=g_e, n_elem=ne)["h_buckling_m"]) - h_gr_exact) / h_gr_exact
    for ne in (2, 4, 8, 16)
]
order_hermite = float(np.log2(errs_ne[0] / errs_ne[1]))
print(f"Hermite buckling rel errors Ne=(2,4,8,16): {[f'{e:.2e}' for e in errs_ne]} | order = {order_hermite:.2f}")
assert errs_ne[-1] < 1e-6 and order_hermite > 3.5
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We map the Suiker (2018) critical wall height $H_{\text{crit}}$ and buckling-to-collapse transition across wall thickness $w$ on Earth versus the Moon, simulate 3-layer JSC-1A lunar regolith printing across all five celestial gravities (`Phobos`, `Moon`, `Mars`, `Earth`, `Ross 128b`), and verify curing stabilization ($\alpha \in \{0, 0.92, 4.59\}\,\text{Pa/s}$) for large-scale ($D = 50\,\text{mm}$) lunar construction (Mollah et al., 2026, Figs. 4, 7).
"""),
        code_cell(r"""# Panel (a): Suiker buckling vs plastic collapse regime map across wall width w (Earth vs Moon)
w_grid_mm = np.linspace(20.0, 100.0, 26)
e0_c, edot_c, t0_c, ath_c, v_up = 6.5e4, 60.0, 2600.0, 1.8, 0.0025
hb_earth, hp_earth, hb_moon, hp_moon = [], [], [], []
for wm in w_grid_mm:
    se = erc.solve_suiker_wall_stability(float(wm) * 1e-3, 2150.0, e0_c, t0_c, v_up, edot_c, ath_c, g_m_s2=9.81, n_elem=20)
    sm = erc.solve_suiker_wall_stability(float(wm) * 1e-3, 2150.0, e0_c, t0_c, v_up, edot_c, ath_c, g_m_s2=1.62, n_elem=20)
    hb_earth.append(float(se["h_buckling_m"]))
    hp_earth.append(float(se["h_plastic_m"]))
    hb_moon.append(float(sm["h_buckling_m"]))
    hp_moon.append(float(sm["h_plastic_m"]))

# Panel (b): 5-celestial-body gravity sweep on JSC-1A Case 4 (D = 15 mm, h = 7.5 mm)
case4 = erc.JSC1A_CASES[3]
db_planets = []
for b_name, g_val in erc.CELESTIAL_BODIES:
    rp = erc.simulate_regolith_printing(case4, nozzle_d_mm=15.0, layer_h_mm=7.5, n_layers=3, gravity=g_val, nx_l=12, nz_l=4, n_weld=9, label=b_name)
    db_planets.append(rp.deformation_db_pct[-1])
print("3-layer bottom deformation D_B [%] across Phobos..Ross128b:", [round(v, 2) for v in db_planets])
assert db_planets[0] < db_planets[1] < db_planets[2] < db_planets[3] <= db_planets[4]

# Panel (c): Large-scale Lunar curing stabilization (D = 50 mm, h = 25 mm, JSC-1A Case 3, alpha = 0, 0.92, 4.59 Pa/s)
case3 = erc.JSC1A_CASES[2]
curing_runs = {
    alp: erc.simulate_regolith_printing(
        case3, nozzle_d_mm=50.0, layer_h_mm=25.0, n_layers=3, print_speed_mm_s=20.0, extrude_speed_mm_s=20.0,
        gravity=1.62, curing_alpha_pa_s=alp, layer_length_factor=5.0, post_layer_wait_s=32.0, nx_l=12, nz_l=4, n_weld=9
    )
    for alp in (0.0, 0.92, 4.59)
}
assert curing_runs[4.59].deformation_db_pct[-1] < curing_runs[0.92].deformation_db_pct[-1] < curing_runs[0.0].deformation_db_pct[-1]

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

ax = axes[0]
ax.plot(w_grid_mm, hb_earth, "-", color=erc.PALETTE["navy"], lw=2.0, label="Earth $H_{\\mathrm{buckle}}$ ($9.81$ m/s$^2$)")
ax.plot(w_grid_mm, hp_earth, "--", color=erc.PALETTE["navy"], lw=1.6, label="Earth $H_{\\mathrm{plastic}}$")
ax.plot(w_grid_mm, hb_moon, "-", color=erc.PALETTE["vermilion"], lw=2.0, label="Moon $H_{\\mathrm{buckle}}$ ($1.62$ m/s$^2$)")
ax.plot(w_grid_mm, [min(v, 4.5) for v in hp_moon], "--", color=erc.PALETTE["vermilion"], lw=1.6, label="Moon $H_{\\mathrm{plastic}}$")
ax.set_ylim(0.0, 2.28)
ax.set_xlabel("Printed wall width $w$ [mm]")
ax.set_ylabel("Critical wall height $H_{\\mathrm{cr}}$ [m]")
ax.set_title("Suiker Buckling vs Plastic Collapse")
ax.legend(loc="center left", fontsize=7.0)
erc.panel_label(ax, "(a)")

ax = axes[1]
names_p = [b[0] for b in erc.CELESTIAL_BODIES]
ax.bar(names_p, db_planets, color=[erc.PALETTE["sky"], erc.PALETTE["blue"], erc.PALETTE["orange"], erc.PALETTE["navy"], erc.PALETTE["vermilion"]])
ax.axhline(20.0, color="black", ls=":", lw=1.3, label="20% slumping tolerance")
ax.set_ylabel("3-layer bottom spread $D_B$ [%]")
ax.set_title("Off-Earth Gravity Sweep (JSC-1A)")
ax.tick_params(axis="x", labelsize=8.0)
ax.legend(loc="upper left", fontsize=7.4)
erc.panel_label(ax, "(b)")

ax = axes[2]
for alp, col, lbl in zip((0.0, 0.92, 4.59), [erc.PALETTE["vermilion"], erc.PALETTE["orange"], erc.PALETTE["green"]], ["Uncured ($\\alpha=0$)", "Moderate ($\\alpha=0.92$ Pa/s)", "Fast curing ($\\alpha=4.59$ Pa/s)"]):
    cr = curing_runs[alp]
    ax.plot(cr.time_history_s, cr.db_history_pct, "-", color=col, lw=2.0, label=lbl)
ax.set_xlabel("Elapsed print & wait time $t$ [s]")
ax.set_ylabel("Bottom-layer deformation $D_B(t)$ [%]")
ax.set_title("Lunar $D=50$ mm Curing Kinetics")
ax.legend(loc="upper left", fontsize=7.3)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 18
- **Panel (a) (Suiker competing failure modes):** On Earth, slender walls ($w < 73\,\text{mm}$) fail by elastic self-weight buckling ($H_{\text{buckle}} < H_{\text{plastic}} \approx 0.23\,\text{m}$) whereas wider walls ($w > 73\,\text{mm}$) fail by bottom-layer plastic yielding; under Lunar gravity ($1.62\,\text{m/s}^2$), plastic yield capacity jumps nearly ninefold ($H_{\text{plastic}} \approx 2.01\,\text{m}$) so elastic buckling ($0.17\text{–}0.52\,\text{m}$) governs across the entire $20\text{–}100\,\text{mm}$ wall-width range.
- **Panel (b) (Planetary gravity scaling):** A soft regolith paste (`JSC-1A Case 4`, $\tau_0 = 36\,\text{Pa}$) that slumps excessively on Earth and Ross 128b prints cleanly inside the `20%` dimensional stability bound on Phobos, the Moon, and Mars.
- **Panel (c) (Wet-on-solidifying curing kinetics):** Scaling lunar nozzles up to architectural $D = 50\,\text{mm}$ ($P_H = 3\rho g_{\text{Moon}} h \approx 245\,\text{Pa} \gg \tau_0 = 26\,\text{Pa}$) collapses uncured slurry ($\alpha = 0$), whereas chemical/thermal curing at $\alpha = 4.59\,\text{Pa/s}$ arrests bottom-layer creep completely after Layer 2.

---

## 5. Conceptual Exploration & Self-Check Questions

### Interactive Browser Explorer — Suiker 3DCP Wall Buckling vs Plastic Collapse

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/wall_buckling_explorer.html
:width: 100%
:title: Interactive Suiker 3DCP Wall Buckling vs Plastic Collapse Explorer

Switch among Earth, Mars, and Moon gravities and vary wall thickness, green modulus, curing rate, and yield structuration ([open full-screen lab](https://ktwyw.github.io/engrheoconcrete/widgets/wall_buckling_explorer.html)).
:::

> **Self-Check Question 1:** Why does faster gantry travel speed (higher vertical rise rate $\dot{H}$) *reduce* buildable wall height when curing rate $\dot{E}, A_{\text{thix}} > 0$, yet have *zero* effect on critical height when $\dot{E} = A_{\text{thix}} = 0$?
>
> *Answer:* At height $H$, bottom-layer age is $t_{\text{base}} = H / \dot{H}$; doubling $\dot{H}$ halves available curing time before overburden $\rho g H$ arrives. When $\dot{E} = A_{\text{thix}} = 0$, material properties are time-invariant so $H_{\text{cr}}$ depends only on instantaneous geometry.

> **Self-Check Question 2:** What critical value of linear thixotropic build-up rate $A_{\text{thix,crit}}$ prevents plastic yield collapse at *any* wall height $H$ (leaving elastic buckling as the sole failure limit)?
>
> *Answer:* Setting $\tau_0 + (A_{\text{thix}} / \dot{H}) H > \rho g H / \sqrt{3}$ for all $H > 0$ gives $A_{\text{thix,crit}} = \rho g \dot{H} / \sqrt{3}$ (Roussel, 2018).

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Warm-Up]` (Gravity Scaling Exponent $g^{-1/3}$ of Uniform-Wall Self-Weight Buckling):** Evaluate `solve_suiker_wall_stability` ($\dot{E} = 0, \tau_0 = 10^6\,\text{Pa}$) across `CELESTIAL_BODIES` (`Moon`, `Mars`, `Earth`, `Ross 128b`), fit $\ln H_{\text{buckle}}$ against $\ln g$, and verify that the slope equals $-1/3$ within `1e-5`.
2. **Exercise 2 `[Advanced]` (LMS-1 Lunar Mare Geopolymer Earth Benchmark — Mollah et al., 2026 Table 4):** Run `simulate_regolith_printing` on `LMS1_GEOPOLYMER` ($D = 4.75\,\text{mm}, h = 4.5\,\text{mm}, V = 3.33\,\text{mm/s}, U = 5.15\,\text{mm/s}, g = 9.81\,\text{m/s}^2$) and verify that 3-layer height and cross-sectional area match `MOLLAH_2026_TABLE4_LMS1[3]` within `10%`.
3. **Exercise 3 `[Core]` (Critical Wall Width $w^*$ Separating Buckling from Plastic Collapse):** For uniform uncured mortar ($E_0 = 2.0\times 10^5\,\text{Pa}, \tau_0 = 800\,\text{Pa}, \rho = 2150\,\text{kg/m}^3, g = 9.81\,\text{m/s}^2$), derive the exact crossover thickness $w^* = \sqrt{\frac{12\cdot 3\sqrt{3}\,\tau_0^3}{7.8373474\,E_0 (\rho g)^2}}$ where $H_{\text{buckle}}(w^*) = H_{\text{plastic}}$ and confirm with `solve_suiker_wall_stability`.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 18 · Worked Solutions — Curing Kinetics, Off-Earth Printing & Wall Buckling

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 18.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

For a time-invariant vertical wall ($\dot{E} = 0$) of width $w$ and density $\rho$, nondimensionalizing the self-weight Euler–Bernoulli stability ODE $(E_0 I u'')'' + \rho g A ((H - z) u')' = 0$ on $\zeta = z / H \in [0, 1]$ shows that the critical parameter group $\rho g A H_{\text{buckle}}^3 / (E_0 I) = c_{\text{Gr}} = 7.8373474$ is an exact constant independent of $g$. Taking logarithms gives $\ln H_{\text{buckle}} = \text{const} - \frac{1}{3}\ln g$, which we verify across lunar, Martian, terrestrial, and super-Earth gravities via linear regression in log-log space.
"""),
        code_cell(r"""gs = np.array([b[1] for b in erc.CELESTIAL_BODIES[1:]])
hbs = np.array([
    float(erc.solve_suiker_wall_stability(0.04, 2100.0, 2e5, 1e6, e_rate_pa_s=0.0, g_m_s2=float(gv), n_elem=24)["h_buckling_m"])
    for gv in gs
])
slope_g = float(np.polyfit(np.log(gs), np.log(hbs), 1)[0])
print(f"Ex 1 log(H_buckle)/log(g) slope = {slope_g:.7f} vs exact -1/3 = {-1.0 / 3.0:.7f}")
assert abs(slope_g + 1.0 / 3.0) < 1e-5
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

At nozzle diameter $D = 4.75\,\text{mm}$ and extrusion-to-print speed ratio $U / V = 5.15 / 3.33 = 1.547$, each deposited `LMS-1` geopolymer filament carries nominal area $A_1 = \frac{\pi D^2}{4}\frac{U}{V} = 27.41\,\text{mm}^2$ (`82.2 mm^2` across 3 layers). Stiffened `B-bar` centroid dilatation penalty preserves cross-sectional incompressibility within `< 1%` drift while bi-viscous Bingham creeping flow ($\tau_0 = 329.5\,\text{Pa}, \eta_p = 73.5\,\text{Pa}\cdot\text{s}$) reproduces the 3-layer height and area measured by Mollah, Šeta, and Spangenberg (2026, Table 4).
"""),
        code_cell(r"""lms = erc.simulate_regolith_printing(
    erc.LMS1_GEOPOLYMER, nozzle_d_mm=4.75, layer_h_mm=4.5, n_layers=3,
    print_speed_mm_s=3.33, extrude_speed_mm_s=5.15, gravity=9.81, nx_l=12, nz_l=4, n_weld=9,
)
ref3 = erc.MOLLAH_2026_TABLE4_LMS1[3]
err_area = abs(lms.areas_mm2[-1] - ref3["exp_area"]) / ref3["exp_area"]
err_h = abs(lms.heights_mm[-1] - ref3["exp_h"]) / ref3["exp_h"]
print(f"Ex 2 LMS-1 Layer 3: area={lms.areas_mm2[-1]:.1f} mm^2 (exp {ref3['exp_area']}), H={lms.heights_mm[-1]:.2f} mm (exp {ref3['exp_h']})")
assert err_area < 0.10 and err_h < 0.10
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

Equating Greenhill's uniform-wall elastic buckling height $H_{\text{buckle}}(w) = [c_{\text{Gr}} E_0 w^2 / (12\rho g)]^{1/3}$ to the von Mises bottom-layer plastic collapse height $H_{\text{plastic}} = \sqrt{3}\tau_0 / (\rho g)$ (which is independent of wall width $w$) and cubing both sides yields $c_{\text{Gr}} E_0 (w^*)^2 / (12\rho g) = 3\sqrt{3}\tau_0^3 / (\rho g)^3$. Solving for $w^*$ gives $w^* = \sqrt{36\sqrt{3}\tau_0^3 / [c_{\text{Gr}} E_0 (\rho g)^2]}$, below which slender elastic buckling governs and above which plastic slumping governs.
"""),
        code_cell(r"""e0, t0, rho, g_e = 2.0e5, 800.0, 2150.0, 9.81
w_star = float(np.sqrt((12.0 * (np.sqrt(3.0) ** 3) * (t0**3)) / (erc.GREENHILL_SELF_WEIGHT_FACTOR * e0 * ((rho * g_e) ** 2))))
s_lo = erc.solve_suiker_wall_stability(0.92 * w_star, rho, e0, t0, e_rate_pa_s=0.0, a_thix_pa_s=0.0, g_m_s2=g_e, n_elem=28)
s_hi = erc.solve_suiker_wall_stability(1.08 * w_star, rho, e0, t0, e_rate_pa_s=0.0, a_thix_pa_s=0.0, g_m_s2=g_e, n_elem=28)
print(f"Ex 3 crossover w* = {w_star * 1e3:.2f} mm: 0.92*w* -> {s_lo['governing_mode']}, 1.08*w* -> {s_hi['governing_mode']}")
assert s_lo["governing_mode"] == "elastic_buckling" and s_hi["governing_mode"] == "plastic_collapse"
"""),
    ]
    return decorate_chapter_and_solution("ch18_curing_offearth_3dp_and_wall_buckling", "sol18-offearth-wall-buckling", ch_cells, sol_cells)


# ============================================================================
# Chapter 19 + Solution 19
# ============================================================================

def build_ch19() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 19 · Hardened Reinforced 3DCP Elements: Anisotropic Damage vs Cohesive-Frictional Interlayers

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part IV, §19.1–19.4)<br>
**Prerequisites:** Chapter 17, 2D plane-stress nonlinear FEM, crack-band fracture energy regularization<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Swing an axe into a block of seasoned oak firewood: chopping **across** the wood fibers takes enormous effort because tough fibers bridge the cut, whereas splitting **along** the wood grain pops the log open cleanly along a weak seam. Hardened 3D-printed concrete behaves like artificial wood grain: short polymer fibers align lengthwise inside each extruded bead (`f_tx = 2.45 MPa`, fracture energy `G_fx = 0.956 N/mm`), whereas zero fibers cross the horizontal seam between consecutive print layers (`f_ty = 1.25 MPa`, `G_fy = 0.063 N/mm` — **fifteen times more brittle**). Consequently, diagonal shear cracks in a printed concrete beam do not slice smoothly at $45^\circ$ like cast concrete; they **stair-step horizontally** along weak print interlayers unless steel reinforcement (`2Y10` rebar) and compressive arch clamping hold the seams shut.

### Continuum vs Discrete Interlayer Finite-Element Strategies
Even after hydration hardens a 3D-printed concrete member, its fresh-state layer-by-layer deposition history leaves permanent mechanical anisotropy: intralayer filament tensile strength ($f_{tx} = 2.45\,\text{MPa}, G_{fx} = 0.956\,\text{N/mm}$ in polypropylene-fiber 3DCP) is nearly **twice** the interlayer bond tensile strength ($f_{ty} = 1.25\,\text{MPa}$) and **fifteen times** tougher in Mode I fracture energy ($G_{fy} = 0.063\,\text{N/mm}$).

Following van den Heever, Bester, Kruger, and van Zijl (2022, *Additive Manufacturing* 50, 102569), we implement and compare two plane-stress nonlinear finite element strategies across notched and reinforced deep beams (`C1`, `C2`, `C3`):
1. **Anisotropic Rankine–Hill Continuum Model (`CM-2D`):** Homogenized orthotropic smeared-crack secant damage with crack-band fracture energy regularization and damage-based Poisson reduction.
2. **Discrete Interface Micro-Model (`IFM-2D`):** Isotropic intralayer filament strips connected by **zero-thickness 4-node cohesive-frictional Mohr–Coulomb line elements** ($c_c = 2.96\,\text{MPa}, \tan\phi = 0.75$) and embedded `2Y10` elastoplastic steel rebars.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Formulate the frame-invariant orthotropic Rankine–Hill equivalent tensile stress surface and coupled Mode I / Mode II Mohr–Coulomb cohesive-zone softening with unilateral compressive contact recovery.
- **Algorithmic:** Implement explicit $SO(2)$ Cauchy stress tensor transformation into rotated print-layer axes $(\mathbf{e}_1, \mathbf{e}_2)$, eliminate parasitic `Q1` bending shear locking via centroid selective-reduced shear integration, and assemble 2-point Gauss–Lobatto zero-thickness interlayer interface stiffnesses.
- **Verification:** Verify exact $SO(2)$ frame-rotation invariance (`< 1e-14`) and unilateral compression parity of the Rankine–Hill criterion (Tier 1), and benchmark `CM-2D` vs `IFM-2D` pushover capacities and continuous finite-element strain localization across deep beams `C1`, `C2`, and `C3` (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Frame-Invariant Orthotropic Rankine–Hill Equivalent Stress (`CM-2D`)
Given global plane stress $\boldsymbol{\sigma}$ and filament print orientation $\mathbf{e}_1 = (\cos\theta, \sin\theta)^\top, \mathbf{e}_2 = (-\sin\theta, \cos\theta)^\top$, transforming $\boldsymbol{\sigma}$ into material axes via $\boldsymbol{\sigma}' = \mathbf{Q}(\theta)\boldsymbol{\sigma}\mathbf{Q}(\theta)^\top$ where $\mathbf{Q}(\theta) = \begin{bmatrix}\cos\theta & \sin\theta \\ -\sin\theta & \cos\theta\end{bmatrix}$ yields local normal and interlayer shear stresses $(\sigma'_{11}, \sigma'_{22}, \sigma'_{12})$. Following van den Heever et al. (2022, Eq. 4), the unilateral orthotropic Rankine–Hill equivalent tensile stress reads

$$\sigma_{\text{eq},t}(\boldsymbol{\sigma}, \theta) = \sqrt{\langle\sigma'_{11}\rangle_+^2 + \left(\frac{f_{t1}}{f_{t2}}\langle\sigma'_{22}\rangle_+\right)^2 + \alpha_{\text{sh}}\frac{f_{t1}}{f_{t2}}\left(\sigma'_{12}\right)^2}, \qquad \langle x\rangle_+ = \max(0, x).$$

Crack initiation occurs when $\sigma_{\text{eq},t} > f_{t1}$, followed by exponential crack-band softening $d_t(\varepsilon_{\text{eq}}) = 1 - \frac{\varepsilon_0}{\varepsilon_{\text{eq}}}\exp\!\left(-\frac{\varepsilon_{\text{eq}} - \varepsilon_0}{\varepsilon_f}\right)$ with characteristic fracture strain $\varepsilon_f = G_{f,\text{eff}} / (h_b f_{t,\text{eff}})$ ensuring mesh-size objectivity.

### 2.2 Cohesive-Frictional Interlayer Interface Law (`IFM-2D`)
Across horizontal print interlayers with displacement jump $(\Delta u_s, \Delta u_n)$, Mode I opening traction $t_n = k_{nc}\langle\Delta u_n\rangle_+$ and Mode II shear traction $|t_s| = k_{sc}|\Delta u_s|$ interact through the elliptical initiation index

$$\Phi_{\text{int}}(\Delta u_n, \Delta u_s) = \sqrt{\left(\frac{k_{nc}\langle\Delta u_n\rangle_+}{f_{t,j}}\right)^2 + \left(\frac{k_{sc}|\Delta u_s|}{c_c + k_{nc}\langle-\Delta u_n\rangle_+\tan\phi}\right)^2} \le 1,$$

restoring full undamaged penalty normal stiffness $k_{nc}$ and Coulomb residual friction under interlayer compression ($\Delta u_n < 0$).

| Symbol | Physical Meaning | Value (`van den Heever 2022`) |
| :--- | :--- | :--- |
| $f_{tx}, f_{ty}$ | Intralayer vs interlayer uniaxial tensile strength | $2.45, 1.25\,\text{MPa}$ |
| $G_{fx}, G_{fy}$ | Intralayer (PP fiber) vs interlayer Mode I fracture energy | $0.956, 0.063\,\text{N/mm}$ |
| $c_c, \tan\phi, G_{fc}^{II}$ | Interlayer cohesion, friction coefficient, Mode II energy | $2.96\,\text{MPa}, 0.75, 0.296\,\text{N/mm}$ |
| $A_s, f_y, E_s$ | `2Y10` steel rebar area, yield strength, and modulus | $157.1\,\text{mm}^2, 500\,\text{MPa}, 200\,\text{GPa}$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

#### Advanced Deep Dive — $SO(2)$ Stress-Frame Objectivity, Damage Poisson Reduction & Gauss–Lobatto Cohesive Quadrature
*(Note for Track C structural FEM readers; Track A & B readers may skim the quadrature pairing details below and compare the `CM-2D` vs `IFM-2D` load-deflection and stair-stepped crack maps in Figure 19a–c.)*

Two numerical details are essential in plane-stress 3DCP pushover FEM:
1. **Material-frame $SO(2)$ stress rotation & damage-based Poisson reduction:** Rotating global stress via $\boldsymbol{\sigma}' = \mathbf{Q}(\theta)\boldsymbol{\sigma}\mathbf{Q}(\theta)^\top$ guarantees exact frame objectivity for inclined or curved print paths, while scaling $\nu_{\text{eff}} = \nu\sqrt{(1 - d_x)(1 - d_y)}$ (Table 3 of van den Heever et al., 2022) prevents an open vertical flexural crack ($d_x \to 1$) from inducing fictitious lateral Poisson tension $\sigma_{yy} \propto \nu\varepsilon_{xx}$.
2. **2-point Gauss–Lobatto interface quadrature:** Integrating zero-thickness 4-node line interfaces at their endpoints ($s = 0, 1$) diagonalizes nodal pairing and eliminates spurious oscillatory traction ripples ahead of delamination fronts.

> **Numerical Watch-Outs:** Always use exact secant axial stiffness $E_{\text{sec}} = \sigma_r / \varepsilon_r$ for embedded yielded rebars inside a global secant solver so nodal reaction sum $-\sum_{i\in\text{load}}(\mathbf{K}_{\text{sec}}\mathbf{u})_i$ equals internal virtual work identically.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def rankine_hill_so2_from_scratch(
    sig_global: np.ndarray, theta_rad: float, f_t1: float = 2.45, f_t2: float = 1.25, alpha_sh: float = 0.35
) -> float:
    '''Rotate 2x2 global stress into material axes (e_1, e_2) via SO(2) and evaluate Rankine-Hill stress.'''
    c_th, s_th = float(np.cos(theta_rad)), float(np.sin(theta_rad))
    q_mat = np.array([[c_th, s_th], [-s_th, c_th]], dtype=float)
    sig_prime = q_mat @ sig_global @ q_mat.T
    s11_pos = max(0.0, float(sig_prime[0, 0]))
    s22_pos = max(0.0, float(sig_prime[1, 1]))
    s12_loc = float(sig_prime[0, 1])
    ratio = f_t1 / f_t2
    return float(np.sqrt(s11_pos**2 + (ratio * s22_pos) ** 2 + alpha_sh * ratio * (s12_loc**2)))

# Tier 1 exact SO(2) frame-rotation invariance across oblique interlayer angles theta in [0, pi/2]
sig_mat_ref = np.array([[2.10, -0.65], [-0.65, 0.85]], dtype=float)
eq_ref = rankine_hill_so2_from_scratch(sig_mat_ref, theta_rad=0.0)
angles_test = np.linspace(0.0, 0.5 * np.pi, 7)
max_frame_err = 0.0
for th in angles_test:
    rot_to_global = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    sig_g = rot_to_global @ sig_mat_ref @ rot_to_global.T
    eq_scratch = rankine_hill_so2_from_scratch(sig_g, theta_rad=float(th))
    eq_pkg = float(erc.rankine_hill_equivalent_tensile_stress(sig_g[0, 0], sig_g[1, 1], sig_g[0, 1], layer_angle_rad=float(th)))
    assert np.isclose(eq_scratch, eq_pkg, rtol=1e-15, atol=1e-15)
    max_frame_err = max(max_frame_err, abs(eq_pkg - eq_ref))

print(f"Rankine-Hill SO(2) frame-invariance max error across [0, pi/2] = {max_frame_err:.2e} MPa")
assert max_frame_err < 1e-14
assert erc.rankine_hill_equivalent_tensile_stress(-25.0, -15.0, 0.0) == 0.0
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We run displacement-controlled nonlinear pushover simulations (`CM-2D` and `IFM-2D`) across all three experimental 3DCP deep-beam configurations of van den Heever et al. (2022, Table 1):
- **`C1`:** Notched 4-point bending without steel rebar (PP microfibers only, experimental peak `45.3 kN`, DIANA FEA `46.2–53.0 kN`),
- **`C2`:** Notched 4-point bending dually reinforced with `2Y10` rebar (experimental peak `164.0 kN`, DIANA FEA `178.0–186.0 kN`),
- **`C3`:** Unnotched eccentric 3-point bending with `2Y10` rebar (diagonal shear-delamination failure, experimental peak `124.0 kN`, DIANA FEA `138.0 kN`).
"""),
        code_cell(r"""from matplotlib.collections import PolyCollection

results_cm = {code: erc.solve_beam_fem(code, strategy="CM-2D") for code in ("C1", "C2", "C3")}
results_ifm = {code: erc.solve_beam_fem(code, strategy="IFM-2D") for code in ("C1", "C2", "C3")}

for code in ("C1", "C2", "C3"):
    exp_p = erc.BEAM_CONFIGS[code].exp_peak_kn
    cm_p = results_cm[code].peak_load_kn
    ifm_p = results_ifm[code].peak_load_kn
    print(f"Beam {code}: Exp = {exp_p:5.1f} kN | CM-2D = {cm_p:5.1f} kN | IFM-2D = {ifm_p:5.1f} kN")
    assert abs(ifm_p - exp_p) / exp_p < 0.18 and abs(cm_p - exp_p) / exp_p < 0.18
assert results_ifm["C1"].peak_load_kn <= results_cm["C1"].peak_load_kn

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Singly reinforced notched beam C1 (flexural fiber-bridged softening)
ax = axes[0]
c1_max = max(results_cm["C1"].peak_load_kn, results_ifm["C1"].peak_load_kn)
ax.plot(results_cm["C1"].disp_mm, results_cm["C1"].load_kn, "--", color=erc.PALETTE["blue"], lw=1.9, label=f"CM-2D ({results_cm['C1'].peak_load_kn:.1f} kN)")
ax.plot(results_ifm["C1"].disp_mm, results_ifm["C1"].load_kn, "-", color=erc.PALETTE["navy"], lw=2.1, label=f"IFM-2D ({results_ifm['C1'].peak_load_kn:.1f} kN)")
ax.axhline(45.3, color=erc.PALETTE["vermilion"], ls=":", lw=1.6, label="Exp. C1 peak (45.3 kN)")
ax.set_ylim(0.0, 1.34 * c1_max)
ax.set_xlabel("Mid-span deflection $\\delta$ [mm]")
ax.set_ylabel("Total applied load $P$ [kN]")
ax.set_title("Beam C1: Notched Fiber-Only 4PB")
ax.legend(loc="upper right", fontsize=7.2)
erc.panel_label(ax, "(a)")

# Panel (b): Dually reinforced beams C2 (4PB) & C3 (eccentric 3PB) load-deflection curves
ax = axes[1]
ax.plot(results_ifm["C2"].disp_mm, results_ifm["C2"].load_kn, "-", color=erc.PALETTE["navy"], lw=2.1, label=f"C2 IFM-2D ({results_ifm['C2'].peak_load_kn:.0f} kN)")
ax.plot(results_cm["C2"].disp_mm, results_cm["C2"].load_kn, "--", color=erc.PALETTE["sky"], lw=1.7, label=f"C2 CM-2D ({results_cm['C2'].peak_load_kn:.0f} kN)")
ax.axhline(164.0, color=erc.PALETTE["navy"], ls=":", lw=1.2, label="C2 Exp. peak (164 kN)")
ax.plot(results_ifm["C3"].disp_mm, results_ifm["C3"].load_kn, "-", color=erc.PALETTE["vermilion"], lw=2.1, label=f"C3 IFM-2D ({results_ifm['C3'].peak_load_kn:.0f} kN)")
ax.axhline(124.0, color=erc.PALETTE["vermilion"], ls=":", lw=1.2, label="C3 Exp. peak (124 kN)")
ax.set_ylim(0.0, 210.0)
ax.set_xlabel("LVDT vertical deflection $\\delta$ [mm]")
ax.set_ylabel("Total applied load $P$ [kN]")
ax.set_title("Beams C2 & C3: Reinforced (+2Y10)")
ax.legend(loc="lower right", fontsize=6.9)
erc.panel_label(ax, "(b)")

# Panel (c): Continuous finite-element principal tensile strain map in eccentric 3PB beam C3 (IFM-2D)
ax = axes[2]
r_c3 = results_ifm["C3"]
strain_milli = np.clip(r_c3.elem_max_prin_strain * 1e3, 0.0, 12.0)
polys_mm = [r_c3.coords[el] for el in r_c3.elems]
pc = PolyCollection(polys_mm, array=strain_milli, cmap="inferno", clim=(0.0, 12.0), edgecolors="face", linewidths=0.2)
ax.add_collection(pc)
ax.plot([0.0, 910.0, 910.0, 0.0, 0.0], [0.0, 0.0, 260.0, 260.0, 0.0], "k-", lw=0.7)
ax.plot([0.0, 910.0], [30.0, 30.0], "-", color=erc.PALETTE["sky"], lw=2.0, label="2Y10 rebar ($y=30$ mm)")
ax.plot([35.0, 875.0], [4.0, 4.0], "^", color=erc.PALETTE["green"], ms=5.2, label="Supports & eccentric load ($x=537$ mm)")
ax.plot([537.0], [256.0], "v", color=erc.PALETTE["green"], ms=5.5)
fig.colorbar(pc, ax=ax, fraction=0.046, pad=0.03, label="$\\varepsilon_1$ [$\\times 10^{-3}$]")
ax.set_xlim(0.0, 910.0)
ax.set_ylim(0.0, 314.0)
ax.set_xlabel("Beam longitudinal coordinate $x$ [mm]")
ax.set_ylabel("Beam height $y$ [mm]")
ax.set_title("Beam C3: Shear-Interlayer Localization")
ax.legend(loc="upper left", fontsize=6.8)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 19
- **Panel (a) (Unreinforced notched beam `C1`):** Captures linear-elastic ascent to notch-tip cracking followed by ductile polypropylene-fiber post-peak softening (`51.3 kN` for discrete `IFM-2D` $\le$ `51.7 kN` for continuum `CM-2D`, sitting cleanly inside the `45.3 kN` experimental to `53.0 kN` DIANA FEA reference envelope of van den Heever et al., 2022).
- **Panel (b) (Dually reinforced beams `C2` & `C3`):** Embedding `2Y10` rebars along interlayer 3 raises capacity nearly fourfold in `C2` (`191–193 kN` simulated vs `164 kN` experimental and `178–186 kN` DIANA FEA, exhibiting a ductile rebar yielding plateau) and reproduces the stiffer, lower-ductility diagonal shear-compression failure of eccentric beam `C3` (`130 kN` vs `124 kN` experimental and `138 kN` DIANA FEA).
- **Panel (c) (Continuous `IFM-2D` mesh principal tensile strain map):** Renders elementwise maximum principal tensile strain $\varepsilon_1$ across the full `910 x 260 mm` layered finite-element mesh, showing strain localization beneath the eccentric load point ($x = 537\,\text{mm}$) and along the short right shear span ($x \in [537, 875]\,\text{mm}$) stepping horizontally along weak print interlayers near rebar elevation $y = 30\,\text{mm}$.

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** When is homogenized `CM-2D` sufficient for structural design of 3DCP members, and when is discrete `IFM-2D` indispensable?
>
> *Answer:* `CM-2D` accurately and economically predicts global stiffness and flexural capacity when cracks run perpendicular to filaments (`C1` and `C2` flexural zones), whereas `IFM-2D` is needed when diagonal shear or dowel splitting deflects along individual horizontal interlayers (`C3` and cold-joint delamination).

> **Self-Check Question 2:** How does the Rankine shear-coupling parameter $\alpha_{\text{sh}} = f_{tx} f_{ty} / \tau_u^2$ control diagonal shear capacity in `CM-2D`?
>
> *Answer:* Increasing $\alpha_{\text{sh}}$ lowers pure-shear strength $\tau_u = \sqrt{f_{tx} f_{ty} / \alpha_{\text{sh}}}$, accelerating web shear damage in deep shear spans.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Core]` ($90^\circ$ Axis Swap Symmetry of `rankine_hill_equivalent_tensile_stress`):** Verify that evaluating `rankine_hill_equivalent_tensile_stress(s_xx, s_yy, t_xy, f_t1=a, f_t2=b, layer_angle_rad=pi/2)` equals `(a / b) * rankine_hill_equivalent_tensile_stress(s_xx, s_yy, t_xy, f_t1=b, f_t2=a, layer_angle_rad=0.0)` identically across arbitrary biaxial-shear stress states.
2. **Exercise 2 `[Advanced]` (Interlayer Bond & Friction Degradation Sensitivity on Eccentric Beam `C3`):** Run `solve_beam_fem("C3", strategy="IFM-2D")` with severely cold-joint degraded interlayer bond and friction (`f_tj = 0.45 MPa, c_c = 0.95 MPa, tan_phi = 0.35`) and verify that peak shear capacity decreases relative to well-bonded printing while `2Y10` dowel + compressive-arch clamping prevents catastrophic brittle collapse.
3. **Exercise 3 `[Warm-Up]` (Rebar Yield Confirmation Between `C1` and `C2`):** Confirm programmatically from `BeamFEMResult.rebar_yielded` that `2Y10` steel reinforcement reaches plastic yielding (`f_y = 500 MPa`) in `C2`, accounting for its flat post-kink load plateau.
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 19 · Worked Solutions — Hardened Reinforced 3DCP Elements & Interlayers

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 19.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

Rotating the filament print axis by $\theta = \pi/2$ maps material coordinates $(\sigma'_{11}, \sigma'_{22}, \sigma'_{12})\big|_{\theta=\pi/2} = (\sigma_{yy}, \sigma_{xx}, -\tau_{xy})$. Substituting these components into $\sigma_{\text{eq},t} = \sqrt{\langle\sigma'_{11}\rangle_+^2 + [(a/b)\langle\sigma'_{22}\rangle_+]^2 + \alpha_{\text{sh}}(a/b)(\sigma'_{12})^2}$ and factoring out $a / b$ yields $(a/b)\sqrt{\langle\sigma_{xx}\rangle_+^2 + [(b/a)\langle\sigma_{yy}\rangle_+]^2 + \alpha_{\text{sh}}(b/a)\tau_{xy}^2}$, proving the exact $90^\circ$ orthotropic axis-interchange scaling identity.
"""),
        code_cell(r"""a, b = 2.6, 1.3
for sxx, syy, txy in ((1.8, 0.9, 0.4), (0.5, 2.2, -0.7), (1.1, 1.1, 0.9)):
    v_rot = erc.rankine_hill_equivalent_tensile_stress(sxx, syy, txy, f_t1=a, f_t2=b, alpha_shear=0.4, layer_angle_rad=0.5 * np.pi)
    v_swp = (a / b) * erc.rankine_hill_equivalent_tensile_stress(sxx, syy, txy, f_t1=b, f_t2=a, alpha_shear=0.4, layer_angle_rad=0.0)
    assert np.isclose(v_rot, v_swp, rtol=1e-14)
print("Ex 1 verified: exact pi/2 orthotropic axis-swap identity (< 1e-14).")
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

In eccentric 3-point bending of `Beam C3` (short right shear span $a = 338\,\text{mm}$ vs depth $H = 260\,\text{mm}$, $a/H = 1.30$), horizontal shear flow along print interlayers competes with direct compressive strut action from $(537, 260)\,\text{mm}$ to $(875, 0)\,\text{mm}$ tied by the `2Y10` bottom reinforcement. Degrading interlayer tensile bond $f_{t,j}$, cohesion $c_c$, and friction $\tan\phi$ triggers earlier horizontal interlayer sliding and lowers peak shear capacity, while compressive-strut clamping ($k_{nc}\langle-\Delta u_n\rangle_+\tan\phi$) and rebar tension preserve substantial tied-arch load resistance.
"""),
        code_cell(r"""res_good = erc.solve_beam_fem("C3", strategy="IFM-2D")
weak_ifm = erc.InterfaceIFM2DParams(f_tj=0.45, c_c=0.95, tan_phi=0.35, g_fj_i=0.02, g_fc_ii=0.08)
res_cold = erc.solve_beam_fem("C3", strategy="IFM-2D", ifm_params=weak_ifm)
print(f"Ex 2 Beam C3 capacity: well-bonded = {res_good.peak_load_kn:.1f} kN -> cold-joint = {res_cold.peak_load_kn:.1f} kN")
assert res_cold.peak_load_kn < 0.985 * res_good.peak_load_kn and res_cold.peak_load_kn > 80.0
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

In `Beam C2` (`2Y10` steel area $A_s = 157.08\,\text{mm}^2$ at $y = 30\,\text{mm}$, effective depth $d = 230\,\text{mm}$, shear span $a = 280\,\text{mm}$), plastic rebar yielding at $f_y = 500\,\text{MPa}$ develops tensile force $T_y = A_s f_y = 78.54\,\text{kN}$. Moment equilibrium $M_y \approx T_y z_{\text{lever}} = (P/2) a$ with internal lever arm $z_{\text{lever}} \approx 0.9 d \approx 207\,\text{mm}$ predicts flexural yield onset near $P \approx 2 T_y z_{\text{lever}} / a \approx 116\,\text{kN}$, followed by strain hardening ($E_{\text{sh}} = 8.07\,\text{GPa}$) and fiber bridging up to the ductile plateau peak, whereas unreinforced `Beam C1` has `rebar_yielded == False`.
"""),
        code_cell(r"""res_c1 = erc.solve_beam_fem("C1", strategy="IFM-2D")
res_c2 = erc.solve_beam_fem("C2", strategy="IFM-2D")
print(f"Ex 3 rebar_yielded: C1 = {res_c1.rebar_yielded}, C2 = {res_c2.rebar_yielded} (C2 peak = {res_c2.peak_load_kn:.1f} kN)")
assert res_c1.rebar_yielded is False and res_c2.rebar_yielded is True
"""),
    ]
    return decorate_chapter_and_solution("ch19_reinforced_3dcp_beams_and_interlayers", "sol19-reinforced-3dcp-beams", ch_cells, sol_cells)


# ============================================================================
# Chapter 20 + Solution 20
# ============================================================================

def build_ch20() -> tuple[list[dict], list[dict]]:
    ch_cells = [
        md_cell(r"""
# Chapter 20 · Form-Found Post-Tensioned 3DPC Trusses and Lower-Bound Finite-Element Limit Analysis (FELA)

**Companion Book:** *Computational Rheology and Processing of Concrete* (Part IV, §20.1–20.4)<br>
**Prerequisites:** Chapters 18 and 19, reciprocal graphic statics, convex plasticity & linear programming<br>
**Estimated Study Time:** 75 minutes

---

## 1. Context, Motivation & Learning Objectives

### Physical Picture First — Everyday Intuition
Concrete loves compression (`40–60 MPa`) and hates tension (`1.2–2.5 MPa`). If you 3D-print a solid rectangular concrete beam like a wooden plank, more than half the concrete in the bottom web merely adds dead weight waiting to crack. Instead, hang a flexible steel cable under the floor loads and prop it away from a flat 3D-printed top compression chord using inclined printed struts aimed exactly down the **bisector** of each cable bend (**Constant Force Truss**, `Minimass` beam): the cable pulls with the exact same tension $T$ from end to end without slipping over the joints, every printed concrete piece sits in pure compression, and concrete mass drops by `50%–70%`. And how do structural engineers **guarantee** a printed concrete joint with weak layer seams will not crush under the anchor plate? **Lower-Bound Finite-Element Limit Analysis (`FELA`)** uses linear programming to find an internal stress map in exact equilibrium everywhere without exceeding strength anywhere — certifying a mathematical safe floor on the collapse load.

### Structural Form-Finding & Convex Plastic Limit Analysis
3D concrete printing unlocks its highest structural and environmental value when geometry is **form-found** so unreinforced printed concrete carries pure compression while external unbonded post-tensioning tendons carry pure tension — eliminating conventional steel formwork and cutting embodied concrete mass by `50%–70%`. Coward and Sørensen (2023, *Structures* 58, 105624) realized this paradigm at `5.8 m` span in the **Minimass Constant Force Truss (`CFT`)** beam, while Andersen (2022) and Larsen et al. (2026) established **Finite-Element Limit Analysis (`FELA`)** for ultimate plastic collapse design of layered 3DCP joints and bearing blocks.

In this final capstone chapter we implement both structural optimization and limit-state engines from first principles using solely NumPy and SciPy: (1) algebraic Maxwell reciprocal graphic statics + Eurocode 2 second-order chord buckling capacity for `Minimass Beams 1–3`, and (2) a **mathematically rigorous Sloan (1988) discontinuous-stress 2D Lower-Bound `FELA` solver** via `scipy.optimize.linprog` (`HiGHS`) verified against Prandtl (1920)'s exact plastic collapse factor $N_c = 2 + \pi$ and quantifying weak 3DCP interlayer bearing reduction.

### Learning Objectives
By the end of this notebook, you will be able to:
- **Conceptual & Mathematical:** Prove why bisecting tendon kink angles $\phi_i = \frac{1}{2}(\theta_{i-1} + \theta_i)$ enforces strictly constant cable tension $T$ and zero bending moment at every truss joint, and state the Lower-Bound Theorem of classical plasticity.
- **Algorithmic:** Construct sequential CFT node coordinates and verify vector nodal force equilibrium $\sum_{j\in\mathcal{N}(i)} F_{ij}\mathbf{e}_{ij} + \mathbf{P}_i = \mathbf{0}$ in pure NumPy, iterate Eurocode 2 Condition-3 second-order top-chord eccentricity, and solve dimensionless sparse `HiGHS` dual linear programs enforcing exact elementwise $\nabla\cdot\boldsymbol{\sigma} = \mathbf{0}$ and inscribed polygonal Tresca + weak-interlayer yield caps.
- **Verification:** Verify machine-precision nodal force equilibrium (`< 1e-13`) and Prandtl lower-bound inequality $N_{c,\text{LB}} \le 2 + \pi$ (`~96.9%` tightness on `(5, 7, 7)`, Tier 1), alongside `Minimass Beams 1–3` experimental failure loads and failure-mode transitions (Tier 3).
"""),
        md_cell(r"""
## 2. Physical Principles & Step-by-Step Derivations

### 2.1 Constant Force Truss (`CFT`) Graphic Statics & Reciprocal Force Diagram
Given downward nodal loads $F_1, \dots, F_n$ at $0 < x_1 < \dots < x_n < L$ and reactions $R_A, R_B$, bay vertical shear is $V_k = R_A - \sum_{i=1}^k F_i$. Requiring every bottom tendon segment $k = 0\dots n$ to carry the **exact same tension $T > \max_k |V_k|$** fixes cable inclinations $\theta_k = \arcsin(V_k / T)$. For the printed web strut at node $B_i$ to carry pure axial compression $C_{\text{web},i}$ without friction or slip along the unbonded tendon saddle, the strut inclination must bisect adjacent cable angles:

$$\phi_i = \frac{\theta_{i-1} + \theta_i}{2}, \qquad C_{\text{web},i} = 2 T \sin\!\left(\frac{\theta_{i-1} - \theta_i}{2}\right), \qquad C_{\text{top},k} = T\cos\theta_k.$$

Intersecting cable ray $k-1$ from $(x_{B,i-1}, y_{B,i-1})$ at slope $-\tan\theta_{i-1}$ with web strut $i$ descending from $(x_i, 0)$ at angle $\phi_i$ from vertical yields the sequential bottom-joint coordinates

$$y_{B,i} = \frac{y_{B,i-1} - (x_i - x_{B,i-1})\tan\theta_{i-1}}{1 + \tan\phi_i\tan\theta_{i-1}}, \qquad x_{B,i} = x_i + y_{B,i}\tan\phi_i.$$

In Maxwell's reciprocal force diagram, all cable force rays $\mathbf{p}_k = (T\cos\theta_k, -T\sin\theta_k)$ lie on a **circle of radius $T$** centered at the pole $(0, 0)$.

### 2.2 Strict Statically Admissible 2D Lower-Bound `FELA`

#### Advanced Deep Dive — Sloan Discontinuous-Stress Triangulation & Inscribed Yield-Polygon Linear Programming
*(Note for Track C optimization & structural plasticity readers; Track A & B readers may skim the 9-DOF discontinuous stress LP construction below and focus on Figure 20a–c showing the form-found `Minimass` truss and how weak 3DCP interlayers lower certified bearing capacity $N_c$.)*

By the Lower-Bound Theorem of plasticity, any stress field $\boldsymbol{\sigma}(x, y)$ satisfying continuum equilibrium $\nabla\cdot\boldsymbol{\sigma} = \mathbf{0}$ inside every element, normal and shear traction continuity $[\![\boldsymbol{\sigma}\cdot\mathbf{n}]\!] = \mathbf{0}$ across all interior element edges, traction boundary conditions on $\partial\Omega_t$, and $f(\boldsymbol{\sigma}(x, y)) \le 0$ **everywhere** in $\Omega$ yields a collapse load multiplier guaranteed not to exceed the true limit load. Following Sloan (1988), assigning each triangle on a Union-Jack crossed-triangle mesh its own independent linear stress field ($9$ DOFs/triangle) allows tangential stress $\sigma_{tt}$ to jump discontinuously across Prandtl fan rays and at the punch lip $(B/2, 0)$ while enforcing exact edge traction continuity and an **inscribed** $P$-sided polygon ($r_{\text{in}} = c_u\cos(\pi/P)$) plus horizontal interlayer shear cap $|\tau_{xy}| \le \eta_{\text{int}} c_u$ at all triangle vertices.

| Symbol | Physical Meaning | SI Unit |
| :--- | :--- | :--- |
| $T, C_{\text{top},k}, C_{\text{web},i}$ | Constant tendon tension, top-chord and web compressions | $\text{kN}$ |
| $e_{\text{in}}, \Delta_{\text{camber}}, N_{Rd}(P)$ | Imperfection ($0$ or $L/300$), pre-camber, and EC2 2nd-order chord resistance | $\text{mm}, \text{kN}$ |
| $c_u, \eta_{\text{int}} = c_{\text{int}}/c_u$ | Bulk cohesive shear strength and 3DCP interlayer bond ratio | $\text{Pa}, -$ |
| $N_c = q_{\text{collapse}} / c_u$ | Dimensionless bearing capacity factor (Prandtl exact $2 + \pi \approx 5.1416$) | $-$ |
"""),
        md_cell(r"""
## 3. Inside the Algorithm

Below we construct a 4-panel Constant Force Truss directly in pure NumPy from sequential ray-bisector intersection and verify exact vector pin-joint force equilibrium $\sum_{j\in\mathcal{N}(i)} F_{ij}\mathbf{e}_{ij} + \mathbf{P}_i = \mathbf{0}$ at every top and bottom joint against `solve_cft_graphic_statics`. We also verify Sloan (1988)'s discontinuous-stress Lower-Bound `FELA` LP: because `solve_2d_lower_bound_fela_punch` formulates the dual HiGHS interior-point problem in dimensionless stress $\tilde{\boldsymbol{\sigma}} = \boldsymbol{\sigma} / c_u$, the certified bearing factor $N_c = q_{\text{ult}} / c_u$ is strictly invariant across arbitrary stress unit scales (`1 Pa` vs `1 MPa`).

> **Numerical Watch-Outs:** Never use a *circumscribed* yield polygon ($r_{\text{out}} = c_u$) in a Lower-Bound FELA program if strict lower-bound certification is claimed: vertices of a circumscribed polygon protrude outside the Tresca circle by $1/\cos(\pi/P)$, violating $f(\boldsymbol{\sigma}) \le 0$; multiplying the polygon RHS by $\cos(\pi/P)$ inscribes every facet strictly inside the true yield circle.
"""),
        code_cell(BOOTSTRAP_HEADER + r"""

def build_and_check_cft_from_scratch(
    span: float, x_loads: np.ndarray, loads: np.ndarray, tension_t: float
) -> tuple[np.ndarray, float]:
    '''Construct CFT nodes sequentially in pure NumPy and return (bottom_nodes, max_joint_residual).'''
    r_b = float(np.sum(loads * x_loads) / span)
    r_a = float(np.sum(loads) - r_b)
    shears = np.concatenate([[r_a], r_a - np.cumsum(loads)])
    thetas = np.arcsin(shears / tension_t)
    phis = 0.5 * (thetas[:-1] + thetas[1:])
    n_ld = len(x_loads)
    top_xy = np.column_stack([np.concatenate([[0.0], x_loads, [span]]), np.zeros(n_ld + 2)])
    bot_xy = np.zeros((n_ld, 2), dtype=float)
    xp, yp = 0.0, 0.0
    for idx in range(n_ld):
        yi = (yp - (x_loads[idx] - xp) * np.tan(thetas[idx])) / (1.0 + np.tan(phis[idx]) * np.tan(thetas[idx]))
        xi = x_loads[idx] + yi * np.tan(phis[idx])
        bot_xy[idx] = [xi, yi]
        xp, yp = xi, yi
    c_top = tension_t * np.cos(thetas)
    c_web = 2.0 * tension_t * np.sin(0.5 * (thetas[:-1] - thetas[1:]))
    cab_nodes = np.vstack([top_xy[0], bot_xy, top_xy[-1]])
    u_sup_l = (bot_xy[0] - top_xy[0]) / np.linalg.norm(bot_xy[0] - top_xy[0])
    u_sup_r = (bot_xy[-1] - top_xy[-1]) / np.linalg.norm(bot_xy[-1] - top_xy[-1])
    res_sup_l = np.array([-c_top[0], r_a]) + tension_t * u_sup_l
    res_sup_r = np.array([c_top[-1], r_b]) + tension_t * u_sup_r
    max_res = max(float(np.linalg.norm(res_sup_l)), float(np.linalg.norm(res_sup_r)))
    for idx in range(n_ld):
        u_prev = (cab_nodes[idx] - bot_xy[idx]) / np.linalg.norm(cab_nodes[idx] - bot_xy[idx])
        u_next = (cab_nodes[idx + 2] - bot_xy[idx]) / np.linalg.norm(cab_nodes[idx + 2] - bot_xy[idx])
        u_top = (top_xy[idx + 1] - bot_xy[idx]) / np.linalg.norm(top_xy[idx + 1] - bot_xy[idx])
        res_bot = tension_t * u_prev + tension_t * u_next - c_web[idx] * u_top
        res_top = np.array([c_top[idx] - c_top[idx + 1], -loads[idx]]) + c_web[idx] * u_top
        max_res = max(max_res, float(np.linalg.norm(res_bot)), float(np.linalg.norm(res_top)))
    return bot_xy, max_res

# 1. Tier 1 4-panel CFT from-scratch nodal equilibrium & exact match with solve_cft_graphic_statics
x_4p = np.array([1.0, 2.2, 3.6, 4.8])
f_4p = np.array([18.0, 30.0, 26.0, 16.0])
cft = erc.solve_cft_graphic_statics(span=5.8, x_loads=x_4p, loads=f_4p, target_depth=0.72)
bot_scratch, max_eq_res = build_and_check_cft_from_scratch(5.8, x_4p, f_4p, cft.cable_tension)
radii_force = np.hypot(cft.force_cable_rays[:, 0], cft.force_cable_rays[:, 1])
print(f"4-panel CFT max joint force residual = {max_eq_res:.2e} kN | closure = {cft.closure_error:.2e} m | T = {cft.cable_tension:.2f} kN")
assert np.allclose(bot_scratch, cft.bottom_nodes, atol=1e-13)
assert max_eq_res < 1e-13 and cft.closure_error < 1e-13 and np.std(radii_force) < 1e-13

# 2. Tier 1 rigorous Sloan Lower-Bound FELA vs exact Prandtl N_c = 2 + pi = 5.14159 (Pa <-> MPa invariant)
fela_pa = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0, interlayer_shear_ratio=1.0, nx_punch=5, nx_free=7, ny=7, n_yield_planes=24)
fela_mpa = erc.solve_2d_lower_bound_fela_punch(cohesion_cu=1.0e6, interlayer_shear_ratio=1.0, nx_punch=5, nx_free=7, ny=7, n_yield_planes=24)
nc_lb = float(fela_pa["nc_lower_bound"])
print(f"Tier 1 Lower-Bound FELA N_c = {nc_lb:.4f} <= Prandtl exact 2 + pi = {erc.PRANDTL_EXACT_NC:.4f} ({100.0 * nc_lb / erc.PRANDTL_EXACT_NC:.2f}% tightness)")
assert np.isclose(nc_lb, float(fela_mpa["nc_lower_bound"]), rtol=1e-14)
assert 4.97 < nc_lb <= erc.PRANDTL_EXACT_NC
"""),
        md_cell(r"""
## 4. Simulation, Visualization & Benchmark Verification

We plot the form-found `Minimass` Constant Force Truss geometry alongside an inset of its circular Maxwell reciprocal constant-force fan, evaluate Eurocode 2 three-stage second-order top-chord capacity versus web crushing across `Minimass Beams 1, 2, and 3` (Coward & Sørensen, 2023, Table 3 & Figs. 14–22), and sweep 2D Lower-Bound `FELA` bearing capacity across horizontal 3DCP interlayer shear bond ratios $\eta_{\text{int}} = c_{\text{int}} / c_u \in [0.20, 1.00]$.
"""),
        code_cell(r"""# Analyze all 3 experimental Minimass 3DPC beams (5.8 m span, 1, 2, and 4 tendons)
mm_analyses = [erc.analyze_minimass_beam(b) for b in erc.MINIMASS_BEAMS]
for an in mm_analyses:
    sp_b = an.spec
    print(
        f"{sp_b.name} ({sp_b.n_tendons} tendons): Exp={sp_b.exp_max_load_kn:5.1f} kN | "
        f"EC2 chord [e=L/300..0]=[{an.pred_failure_el300_kn:5.1f}, {an.pred_failure_e0_kn:5.1f}] kN | Web={sp_b.paper_pred_web_kn:5.1f} kN"
    )
# Beam 1 experimental peak (52.1 kN) sits cleanly inside [L/300, 0] EC2 chord buckling bracket [48.4, 67.2] kN;
# Beam 3 (4 tendons) pushes chord capacity [273.5, 334.2] kN above web splitting capacity (200 kN vs 223.7 kN exp)
assert mm_analyses[0].pred_failure_el300_kn < mm_analyses[0].spec.exp_max_load_kn < mm_analyses[0].pred_failure_e0_kn
assert mm_analyses[2].spec.paper_pred_web_kn < mm_analyses[2].pred_failure_el300_kn

# Sweep 3DCP interlayer shear bond ratio eta_int = c_int / c_u in 2D Lower-Bound FELA
eta_ratios = np.array([0.20, 0.35, 0.50, 0.65, 0.80, 1.00])
nc_layered = [
    float(erc.solve_2d_lower_bound_fela_punch(1.0, float(er), nx_punch=5, nx_free=7, ny=7, n_yield_planes=24)["nc_lower_bound"])
    for er in eta_ratios
]
assert np.all(np.diff(nc_layered) > 0.0)

fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.3))

# Panel (a): Form-found 6-load CFT geometry + Maxwell reciprocal constant-force fan inset
ax = axes[0]
x6 = np.linspace(0.75, 5.05, 6)
f6 = np.array([14.0, 22.0, 28.0, 28.0, 22.0, 14.0])
cft6 = erc.solve_cft_graphic_statics(5.80, x6, f6, target_depth=0.68)
ax.plot(cft6.top_nodes[:, 0], cft6.top_nodes[:, 1], "s-", color=erc.PALETTE["navy"], lw=2.4, ms=4.5, label="3DPC top chord (compression)")
cab_pts = np.vstack([cft6.top_nodes[0], cft6.bottom_nodes, cft6.top_nodes[-1]])
ax.plot(cab_pts[:, 0], cab_pts[:, 1], "o-", color=erc.PALETTE["vermilion"], lw=1.9, ms=4.2, label=f"Constant-T tendon ($T={cft6.cable_tension:.0f}$ kN)")
for i in range(len(x6)):
    lbl_w = "3DPC web struts (angle bisectors)" if i == 0 else None
    ax.plot([cft6.top_nodes[i + 1, 0], cft6.bottom_nodes[i, 0]], [0.0, cft6.bottom_nodes[i, 1]], "-", color=erc.PALETTE["blue"], lw=1.8, label=lbl_w)
ax.set_xlim(-0.25, 6.20)
ax.set_ylim(-1.58, 0.22)
ax.set_xlabel("Span coordinate $x$ [m]")
ax.set_ylabel("Elevation $y$ [m]")
ax.set_title("CFT Form & Reciprocal Force Fan")
ax.legend(loc="lower left", fontsize=6.8)
erc.panel_label(ax, "(a)")

ax_in = ax.inset_axes([0.66, 0.11, 0.31, 0.38])
th_arc = np.linspace(-0.55, 0.55, 80)
t_rad = cft6.cable_tension
ax_in.plot(t_rad * np.cos(th_arc), t_rad * np.sin(th_arc), "--", color=erc.PALETTE["gray"], lw=0.9)
for rx, ry in cft6.force_cable_rays:
    ax_in.plot([0.0, float(rx)], [0.0, float(ry)], "-", color=erc.PALETTE["vermilion"], lw=1.0)
ax_in.plot(cft6.force_cable_rays[:, 0], cft6.force_cable_rays[:, 1], "o-", color=erc.PALETTE["blue"], ms=2.4, lw=0.8)
ax_in.set_xlim(-12.0, 190.0)
ax_in.set_ylim(-85.0, 85.0)
ax_in.set_aspect("equal")
ax_in.set_title("Force fan [kN]", fontsize=6.2, pad=2.0)
ax_in.tick_params(labelsize=5.5)

# Panel (b): Minimass Beam 1 & Beam 3 EC2 3-stage second-order top-chord demand vs capacity
ax = axes[1]
b1, b3 = mm_analyses[0], mm_analyses[2]
ax.plot(b1.loads_kn, b1.chord_force_kn, "-", color=erc.PALETTE["vermilion"], lw=1.8, label="Beam 1 chord demand $C(P)$")
ax.plot(b1.loads_kn, b1.chord_cap_e0_kn, "--", color=erc.PALETTE["vermilion"], lw=1.4, label="Beam 1 $N_{Rd}$ ($e_{\\mathrm{in}}=0$)")
ax.plot(b1.loads_kn, b1.chord_cap_el300_kn, ":", color=erc.PALETTE["vermilion"], lw=1.6, label="Beam 1 $N_{Rd}$ ($e_{\\mathrm{in}}=L/300$)")
ax.axvline(b1.spec.exp_max_load_kn, color=erc.PALETTE["vermilion"], alpha=0.38, lw=2.8, label="Beam 1 exp. peak (52.1 kN)")
ax.plot(b3.loads_kn, b3.chord_force_kn, "-", color=erc.PALETTE["navy"], lw=1.8, label="Beam 3 chord demand $C(P)$")
ax.plot(b3.loads_kn, b3.chord_cap_el300_kn, ":", color=erc.PALETTE["navy"], lw=1.6, label="Beam 3 $N_{Rd}$ ($e_{\\mathrm{in}}=L/300$)")
ax.set_xlim(0.0, 360.0)
ax.set_ylim(0.0, 1780.0)
ax.set_xlabel("Applied 4-point load $P$ [kN]")
ax.set_ylabel("Top-chord axial force / resistance [kN]")
ax.set_title("Minimass EC2 2nd-Order Capacity")
ax.legend(loc="upper right", fontsize=6.5)
erc.panel_label(ax, "(b)")

# Panel (c): Tier 1 2D Lower-Bound FELA bearing factor N_c vs 3DCP interlayer bond ratio
ax = axes[2]
ax.axhline(erc.PRANDTL_EXACT_NC, color="black", ls="--", lw=1.5, label=f"Exact isotropic Prandtl $2+\\pi={erc.PRANDTL_EXACT_NC:.3f}$")
ax.plot(eta_ratios, nc_layered, "o-", color=erc.PALETTE["navy"], lw=2.1, ms=5.5, label="Sloan 2D Lower-Bound FELA")
ax.fill_between(eta_ratios, 0.0, nc_layered, color=erc.PALETTE["sky"], alpha=0.22, label="Certified safe lower-bound region")
ax.set_xlim(0.18, 1.03)
ax.set_ylim(3.8, 5.35)
ax.set_xlabel("3DCP interlayer shear bond ratio $c_{\\mathrm{int}} / c_u$ [-]")
ax.set_ylabel("Collapse bearing factor $N_c = q_{\\mathrm{ult}} / c_u$ [-]")
ax.set_title("Tier 1: Layered 3DCP Lower-Bound FELA")
ax.legend(loc="lower right", fontsize=7.2)
erc.panel_label(ax, "(c)")

fig.tight_layout()
plt.show()
"""),
        md_cell(r"""
### How to Read Figure 20
- **Panel (a) (Exact CFT form diagram & Maxwell reciprocal force fan inset):** Web struts fan radially inward to bisect tendon kink angles so every bottom tendon segment carries the exact same tension $T = 169\,\text{kN}$ — confirmed visually in the lower-right reciprocal inset where all seven tendon force rays terminate on a single circle of radius $169\,\text{kN}$ — while the horizontal 3D-printed top chord carries pure compression.
- **Panel (b) (Eurocode 2 3-stage second-order buckling):** As applied load $P$ overcomes pre-camber, downward mid-span deflection triggers Condition-3 second-order eccentricity drops in $N_{Rd}(P)$; `Beam 1` (`52.1 kN` experimental vertical bar) fails right inside the $[L/300, 0]$ imperfection bracket (`[48.4, 67.2] kN`), whereas `Beam 3` (`4` tendons of `140 mm^2`, enlarged `300x200 mm` chord) pushes top-chord buckling resistance to `[273.5, 334.2] kN` so web support splitting (`200 kN` predicted vs `223.7 kN` experimental) becomes governing.
- **Panel (c) (Rigorous Lower-Bound `FELA`):** At isotropic bond $c_{\text{int}}/c_u = 1.0$, our Sloan (1988) discontinuous-stress equilibrium LP certifies `96.9%` ($N_c = 4.981 \le 5.142$) of Prandtl's exact $2 + \pi$ plastic limit strictly from below; weak horizontal 3DCP interlayers ($c_{\text{int}}/c_u < 0.7$) truncate the Prandtl radial shear fan and reduce bearing capacity markedly (Andersen, 2022; Larsen et al., 2026).

---

## 5. Conceptual Exploration & Self-Check Questions

> **Self-Check Question 1:** Why does a half-space with completely frictionless horizontal interlayers ($\tau_{xy} \equiv 0$, $c_{\text{int}} \to 0$) still achieve an exact collapse bearing factor $N_c = 4.0$ (twice the unconfined column strength $2.0$)?
>
> *Answer:* Setting $\tau_{xy} \equiv 0$ in $\nabla\cdot\boldsymbol{\sigma} = \mathbf{0}$ forces $\sigma_{xx} = f(y)$ and $\sigma_{yy} = g(x)$. Outside the punch ($|x| > B/2$), $\sigma_{yy} = 0$ permits passive horizontal compression $\sigma_{xx} = -2 c_u$; continuity of normal traction $\sigma_{xx}$ across the vertical punch-edge planes $x = \pm B/2$ transmits $\sigma_{xx} = -2 c_u$ beneath the punch, where Tresca $|\sigma_{xx} - \sigma_{yy}|/2 \le c_u$ then sustains $-\sigma_{yy} = 4 c_u$ ($N_c = 4$), rising to $2 + \pi \approx 5.1416$ once full interlayer shear $c_{\text{int}} = c_u$ activates the Prandtl radial fan.

> **Self-Check Question 2:** Why was upward pre-camber ($\Delta_{\text{camber}} = 11\text{–}25\,\text{mm}$) built into the `Minimass` beams prior to loading?
>
> *Answer:* Pre-camber delays the onset of downward mid-span eccentricity relative to the support-to-support compression line of action, keeping the top chord inside Eurocode 2's high-capacity first-order Condition 1 throughout service loads.

---

## 6. Exercises ("Implement It Yourself")

1. **Exercise 1 `[Core]` (Monotonic Mesh & Polygon Refinement of Lower-Bound `FELA` Toward Prandtl $2 + \pi$):** Run `solve_2d_lower_bound_fela_punch(1.0, 1.0)` across three progressively refined discretizations `(nx_punch, nx_free, ny, n_yield_planes)` $\in \{(2, 3, 3, 12), (3, 5, 5, 18), (5, 7, 7, 24)\}$ and verify monotonic upward convergence $N_{c,1} < N_{c,2} < N_{c,3} \le 2 + \pi$.
2. **Exercise 2 `[Advanced]` (Asymptotic Zero-Interlayer-Shear Half-Space Limit $N_c \to 4.0$):** Evaluate `solve_2d_lower_bound_fela_punch` at ultra-weak horizontal interlayer shear ratio `interlayer_shear_ratio = 0.01` (`n_yield_planes = 32`) and verify the passive-confinement analytical plateau $N_c \to 4.0$ (`3.94 < N_c < 4.08`).
3. **Exercise 3 `[Warm-Up]` (Tendon Count & Stiffness Scaling Across `Minimass Beams 1–3`):** Verify from `analyze_minimass_beam` across `MINIMASS_BEAMS` that virtual-work elastic bending stiffness $K = P / \delta$ (`stiffness_kn_per_mm`) increases superlinearly from `Beam 1` (`1` tendon) to `Beam 3` (`4` tendons).
"""),
    ]

    sol_cells = [
        md_cell(r"""
# Chapter 20 · Worked Solutions — Form-Found 3DPC Trusses & Lower-Bound FELA

Worked analytical derivations and self-verifying computational solutions for Exercises 1–3 of Chapter 20.
"""),
        code_cell(SOL_BOOTSTRAP_HEADER),
        md_cell(r"""
### Exercise 1 — Mathematical Strategy & Derivation

In Sloan (1988)'s discontinuous-stress Lower-Bound FELA formulation, every feasible stress field $\boldsymbol{\sigma}_h$ on mesh $\mathcal{T}_h$ with inscribed $P$-sided yield polygon ($r_{\text{in}} = c_u\cos(\pi/P) < c_u$) is strictly statically and plastically admissible inside the continuum Tresca cylinder. Simultaneously refining the crossed-triangle grid and increasing $P$ expands the discrete statically admissible subspace while pushing $\cos(\pi/P) \uparrow 1$, driving $N_{c,\text{LB}}$ monotonically upward toward Prandtl (1920)'s exact collapse factor $2 + \pi \approx 5.1416$ without ever crossing above it.
"""),
        code_cell(r"""ncs = []
for nxp, nxf, nyc, npoly in ((2, 3, 3, 12), (3, 5, 5, 18), (5, 7, 7, 24)):
    r = erc.solve_2d_lower_bound_fela_punch(1.0, 1.0, nx_punch=nxp, nx_free=nxf, ny=nyc, n_yield_planes=npoly)
    ncs.append(float(r["nc_lower_bound"]))
print("Ex 1 Lower-Bound FELA N_c refinement:", [round(v, 4) for v in ncs], f"<= {erc.PRANDTL_EXACT_NC:.4f}")
assert np.all(np.diff(ncs) > 0.0) and ncs[-1] <= erc.PRANDTL_EXACT_NC
"""),
        md_cell(r"""
### Exercise 2 — Mathematical Strategy & Derivation

When horizontal print interlayers have vanishing shear capacity ($|\tau_{xy}| \le \eta_{\text{int}} c_u$ with $\eta_{\text{int}} \to 0^+$), equilibrium $\partial_x\sigma_{xx} + \partial_y\tau_{xy} = 0$ and $\partial_x\tau_{xy} + \partial_y\sigma_{yy} = 0$ decouples into $\sigma_{xx} \approx f(y)$ and $\sigma_{yy} \approx g(x)$. Unloaded flanks ($|x| > B/2, \sigma_{yy} = 0$) sustain passive lateral compression $\sigma_{xx} = -2 c_u$, which transmits across $x = \pm B/2$ into the punch column where Tresca $|\sigma_{xx} - \sigma_{yy}| \le 2 c_u$ yields $-\sigma_{yy} = 4 c_u$ ($N_c \to 4.0$).
"""),
        code_cell(r"""nc_zero_sh = float(
    erc.solve_2d_lower_bound_fela_punch(1.0, 0.01, nx_punch=4, nx_free=6, ny=6, n_yield_planes=32)["nc_lower_bound"]
)
print(f"Ex 2 ultra-weak interlayer (c_int/c_u = 0.01) N_c = {nc_zero_sh:.4f} vs exact frictionless-sheet limit 4.0000")
assert 3.94 < nc_zero_sh < 4.08
"""),
        md_cell(r"""
### Exercise 3 — Mathematical Strategy & Derivation

By the principle of virtual work for an externally post-tensioned Constant Force Truss, elastic mid-span compliance $\delta / P = \sum_m (N_m^{(1)}\bar{N}_m L_m)/(E_m A_m)$ is dominated by elongation of the high-strength steel tendon ($L_{\text{tendon}} / (n_{\text{tendons}} A_p E_p)$ with $A_p = 140\,\text{mm}^2$ per strand) in series with concrete top-chord shortening. Increasing $n_{\text{tendons}}$ from `1` (`Beam 1`) to `2` (`Beam 2`) to `4` (`Beam 3`) while simultaneously deepening the truss ($520 \to 580\,\text{mm}$, lowering $N_m^{(1)} \propto a / z_0$) and enlarging the concrete chord ($200\times 120 \to 300\times 200\,\text{mm}^2$) raises $K = P / \delta$ more than fourfold (`0.589 -> 1.174 -> 2.467 kN/mm`).
"""),
        code_cell(r"""stiffs = np.array([erc.analyze_minimass_beam(b).stiffness_kn_per_mm for b in erc.MINIMASS_BEAMS])
print("Ex 3 Minimass stiffnesses [kN/mm] (Beams 1..3):", [round(float(s), 3) for s in stiffs])
assert np.all(np.diff(stiffs) > 0.0) and stiffs[2] > 4.0 * stiffs[0]
"""),
    ]
    return decorate_chapter_and_solution("ch20_minimass_graphic_statics_and_convex_fela", "sol20-minimass-fela", ch_cells, sol_cells)


CHAPTER_SPECS = [
    ("ch16_viscoelastic_extrudate_swell", "ch16_extrudate_swell.png", build_ch16),
    ("ch17_multilayer_evp_and_coreshell_printability", "ch17_multilayer_evp_3dcp.png", build_ch17),
    ("ch18_curing_offearth_3dp_and_wall_buckling", "ch18_offearth_and_wall_buckling.png", build_ch18),
    ("ch19_reinforced_3dcp_beams_and_interlayers", "ch19_reinforced_3dcp_beams.png", build_ch19),
    ("ch20_minimass_graphic_statics_and_convex_fela", "ch20_minimass_and_fela.png", build_ch20),
]


def main() -> None:
    for stem, fig_name, builder in CHAPTER_SPECS:
        ch_cells, sol_cells = builder()
        execute_and_write_notebook(ch_cells, NOTEBOOKS_DIR / f"{stem}.ipynb", fig_export_name=fig_name)
        execute_and_write_notebook(sol_cells, solution_path_for_stem(stem), fig_export_name=None)


if __name__ == "__main__":
    main()
