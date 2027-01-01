# Computational Rheology and Mechanics of Concrete

**Flowability Tests, Pipeline Pumping, and 3D Printing — A Learning-by-Computing Open Textbook**

**Author:** Yanwei Wang, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [GitHub @ktwyw](https://github.com/ktwyw) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

---

![Concrete rheology in motion: axisymmetric viscoplastic slump-flow spreading and yield arrest alongside two-fluid DN125 pipeline concrete pumping velocity profiles](images/slump_and_pumping.gif)

*Concrete rheology in motion (Parts II & III): (a) an Abrams slump-flow patty spreads under gravity via the conservative 1D axisymmetric viscoplastic lubrication PDE (`erc.simulate_axisymmetric_slump_flow_pde`, Chapter 07), crossing the $T_{500}$ benchmark radius and arresting on the exact Roussel–Coussot yield dome $h_\infty(r)$; (b) a DN125 steel delivery line carries a rigid concrete plug core riding on a $2.5\,\text{mm}$ mortar lubrication layer via exact two-fluid coaxial superposition (`erc.compute_twofluid_radial_profiles`, Chapter 12).*

---

## Scope and Philosophy

Fresh cementitious materials traverse four coupled mechanical regimes between mixing and structural service. This 20-chapter executable book and minimal-core Python package (`engrheoconcrete`, requiring only `numpy` and `scipy` in its physics core) develops each regime from governing conservation and constitutive equations, implements every numerical operator transparently from scratch, and verifies every prediction against independent analytical limits, multi-grid convergence rates, and primary experimental datasets:

| Part | Chapters | Governing Physics & Numerical Solvers |
| :--- | :--- | :--- |
| **Part I — Constitutive Rheology & Inverse Viscometry** | **Ch 01–05** | Krieger–Dougherty & Chateau–Ovarlez–Trung suspension packing, signed 4-parameter yield-stress law, Roussel/Perrot thixotropy & Perzyna EVP, exact Krieger–Elrod Couette inverse & 3-branch Modified Bingham ($A \gtrless 0$), monotone Yeow–Ko–Tang Tikhonov recovery, 2D polar ribbed-rotor PDE, and two-fluid rotational tribometry |
| **Part II — Physics & Simulation of Flowability Tests** | **Ch 06–10** | Tall-cone & Pashias cylindrical slump quadrature, 1D axisymmetric viscoplastic lubrication slump-flow/$T_{500}$ PDE + paste capillarity, planar LCPC-Box channel arrest & Ovarlez–Roussel passive thixotropic formwork pressure, V-funnel efflux & L-box rebar passing ability, and Stefan/Scott squeeze + BTRHEOM plastometry |
| **Part III — Pipeline Concrete Pumping & Printhead Delivery** | **Ch 11–15** | Power-mapped 32-point Tozzi–Hartt single-fluid pipe quadrature & Weissenberg–Rabinowitsch reconstruction, Zhaidarbek & Wang (2023) exact two-fluid coaxial superposition (23 Kwon 350/548 m tests & 576 m vertical Burj Khalifa test), Phillips radial shear-induced particle migration, multi-diameter Fisher/profile-likelihood identifiability, and 2D rectangular dies + helical rotating-shaft printheads |
| **Part IV — 3D Concrete Printing & Hardened Mechanics** | **Ch 16–20** | Free-surface `Q2-Q1` Taylor–Hood viscoelastic extrudate swell with SPD Lie-group conformation marching, Updated-Lagrangian `B-bar Q1` multi-layer Perzyna EVP deposition & coaxial core–shell pumping memory, altered-gravity regolith curing & $O(h^4)$ Hermite self-weight wall buckling vs plastic collapse, frame-invariant Rankine–Hill continuum vs cohesive-interlayer reinforced 3DCP beams, and Minimass Constant Force Truss graphic statics + Sloan 2D discontinuous-stress Lower-Bound FELA |

---

## Quick Start (`engrheoconcrete`)

```python
import engrheoconcrete as erc

# 1. Part I: Branch-complete Modified Bingham Couette inverse (A = mu_p^2 - 4*c*tau_0 = +780 > 0)
geom = erc.CouetteGeometry.contec_visco5(height_m=0.125)
fl = erc.UnifiedYieldStressFluid.modified_bingham(tau_0=100.0, mu_p=30.0, c_quad=0.30)
n_quad = erc.couette_speed_rps(fl, geom, torque_nm=5.50)
n_closed = erc.couette_speed_modified_bingham_closed_form(100.0, 30.0, 0.30, geom, torque_nm=5.50)
print(f"N_quad = {n_quad:.8f} rps | N_closed = {n_closed:.8f} rps")
# -> N_quad = 0.69135150 rps | N_closed = 0.69135150 rps

# 2. Part III: Zhaidarbek & Wang (2023) two-fluid coaxial pumping superposition (DN125)
cfg = erc.TwoFluidPipeConfig(
    bulk=erc.UnifiedYieldStressFluid.modified_bingham(45.0, 28.0, 0.55),
    lubrication=erc.UnifiedYieldStressFluid.herschel_bulkley(12.0, 2.8, 1.12),
    pipe_radius_m=0.0625,
    ll_thickness_m=0.0020,
)
g_req = erc.solve_pressure_gradient_for_flow_rate(cfg, target_q_m3_s=0.012)
print(f"Required modified pressure gradient at 12 L/s: G = {g_req / 1e3:.3f} kPa/m")
# -> Required modified pressure gradient at 12 L/s: G = 47.593 kPa/m
```

---

## How to Use This Book

- **Browse online:** Every chapter (`Ch 01`–`Ch 20`) and every worked-solution notebook (`Sol 01`–`Sol 20`, 60 solved exercises with mathematical derivations and passing `assert` checks) is pre-executed in the left navigation bar, alongside [Notation & Dimensionless Groups](notation.md), [Independent Validation Checks](validation.md), and the 89-entry [Primary Bibliography](references.md).
- **Launch in 1 click in Google Colab or run locally:** Every chapter and worked-solution page includes a direct **Open in Google Colab** link at the top of the notebook and a self-bootstrapping import cell that automatically installs `engrheoconcrete` when opened standalone outside a local clone.
