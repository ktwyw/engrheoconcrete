# Computational Rheology and Processing of Concrete

**Viscometry, Flowability, Pipeline Pumping, and 3D Printing — A Learning-by-Computing Open Textbook**

**Author:** Yanwei Wang, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [GitHub @ktwyw](https://github.com/ktwyw) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

---

![Concrete rheology in motion: axisymmetric viscoplastic slump-flow spreading and yield arrest alongside two-fluid DN125 pipeline concrete pumping velocity profiles](images/slump_and_pumping.gif)

*Concrete rheology in motion (Parts II & III): (a) an Abrams slump-flow patty spreads under gravity via the conservative 1D axisymmetric viscoplastic lubrication PDE (`erc.simulate_axisymmetric_slump_flow_pde`, Chapter 07), crossing the $T_{500}$ benchmark radius and arresting on the exact Roussel–Coussot yield dome $h_\infty(r)$; (b) a DN125 steel delivery line carries a rigid concrete plug core riding on a $2.5\,\text{mm}$ mortar lubrication layer via exact two-fluid coaxial superposition (`erc.compute_twofluid_radial_profiles`, Chapter 12).*

![3D concrete printing in motion: multi-layer B-bar EVP filament deposition and von Mises squeeze plastification alongside Earth versus Moon Suiker wall buckling and plastic collapse limits](images/printing_and_buckling.gif)

*3D concrete printing in motion (Part IV): (a) sequential 3-layer filament extrusion via Updated-Lagrangian `B-bar Q1` Perzyna elasto-viscoplasticity (`erc.simulate_multilayer_3dcp`, Chapter 17), showing yielded squeeze plastification ($\tau_{II} > \tau_0$) re-yielding Layer 2 while Layer 1 remains elastic; (b) competing self-weight elastic buckling ($C^1$ Hermite FEM) versus basal plastic collapse across Earth ($9.81\,\text{m/s}^2$) and Moon ($1.62\,\text{m/s}^2$) gravities (`erc.solve_suiker_wall_stability`, Chapter 18).*

> **Try the Five Zero-Server Interactive Sliders:** Open [Interactive Virtual Labs](interactive_labs.md) in the left navigation bar to drag $\tau_0$, $\mu_p$, lubrication-layer thickness $\ell$, celestial gravity $g$, clear rebar spacing $b / D_{\max}$, and 3DCP interlayer bond ratio $c_{\text{int}}/c_u$ in real time across all five parts of the book—with zero installation required.

---

## Scope and Philosophy

Fresh cementitious materials traverse five coupled mechanical regimes between mixing and structural service. This 24-chapter executable book (an onboarding **Chapter 00 Foundations Primer**, four 5-chapter core parts, and a 3-chapter **Part V Capstone** on discrete aggregate jamming, boom-pump networks/transients, and dual UB/LB limit analysis) and minimal-core Python package (`engrheoconcrete`, requiring only `numpy` and `scipy` in its physics core) develops each regime from everyday physical intuition and governing conservation equations, implements every numerical operator transparently from scratch, and verifies every prediction against independent analytical limits, multi-grid convergence rates, and primary experimental datasets:

| Part | Chapters | Governing Physics & Numerical Solvers |
| :--- | :--- | :--- |
| **Foundations Primer** | **Ch 00** | Everyday intuition for yield stress $\tau_0$ in Pascals, sliding-trowel stress vs apparent viscosity $\eta_{\text{app}}(\dot{\gamma})$, the four governing dimensionless numbers ($Bn, \tau_0^*, Re, \Lambda_{\text{thix}}$), 1D planar slit plug flow, and a 10-minute NumPy/SciPy survival kit (`np.where`, `leggauss`, `brentq`) |
| **Part I — Constitutive Rheology & Inverse Viscometry** | **Ch 01–05** | Krieger–Dougherty & Chateau–Ovarlez–Trung suspension packing, signed 4-parameter yield-stress law, Roussel/Perrot thixotropy & Perzyna EVP, exact Krieger–Elrod Couette inverse & 3-branch Modified Bingham ($A \gtrless 0$), monotone Yeow–Ko–Tang Tikhonov recovery, 2D polar ribbed-rotor PDE, and two-fluid rotational tribometry |
| **Part II — Physics & Simulation of Flowability Tests** | **Ch 06–10** | Tall-cone & Pashias cylindrical slump quadrature, 1D axisymmetric viscoplastic lubrication slump-flow/$T_{500}$ PDE + paste capillarity, planar LCPC-Box channel arrest & Ovarlez–Roussel passive thixotropic formwork pressure, V-funnel efflux & L-box rebar passing ability, and Stefan/Scott squeeze + BTRHEOM plastometry |
| **Part III — Pipeline Concrete Pumping & Printhead Delivery** | **Ch 11–15** | Power-mapped 32-point Tozzi–Hartt single-fluid pipe quadrature & Weissenberg–Rabinowitsch reconstruction, Zhaidarbek & Wang (2023) exact two-fluid coaxial superposition (23 Kwon 350/548 m tests & 576 m vertical Burj Khalifa test), Phillips radial shear-induced particle migration, multi-diameter Fisher/profile-likelihood identifiability, and 2D rectangular dies + helical rotating-shaft printheads |
| **Part IV — 3D Concrete Printing & Hardened Mechanics** | **Ch 16–20** | Free-surface `Q2-Q1` Taylor–Hood viscoelastic extrudate swell with SPD Lie-group conformation marching, Updated-Lagrangian `B-bar Q1` multi-layer Perzyna EVP deposition & coaxial core–shell pumping memory, altered-gravity regolith curing & $O(h^4)$ Hermite self-weight wall buckling vs plastic collapse, frame-invariant Rankine–Hill continuum vs cohesive-interlayer reinforced 3DCP beams, and Minimass Constant Force Truss graphic statics + Sloan 2D discontinuous-stress Lower-Bound FELA |
| **Part V — Discrete Jamming, Pipeline Networks & Dual FELA** | **Ch 21–23** | Roussel et al. (2009) probabilistic multi-class rebar filtration & pure-NumPy 2D Velocity-Verlet soft-sphere DEM arch jamming, multi-segment boom-pump networks (reducers + $90^\circ$ elbows) & 1D Method-of-Characteristics dual-piston S-valve compressibility transients, and Sloan–Kleeman 2D discontinuous-velocity Upper-Bound FELA pairing with Chapter 20 for certified $N_c^{\text{LB}} \le N_c^* \le N_c^{\text{UB}}$ duality bracketing |

![Multi-method verification showcase across Parts I to V: numerical convergence orders, full-scale 350 to 576 m field concrete pumping parity, and certified two-sided UB/LB FELA bracketing of Prandtl 2 + pi](images/checks_overview.png)

*Representative verifications across Parts I–V: (a) exact $O(h^2)$ 2D rectangular-die FVM (Ch. 15), $O(\Delta t^4)$ Roussel thixotropy RK4 (Ch. 02), and $O(h^4)$ $C^1$ Hermite self-weight wall-buckling FEM (Ch. 18); (b) Zhaidarbek & Wang (2023) two-fluid pipeline pumping predictions against 23 Kwon et al. (2013) $350/548\,\text{m}$ horizontal tests and the $576\,\text{m}$ vertical Burj Khalifa test (Ch. 12); (c) certified Sloan Lower-Bound (Ch. 20) and Sloan–Kleeman Upper-Bound (Ch. 23) FELA two-sided convergence onto Prandtl $2 + \pi = 5.1416$.*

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

## How to Read This Book: Three Guided Reading Tracks

Every chapter opens with a plain-language **"Physical Picture First — Everyday Intuition"** section anchored in tangible physical numbers (`Pa`, `mm`, `L/s`), while heavy mathematical proofs and numerical discretizations are framed inside **"Advanced Deep Dive"** subsections so beginners and researchers can read the same book at their own depth:

1. **Track A — Undergraduate & Beginner Core (~8–10 hours, no prior rheology required):**
   - **Path:** `Ch 00` (Foundations Primer) → `Ch 01` (yield stress & suspensions) → `Ch 02` (thixotropy at rest) → `Ch 06` (Abrams slump cone) → `Ch 07` (slump-flow spreading & $T_{500}$) → `Ch 11` (single-fluid pipe plug flow) → `Ch 12` (lubrication-layer pipeline pumping) → `Ch 17` (multi-layer 3D concrete printing) → `Ch 18` (wall buckling vs plastic collapse).
   - *Study tip:* Focus on the **Physical Picture First** openers, core force balances, figures, and `[Warm-Up]` / `[Core]` exercises; feel free to skim the **Advanced Deep Dive** subsections on your first pass.
2. **Track B — Concrete Laboratory, Pumping & 3DCP Engineer:**
   - **Path:** `Ch 00–05` (rotational viscometry, hysteresis avoidance, partial-plug inversion, and tribometry) → `Ch 06–10 & 21` (converting site slump, `LCPC-Box`, formwork pressure, V-funnel, L-box, squeeze, `BTRHEOM`, and discrete rebar blocking risk into physical design limits) → `Ch 12, 14 & 22` (two-fluid field pumping circuits, 2-pipe lubrication-layer calibration, boom elbows/reducers, and S-valve transients) → `Ch 15, 17, 18 & 23` (nozzle pressure drops, core–shell pumping memory, printable buildability maps, and certified UB/LB collapse brackets).
3. **Track C — Graduate Computational Mechanics & Research (Full Rigor):**
   - **Path:** Sequential study of `Ch 00–23` including every **Advanced Deep Dive** derivation and `[Advanced]` exercise — covering endpoint-desingularized Krieger–Elrod and Tozzi–Hartt quadrature, Yeow–Ko–Tang monotone Tikhonov deconvolution, 2D polar ribbed-rotor and rectangular-die finite-volume PDEs, Phillips radial particle migration, `Q2-Q1` Taylor–Hood viscoelastic extrudate swell with SPD Lie-group conformation marching, Updated-Lagrangian `B-bar Q1` Perzyna EVP, $C^1$ Hermite self-weight wall buckling, Rankine–Hill / cohesive-interlayer deep-beam FEM, symplectic soft-sphere DEM, 1D hyperbolic MOC pipeline transients, and coupled Sloan Lower-Bound + Sloan–Kleeman Upper-Bound convex FELA.

---

## How to Use This Book

- **Browse online:** Every chapter (`Ch 00`–`Ch 23`) and every worked-solution notebook (`Sol 00`–`Sol 23`, 72 solved exercises with difficulty tags, mathematical derivations, and passing `assert` checks) is pre-executed in the left navigation bar, alongside [Interactive Virtual Labs](interactive_labs.md), [Atlas of Models & Solvers](atlas.md), [15-Week Course Syllabus](syllabus.md), [Notation & Dimensionless Groups](notation.md), [Independent Validation Checks](validation.md), and the 93-entry [Primary Bibliography](references.md).
- **Launch in 1 click in Google Colab or run locally:** Every chapter and worked-solution page includes a direct **Open in Google Colab** link at the top of the notebook and a self-bootstrapping import cell that automatically installs `engrheoconcrete` when opened standalone outside a local clone.
