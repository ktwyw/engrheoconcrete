<div align="center">

# Computational Rheology and Processing of Concrete

**Viscometry, Flowability, Pipeline Pumping, and 3D Printing — Learned by Computing in 48 Executed Jupyter Notebooks**

[![tests](https://github.com/ktwyw/engrheoconcrete/actions/workflows/tests.yml/badge.svg)](https://github.com/ktwyw/engrheoconcrete/actions/workflows/tests.yml)
[![book](https://github.com/ktwyw/engrheoconcrete/actions/workflows/book.yml/badge.svg)](https://ktwyw.github.io/engrheoconcrete/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-blue)](pyproject.toml)
[![executed notebooks](https://img.shields.io/badge/executed%20notebooks-48-orange)](#whats-inside)
[![code: MIT](https://img.shields.io/badge/code-MIT-green)](LICENSE)
[![text: CC BY 4.0](https://img.shields.io/badge/text-CC%20BY%204.0-lightgrey)](DATA_LICENSE.md)

<a href="docs/images/slump_and_pumping.gif"><img src="docs/images/slump_and_pumping.gif" width="820" alt="Animation: axisymmetric viscoplastic slump-flow spreading and yield arrest alongside two-fluid coaxial pipeline concrete pumping velocity profiles"></a>

<p><em>Concrete rheology in motion (Parts II &amp; III): (a) an Abrams slump-flow patty spreads under gravity via the conservative 1D axisymmetric viscoplastic lubrication PDE (<code>erc.simulate_axisymmetric_slump_flow_pde</code>, Chapter 07), crossing the T<sub>500</sub> benchmark radius and arresting on the exact Roussel–Coussot yield dome h<sub>&infin;</sub>(r); (b) a DN125 steel delivery line carries a rigid concrete plug core riding on a 2.5 mm mortar lubrication layer via exact two-fluid coaxial superposition (<code>erc.compute_twofluid_radial_profiles</code>, Chapter 12).</em></p>

<a href="docs/images/printing_and_buckling.gif"><img src="docs/images/printing_and_buckling.gif" width="820" alt="Animation: multi-layer B-bar EVP 3D concrete printing squeeze plastification alongside Earth versus Moon Suiker wall buckling and plastic collapse"></a>

<p><em>3D concrete printing in motion (Part IV): (a) 3-layer Updated-Lagrangian <code>B-bar Q1</code> Perzyna EVP filament deposition and active nozzle squeeze plastification (<code>erc.simulate_multilayer_3dcp</code>, Chapter 17); (b) self-weight C<sup>1</sup> Hermite elastic buckling versus basal plastic collapse across Earth (9.81 m/s<sup>2</sup>) and Lunar (1.62 m/s<sup>2</sup>) gravities (<code>erc.solve_suiker_wall_stability</code>, Chapter 18) (<code>scripts/make_animations.py</code>).</em></p>

</div>

Fresh cementitious materials traverse five coupled mechanical regimes between mixing and structural service: **multiscale suspension rheology and inverse viscometry**, **free-surface and confined flowability tests**, **two-fluid pipeline concrete pumping**, **3D concrete printing extrusion, buildability, and hardened mechanics**, and **discrete coarse-aggregate jamming, boom-pump network transients, and dual Upper/Lower-Bound limit analysis**. This open textbook builds the governing mechanics of all five regimes from first principles and computes each transparently with **`engrheoconcrete`** — a minimal-core Python package requiring **only NumPy and SciPy** (with Matplotlib lazy-loaded via PEP 562). All **24 chapter notebooks** (starting with a zero-prerequisite **Chapter 00 Foundations Primer**) and **24 worked-solution notebooks** (72 graded computational exercises) are stored pre-executed and paired with [5 Interactive Virtual Labs](https://ktwyw.github.io/engrheoconcrete/interactive-labs/), an [Atlas of Models & Solvers](docs/atlas.md), a [15-Week Course Syllabus](docs/syllabus.md), [Notation](docs/notation.md), [Independent Validation Checks](docs/validation.md), and a 93-entry [Primary Bibliography](docs/references.md).

## Start in 60 seconds

```bash
git clone https://github.com/ktwyw/engrheoconcrete.git
cd engrheoconcrete
pip install -e ".[notebooks]"
jupyter lab notebooks/ch00_foundations_primer.ipynb
```

Or read all 48 pre-executed chapter and solution notebooks and experiment with the **five zero-server browser physics sliders** ([Interactive Virtual Labs](https://ktwyw.github.io/engrheoconcrete/interactive-labs/)) directly on the [live MyST Book site](https://ktwyw.github.io/engrheoconcrete/), or open any notebook standalone in Google Colab (each notebook's first code cell auto-installs `engrheoconcrete` when opened outside a local checkout).

## Why this book?

- **No black boxes.** Endpoint-desingularized Krieger–Elrod and Tozzi–Hartt quadrature, monotone Yeow–Ko–Tang Tikhonov deconvolution, conservative 1D/2D viscoplastic lubrication and FVM die solvers, Zhaidarbek & Wang (2023) coaxial two-fluid pipeline superposition, Phillips radial particle migration, body-fitted `Q2-Q1` Taylor–Hood free-surface extrudate swell with SPD Lie-group conformation marching, Updated-Lagrangian `B-bar Q1` Perzyna EVP multi-layer deposition, $C^1$ cubic Hermite wall-buckling FEM, Rankine–Hill / cohesive-interlayer deep-beam FEM, symplectic 2D soft-sphere DEM, 1D Method-of-Characteristics dual-piston pipeline transients, and coupled Sloan Lower-Bound + Sloan–Kleeman Upper-Bound convex FELA are each written out transparently in pure NumPy and SciPy — and every chapter repeats by hand the core calculation of a solver it calls.
- **Strict 4-tier claim calibration.** Independent numerical verifications against exact analytical solutions and multi-grid convergence rates (**Tier 1**) are separated cleanly from synthetic forward-inverse identifiability checks (**Tier 2**), quoted primary experimental/field benchmark tables and bounded `*_fit` correlations (**Tier 3**), and divergence-free kinematic schematics (**Tier 4**).
- **Accessible from undergraduate onboarding to research frontier.** A zero-prerequisite **Chapter 00 Foundations Primer**, plain-English **"Physical Picture First"** openers in every chapter, five client-side HTML5 Canvas **Interactive Virtual Labs**, and modularized **"Advanced Deep Dive"** subsections allow undergraduates, concrete field engineers, and computational mechanics researchers to study the same book at their chosen depth.

## How to read this book — Three guided reading tracks

Every chapter begins with a plain-English **"Physical Picture First — Everyday Intuition"** opener using tangible numbers (`Pa`, `mm`, `L/s`), while specialized mathematical proofs and PDE discretizations are modularized inside **"Advanced Deep Dive"** subsections so students and researchers can study the same book at their chosen depth:

- **Track A — Undergraduate & Beginner Core (~8–10 h, no prior rheology required):** [`Ch 00`](notebooks/ch00_foundations_primer.ipynb) (Foundations Primer) → [`Ch 01`](notebooks/ch01_suspensions_and_unified_viscoplasticity.ipynb) → [`Ch 02`](notebooks/ch02_thixotropy_and_evp_kinetics.ipynb) → [`Ch 06`](notebooks/ch06_tall_cone_slump_mechanics.ipynb) → [`Ch 07`](notebooks/ch07_slump_flow_spreading_and_t500.ipynb) → [`Ch 11`](notebooks/ch11_single_fluid_pipe_and_tozzi_hartt.ipynb) → [`Ch 12`](notebooks/ch12_twofluid_pumping_unification_and_field.ipynb) → [`Ch 17`](notebooks/ch17_multilayer_evp_and_coreshell_printability.ipynb) → [`Ch 18`](notebooks/ch18_curing_offearth_3dp_and_wall_buckling.ipynb) *(skim `Advanced Deep Dive` subsections on first pass; solve `[Warm-Up]` and `[Core]` exercises)*.
- **Track B — Concrete Lab, Pumping & 3DCP Engineer:** `Ch 00–05` (viscometry, hysteresis avoidance & tribometry) → `Ch 06–10 & 21` (slump, `LCPC-Box`, formwork pressure, V-funnel, L-box, squeeze, `BTRHEOM` & discrete rebar blocking risk) → `Ch 12, 14 & 22` (two-fluid field pumping, 2-pipe lubrication-layer calibration, boom elbows/reducers & S-valve transients) → `Ch 15, 17, 18 & 23` (nozzles, core–shell pumping memory, printability maps & certified UB/LB collapse brackets).
- **Track C — Graduate Computational Mechanics & Research:** Complete `Ch 00–23` including all **`Advanced Deep Dive`** derivations and **`[Advanced]`** exercises.

## Status

Complete (release `1.4.2`): all 24 chapter notebooks, 24 worked-solution notebooks (72 exercises), and 5 zero-server interactive browser virtual labs are verified across Python `3.10–3.13` (`Linux`, `Windows`, `macOS`, plus isolated `NumPy 1.26` / `sdist` / minimal-wheel gates) against independent analytical solutions, multi-grid convergence studies ($O(h^2)$, $O(h^4)$, $O(\Delta t^4)$), $SO(2)$ rotation and $10^{\pm 6}$ unit-scale invariance checks, and primary laboratory and field benchmarks.

## What the checks show

<p align="center">
  <a href="docs/images/checks_overview.png"><img src="docs/images/checks_overview.png" width="840" alt="Three-panel verification showcase: (a) O(h^2), O(dt^4), and O(h^4) numerical convergence across FVM, RK4, and Hermite FEM; (b) 350-576 m full-scale field concrete pumping parity across 23 Kwon tests and Burj Khalifa; (c) certified Sloan LB and Sloan-Kleeman UB FELA two-sided pinch onto Prandtl 2 + pi"></a><br>
  <sub>Representative verifications across Parts I–V (<code>scripts/make_readme_figures.py</code>): (a) exact <i>O</i>(<i>h</i><sup>2</sup>) 2D rectangular-die FVM (Ch. 15), <i>O</i>(&Delta;<i>t</i><sup>4</sup>) Roussel thixotropy RK4 (Ch. 02), and <i>O</i>(<i>h</i><sup>4</sup>) <i>C</i><sup>1</sup> Hermite self-weight wall-buckling FEM (Ch. 18); (b) Zhaidarbek &amp; Wang (2023) two-fluid pipeline pumping predictions against 23 Kwon et al. (2013) 350/548 m tests and the 576 m vertical Burj Khalifa test (Ch. 12); (c) monotone two-sided Sloan Lower-Bound (Ch. 20) and Sloan–Kleeman Upper-Bound (Ch. 23) FELA convergence onto Prandtl 2 + &pi; = 5.1416 (0.26% midpoint error).</sub>
</p>

Every model and numerical solver in `engrheoconcrete` is verified against independent analytical limits, high-order convergence rates, or cited experimental/field datasets (generated reproducibly in [docs/validation.md](docs/validation.md) by `scripts/validate.py`):

| Check | Model / Solver | Independent Reference | Agreement |
|---|---|---|---|
| Planar slit plug primer (Ch. 00) | split Gauss–Legendre planar Bingham quadrature & `brentq` inverter | exact Buckingham planar slit law $1 - \tfrac{3}{2}\xi_p + \tfrac{1}{2}\xi_p^3$ | $< 10^{-14}$ |
| Multiscale packing & parity (Ch. 01) | `UnifiedYieldStressFluid`, Krieger–Dougherty, Chateau–Ovarlez | signed parity $\tau(-\dot{\gamma})=-\tau(\dot{\gamma})$; dilute Einstein slope $2.5$ | $10^{-15}$; $10^{-5}$ |
| Thixotropy & Perzyna EVP (Ch. 02) | `simulate_roussel_thixotropy` (RK4), `perzyna_evp_step_response` | closed constant-rate $\lambda(t)$ & viscoplastic step plateau | order $4.00$; $10^{-12}$ |
| 3-branch Modified Bingham Couette (Ch. 03) | `couette_speed_rps` (desingularized Krieger–Elrod quadrature) | closed forms across $A > 0$, $A = 0$, $A < 0$ & $G_\infty(n,\kappa)$ | $< 10^{-13}$ |
| Wide-gap inverse viscometry (Ch. 04) | monotone Tikhonov `tikhonov_couette_nonparametric` & parametric NLLS | Skadsem & Saasen (2019) Table 1; Heirman (2009) 31 SCC mixes | $< 0.2\%$ |
| 2D ribbed rotor & tribometry (Ch. 05) | `solve_2d_polar_ribbed_couette`, `two_fluid_couette_speed_rps` | 1D Margules limit ($O(\Delta r^2)$); Wang et al. (2023) `ConTec` series | order $2.0$; $< 0.2\%$ |
| Tall-cone slump mechanics (Ch. 06) | `conical_slump_1d_exact` | Pashias et al. (1996) exact cylindrical identity at $R_t = R_b$ | $10^{-14}$ |
| Slump-flow & $T_{500}$ PDE (Ch. 07) | conservative 1D lubrication `simulate_axisymmetric_slump_flow_pde` | Roussel–Coussot $h_\infty(r)$ arrest dome & Huppert (1982) $t^{1/8}$ similarity front | $0.69\%$; $3.1\%$ |
| `LCPC-Box` & formwork pressure (Ch. 08) | `simulate_planar_channel_dambreak_pde`, `ovarlez_roussel_formwork_pressure` | Roussel (2007) sidewall integral; hydrostatic & self-supporting $z^*$ limits | $< 2\%$; $10^{-15}$ |
| V-funnel & L-box passing (Ch. 09) | `simulate_vfunnel_efflux`, `simulate_lbox_rebar_passing_pde` | inviscid Torricelli emptying time & mass-conserving arrest plateau | $< 1\%$ |
| Squeeze & `BTRHEOM` plastometry (Ch. 10) | `squeeze_force_noslip_lubrication`, `btrheom_torque_quadrature` | Stefan (1874), Scott (1931), and Hu et al. (1996) closed forms | $< 10^{-4}$; $10^{-12}$ |
| Single-fluid pipe flow (Ch. 11) | 32-pt power-mapped `q_hp_tozzi_hartt` & Rabinowitsch derivative | Buckingham–Reiner, Herschel–Bulkley & Mod-Bingham closed forms | $< 10^{-13}$ |
| Two-fluid pipeline pumping (Ch. 12) | `two_fluid_flow_rate` (Zhaidarbek & Wang, 2023) | Kwon (2013) & Khatib–Khayat (2021) reductions; 23 field tests & 576 m Burj Khalifa | $10^{-14}$; $6.5\%$ MAPE |
| Particle migration SIPM (Ch. 13) | semi-implicit `simulate_phillips_sipm_transient_pde` | exact steady Phillips radial invariant BVP & solid-volume conservation | $< 1\%$ $L_2$; $10^{-14}$ |
| 2-pipe LL identifiability (Ch. 14) | `pumping_ll_fisher_information`, `propagate_rheology_covariance_to_pumping` | 1-pipe collinearity vs 2-pipe FIM & `Pa`/`MPa` scale invariance | $10^{-12}$ |
| 2D dies & helical printheads (Ch. 15) | `solve_2d_rectangular_die_viscoplastic`, `solve_helical_annular_printhead` | Navier rectangular Fourier series ($O(h^2)$) & Lamb annulus exact $Q$ | order $2.00$; $< 0.12\%$ |
| Viscoelastic extrudate swell (Ch. 16) | `Q2-Q1` free-surface Stokes + SPD Lie-group conformation `swell.py` | Comminal et al. (2018) Tables 3–5; outlet mass flux $= 1$; $\det\mathbf{c} > 0$ | $< 0.8\%$; $0.08\%$ flux |
| Multi-layer EVP 3DCP (Ch. 17) | Updated-Lagrangian `B-bar Q1` `simulate_multilayer_3dcp` | incompressible filament area conservation & Spangenberg (2021) profiles | $0.03\%$ area drift |
| Off-Earth curing & buckling (Ch. 18) | $C^1$ cubic Hermite `solve_suiker_wall_stability` | exact Bessel $J_{-1/3}$ Greenhill factor $7.83735$; Mollah (2026) lunar curing | order $4.00$ |
| Reinforced 3DCP beams (Ch. 19) | `CM-2D` & cohesive-frictional `IFM-2D` `solve_beam_fem` | $SO(2)$ Rankine–Hill rotation invariance; van den Heever (2022) `C1–C3` | $10^{-14}$ |
| Minimass trusses & convex FELA (Ch. 20) | `solve_cft_graphic_statics`, HiGHS LP `solve_2d_lower_bound_fela_punch` | Maxwell nodal equilibrium; strict lower bound $N_c \le 2 + \pi$ at $1\,\text{MPa}$ | $10^{-13}$; $96.9\%$ LB |
| Rebar blocking & soft-sphere DEM (Ch. 21) | `roussel_2009_blocking_probability`, Velocity-Verlet `simulate_2d_dem_particles` | linear momentum ($10^{-14}$), elastic energy ($10^{-4}$), and analytical restitution $e_n(\zeta)$ | $< 1.2\%$ |
| Boom networks & MOC transients (Ch. 22) | `evaluate_boom_pipeline_circuit`, 1D MOC `simulate_1d_moc_piston_pumping` | exact steady collapse onto Zhaidarbek–Wang drop; S-valve ripple damping & scale invariance | $< 0.2\%$; $10^{-10}$ |
| Upper-Bound FELA & dual bracket (Ch. 23) | Sloan–Kleeman `solve_2d_upper_bound_fela_punch`, `bracket_2d_fela_punch` | certified $N_c^{\text{LB}} \le 2+\pi \le N_c^{\text{UB}}$ & frictionless-sheet limit $N_c^* \to 4.0$ | $0.45\%$ midpoint |

## Gallery

All 24 chapter verification figures are generated directly by executing the chapter notebooks (`180–240` DPI; click any panel for full resolution):

<p align="center">
  <a href="docs/images/ch00_foundations_primer.png"><img src="docs/images/ch00_foundations_primer.png" width="760" alt="Chapter 00 foundations primer"></a><br>
  <sub>Ch. 00 (Foundations Primer): everyday liquids vs concrete mixes, apparent viscosity divergence near rest, and planar slit plug-core velocity profiles</sub>
</p>

<table align="center">
<tbody>
<tr>
  <td align="center"><a href="docs/images/ch01_unified_viscoplasticity.png"><img src="docs/images/ch01_unified_viscoplasticity.png" width="400" alt="Chapter 01 unified viscoplasticity"></a><br><sub>Ch. 01: multiscale Krieger–Dougherty / Chateau–Ovarlez packing &amp; unified 4-parameter viscoplasticity</sub></td>
  <td align="center"><a href="docs/images/ch02_thixotropy_and_evp.png"><img src="docs/images/ch02_thixotropy_and_evp.png" width="400" alt="Chapter 02 thixotropy and EVP"></a><br><sub>Ch. 02: Roussel thixotropic hysteresis, structural build-up, and Perzyna EVP start-up</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch03_couette_inverse_asymptotics.png"><img src="docs/images/ch03_couette_inverse_asymptotics.png" width="400" alt="Chapter 03 Couette inverse and asymptotics"></a><br><sub>Ch. 03: 3-branch Modified Bingham Couette curves, G<sub>&infin;</sub>(n,&kappa;) intercept &amp; Heirman bias</sub></td>
  <td align="center"><a href="docs/images/ch04_tikhonov_and_partial_plug.png"><img src="docs/images/ch04_tikhonov_and_partial_plug.png" width="400" alt="Chapter 04 Tikhonov and partial plug"></a><br><sub>Ch. 04: partial-plug shear profiles, monotone Tikhonov recovery &amp; SCC 95% confidence bands</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch05_ribbed_pde_and_tribometry.png"><img src="docs/images/ch05_ribbed_pde_and_tribometry.png" width="400" alt="Chapter 05 ribbed PDE and tribometry"></a><br><sub>Ch. 05: 2D polar ribbed-rotor PDE shear-rate field &amp; two-fluid interface tribometry</sub></td>
  <td align="center"><a href="docs/images/ch06_tall_cone_slump.png"><img src="docs/images/ch06_tall_cone_slump.png" width="400" alt="Chapter 06 tall cone slump"></a><br><sub>Ch. 06: tall-cone vs Pashias cylindrical slump &amp; bounded empirical Abrams correlations</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch07_slump_flow_and_t500.png"><img src="docs/images/ch07_slump_flow_and_t500.png" width="400" alt="Chapter 07 slump flow and T500"></a><br><sub>Ch. 07: axisymmetric T<sub>500</sub> spreading dynamics, Roussel–Coussot arrest dome &amp; paste capillarity</sub></td>
  <td align="center"><a href="docs/images/ch08_lcpc_and_formwork.png"><img src="docs/images/ch08_lcpc_and_formwork.png" width="400" alt="Chapter 08 LCPC box and formwork pressure"></a><br><sub>Ch. 08: planar LCPC-Box sidewall arrest &amp; Ovarlez–Roussel thixotropic formwork pressure</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch09_vfunnel_and_lbox.png"><img src="docs/images/ch09_vfunnel_and_lbox.png" width="400" alt="Chapter 09 V-funnel and L-box"></a><br><sub>Ch. 09: V-funnel efflux curves &amp; L-box rebar passing-ability lubrication PDE</sub></td>
  <td align="center"><a href="docs/images/ch10_squeeze_and_btrheom.png"><img src="docs/images/ch10_squeeze_and_btrheom.png" width="400" alt="Chapter 10 squeeze plastometry and BTRHEOM"></a><br><sub>Ch. 10: Stefan/Scott squeeze plastometry, slip vs no-slip regimes &amp; BTRHEOM rheometry</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch11_single_fluid_pipe.png"><img src="docs/images/ch11_single_fluid_pipe.png" width="400" alt="Chapter 11 single fluid pipe"></a><br><sub>Ch. 11: power-mapped Tozzi–Hartt pipe quadrature, plug profiles &amp; Rabinowitsch inversion</sub></td>
  <td align="center"><a href="docs/images/ch12_twofluid_pumping.png"><img src="docs/images/ch12_twofluid_pumping.png" width="400" alt="Chapter 12 two-fluid pumping"></a><br><sub>Ch. 12: Zhaidarbek–Wang two-fluid pumping unification across 23 Kwon tests &amp; 576 m Burj Khalifa</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch13_particle_migration_sipm.png"><img src="docs/images/ch13_particle_migration_sipm.png" width="400" alt="Chapter 13 particle migration SIPM"></a><br><sub>Ch. 13: transient Phillips radial particle migration &amp; emergent wall lubrication conductance</sub></td>
  <td align="center"><a href="docs/images/ch14_ll_identifiability.png"><img src="docs/images/ch14_ll_identifiability.png" width="400" alt="Chapter 14 LL identifiability"></a><br><sub>Ch. 14: 1-pipe vs 2-pipe profile likelihood identifiability &amp; Monte Carlo pumping uncertainty</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch15_nozzles_dies_and_annular.png"><img src="docs/images/ch15_nozzles_dies_and_annular.png" width="400" alt="Chapter 15 nozzles dies and annular mixers"></a><br><sub>Ch. 15: 2D rectangular die Mosolov corner zones, helical shaft unblocking &amp; conical nozzles</sub></td>
  <td align="center"><a href="docs/images/ch16_extrudate_swell.png"><img src="docs/images/ch16_extrudate_swell.png" width="400" alt="Chapter 16 viscoelastic extrudate swell"></a><br><sub>Ch. 16: Q2–Q1 Taylor–Hood Carreau, Oldroyd-B &amp; Giesekus free-surface extrudate swell</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch17_multilayer_evp_3dcp.png"><img src="docs/images/ch17_multilayer_evp_3dcp.png" width="400" alt="Chapter 17 multi-layer EVP 3DCP"></a><br><sub>Ch. 17: B-bar Updated-Lagrangian multi-layer EVP deposition &amp; core–shell printability map</sub></td>
  <td align="center"><a href="docs/images/ch18_offearth_and_wall_buckling.png"><img src="docs/images/ch18_offearth_and_wall_buckling.png" width="400" alt="Chapter 18 off-Earth 3DP and wall buckling"></a><br><sub>Ch. 18: Earth/Moon/Mars wall buckling vs plastic collapse &amp; lunar regolith curing</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch19_reinforced_3dcp_beams.png"><img src="docs/images/ch19_reinforced_3dcp_beams.png" width="400" alt="Chapter 19 reinforced 3DCP beams"></a><br><sub>Ch. 19: orthotropic Rankine–Hill CM-2D vs discrete cohesive-interlayer IFM-2D 3DCP beams</sub></td>
  <td align="center"><a href="docs/images/ch20_minimass_and_fela.png"><img src="docs/images/ch20_minimass_and_fela.png" width="400" alt="Chapter 20 Minimass graphic statics and FELA"></a><br><sub>Ch. 20: Minimass Constant Force Truss graphic statics &amp; Sloan 2D Lower-Bound convex FELA</sub></td>
</tr>
<tr>
  <td align="center"><a href="docs/images/ch21_aggregate_jamming_dem.png"><img src="docs/images/ch21_aggregate_jamming_dem.png" width="400" alt="Chapter 21 aggregate jamming and rebar DEM"></a><br><sub>Ch. 21: Roussel (2009) probabilistic rebar filtration &amp; 2D soft-sphere DEM multi-grain arch jamming</sub></td>
  <td align="center"><a href="docs/images/ch22_pipeline_networks_transients.png"><img src="docs/images/ch22_pipeline_networks_transients.png" width="400" alt="Chapter 22 boom pipeline networks and MOC transients"></a><br><sub>Ch. 22: boom-pump reducers/elbows, air-entrained wave speed &amp; 1D MOC dual-piston ripple damping</sub></td>
</tr>
</tbody>
</table>

<p align="center">
  <a href="docs/images/ch23_fela_duality_bracketing.png"><img src="docs/images/ch23_fela_duality_bracketing.png" width="760" alt="Chapter 23 Upper-Bound FELA and dual plasticity bracketing"></a><br>
  <sub>Ch. 23: Sloan–Kleeman 2D discontinuous-velocity Upper-Bound FELA &amp; certified two-sided 3DCP collapse bracket [N<sub>c</sub><sup>LB</sup>, N<sub>c</sub><sup>UB</sup>]</sub>
</p>

## Installation

Requires Python 3.10 or later.

```bash
pip install -e .               # minimal NumPy + SciPy physics core (zero Matplotlib dependency)
pip install -e ".[notebooks]"  # plus Matplotlib and Pillow for figure & GIF rendering
pip install -e ".[test]"       # plus pytest and ruff verification tools
pip install -e ".[book]"       # plus MyST (Jupyter Book 2) HTML site builder
pytest -W error -q
```

## Quick start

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

## What's inside

<p align="center">
  <a href="docs/images/curriculum_map.png"><img src="docs/images/curriculum_map.png" width="860" alt="24-tile architectural roadmap of Computational Rheology and Processing of Concrete grouped across Foundations and Parts I to V"></a><br>
  <sub>The 24 chapters grouped across Foundations and Parts I–V, showing each chapter's governing dimensionless group or theorem and primary <code>engrheoconcrete</code> solver entry point (full table in <a href="docs/atlas.md"><code>docs/atlas.md</code></a>; 15-week teaching plan in <a href="docs/syllabus.md"><code>docs/syllabus.md</code></a>).</sub>
</p>

**Foundations Primer (Chapter 00)**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [00. Foundations primer: stress, flow & Python from zero](notebooks/ch00_foundations_primer.ipynb) | physical intuition for Pascals in concrete, sliding-trowel stress vs apparent viscosity $\eta_{\text{app}}(\dot{\gamma})$, 4 dimensionless force ratios ($Bn, \tau_0^*, Re, \Lambda_{\text{thix}}$), planar slit plug core, 10-min NumPy/SciPy kit | split Gauss–Legendre planar discharge vs exact $1 - \tfrac{3}{2}\xi_p + \tfrac{1}{2}\xi_p^3$ ($< 10^{-14}$) and `brentq` nozzle pressure inversion |

**Part I — Constitutive Rheology & Inverse Viscometry (Chapters 01–05)**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [01. Multiscale suspensions & unified 4-parameter viscoplasticity](notebooks/ch01_suspensions_and_unified_viscoplasticity.ipynb) | Krieger–Dougherty & Chateau–Ovarlez–Trung packing homogenization, signed 4-parameter yield-stress law, Papanastasiou smoothness, monotonicity ceilings | signed odd parity, dilute Einstein slope, exact inverse stress–rate round-trip, Heirman (2009) `SCC24` series |
| [02. Thixotropy, structural kinetics & EVP](notebooks/ch02_thixotropy_and_evp_kinetics.ipynb) | Roussel reversible flocculation + Perrot hydration build-up, common-abscissa spline hysteresis area, Perzyna elasto-visco-plastic start-up | $O(\Delta t^4)$ RK4 convergence against analytical constant-rate $\lambda(t)$, EVP elastic-to-viscoplastic transition |
| [03. Coaxial-cylinder Couette inverse & asymptotics](notebooks/ch03_couette_inverse_and_asymptotics.ipynb) | exact Krieger–Elrod shear-rate integral, 3-branch Modified Bingham ($A \gtrless 0$), high-speed asymptotic torque intercept $G_\infty(n,\kappa)$, Heirman decoupling bias | machine-precision quadrature vs Reiner–Riwlin, Casson, Robertson–Stiff & 3-branch Modified Bingham closed forms |
| [04. Partial-plug, Tikhonov recovery & uncertainty](notebooks/ch04_partial_plug_tikhonov_and_uncertainty.ipynb) | partial-plug shear localization, monotone Yeow–Ko–Tang Tikhonov nonparametric inversion, nonlinear Jacobian covariance & 95% flow-curve CIs | Skadsem & Saasen (2019) Table 1 exact wall shear rates, Heirman (2009) 31-mixture SCC database |
| [05. Vanes, ribbed rotors & two-fluid tribometry](notebooks/ch05_vanes_ribs_and_twofluid_tribometry.ipynb) | 2D polar finite-volume viscoplastic ribbed-rotor PDE, inter-rib plug trapping, coaxial two-fluid interface tribometry & effective height $\hat{h}/h$ | $O(\Delta r^2)$ convergence to 1D Margules Couette, Wang et al. (2023) `ConTec` smooth/ribbed series |

**Part II — Physics & Simulation of Flowability Tests (Chapters 06–10)**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [06. Tall-cone slump mechanics](notebooks/ch06_tall_cone_slump_mechanics.ipynb) | Pashias cylindrical slump formula, Christensen/Schowalter 1D conical frustum quadrature, yield-stress inversion, bounded empirical Abrams `*_fit` models | exact collapse onto Pashias identity as $R_t \to R_b$, monotone inverse recovery |
| [07. Slump-flow spreading, surface tension & $T_{500}$](notebooks/ch07_slump_flow_spreading_and_t500.ipynb) | conservative 1D axisymmetric viscoplastic lubrication PDE, $T_{500}$ viscosity scaling, Roussel–Coussot arrest dome, paste capillary correction | Huppert (1982) $t^{1/8}$ Newtonian similarity front, viscosity-invariant arrest onto $h_\infty(r)$, Peng (2021) pastes |
| [08. `LCPC-Box` channel & formwork pressure](notebooks/ch08_lcpc_channel_and_formwork_pressure.ipynb) | Roussel `LCPC-Box` sidewall-drag arrest integral, planar dam-break lubrication PDE, Ovarlez–Roussel passive thixotropic formwork pressure | volume conservation, sidewall arrest convergence, hydrostatic and self-supporting $z^*$ limits |
| [09. V-funnel efflux & L-box passing ability](notebooks/ch09_vfunnel_marsh_cone_and_lbox.ipynb) | quasi-steady tapering V-funnel momentum + Bernoulli efflux ODE, 1D L-box lubrication PDE with localized porous-rebar screen drag | exact inviscid Torricelli emptying floor, grid-invariant rebar yield head drop |
| [10. Squeeze plastometry & `BTRHEOM` rheometry](notebooks/ch10_squeeze_plastometry_and_btrheom.ipynb) | Stefan Newtonian & Scott power-law no-slip lubrication squeeze, Roussel perfect-slip biaxial squeeze, Hu et al. 4-parameter `BTRHEOM` parallel-plate torque | closed-form Stefan, Scott, Covey–Stanmore & `BTRHEOM` identities, scale-invariant inverse recovery |

**Part III — Pipeline Concrete Pumping & Printhead Delivery (Chapters 11–15)**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [11. Single-fluid pipe flow & Tozzi–Hartt operator](notebooks/ch11_single_fluid_pipe_and_tozzi_hartt.ipynb) | piezometric modified pressure $\mathcal{P} = p + \rho g h$, 32-pt power-mapped Tozzi–Hartt stress quadrature, Weissenberg–Rabinowitsch wall-shear reconstruction | machine-precision match to Buckingham–Reiner, Herschel–Bulkley & 3-branch Modified Bingham closed forms |
| [12. Two-fluid pumping unification & field circuits](notebooks/ch12_twofluid_pumping_unification_and_field.ipynb) | Zhaidarbek & Wang (2023) coaxial two-fluid superposition unifying Kaplan, Kwon, and Khatib–Khayat models across plug, core-shear, and LL regimes | exact algebraic reductions; 23 Kwon (2013) 350/548 m tests & 576 m vertical Burj Khalifa pumping test |
| [13. Shear-induced particle migration (SIPM)](notebooks/ch13_particle_migration_and_ll_formation.ipynb) | Phillips radial collision vs viscosity-gradient flux balance, nonlocal axis regularization, semi-implicit mass-conserving transient radial PDE, emergent $\ell_{\text{eff}}$ | solid-volume conservation to $10^{-14}$ and transient $L_2$ convergence onto exact steady Phillips BVP |
| [14. Lubrication-layer identifiability & uncertainty](notebooks/ch14_ll_identifiability_and_error_propagation.ipynb) | wall-slip conductance collinearity $\mathcal{S} = \ell/\mu_{\text{LL}}$, 1-pipe vs 2-pipe Fisher Information & profile likelihood, delta-method vs Monte Carlo pumping CIs | rank-deficiency diagnosis, $10^{\pm 6}$ unit-scale invariance, Monte Carlo coverage agreement |
| [15. Converging nozzles, rectangular dies & annular mixers](notebooks/ch15_nozzles_rectangular_dies_and_annular_mixers.ipynb) | quadrant-symmetric 2D FVM rectangular-die Poisson solver, Mosolov corner dead zones, coupled $(u_z, u_\theta)$ helical rotating-shaft unblocking, Basterfield–Cogswell nozzles | $O(h^2)$ convergence to Navier rectangular Fourier series & Lamb concentric-annulus exact discharge |

**Part IV — 3D Concrete Printing & Hardened Mechanics (Chapters 16–20)**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [16. Viscoelastic extrudate swell](notebooks/ch16_viscoelastic_extrudate_swell.ipynb) | body-fitted `Q2-Q1` Taylor–Hood free-surface Stokes FEM, SPD Lie-group log-conformation marching (Carreau, Oldroyd-B, Giesekus), Tanner planar theory | pointwise $\det\mathbf{c} > 0$, outlet mass conservation $< 1.5\%$, Comminal et al. (2018) Tables 3–5 |
| [17. Multi-layer EVP deposition & core–shell 3DCP](notebooks/ch17_multilayer_evp_and_coreshell_printability.ipynb) | Updated-Lagrangian `B-bar Q1` deviatoric Perzyna radial return, platen contact equilibrium, coaxial core–shell pumping memory, empirical printability maps | locking-free cross-section area conservation, Spangenberg (2021) & Haghighat (2027) benchmarks |
| [18. Off-Earth curing & self-weight wall buckling](notebooks/ch18_curing_offearth_3dp_and_wall_buckling.ipynb) | Earth/Moon/Mars/Phobos self-weight elastic wall buckling vs bottom-layer plastic collapse, $C^1$ cubic Hermite stability FEM, lunar regolith geopolymer curing | $O(h^4)$ convergence to Bessel $J_{-1/3}$ Greenhill factor $7.83735$, Mollah et al. (2026) Table 4 |
| [19. Reinforced 3DCP beams & discrete interlayers](notebooks/ch19_reinforced_3dcp_beams_and_interlayers.ipynb) | orthotropic Rankine–Hill smeared continuum (`CM-2D`) vs discrete cohesive-frictional zero-thickness interlayer (`IFM-2D`) + bonded rebar deep-beam FEM | $SO(2)$ arbitrary-angle frame-rotation invariance, van den Heever et al. (2022) `C1–C3` deep beams |
| [20. Minimass graphic statics & convex FELA](notebooks/ch20_minimass_graphic_statics_and_convex_fela.ipynb) | Constant Force Truss form-finding & Maxwell reciprocal diagram, Eurocode 2 stepped-chord capacity, Sloan 2D discontinuous-stress Lower-Bound HiGHS LP FELA | nodal force closure to $10^{-13}$, Coward & Sørensen (2023) `Beams 1–3`, strict lower bound $N_c \le 2 + \pi$ |

**Part V — Discrete Jamming, Pipeline Networks & Dual Limit Analysis (Chapters 21–23)**

| Chapter | Topics | Independent Checks |
|---|---|---|
| [21. Discrete aggregate jamming & rebar DEM](notebooks/ch21_aggregate_jamming_and_rebar_dem.ipynb) | Fuller–Thompson coarse grading, Roussel et al. (2009) volume-dependent Poisson rebar filtration, 2D Velocity-Verlet soft-sphere DEM with Coulomb friction & mortar drag | momentum ($10^{-14}$), symplectic energy ($10^{-4}$), analytical restitution $e_n(\zeta)$, multi-grain arch jamming ($D_{\max} < b$) |
| [22. Boom-pump networks & 1D MOC piston transients](notebooks/ch22_pipeline_networks_and_transients.ipynb) | serial boom-pump hydraulics (`DN150/DN125` pipes, conical reducers, $90^\circ$ elbows & $L_{\text{eq}}$), Wood air-entrained wave speed, 1D MOC dual-piston S-valve transient solver | exact steady collapse onto Zhaidarbek–Wang drop, outlet ripple attenuation, $10^{\pm 6}$ unit-scale invariance |
| [23. Kinematic Upper-Bound FELA & dual bracketing](notebooks/ch23_upper_bound_fela_and_duality.ipynb) | Sloan & Kleeman (1995) 2D discontinuous-velocity UB-FELA, circumscribed outer yield polygon duality, anisotropic directional edge cohesion, coupled `[LB, UB]` bracket | certified $N_c^{\text{LB}} \le 2+\pi \le N_c^{\text{UB}}$, monotone two-sided pinch, Hill 2-wedge hierarchy ($4\sqrt{2}$), laminate $N_c^* \to 4.0$ |

Executed worked solutions (72 exercises with difficulty tags, mathematical strategy notes, and `assert` checks):
[00](solutions/ch00_foundations_solutions.ipynb) · [01](solutions/ch01_suspensions_solutions.ipynb) · [02](solutions/ch02_thixotropy_evp_solutions.ipynb) · [03](solutions/ch03_couette_inverse_solutions.ipynb) · [04](solutions/ch04_tikhonov_plug_solutions.ipynb) · [05](solutions/ch05_ribbed_tribometry_solutions.ipynb) · [06](solutions/ch06_tall_cone_slump_solutions.ipynb) · [07](solutions/ch07_slump_flow_t500_solutions.ipynb) · [08](solutions/ch08_lcpc_formwork_solutions.ipynb) · [09](solutions/ch09_vfunnel_lbox_solutions.ipynb) · [10](solutions/ch10_squeeze_btrheom_solutions.ipynb) · [11](solutions/ch11_single_fluid_pipe_solutions.ipynb) · [12](solutions/ch12_twofluid_pumping_solutions.ipynb) · [13](solutions/ch13_particle_migration_solutions.ipynb) · [14](solutions/ch14_ll_identifiability_solutions.ipynb) · [15](solutions/ch15_nozzles_dies_annular_solutions.ipynb) · [16](solutions/ch16_extrudate_swell_solutions.ipynb) · [17](solutions/ch17_multilayer_evp_3dcp_solutions.ipynb) · [18](solutions/ch18_offearth_buckling_solutions.ipynb) · [19](solutions/ch19_reinforced_beams_solutions.ipynb) · [20](solutions/ch20_minimass_fela_solutions.ipynb) · [21](solutions/ch21_aggregate_dem_solutions.ipynb) · [22](solutions/ch22_pipeline_network_solutions.ipynb) · [23](solutions/ch23_upper_bound_fela_solutions.ipynb).

## The package (`engrheoconcrete`)

All 23 physics modules depend solely on **NumPy and SciPy** (verified in CI by an isolated minimal-wheel job from `/tmp`); Matplotlib is lazy-loaded only when `engrheoconcrete.plotting` helpers are accessed.

| Module | Chapter | Purpose |
|---|---|---|
| `engrheoconcrete.constitutive` | 01 | Krieger–Dougherty & Chateau–Ovarlez–Trung packing laws, signed 4-parameter `UnifiedYieldStressFluid`, smooth Papanastasiou regularization, monotonicity ceilings |
| `engrheoconcrete.thixotropy` | 02 | Roussel reversible flocculation + Perrot hydration RK4 solver, common-abscissa cubic-spline hysteresis area, Perzyna EVP step response |
| `engrheoconcrete.couette` | 03 | `CouetteGeometry`, endpoint-desingularized Krieger–Elrod quadrature, Reiner–Riwlin, Casson, Robertson–Stiff, Parabolic & 3-branch Modified Bingham closed forms, $G_\infty(n,\kappa)$ |
| `engrheoconcrete.couette_inverse` | 04 | scale-invariant exact parametric Couette NLLS, Heirman decoupled HB fit, monotone Yeow–Ko–Tang Tikhonov recovery, Skadsem & Heirman datasets |
| `engrheoconcrete.tribometry` | 05 | coaxial two-fluid Couette tribometer forward/inverse solvers, 2D polar finite-volume ribbed-rotor PDE, Wang et al. (2023) `ConTec` benchmark table |
| `engrheoconcrete.slump` | 06 | `SlumpConeGeometry`, Pashias cylindrical slump, 1D conical frustum quadrature & inverse solver, bounded Abrams empirical `*_fit` correlations |
| `engrheoconcrete.spreading` | 07 | Roussel–Coussot arrest profile & capillary yield equation, Huppert $t^{1/8}$ similarity front, conservative 1D axisymmetric viscoplastic lubrication PDE, Peng (2021) table |
| `engrheoconcrete.channel_formwork` | 08 | Roussel `LCPC-Box` analytical sidewall profile, planar channel dam-break PDE, Ovarlez–Roussel passive thixotropic formwork pressure |
| `engrheoconcrete.confined_tests` | 09 | `VFunnelGeometry` quasi-steady efflux ODE + Torricelli limit, 1D L-box lubrication PDE with localized porous-rebar screen drag |
| `engrheoconcrete.squeeze_plastometry` | 10 | Stefan, Scott, Roussel perfect-slip, and general no-slip lubrication squeeze plastometry; `BTRHEOM` parallel-plate closed-form/quadrature torque & inverse fit |
| `engrheoconcrete.pipe_single` | 11 | piezometric modified pressure gradient, 32-pt power-mapped Tozzi–Hartt quadrature, closed-form pipe laws, radial velocity profiles, Weissenberg–Rabinowitsch reconstruction |
| `engrheoconcrete.pipe_twofluid` | 12 | `TwoFluidPipeConfig`, Zhaidarbek & Wang (2023) coaxial two-fluid superposition, Kaplan / Kwon / Khatib–Khayat reductions, 23 Kwon tests & 576 m Burj Khalifa benchmark |
| `engrheoconcrete.sipm` | 13 | Phillips radial shear-induced particle-migration steady BVP, mass-conserving semi-implicit transient PDE, emergent effective lubrication conductance |
| `engrheoconcrete.ll_identifiability` | 14 | wall-slip conductance, multi-diameter Fisher Information Matrix, profile likelihood over $\ell$, scale-invariant delta-method covariance propagation |
| `engrheoconcrete.nozzles_dies` | 15 | Basterfield–Cogswell conical nozzle pressure integration, Navier rectangular Fourier series, quadrant-symmetric 2D FVM viscoplastic die solver, helical annular rotating-shaft solver |
| `engrheoconcrete.swell` | 16 | Giesekus shear/planar-extensional functions, Tanner planar swell, body-fitted `Q2-Q1` free-surface Stokes + SPD Lie-group conformation solvers, Comminal (2018) Tables 3–5 |
| `engrheoconcrete.evp_deposition` | 17 | Updated-Lagrangian `B-bar Q1` multi-layer Perzyna EVP filament deposition, coaxial core–shell pumping memory, Haghighat (2027) printability map |
| `engrheoconcrete.curing_buckling` | 18 | Bessel $J_{-1/3}$ Greenhill self-weight factor, $C^1$ cubic Hermite Suiker wall buckling vs plastic collapse solver, altered-gravity lunar regolith curing (Mollah, 2026) |
| `engrheoconcrete.reinforced_beams` | 19 | frame-invariant orthotropic Rankine–Hill continuum (`CM-2D`) and discrete cohesive-frictional interlayer (`IFM-2D`) + rebar FEM for 3DCP beams (van den Heever, 2022) |
| `engrheoconcrete.truss_fela` | 20 | Constant Force Truss graphic statics, Eurocode 2 Minimass stepped-chord analysis (Coward & Sørensen, 2023), nondimensionalized Sloan 2D Lower-Bound HiGHS LP FELA |
| `engrheoconcrete.aggregate_jamming` | 21 | Fuller–Thompson grading, Roussel et al. (2009) probabilistic rebar filtration, pure-NumPy 2D Velocity-Verlet soft-sphere DEM rebar-gate kernel |
| `engrheoconcrete.pipeline_network` | 22 | serial boom-pump networks (`StraightPipeSegment`, `TaperedReducerSegment`, `ElbowBendSegment`), Wood air-entrained wave speed, 1D MOC dual-piston transient solver |
| `engrheoconcrete.upper_bound_fela` | 23 | Sloan & Kleeman (1995) 2D discontinuous-velocity Upper-Bound FELA, anisotropic directional edge cohesion, coupled `[LB, UB]` duality bracket `bracket_2d_fela_punch` |
| `engrheoconcrete.plotting` | all | lazy-loaded publication Matplotlib styling, Okabe–Ito palette, `panel_label`, and sign-aware `slope_triangle` |
| `engrheoconcrete._validation` | all | shared finite-real, integer (bool-rejecting), array-domain, and NumPy 1.26–2.x `trapezoid` helpers |

## Repository layout

```text
src/engrheoconcrete/   23 minimal-core NumPy+SciPy physics modules + _validation.py + lazy plotting.py
notebooks/             24 executed chapter notebooks (Ch 00 Primer + Parts I-V, Colab-ready)
solutions/             24 executed worked-solution notebooks (72 graded exercises with derivations)
docs/                  MyST book pages (index, interactive_labs, atlas, syllabus, notation, validation, references)
docs/widgets/          5 zero-server client-side HTML5 Canvas + ES6 JS interactive physics virtual labs
docs/images/           2 hero physics GIFs, 2 overview PNGs, and 24 high-DPI chapter verification figures
scripts/               deterministic notebook builders, stratified validator, GIF & overview figure generators
tests/                 180+ atomic physics, widget Node.js parity, notebook hygiene, and regression checks
.github/workflows/     3-OS x Python 3.10-3.13 CI, NumPy 1.26/sdist/isolated-wheel gates & GitHub Pages deploy
myst.yml               Jupyter Book 2 (mystmd) configuration
```

## Companion books

**Rheology, Suspensions & Polymer Fluid Mechanics Series**

| Repository | Focus |
|---|---|
| [computational-rheology-fundamentals](https://github.com/ktwyw/computational-rheology-fundamentals) | *Computational Rheology Trilogy, Vol. I* — constitutive laws, channel flows, linear viscoelastic memory, Prony identifiability, and inverse checks |
| [computational-rheology-applied](https://github.com/ktwyw/computational-rheology-applied) | *Computational Rheology Trilogy, Vol. II* — frame-indifferent tensor models, Brownian dynamics, shear banding, yield-stress ADMM, log-conformation viscoelastic flow, and suspensions |
| [computational-rheology-advanced](https://github.com/ktwyw/computational-rheology-advanced) | *Computational Rheology Trilogy, Vol. III* — viscoelastic PDEs, mixed & spectral elements, curvilinear benchmarks, and mesoscopic melts |
| [rheology-constitutive-laws](https://github.com/ktwyw/rheology-constitutive-laws) | Stress, finite deformation, elastic solids, viscous & yield-stress liquids, and linear & nonlinear viscoelastic constitutive laws across 16 chapters |
| [rheometry-by-computing](https://github.com/ktwyw/rheometry-by-computing) | Rheological measurement, working equations, end/slip/inertia corrections, and signal analysis across 18 chapters |
| [rheology-complex-fluids](https://github.com/ktwyw/rheology-complex-fluids) | Microstructural rheology of dilute & concentrated suspensions, emulsions, colloids, fractal gels, polymer solutions, and entangled melts across 16 chapters |
| **`engrheoconcrete`** *(this repo)* | Foundations primer plus multiscale cementitious suspension rheology, Couette inverse viscometry, slump/flowability lubrication PDEs, discrete rebar jamming DEM, two-fluid pipeline concrete pumping networks & transients, 3D concrete printing buildability, and dual Upper/Lower-Bound convex limit analysis across 24 chapters |

**Related yield-stress & processing companions**

- [generalized-yield-stress-fluids-family](https://github.com/ktwyw/generalized-yield-stress-fluids-family) · [herschel-bulkley-determinant-fit](https://github.com/ktwyw/herschel-bulkley-determinant-fit) · [hb1926](https://github.com/ktwyw/hb1926): initial-guess-free fitting and centenary edition of yield-stress constitutive laws.
- [melt-printing](https://github.com/ktwyw/melt-printing) · [screw-extrusion](https://github.com/ktwyw/screw-extrusion) · [sheet-die-design](https://github.com/ktwyw/sheet-die-design): fluid mechanics and heat transfer of extrusion and filament additive manufacturing.

## Scope and limitations

- **Part I–II & Ch. 21 (Viscometry, Flowability & Rebar Jamming):** `LCPC-Box`, slump-flow, and L-box continuum solvers employ depth-integrated shallow viscoplastic lubrication (`H/R << 1`), complemented in Chapter 21 by Roussel et al. (2009) probabilistic filtration and 2D soft-sphere DEM arch-jamming mechanics; full 3D non-spherical polyhedral aggregate interlocking coupled two-way to free-surface VOF mortar requires dedicated 3D CFD-DEM.
- **Part III & Ch. 22 (Pipeline Pumping Networks & Transients):** Chapters 11–15 and 22 cover steady coaxial two-fluid pumping, radial Phillips particle migration, conical reducers, curved $90^\circ$ elbows, and 1D weakly compressible Method-of-Characteristics dual-piston S-valve transients; 3D secondary Dean vortices inside elbows and water-filtration consolidation blockages in unsaturated porous aggregates remain active 3D multiphase research problems.
- **Part IV & Ch. 23 (3DCP & Certified Dual Limit Analysis):** Planar extrudate swell, `B-bar` multi-layer EVP deposition, 2D reinforced deep-beam FEM, and coupled Sloan Lower-Bound + Sloan–Kleeman Upper-Bound FELA (`bracket_2d_fela_punch`) operate in 2D plane-strain or plane-stress cross-sections designed to execute in seconds on a laptop CPU so every matrix operator and convex duality constraint remains inspectable.

---

## Author

**Yanwei Wang**, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [GitHub @ktwyw](https://github.com/ktwyw) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

## Citing

If you use this open textbook or `engrheoconcrete` in teaching or research, please cite it via [`CITATION.cff`](CITATION.cff) (or click **Cite this repository** in the GitHub sidebar), or:

```bibtex
@software{Wang2027engrheoconcrete,
  author  = {Wang, Yanwei},
  title   = {engrheoconcrete: Computational Rheology and Processing of Concrete — Viscometry, Flowability, Pipeline Pumping, and 3D Printing},
  version = {1.4.4},
  year    = {2027},
  url     = {https://github.com/ktwyw/engrheoconcrete}
}
```

## License

- **Code** (`src/`, `scripts/`, `tests/`, and notebook code cells): [MIT License](LICENSE).
- **Original textbook prose, derivations, animations, and generated figures** (`docs/`, `notebooks/`, `solutions/`): [CC BY 4.0](DATA_LICENSE.md) (excluding quoted third-party experimental and numerical reference tables documented in [DATA_LICENSE.md](DATA_LICENSE.md)).
