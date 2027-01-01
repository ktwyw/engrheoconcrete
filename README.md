# `engrheoconcrete`: Computational Rheology and Mechanics of Concrete

**Flowability Tests, Pipeline Pumping, and 3D Printing — A Learning-by-Computing Open Textbook**

**Author:** Yanwei Wang ([wangyanwei@gmail.com](mailto:wangyanwei@gmail.com), ORCID: [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833))  
**Affiliation:** School of Engineering, Nazarbayev University, Astana, Kazakhstan  
**Licenses:** MIT (software) and CC BY 4.0 (original textbook prose and generated figures; see [DATA_LICENSE.md](DATA_LICENSE.md))

---

## Overview

`engrheoconcrete` is a 20-chapter executable MyST Book and minimal-core Python package (`numpy`, `scipy`) guiding engineers, graduate students, and researchers from **multiscale suspension rheology and inverse viscometry** through **laboratory and field flowability tests** and **two-fluid pipeline concrete pumping** to **3D concrete printing and hardened structural mechanics**.

Every chapter follows the **Learning by Computing** methodology (*Physics First -> Equations Second -> Inside the Algorithm Third*), pairing first-principles derivations with transparent NumPy/SciPy implementations, falsifiable four-tier verification checks, and three graded computational exercises with executed worked solutions in `solutions/`.

### Four-Part, 20-Chapter Curriculum

| Part | Chapters | Physical and Algorithmic Scope | Status |
| :--- | :--- | :--- | :--- |
| **Part I: Constitutive Rheology & Inverse Viscometry** | **Ch 01–05** | Multiscale packing, signed 4-parameter yield-stress law, Roussel thixotropy & Perzyna EVP, Krieger–Elrod Couette inverse theory, 3-branch Modified Bingham, partial-plug & Tikhonov nonparametric recovery, 2D polar ribbed-rotor PDE, and two-fluid rotational tribometry | **Complete & Certified (`10/10` notebooks)** |
| **Part II: Physics & Simulation of Flowability Tests** | **Ch 06–10** | Tall-cone slump asymptotics, axisymmetric viscoplastic lubrication spreading + surface tension & $T_{500}$ dynamics, planar `LCPC-Box` & thixotropic formwork pressure, V-funnel efflux & porous-rebar L-box passing ability, squeeze-flow & `BTRHEOM` plastometry | **Complete & Certified (`10/10` notebooks)** |
| **Part III: Pipeline Pumping & Printhead Delivery** | **Ch 11–15** | Single-fluid power-mapped Tozzi–Hartt operator, Zhaidarbek & Wang (2023) two-fluid superposition unifying classical models across 350 m / 548 m & 576 m Burj Khalifa pipelines, Phillips radial SIPM, 2-pipe LL identifiability, 2D rectangular dies & helical annular mixers | **Complete & Certified (`10/10` notebooks)** |
| **Part IV: 3D Concrete Printing & Hardened Mechanics** | **Ch 16–20** | `Q2-Q1` viscoelastic extrudate swell, `B-bar Q1` multi-layer EVP + core–shell pumping memory, altered-gravity curing & Suiker/Greenhill wall buckling vs collapse, `CM-2D`/`IFM-2D` reinforced 3DCP beams, Minimass graphic statics & Sloan 2D Lower-Bound FELA | **Complete & Certified (`10/10` notebooks)** |

---

## 20-Chapter Verification Gallery

### Part I · Constitutive Rheology & Inverse Viscometry (Chapters 01–05)

| Chapter | Verification Figure (click for full resolution) | Tier Classification |
| :--- | :--- | :--- |
| **Ch 01** · [ch01_suspensions_and_unified_viscoplasticity.ipynb](notebooks/ch01_suspensions_and_unified_viscoplasticity.ipynb) | [<img src="docs/images/ch01_unified_viscoplasticity.png" width="400" alt="Chapter 01 unified viscoplasticity"/>](docs/images/ch01_unified_viscoplasticity.png) | **Tier 1** signed parity & packing laws; **Tier 3** Heirman (2009) `SCC24` series |
| **Ch 02** · [ch02_thixotropy_and_evp_kinetics.ipynb](notebooks/ch02_thixotropy_and_evp_kinetics.ipynb) | [<img src="docs/images/ch02_thixotropy_and_evp.png" width="400" alt="Chapter 02 thixotropy and EVP"/>](docs/images/ch02_thixotropy_and_evp.png) | **Tier 1** $O(\Delta t^4)$ RK4 convergence, spline hysteresis & Perzyna EVP startup |
| **Ch 03** · [ch03_couette_inverse_and_asymptotics.ipynb](notebooks/ch03_couette_inverse_and_asymptotics.ipynb) | [<img src="docs/images/ch03_couette_inverse_asymptotics.png" width="400" alt="Chapter 03 Couette inverse and asymptotics"/>](docs/images/ch03_couette_inverse_asymptotics.png) | **Tier 1** 3-branch Mod-Bingham & $G_\infty(n,\kappa)$ asymptote; **Tier 2** Heirman bias |
| **Ch 04** · [ch04_partial_plug_tikhonov_and_uncertainty.ipynb](notebooks/ch04_partial_plug_tikhonov_and_uncertainty.ipynb) | [<img src="docs/images/ch04_tikhonov_and_partial_plug.png" width="400" alt="Chapter 04 Tikhonov and partial plug"/>](docs/images/ch04_tikhonov_and_partial_plug.png) | **Tier 1** partial-plug profiles; **Tier 2** Tikhonov recovery; **Tier 3** SCC 95% CIs |
| **Ch 05** · [ch05_vanes_ribs_and_twofluid_tribometry.ipynb](notebooks/ch05_vanes_ribs_and_twofluid_tribometry.ipynb) | [<img src="docs/images/ch05_ribbed_pde_and_tribometry.png" width="400" alt="Chapter 05 2D polar ribbed PDE and tribometry"/>](docs/images/ch05_ribbed_pde_and_tribometry.png) | **Tier 1** $O(\Delta r^2)$ 2D polar PDE & 2-fluid superposition; **Tier 2** LL recovery |

### Part II · Physics & Simulation of Flowability Tests (Chapters 06–10)

| Chapter | Verification Figure (click for full resolution) | Tier Classification |
| :--- | :--- | :--- |
| **Ch 06** · [ch06_tall_cone_slump_mechanics.ipynb](notebooks/ch06_tall_cone_slump_mechanics.ipynb) | [<img src="docs/images/ch06_tall_cone_slump.png" width="400" alt="Chapter 06 tall cone slump"/>](docs/images/ch06_tall_cone_slump.png) | **Tier 1** Pashias cylindrical identity; **Tier 3** bounded Abrams `*_fit` models |
| **Ch 07** · [ch07_slump_flow_spreading_and_t500.ipynb](notebooks/ch07_slump_flow_spreading_and_t500.ipynb) | [<img src="docs/images/ch07_slump_flow_and_t500.png" width="400" alt="Chapter 07 slump flow and T500"/>](docs/images/ch07_slump_flow_and_t500.png) | **Tier 1** Huppert $t^{1/8}$ & Roussel–Coussot arrest PDE; **Tier 3** Peng (2021) pastes |
| **Ch 08** · [ch08_lcpc_channel_and_formwork_pressure.ipynb](notebooks/ch08_lcpc_channel_and_formwork_pressure.ipynb) | [<img src="docs/images/ch08_lcpc_and_formwork.png" width="400" alt="Chapter 08 LCPC box and formwork pressure"/>](docs/images/ch08_lcpc_and_formwork.png) | **Tier 1** `LCPC-Box` sidewall PDE arrest & Ovarlez–Roussel hydrostatic limit |
| **Ch 09** · [ch09_vfunnel_marsh_cone_and_lbox.ipynb](notebooks/ch09_vfunnel_marsh_cone_and_lbox.ipynb) | [<img src="docs/images/ch09_vfunnel_and_lbox.png" width="400" alt="Chapter 09 V-funnel and L-box"/>](docs/images/ch09_vfunnel_and_lbox.png) | **Tier 1** inviscid Torricelli efflux limit & Vasilic–Roussel porous-rebar L-box PDE |
| **Ch 10** · [ch10_squeeze_plastometry_and_btrheom.ipynb](notebooks/ch10_squeeze_plastometry_and_btrheom.ipynb) | [<img src="docs/images/ch10_squeeze_and_btrheom.png" width="400" alt="Chapter 10 squeeze plastometry and BTRHEOM"/>](docs/images/ch10_squeeze_and_btrheom.png) | **Tier 1** Stefan Newtonian, Scott power-law & `BTRHEOM` closed-form identities |

### Part III · Pipeline Concrete Pumping & Printhead Delivery (Chapters 11–15)

| Chapter | Verification Figure (click for full resolution) | Tier Classification |
| :--- | :--- | :--- |
| **Ch 11** · [ch11_single_fluid_pipe_and_tozzi_hartt.ipynb](notebooks/ch11_single_fluid_pipe_and_tozzi_hartt.ipynb) | [<img src="docs/images/ch11_single_fluid_pipe.png" width="400" alt="Chapter 11 single fluid pipe"/>](docs/images/ch11_single_fluid_pipe.png) | **Tier 1** power-mapped Tozzi–Hartt vs closed forms & Rabinowitsch inversion |
| **Ch 12** · [ch12_twofluid_pumping_unification_and_field.ipynb](notebooks/ch12_twofluid_pumping_unification_and_field.ipynb) | [<img src="docs/images/ch12_twofluid_pumping.png" width="400" alt="Chapter 12 two-fluid pumping"/>](docs/images/ch12_twofluid_pumping.png) | **Tier 1** Zhaidarbek–Wang unification; **Tier 3** 23 Kwon tests & 576 m Burj Khalifa |
| **Ch 13** · [ch13_particle_migration_and_ll_formation.ipynb](notebooks/ch13_particle_migration_and_ll_formation.ipynb) | [<img src="docs/images/ch13_particle_migration_sipm.png" width="400" alt="Chapter 13 particle migration SIPM"/>](docs/images/ch13_particle_migration_sipm.png) | **Tier 1** transient SIPM PDE convergence to exact steady Phillips radial invariant |
| **Ch 14** · [ch14_ll_identifiability_and_error_propagation.ipynb](notebooks/ch14_ll_identifiability_and_error_propagation.ipynb) | [<img src="docs/images/ch14_ll_identifiability.png" width="400" alt="Chapter 14 LL identifiability"/>](docs/images/ch14_ll_identifiability.png) | **Tier 2** 1-pipe vs 2-pipe profile likelihood & Monte-Carlo-verified 95% pumping CI |
| **Ch 15** · [ch15_nozzles_rectangular_dies_and_annular_mixers.ipynb](notebooks/ch15_nozzles_rectangular_dies_and_annular_mixers.ipynb) | [<img src="docs/images/ch15_nozzles_dies_and_annular.png" width="400" alt="Chapter 15 nozzles dies and annular mixers"/>](docs/images/ch15_nozzles_dies_and_annular.png) | **Tier 1** $O(h^2)$ 2D rectangular die vs Navier series & helical yield unblocking |

### Part IV · 3D Concrete Printing & Hardened Mechanics (Chapters 16–20)

| Chapter | Verification Figure (click for full resolution) | Tier Classification |
| :--- | :--- | :--- |
| **Ch 16** · [ch16_viscoelastic_extrudate_swell.ipynb](notebooks/ch16_viscoelastic_extrudate_swell.ipynb) | [<img src="docs/images/ch16_extrudate_swell.png" width="400" alt="Chapter 16 viscoelastic extrudate swell"/>](docs/images/ch16_extrudate_swell.png) | **Tier 1** SPD Lie-group $\det\mathbf{c} > 0$; **Tier 3** Comminal (2018) Tables 3–5 |
| **Ch 17** · [ch17_multilayer_evp_and_coreshell_printability.ipynb](notebooks/ch17_multilayer_evp_and_coreshell_printability.ipynb) | [<img src="docs/images/ch17_multilayer_evp_3dcp.png" width="400" alt="Chapter 17 multi-layer EVP 3DCP"/>](docs/images/ch17_multilayer_evp_3dcp.png) | **Tier 1** `B-bar` area conservation; **Tier 2** core–shell synthesis; **Tier 3** Spangenberg (2021) & Haghighat (2027) |
| **Ch 18** · [ch18_curing_offearth_3dp_and_wall_buckling.ipynb](notebooks/ch18_curing_offearth_3dp_and_wall_buckling.ipynb) | [<img src="docs/images/ch18_offearth_and_wall_buckling.png" width="400" alt="Chapter 18 off-Earth 3DP and wall buckling"/>](docs/images/ch18_offearth_and_wall_buckling.png) | **Tier 1** $O(h^4)$ Hermite Greenhill buckling; **Tier 3** Mollah (2026) lunar curing |
| **Ch 19** · [ch19_reinforced_3dcp_beams_and_interlayers.ipynb](notebooks/ch19_reinforced_3dcp_beams_and_interlayers.ipynb) | [<img src="docs/images/ch19_reinforced_3dcp_beams.png" width="400" alt="Chapter 19 reinforced 3DCP beams"/>](docs/images/ch19_reinforced_3dcp_beams.png) | **Tier 1** $SO(2)$ Rankine–Hill rotation invariance; **Tier 3** `C1–C3` deep beams |
| **Ch 20** · [ch20_minimass_graphic_statics_and_convex_fela.ipynb](notebooks/ch20_minimass_graphic_statics_and_convex_fela.ipynb) | [<img src="docs/images/ch20_minimass_and_fela.png" width="400" alt="Chapter 20 Minimass graphic statics and FELA"/>](docs/images/ch20_minimass_and_fela.png) | **Tier 1** CFT equilibrium & Sloan FELA $\le 2+\pi$; **Tier 3** Minimass `Beams 1–3` |

---

## Quick Start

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

### Installation and Verification

```powershell
# Minimal core install (numpy + scipy only; zero matplotlib dependency)
python -m pip install .

# Development install with testing and plotting extras
python -m pip install -e ".[test]"
python -m pytest -v
```
