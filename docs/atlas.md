# Atlas of the 24 Models, Dimensionless Groups, and Numerical Solvers

Every chapter of *Computational Rheology and Processing of Concrete* introduces a core constitutive model, inverse operator, or PDE/FEM/DEM/LP solver in `engrheoconcrete` (requiring only `numpy` and `scipy` in its physics core) and verifies it against an independent mathematical identity, multi-grid convergence rate, or primary experimental benchmark.

![Architectural roadmap of the 24 chapters and engrheoconcrete solvers across Foundations and Parts I to V](images/curriculum_map.png)

---

## Foundations Primer & Part I — Constitutive Rheology & Inverse Viscometry

| Ch. | Physical Model / Operator | Module & Primary Function | Governing Group(s) | Independent Property Verified |
|:---:|---|---|---|---|
| [00](../notebooks/ch00_foundations_primer.ipynb) | Planar Bingham slit plug-core quadrature & pressure inversion | *from-scratch primer* (`leggauss`, `brentq`) | $Bn, \tau_0^*, Re, \Lambda_{\text{thix}}, \xi_p$ | Split Gauss–Legendre discharge matches $1 - \tfrac{3}{2}\xi_p + \tfrac{1}{2}\xi_p^3$ to $< 10^{-14}$ |
| [01](../notebooks/ch01_suspensions_and_unified_viscoplasticity.ipynb) | Krieger–Dougherty & Chateau–Ovarlez packing; signed 4-parameter yield law | `constitutive`<br>`UnifiedYieldStressFluid` | $\phi/\phi_m$, $A = \mu_p^2 - 4c\tau_0$ | Odd parity $\tau(-\dot{\gamma})=-\tau(\dot{\gamma})$, dilute slope $2.5$, $C^\infty$ Papanastasiou zero limit |
| [02](../notebooks/ch02_thixotropy_and_evp_kinetics.ipynb) | Roussel reversible flocculation + Perrot hydration & Perzyna EVP | `thixotropy`<br>`simulate_roussel_thixotropy` | $\Lambda_{\text{thix}} = \dfrac{A_{\text{thix}} t_{\text{rest}}}{\tau_0}$ | $O(\Delta t^4)$ RK4 order; common-abscissa cubic-spline hysteresis loop area |
| [03](../notebooks/ch03_couette_inverse_and_asymptotics.ipynb) | Desingularized Krieger–Elrod Couette operator & 3-branch Modified Bingham | `couette`<br>`couette_speed_rps` | $\kappa = R_1/R_2$, $G_\infty(n, \kappa)$ | $< 10^{-13}$ match across $A > 0, A = 0, A < 0$ closed forms & Reiner–Riwlin / Casson |
| [04](../notebooks/ch04_partial_plug_tikhonov_and_uncertainty.ipynb) | Partial-plug NLLS & monotone Yeow–Ko–Tang Tikhonov deconvolution | `couette_inverse`<br>`tikhonov_couette_nonparametric` | $R_p/R_2 = \sqrt{T/(2\pi h R_2^2\tau_0)}$ | Skadsem & Saasen (2019) Table 1 exact wall shear rates; Heirman (2009) 31 SCC mixes |
| [05](../notebooks/ch05_vanes_ribs_and_twofluid_tribometry.ipynb) | 2D polar finite-volume ribbed-rotor PDE & coaxial two-fluid tribometry | `tribometry`<br>`solve_2d_polar_ribbed_couette` | $\hat{h}/h$, $\ell / (R_2 - R_1)$ | $O(\Delta r^2)$ convergence onto 1D Margules Couette; Wang et al. (2023) `ConTec` series |

---

## Part II — Physics & Simulation of Flowability Tests

| Ch. | Physical Model / Operator | Module & Primary Function | Governing Group(s) | Independent Property Verified |
|:---:|---|---|---|---|
| [06](../notebooks/ch06_tall_cone_slump_mechanics.ipynb) | 1D hydrostatic conical-frustum slump quadrature & yield-stress inverter | `slump`<br>`conical_slump_1d_exact` | $\tau_0^* = \dfrac{\tau_0}{\rho g H_0}$ | Collapses to Pashias cylindrical identity $1 - 2\tau_0^*[1 - \ln(2\tau_0^*)]$ to $10^{-14}$ at $R_t = R_b$ |
| [07](../notebooks/ch07_slump_flow_spreading_and_t500.ipynb) | Conservative 1D axisymmetric viscoplastic lubrication $T_{500}$ PDE | `spreading`<br>`simulate_axisymmetric_slump_flow_pde` | $\tau_0 V^{1/3}/(\rho g V^{2/3})$, $\gamma_{\text{cap}}$ | Huppert (1982) $t^{1/8}$ Newtonian similarity front & Roussel–Coussot $h_\infty(r)$ arrest dome |
| [08](../notebooks/ch08_lcpc_channel_and_formwork_pressure.ipynb) | Planar `LCPC-Box` sidewall-drag integral & Ovarlez–Roussel formwork pressure | `channel_formwork`<br>`ovarlez_roussel_formwork_pressure` | $z^* = \dfrac{V_{\text{cast}}}{A_{\text{thix}}}\left(\dfrac{\rho g e}{2} - \tau_0\right)$ | Exact hydrostatic limit as $A_{\text{thix}}, \tau_0 \to 0$ and monotone self-supporting plateau $P_{\max}$ |
| [09](../notebooks/ch09_vfunnel_marsh_cone_and_lbox.ipynb) | Quasi-steady V-funnel efflux ODE & 1D L-box porous-rebar lubrication PDE | `confined_tests`<br>`simulate_vfunnel_efflux` | $K_{\text{exit}}$, $\text{PA} = H_2/H_1$ | Exact lossless inviscid Torricelli drainage integral & mass-conserving L-box arrest |
| [10](../notebooks/ch10_squeeze_plastometry_and_btrheom.ipynb) | No-slip / perfect-slip squeeze plastometry & 4-parameter `BTRHEOM` torque | `squeeze_plastometry`<br>`squeeze_force_noslip_lubrication` | $h/R$, $\tau_0 R / (\mu_p V_{\text{sq}})$ | Recovers Stefan (1874), Scott (1931), Covey–Stanmore, and Hu et al. (1996) closed forms |

---

## Part III — Pipeline Concrete Pumping & Printhead Delivery

| Ch. | Physical Model / Operator | Module & Primary Function | Governing Group(s) | Independent Property Verified |
|:---:|---|---|---|---|
| [11](../notebooks/ch11_single_fluid_pipe_and_tozzi_hartt.ipynb) | Power-mapped 32-pt Tozzi–Hartt pipe quadrature & Rabinowitsch derivative | `pipe_single`<br>`q_hp_tozzi_hartt` | $\xi_p = \dfrac{2\tau_0}{G R}$ | $< 10^{-13}$ match to Buckingham–Reiner, Herschel–Bulkley & 3-branch Modified Bingham |
| [12](../notebooks/ch12_twofluid_pumping_unification_and_field.ipynb) | Zhaidarbek & Wang (2023) exact two-fluid coaxial pumping superposition | `pipe_twofluid`<br>`two_fluid_flow_rate` | $\ell / R$, $G^* = \dfrac{2\tau_{0,\text{bulk}}}{R - \ell}$ | Exact Kwon (2013) & Khatib–Khayat (2021) reductions; 23 field tests & $576\,\text{m}$ Burj Khalifa |
| [13](../notebooks/ch13_particle_migration_and_ll_formation.ipynb) | Nonlocal Phillips radial particle-migration steady BVP & transient PDE | `sipm`<br>`simulate_phillips_sipm_transient_pde` | $K_\eta / K_c$, $a / R$ | Cross-sectional solid volume conserved to $10^{-14}$ and $L_2$ convergence onto steady BVP |
| [14](../notebooks/ch14_ll_identifiability_and_error_propagation.ipynb) | Multi-diameter Fisher Information Matrix, profile likelihood & delta CIs | `ll_identifiability`<br>`pumping_ll_fisher_information` | $\mathcal{S}_{\text{LL}} = \ell / \mu_{\text{LL}}$ | Rank-deficiency diagnosis of 1-pipe slip collinearity & $10^{\pm 6}$ `Pa`/`MPa` invariance |
| [15](../notebooks/ch15_nozzles_rectangular_dies_and_annular_mixers.ipynb) | 2D rectangular-die viscoplastic FVM, helical rotating printhead & nozzles | `nozzles_dies`<br>`solve_2d_rectangular_die_viscoplastic` | $Bn_{\text{duct}}$, $Ta = Re_\theta\sqrt{\delta/R_i}$ | $O(h^2)$ convergence to Navier Fourier series, Lamb annulus exact $Q$, rotational unblocking |

---

## Part IV — 3D Concrete Printing & Hardened Mechanics

| Ch. | Physical Model / Operator | Module & Primary Function | Governing Group(s) | Independent Property Verified |
|:---:|---|---|---|---|
| [16](../notebooks/ch16_viscoelastic_extrudate_swell.ipynb) | `Q2-Q1` free-surface Stokes FEM + SPD Lie-group conformation marching | `swell`<br>`solve_viscoelastic_swell` | $Wi = \lambda U / H$, $\beta_s, \alpha_G$ | Pointwise $\det\mathbf{c} > 0$, outlet mass flux $= 1.001$, Comminal et al. (2018) Tables 3–5 |
| [17](../notebooks/ch17_multilayer_evp_and_coreshell_printability.ipynb) | Updated-Lagrangian `B-bar Q1` Perzyna EVP multi-layer filament deposition | `evp_deposition`<br>`simulate_multilayer_3dcp` | $U_{\text{ext}}/V_{\text{print}}$, $\tau_0 / (\rho g h)$ | Incompressible cross-section area drift $0.03\%$; Spangenberg (2021) & Haghighat (2027) |
| [18](../notebooks/ch18_curing_offearth_3dp_and_wall_buckling.ipynb) | $C^1$ cubic Hermite Suiker self-weight wall buckling & off-Earth curing | `curing_buckling`<br>`solve_suiker_wall_stability` | $\lambda_{\text{Gr}} = 7.83735$, $g / g_\oplus$ | $O(h^4)$ convergence onto exact Bessel $J_{-1/3}$ Greenhill height; Mollah (2026) LMS-1 |
| [19](../notebooks/ch19_reinforced_3dcp_beams_and_interlayers.ipynb) | Orthotropic Rankine–Hill (`CM-2D`) vs discrete cohesive-interlayer (`IFM-2D`) FEM | `reinforced_beams`<br>`solve_beam_fem` | $f_{ty}/f_{tx}$, $G_{f,I}/G_{f,II}$ | $SO(2)$ arbitrary-angle frame invariance to $10^{-14}$; van den Heever (2022) `C1–C3` |
| [20](../notebooks/ch20_minimass_graphic_statics_and_convex_fela.ipynb) | Minimass Constant Force Truss graphic statics & Sloan 2D Lower-Bound FELA | `truss_fela`<br>`solve_2d_lower_bound_fela_punch` | $N_c^{\text{LB}} \le 2 + \pi$, $c_{\text{int}}/c_u$ | Maxwell reciprocal nodal closure $10^{-16}\,\text{N}$; Coward & Sørensen (2023) `Beams 1–3` |

---

## Part V — Capstone Extensions: Discrete Jamming, Boom Networks & Dual Limit Analysis

| Ch. | Physical Model / Operator | Module & Primary Function | Governing Group(s) | Independent Property Verified |
|:---:|---|---|---|---|
| [21](../notebooks/ch21_aggregate_jamming_and_rebar_dem.ipynb) | Roussel (2009) Poisson rebar filtration & 2D Velocity-Verlet soft-sphere DEM | `aggregate_jamming`<br>`simulate_rebar_gate_dem` | $b / D_{\max}$, $\Lambda_{\text{haz}} V$, $e_n(\zeta)$ | Momentum ($10^{-14}$), symplectic energy ($10^{-4}$), analytical restitution $e_n(\zeta)$, arch jamming ($D_{\max}<b$) |
| [22](../notebooks/ch22_pipeline_networks_and_transients.ipynb) | Serial boom-pump circuits (reducers + $90^\circ$ elbows) & 1D MOC piston transients | `pipeline_network`<br>`simulate_1d_moc_piston_pumping` | $R_b / R$, $\alpha_{\text{air}}$, $B = \rho c_{\text{wave}} / A$ | Exact steady collapse onto Zhaidarbek–Wang drop ($< 10^{-13}$), S-valve ripple damping, scale invariance |
| [23](../notebooks/ch23_upper_bound_fela_and_duality.ipynb) | Sloan–Kleeman 2D discontinuous-velocity Upper-Bound FELA & dual bracket | `upper_bound_fela`<br>`bracket_2d_fela_punch` | $N_c^{\text{LB}} \le N_c^* \le N_c^{\text{UB}}$, $\Delta_{\text{dual}}$ | Certified two-sided Prandtl ($2+\pi$) & weak-interlayer 3DCP brackets ($0.26\%$ midpoint err; laminate $\to 4.0$) |
