# Changelog

All notable changes to `engrheoconcrete` are documented in this file.

## [1.3.0] - 2027-01-01

### Added
- **Part V Capstone Curriculum (`Chapters 21–23`, `Solutions 21–23`, `48` total executed notebooks, `72` solved exercises):** Closed the three multiphase, network-transient, and dual-plasticity scope boundaries identified in `README.md`:
  - **Chapter 21 (`aggregate_jamming.py`, `ch21_aggregate_jamming_and_rebar_dem.ipynb`):** Multi-class Roussel, Nguyen, Yazoghli & Coussot (2009) probabilistic rebar filtration hazard model paired with a pure-NumPy 2D Cundall & Strack (1979) Velocity-Verlet soft-sphere DEM kernel resolving multi-grain frictional arch jamming across steel rebar cages.
  - **Chapter 22 (`pipeline_network.py`, `ch22_pipeline_networks_and_transients.ipynb`):** Composable boom-pump circuit hydraulics (`StraightPipeSegment`, `TaperedReducerSegment`, `ElbowBendSegment` with curvature lubrication-thinning and equivalent straight length $L_{\text{eq}}$) coupled with Wood's air-entrained mixture wave speed and a fixed-grid 1D Method-of-Characteristics (Wylie, Streeter & Suo, 1993) dual-piston S-valve transient solver.
  - **Chapter 23 (`upper_bound_fela.py`, `ch23_upper_bound_fela_and_duality.ipynb`):** Sloan & Kleeman (1995) 2D discontinuous-velocity kinematic Upper-Bound FELA with circumscribed outer yield polygons and exact anisotropic directional edge cohesion $c_{\text{edge}}(\mathbf{n}_f; c_{\text{int}}/c_u)$, paired with Chapter 20's Lower-Bound solver in `bracket_2d_fela_punch` to certify $N_c^{\text{LB}} \le N_c^* \le N_c^{\text{UB}}$ across isotropic Prandtl ($2 + \pi$) and weak-interlayer 3DCP regimes.
- **Expanded Verification & Documentation (`tests/test_part5_extensions.py`, `scripts/validate.py`, `docs/validation.md`, `docs/notation.md`, `docs/references.md`):** Added `17` atomic Part V falsifiability tests (`171` total `pytest -W error` checks), expanded `docs/validation.md` to `37` stratified checks across `Chapters 00–23`, added Section 5 to `docs/notation.md`, and expanded `docs/references.md` to `93` primary references.

## [1.2.0] - 2027-01-01

### Added
- **Zero-Server Interactive Browser Virtual Labs (`docs/widgets/*.html`, `docs/interactive_labs.md`, `Ch 03, 07, 12, 18`):** Added four self-contained client-side HTML5 Canvas + ES6 JavaScript physics explorers embedded both in a dedicated **Interactive Virtual Labs** page on the MyST website and inline inside Chapters `03`, `07`, `12`, and `18`:
  1. **Coaxial Couette Partial-Plug & Inverse Viscometry Explorer (`Part I`)** — desingularized Gauss–Legendre Krieger–Elrod quadrature, partial-plug ring visualization, and Heirman decoupling comparison across `ConTec Visco5`, `ICAR Vane`, and `Anton Paar CC27`.
  2. **Axisymmetric Slump-Flow $T_{500}$ & Roussel–Coussot Yield-Arrest Explorer (`Part II`)** — real-time conservative 1D upwind viscoplastic lubrication finite-volume PDE with live $T_{500}$ detection and analytical arrest-dome overlay.
  3. **Two-Fluid Coaxial Pipeline Concrete Pumping Explorer (`Part III`)** — exact Zhaidarbek & Wang (2023) `DN125` velocity profiles and $Q(G)$ characteristics across `Case I` (`CVC` rigid plug) and `Case II` (`SCC` sheared bulk) vs Extended Kaplan and single-fluid no-LL limits.
  4. **Suiker 3DCP Wall Buckling vs Plastic Collapse Explorer (`Part IV`)** — client-side 1D $C^1$ cubic Hermite self-weight buckling eigensolver and thixotropic plastic collapse phase map across Earth ($9.81\,\text{m/s}^2$), Mars ($3.71\,\text{m/s}^2$), and Moon ($1.62\,\text{m/s}^2$) gravities.
- **Part IV 3DCP Hero Animation (`docs/images/printing_and_buckling.gif`, `scripts/make_animations.py`):** Added a reproducible 31-frame dual-panel companion animation pairing 3-layer Updated-Lagrangian `B-bar Q1` Perzyna EVP squeeze plastification (`Ch 17`) with terrestrial vs lunar self-weight wall stability (`Ch 18`).
- **Cross-Language JavaScript-vs-Python Physics Parity Suite (`tests/test_widgets_and_animations.py`):** Added automated Node.js verification asserting quantitative parity between all four client-side JavaScript physics engines and `engrheoconcrete`'s Python solvers alongside animated GIF integrity checks.

## [1.1.1] - 2027-01-01

### Added
- **Foundations Primer Notation & Stratified Validation Coverage (`docs/notation.md`, `scripts/validate.py`, `docs/validation.md`):** Added Section `0. Foundations Primer & Core Dimensionless Groups (Chapter 00)` ($Bn, \tau_0^*, Re, \Lambda_{\text{thix}}, \eta_{\text{app}}, \xi_p$) to `docs/notation.md` and added a Tier 1 planar Bingham slit quadrature verification row (`Ch 00`, `< 1e-14`) to `scripts/validate.py` (`34` reproducible stratified checks across `Chapters 00–20`).
- **100% Public-API Direct Unit-Test Coverage (`tests/test_part1..4_*.py`):** Added direct atomic `pytest` checks for `kaplan_2005_piecewise_linear_pressure_gradient`, `KWON_2013_FIELD_TESTS` (all 23 full-scale field pumping tests), `ZHAIDARBEK_2023_TABLE1`, `tanner_planar_swell`, `solve_fully_developed_inlet`, `SYNTHETIC_CORESHELL_MORTARS`, `HAGHIGHAT_2027_PRINTABLE_PASTES`, `GREENHILL_SELF_WEIGHT_FACTOR`, `CELESTIAL_BODIES`, `concrete_properties_from_cube`, `compute_stepped_chord_capacity_curve`, and lazy-loaded `.plotting` helpers (`PALETTE`, `set_plot_style`, `panel_label`, `slope_triangle`).

### Fixed
- **Closed-Form Helper Input-Validation Symmetry (`squeeze_plastometry.py`, `pipe_twofluid.py`, `truss_fela.py`):** Added explicit `ValueError` domain guards for non-physical negative/zero parameters in `stefan_newtonian_squeeze_force`, `scott_powerlaw_squeeze_force`, `kaplan_2005_piecewise_linear_pressure_gradient`, and `concrete_properties_from_cube`.
- **Documentation Chapter & Notebook Counts (`CONTRIBUTING.md`, `docs/references.md`):** Updated `CONTRIBUTING.md` (`42` executed `.ipynb` files) and `docs/references.md` (`Chapters 00–20`) to reflect the 21-chapter `v1.1` curriculum.

## [1.1.0] - 2027-01-01

### Added
- **Zero-Prerequisite `Chapter 00` Foundations Primer & Worked Solutions (`notebooks/ch00_foundations_primer.ipynb`, `solutions/ch00_foundations_solutions.ipynb`, `docs/images/ch00_foundations_primer.png`):** Added a dedicated onboarding chapter introducing yield stress $\tau_0$ and Pascal magnitudes in fresh vs hardened concrete, sliding-trowel stress vs apparent viscosity $\eta_{\text{app}}(\dot{\gamma})$, the four governing dimensionless numbers ($Bn, \tau_0^*, Re, \Lambda_{\text{thix}}$), exact planar-slit plug flow, a 10-minute NumPy/SciPy survival kit (`np.where`, `leggauss`, `brentq`), and 3 graded beginner exercises (`63` total solved exercises across `42` executed notebooks).
- **Three Guided Reading Tracks (`docs/index.md`, `README.md`, `myst.yml`):** Added tailored study pathways for **Track A (Undergraduate & Beginner Core)**, **Track B (Concrete Lab, Pumping & 3DCP Engineer)**, and **Track C (Graduate Computational Mechanics & Research)**.
- **"Physical Picture First" Openers, Two-Tier "Advanced Deep Dive" Layering & Exercise Difficulty Tags Across All 20 Chapters (`Ch 01–20`):** Added plain-language everyday physical intuition openers with real-world order-of-magnitude numbers at the start of every chapter, modularized specialized mathematical derivations and PDE/FEM/LP discretizations under clearly signposted **`Advanced Deep Dive`** subsections (so Track A students can skim them on first reading while preserving 100% of research-grade rigor), and labeled all 63 exercises with `[Warm-Up]`, `[Core]`, and `[Advanced]` progression tags.

## [1.0.1] - 2027-01-01

### Fixed
- **MyST Table & Heading Rendering (`docs/notation.md`, `Ch 07`, `Sol 07`):** Replaced raw vertical bars `|...|` inside Markdown table math in `docs/notation.md` with `\lvert ... \rvert` so all four columns render intact on `/notation/`, and replaced raw `$T_{500}$` / backticked acronyms inside `# Chapter` H1 headings so browser `<title>` tags and MyST `<h1>` titles render cleanly without stripped math delimiters.
- **Worked-Solution URL Slugs & Interactive Colab Launch Links (`scripts/_nb_common.py`, `notebooks/`, `solutions/`, `myst.yml`):** Standardized all 20 worked-solution filenames to concise $\le 35$-character stems (`ch01_suspensions_solutions.ipynb` through `ch20_minimass_fela_solutions.ipynb`) eliminating MyST 50-character URL truncation, and added one-click **Open in Google Colab** links to all 40 chapter and worked-solution headers.
- **MyST Web Homepage & Validation Table Typography (`docs/index.md`, `scripts/validate.py`, `docs/validation.md`):** Embedded the dual-panel `slump_and_pumping.gif` hero animation, 4-part curriculum summary table, and Quick-Start snippet on the MyST web book landing page, and formatted observable formulas and physical units with KaTeX math in `docs/validation.md`.

## [1.0.0] - 2027-01-01

### Added
- **Live Jupyter Book 2 (MyST) Site & Automated GitHub Pages Deployment:** Configured `.github/workflows/book.yml` and expanded `myst.yml` to publish all 20 executed chapters, all 20 worked-solution notebooks (60 solved exercises), [Notation](docs/notation.md), [Independent Validation Checks](docs/validation.md), and the 89-entry [Primary Bibliography](docs/references.md) at `https://ktwyw.github.io/engrheoconcrete/`.
- **Physics-in-Motion Hero Animation (`scripts/make_animations.py`):** Added reproducible dual-panel concrete rheology animation (`docs/images/slump_and_pumping.gif`) coupling 1D axisymmetric viscoplastic slump-flow arrest (`Ch 07`) with Zhaidarbek–Wang two-fluid coaxial pipeline concrete pumping (`Ch 12`).
- **From-Scratch "Inside the Algorithm" Walkthroughs & Per-Exercise Solution Derivations:** Added transparent plain-NumPy/SciPy algorithm implementations in Section 3 across all 20 chapters prior to package calls, and added `### Exercise k — Strategy & Derivation` Markdown sections across all 20 worked-solution notebooks (`solutions/`).
- **Stratified Validation & Falsifiability Suites (`scripts/validate.py`, `tests/`):** Expanded atomic `pytest` coverage across Parts I–IV (signed parity, $SO(2)$ rotation invariance, $10^{\pm 6}$ `Pa` $\leftrightarrow$ `MPa` unit-scale invariance, multi-grid convergence rates, minimal-core Matplotlib isolation, and automated bibliography citation completeness).
- **Documentation & Governance:** Added `docs/notation.md`, `docs/validation.md`, `CONTRIBUTING.md`, expanded `docs/references.md` (`89` primary sources including Basterfield et al. 2005, Cogswell 1972, Liu & Mei 1989, Roussel 2006b, and Schowalter & Christensen 1998), and aligned `README.md` with the flagship Computational Rheology series.

### Fixed
- **Constitutive Monotonicity & Smooth Regularization (`constitutive.py`):** Guarded `monotonicity_ceiling_gdot` at $n = 1$ and $0 < n < 1$ when $K < 0$, rejected non-physical decreasing parametrizations near $\dot{\gamma} \to 0^+$, and replaced the branch-switched Papanastasiou viscosity with exact $C^\infty$ `-expm1(-x)/x`.
- **Passive Thixotropic Formwork Pressure (`channel_formwork.py`):** Capped passive wall-shear mobilization at the Ovarlez–Roussel self-supporting depth $z^*$ so $P_{\mathrm{lat}}(z)$ plateaus physically ($dP_{\mathrm{lat}}/dz \ge 0$) rather than bending downward past $z^*$.
- **Unit-Scale Invariance & Quadrature Desingularization (`couette.py`, `couette_inverse.py`, `tribometry.py`, `squeeze_plastometry.py`, `ll_identifiability.py`, `truss_fela.py`):**
  - Enabled $u^m$ endpoint power mapping for fractional $n > 1$ (shear-thickening SCC) in partial-plug Couette and slit quadrature (`< 1e-14` accuracy).
  - Enforced exact monotonicity ($\mathbf{g} = \mathbf{L}\boldsymbol{\delta}, \boldsymbol{\delta} \ge \mathbf{0}$) in Yeow–Ko–Tang Tikhonov nonparametric inversion.
  - Eliminated hardcoded `Pa` bounds, seeds, and perturbation floors across all inverse solvers and nondimensionalized the Sloan (1988) discontinuous-stress Lower-Bound FELA HiGHS LP by $c_u$ (`cohesion_cu = 1 MPa` solves in `< 0.15 s` with 0-ULP scale invariance).
  - Fixed Fisher Information Matrix singular-eigenvalue handling and relative flow-rate weighting in `pumping_ll_fisher_information` so single-pipe collinearity properly exhibits divergent uncertainty relative to dual-diameter circuits.
- **Viscoelastic Extrudate Swell, Multi-Layer EVP & Reinforced 3DCP Beams (`swell.py`, `evp_deposition.py`, `curing_buckling.py`, `reinforced_beams.py`):**
  - Preserved true viscometric wall normal stress entering the die lip and unified split-stress velocity-gradient projection in `solve_viscoelastic_swell`, ensuring convergent, monotonic swell and `< 1.5%` mass-flux conservation across $Wi \in [0, 2.5]$ on both default and custom grids.
  - Replaced post-hoc nozzle-pressure rescaling in `evp_deposition.py` with direct platen nodal reaction equilibrium, physical CFL time sub-stepping in `curing_buckling.py`, and consistent Rankine–Hill continuum/interlayer softening in `reinforced_beams.py`.
- **Visual Figure Refinements:** Eliminated all legend–curve overlaps, unarrested comparison curves, missing Mosolov corner dead-zone contours, and discrete scatter gaps across `docs/images/ch01_*.png`–`ch20_*.png`.

## [0.1.0] - 2027-01-01
### Added
- Initial 20-chapter, 4-part `engrheoconcrete` curriculum, minimal-core Python package (`numpy`, `scipy`), and 40 executed notebooks.
