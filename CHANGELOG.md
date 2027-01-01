# Changelog

All notable changes to `engrheoconcrete` are documented in this file.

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
