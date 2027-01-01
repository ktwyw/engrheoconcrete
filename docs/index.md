# Computational Rheology and Mechanics of Concrete

**Flowability Tests, Pipeline Pumping, and 3D Printing — A Learning-by-Computing Open Textbook**

**Author:** Yanwei Wang, School of Engineering, Nazarbayev University, Astana, Kazakhstan · [wangyanwei@gmail.com](mailto:wangyanwei@gmail.com) · [NU Researcher Profile](https://research.nu.edu.kz/en/persons/yanwei-wang/) · [GitHub @ktwyw](https://github.com/ktwyw) · ORCID [0000-0002-8488-9833](https://orcid.org/0000-0002-8488-9833)

---

## Scope and Philosophy

Fresh cementitious materials traverse four coupled mechanical regimes between mixing and structural service. This 20-chapter executable book and minimal-core Python package (`engrheoconcrete`, requiring only `numpy` and `scipy` in its physics core) develops each regime from governing conservation and constitutive equations, implements every numerical operator transparently from scratch, and checks every prediction against independent analytical limits, multi-grid convergence rates, and primary experimental datasets:

1. **Part I — Constitutive Rheology and Inverse Viscometry (Chapters 01–05):** Multiscale suspension packing (Krieger–Dougherty and Chateau–Ovarlez–Trung homogenization), the signed 4-parameter yield-stress constitutive equation, reversible Roussel thixotropy and Perzyna elasto-visco-plasticity, exact Krieger–Elrod coaxial-cylinder inverse theory and 3-branch Modified Bingham asymptotics, partial-plug and monotone Yeow–Ko–Tang Tikhonov nonparametric recovery, 2D polar ribbed-rotor PDEs, and two-fluid rotational tribometry.
2. **Part II — Physics and Simulation of Flowability Tests (Chapters 06–10):** Tall-cone and Pashias slump mechanics, shallow axisymmetric viscoplastic lubrication spreading with capillary surface tension and $T_{500}$ dynamics, planar `LCPC-Box` channel arrest and Ovarlez–Roussel thixotropic formwork pressure, V-funnel efflux and L-box rebar passing ability, and Stefan/Scott squeeze-flow plus `BTRHEOM` parallel-plate plastometry.
3. **Part III — Pipeline Concrete Pumping and Printhead Delivery (Chapters 11–15):** Single-fluid power-mapped Tozzi–Hartt quadrature and Weissenberg–Rabinowitsch reconstruction, Zhaidarbek & Wang (2023) exact two-fluid coaxial superposition unifying classical pumping models across 23 full-scale 350/548 m horizontal circuits and the 576 m vertical Burj Khalifa test, Phillips radial shear-induced particle migration, multi-diameter Fisher/profile-likelihood lubrication-layer identifiability, and 2D rectangular dies plus helical rotating-shaft printheads.
4. **Part IV — 3D Concrete Printing and Hardened Mechanics (Chapters 16–20):** Free-surface `Q2-Q1` Taylor–Hood viscoelastic extrudate swell, Updated-Lagrangian `B-bar Q1` elasto-visco-plastic multi-layer deposition with coaxial core–shell pumping shear memory, altered-gravity regolith curing and $O(h^4)$ Hermite self-weight wall buckling versus plastic collapse, frame-invariant Rankine–Hill continuum versus discrete cohesive-interlayer reinforced 3DCP beams, and Minimass Constant Force Truss graphic statics with Sloan 2D discontinuous-stress Lower-Bound Finite-Element Limit Analysis.

---

## How to Use This Book

- **Browse online:** Every chapter (`notebooks/ch01`–`ch20`) and every worked-solution notebook (`solutions/ch01`–`ch20`, 60 solved exercises with mathematical derivations and passing `assert` checks) is pre-executed and rendered in the left navigation bar, alongside [Notation](notation.md), [Independent Validation Checks](validation.md), and [Primary Bibliography](references.md).
- **Run locally or in Google Colab:** Every notebook begins with a dual local-checkout / Google Colab bootstrap cell that automatically locates `src/engrheoconcrete` locally or installs `engrheoconcrete` from GitHub when opened standalone in Colab.
