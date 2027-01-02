# 15-Week Course Syllabus and Modular Teaching Paths

*Computational Rheology and Processing of Concrete* is designed for a one-semester (15-week) senior undergraduate or graduate course in civil, materials, mechanical, or chemical engineering, as well as shorter 5-week specialist modules and independent laboratory/industry onboarding. Every chapter takes roughly `60–80` minutes to read and execute interactively, paired with three graded `[Warm-Up]`, `[Core]`, and `[Advanced]` computational exercises (`2–3` hours per problem set) and self-verifying worked solutions in `solutions/`.

---

## Full 15-Week Semester Schedule

| Week | Chapters & Browser Virtual Lab | Core Physical Concepts & Numerical Deliverable |
|:---:|---|---|
| **1** | **Ch 00** (Primer) & **Ch 01** (Suspensions) | Pascals in fresh vs hardened concrete, apparent viscosity divergence, planar plug quadrature, Krieger–Dougherty & Chateau–Ovarlez multiscale packing |
| **2** | **Ch 02** (Thixotropy & Perzyna EVP) | Reversible flocculation $\lambda(t)$ vs irreversible hydration, RK4 convergence, common-abscissa hysteresis loops vs Peng multi-step steady protocols |
| **3** | **Ch 03** & **Ch 04** + **Virtual Lab 1** | Coaxial-cylinder Krieger–Elrod operator, 3-branch Modified Bingham ($A \gtrless 0$), Heirman vs Li–Yan asymptotic reconciliation, partial-plug & monotone Tikhonov recovery |
| **4** | **Ch 05** (Ribbed Rotors & Tribometry) | 2D polar finite-volume viscoplastic PDE for anti-slip ribs/vanes, inter-rib plug trapping, coaxial two-fluid interface tribometry |
| **5** | **Ch 06** & **Ch 07** + **Virtual Lab 2** | Pashias cylindrical & 1D conical-frustum slump quadrature, conservative 1D axisymmetric lubrication $T_{500}$ PDE, Roussel–Coussot arrest dome & paste capillarity |
| **6** | **Ch 08** (`LCPC-Box` & Formwork Pressure) | Rectangular sidewall-drag spread integral, planar dam-break lubrication PDE, Ovarlez–Roussel passive thixotropic lateral formwork pressure & self-supporting depth $z^*$ |
| **7** | **Ch 09** & **Ch 21** + **Virtual Lab 5a** | V-funnel efflux ODE, 1D L-box porous-rebar drag PDE, Roussel (2009) volume-dependent Poisson rebar blocking risk, and 2D soft-sphere DEM arch jamming |
| **8** | **Ch 10** (Squeeze & `BTRHEOM`) | Stefan, Scott, and Roussel perfect-slip vs no-slip squeeze plastometry; 4-parameter `BTRHEOM` parallel-plate rheometry & scale-invariant inversion |
| **9** | **Ch 11** & **Ch 12** + **Virtual Lab 3** | Piezometric pressure $\mathcal{P}$, 32-pt Tozzi–Hartt quadrature, Zhaidarbek & Wang (2023) two-fluid coaxial pumping unification (`Kwon` 350/548 m & $576\,\text{m}$ Burj Khalifa) |
| **10** | **Ch 13** & **Ch 14** (SIPM & Identifiability) | Phillips radial shear-induced particle migration BVP/PDE, single-pipe $\ell/\mu_{\text{LL}}$ collinearity, 2-pipe Fisher Information Matrix & profile likelihood |
| **11** | **Ch 15** & **Ch 22** (Dies & Boom Networks) | 2D rectangular-die Mosolov dead corners, rotating-shaft annular printhead unblocking, boom reducers/$90^\circ$ elbows ($L_{\text{eq}}$), and 1D MOC dual-piston S-valve transients |
| **12** | **Ch 16** (Viscoelastic Extrudate Swell) | Body-fitted `Q2-Q1` Taylor–Hood free-surface Stokes FEM + SPD Lie-group conformation transport across Carreau, Oldroyd-B, and Giesekus fluids |
| **13** | **Ch 17** & **Ch 18** + **Virtual Lab 4** | Updated-Lagrangian `B-bar Q1` multi-layer Perzyna EVP squeeze plastification, core–shell pumping memory, $C^1$ Hermite Suiker wall buckling & lunar regolith curing |
| **14** | **Ch 19** (Reinforced 3DCP Deep Beams) | Frame-invariant orthotropic Rankine–Hill smeared continuum (`CM-2D`) vs discrete zero-thickness cohesive-frictional interlayers (`IFM-2D`) + steel rebar FEM |
| **15** | **Ch 20** & **Ch 23** + **Virtual Lab 5b** | Minimass Constant Force Truss graphic statics, Sloan 2D Lower-Bound FELA, Sloan–Kleeman 2D Upper-Bound FELA, and certified $[N_c^{\text{LB}}, N_c^{\text{UB}}]$ 3DCP design brackets |

---

## Focused 5-Week Modular Short Courses

- **Module A — Fresh Concrete Rheometry & Site Flowability (`5 weeks`):** `Ch 00, 01, 02, 03, 04, 06, 07, 08, 09, 21` + Virtual Labs `1, 2, 5a`.
- **Module B — Pipeline Concrete Pumping & Boom Circuit Engineering (`5 weeks`):** `Ch 00, 01, 05, 11, 12, 13, 14, 15, 22` + Virtual Lab `3`.
- **Module C — 3D Concrete Printing: Extrusion, Buildability & Structural Limit Analysis (`5 weeks`):** `Ch 00, 02, 15, 16, 17, 18, 19, 20, 23` + Virtual Labs `4, 5b`.
