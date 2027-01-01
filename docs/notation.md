# Notation and Dimensionless Groups

Consistent SI base units ($\text{Pa}$, $\text{Pa}\cdot\text{s}$, $\text{m}$, $\text{s}$, $\text{kg}\cdot\text{m}^{-3}$, $\text{N}$, $\text{N}\cdot\text{m}$, $\text{rad}\cdot\text{s}^{-1}$) are used inside all `engrheoconcrete` solver functions; notebook tables and figures report convenient engineering multiples ($\text{kPa}$, $\text{MPa}$, $\text{mm}$, $\text{L}\cdot\text{s}^{-1}$, $\text{m}^3\cdot\text{h}^{-1}$) explicitly in square brackets.

---

## 0. Foundations Primer & Core Dimensionless Groups (Chapter 00)

| Symbol | Units | Meaning | Chapters |
|---|---|---|---|
| $\eta_{\text{app}}(\dot{\gamma}) = \lvert\tau(\dot{\gamma})\rvert / \lvert\dot{\gamma}\rvert$ | $\text{Pa}\cdot\text{s}$ | Apparent viscosity of a yield-stress fluid (diverging as $\tau_0 / \lvert\dot{\gamma}\rvert$ when $\dot{\gamma} \to 0$) | 00, 01, 05, 15 |
| $Bn = \tau_0 H / (\mu_p U)$ | $-$ | Bingham number comparing plastic yield stress to characteristic viscous shear stress | 00, 01, 11, 12 |
| $\tau_0^* = \tau_0 / (\rho g H)$ | $-$ | Dimensionless gravity yield number governing slump subsidence, arrest, and 3DCP buildability | 00, 06–08, 16–18 |
| $Re = \rho U H / \eta_{\text{app}}$ | $-$ | Generalized Reynolds number comparing fluid inertia to apparent viscous resistance | 00, 11, 15 |
| $\Lambda_{\text{thix}} = A_{\text{thix}} t_{\text{rest}} / \tau_0$ | $-$ | Dimensionless thixotropic structuration number accumulated over rest time $t_{\text{rest}}$ | 00, 02, 08, 17, 18 |
| $\xi_p = y_p / H = \tau_0 / \tau_w$ | $-$ | Dimensionless unyielded plug half-width in pressure-driven planar slit or pipe flow | 00, 10–12 |

---

## 1. Constitutive Rheology, Thixotropy & Inverse Viscometry (Part I · Chapters 01–05)

| Symbol | Units | Meaning | Chapters |
|---|---|---|---|
| $\phi, \phi_m, [\eta]$ | $-$ | Solid volume fraction, maximum random packing fraction, and intrinsic viscosity | 01, 13 |
| $\dot{\gamma}, \boldsymbol{D}$ | $\text{s}^{-1}$ | Scalar shear rate (or second invariant $\sqrt{2\boldsymbol{D}:\boldsymbol{D}}$) and rate-of-strain tensor | 01–20 |
| $\tau, \boldsymbol{\tau}$ | $\text{Pa}$ | Shear stress and extra-stress deviator tensor | 01–20 |
| $\tau_0$ | $\text{Pa}$ | Dynamic (or static) yield stress in the unified 4-parameter law $\tau = \operatorname{sgn}(\dot{\gamma})[\tau_0 + \mu_p\lvert\dot{\gamma}\rvert + K\lvert\dot{\gamma}\rvert^n]$ | 01–18 |
| $\mu_p, K, n$ | $\text{Pa}\cdot\text{s}, \text{Pa}\cdot\text{s}^n, -$ | Plastic viscosity, power-law consistency, and flow behavior index ($c \equiv K$ for $n = 2$ Modified Bingham) | 01–15 |
| $A = \mu_p^2 - 4 c \tau_0$ | $\text{Pa}^2\cdot\text{s}^2$ | Discriminant governing the three analytical branches ($A > 0, A = 0, A < 0$) of Modified Bingham viscometry and pipe flow | 03, 11, 12 |
| $m_{\text{reg}}$ | $\text{s}$ | Papanastasiou exponential yield-regularization time parameter | 01, 05, 15 |
| $\lambda(t), A_{\text{thix}}$ | $-, \text{Pa}\cdot\text{s}^{-1}$ | Dimensionless flocculation state parameter and resting yield-stress structuration rate | 02, 08, 17 |
| $R_1, R_2, h, \kappa$ | $\text{m}, -$ | Coaxial-cylinder inner bob radius, outer cup radius, active height, and radius ratio $\kappa = R_1 / R_2 \in (0, 1)$ | 03–05 |
| $T, \Omega, N$ | $\text{N}\cdot\text{m}, \text{rad}\cdot\text{s}^{-1}, \text{s}^{-1}$ | Shaft torque, angular speed, and rotational speed in revolutions per second ($\Omega = 2\pi N$) | 03–05, 10, 15 |
| $G_\infty(n, \kappa)$ | $\text{N}\cdot\text{m}$ | High-speed asymptotic linear torque-curve intercept bias in wide-gap Herschel–Bulkley Couette flow | 03 |
| $\lambda_{\text{reg}}$ | $-$ | Dimensionless Tikhonov smoothness penalty weight in nonparametric Krieger–Elrod inversion | 04 |

---

## 2. Flowability Tests, Lubrication Spreading & Formwork Pressure (Part II · Chapters 06–10)

| Symbol | Units | Meaning | Chapters |
|---|---|---|---|
| $H_0, R_t, R_b, V$ | $\text{m}, \text{m}^3$ | Slump cone initial height, top radius, base radius, and sample volume | 06, 07 |
| $S, \tau_0^* = \tau_0 / (\rho g H_0)$ | $\text{m}, -$ | Vertical slump subsidence and dimensionless yield stress | 06 |
| $h(r, t), R(t), SF_\infty$ | $\text{m}$ | Free-surface thickness profile, radial front position, and final arrest spread diameter $2 R_\infty$ | 07 |
| $T_{500}$ | $\text{s}$ | Time after cone lift for axisymmetric slump-flow diameter to reach $500\,\text{mm}$ ($R = 0.25\,\text{m}$) | 07 |
| $z_y(r, t)$ | $\text{m}$ | Yielded shear-layer height $\max(h - \tau_0 / (\rho g \lvert\partial_r h\rvert), 0)$ in shallow viscoplastic lubrication theory | 07–09 |
| $V_{\text{cast}}, e, z^*$ | $\text{m}\cdot\text{s}^{-1}, \text{m}, \text{m}$ | Vertical formwork casting rate, wall thickness, and Ovarlez–Roussel self-supporting depth | 08 |
| $P_{\text{lat}}(z)$ | $\text{Pa}$ | Lateral formwork pressure profile with passive thixotropic wall-friction relief | 08 |
| $T_V, \text{PA} = h_{\text{end}}/h_0$ | $\text{s}, -$ | V-funnel emptying time and L-box blocking/passing-ability ratio across rebar screen | 09 |
| $F_{\text{sq}}(h), V_{\text{sq}}$ | $\text{N}, \text{m}\cdot\text{s}^{-1}$ | Parallel-plate squeeze force at gap $h$ and platen approach speed | 10 |

---

## 3. Pipeline Concrete Pumping, Migration & Printhead Delivery (Part III · Chapters 11–15)

| Symbol | Units | Meaning | Chapters |
|---|---|---|---|
| $\mathcal{P} = p + \rho g z_{\text{elev}}$ | $\text{Pa}$ | Modified piezometric pressure combining static pressure and gravitational elevation head | 11–15 |
| $G = -d\mathcal{P}/dx$ | $\text{Pa}\cdot\text{m}^{-1}$ | Axial modified pressure gradient driving horizontal, inclined, or vertical pumping ($\tau(r) = \frac{1}{2} G r$) | 11–15 |
| $R, \ell$ (or $e_{\text{LL}}$) | $\text{m}$ | Inner pipeline radius and coaxial wall lubrication-layer (LL) thickness ($R_{\text{int}} = R - \ell$) | 11–15 |
| $\tau_{0,\text{LL}}, \mu_{\text{LL}}, K_{\text{LL}}, n_{\text{LL}}$ | $\text{Pa}, \text{Pa}\cdot\text{s}, \text{Pa}\cdot\text{s}^n, -$ | Constitutive parameters of the mortar-rich wall lubrication layer | 05, 12, 14, 15 |
| $\mathcal{S}_{\text{LL}} = \ell / \mu_{\text{LL}}$ | $\text{m}\cdot\text{Pa}^{-1}\cdot\text{s}^{-1}$ | Effective wall-slip conductance controlling single-diameter collinearity between $\ell$ and $\mu_{\text{LL}}$ | 12, 14 |
| $K_c, K_\eta, a/R$ | $-$ | Phillips shear-induced particle-migration collision and viscosity transport constants and aggregate-to-pipe ratio | 13 |
| $\mathbf{F}(\boldsymbol{\theta})$ | varies | Fisher Information Matrix of multi-diameter pipeline discharge measurements with respect to LL parameters | 14 |
| $Ta = Re_\theta\sqrt{(R_o - R_i)/R_i}$ | $-$ | Rotational Taylor number in helical annular inline mixer printheads | 15 |

---

## 4. 3D Concrete Printing, Buildability & Hardened Mechanics (Part IV · Chapters 16–20)

| Symbol | Units | Meaning | Chapters |
|---|---|---|---|
| $Wi = \lambda_{\text{rel}} U / H, \beta_s, \alpha_G$ | $-$ | Weissenberg number, solvent viscosity ratio $\eta_s / \eta_0$, and Giesekus mobility factor | 16 |
| $\mathbf{c}, \boldsymbol{\psi} = \log\mathbf{c}, S_r$ | $-$ | Symmetric positive-definite polymer conformation tensor, matrix logarithm, and planar extrudate swell ratio $h_\infty / H$ | 16 |
| $G_{\text{el}}, K_{\text{bulk}}, \eta_{\text{vp}}$ | $\text{Pa}, \text{Pa}, \text{Pa}\cdot\text{s}$ | Elastic shear modulus, bulk modulus, and Perzyna overstress viscoplastic viscosity in `B-bar` multi-layer deposition | 17, 18 |
| $H_{\text{buck}}, H_{\text{plast}}$ | $\text{m}$ | Critical self-weight elastic wall-buckling height ($\lambda_{\text{Gr}} \approx 7.83735$) versus bottom-layer plastic collapse height | 18 |
| $f_{tx}, f_{ty}, G_{f,I}, G_{f,II}$ | $\text{Pa}, \text{J}\cdot\text{m}^{-2}$ | Orthotropic filament/interlayer tensile strengths and Mode-I / Mode-II cohesive fracture energies | 19 |
| $c_u, \eta_{\text{int}}, N_c$ | $\text{Pa}, -, -$ | Undrained/effective cohesion, weak-interlayer shear strength ratio $c_{\text{int}}/c_u$, and dimensionless bearing-capacity factor ($\le 2 + \pi$) | 20, 23 |

---

## 5. Discrete Jamming, Pipeline Networks & Dual Limit Analysis (Part V · Chapters 21–23)

| Symbol | Units | Meaning | Chapters |
|---|---|---|---|
| $b = d_{\text{clear}}, b / D_{\max}$ | $\text{m}, -$ | Clear spacing between adjacent reinforcing bars and clear-gap-to-maximum-aggregate ratio | 21 |
| $P_{\text{block}}(V), \Lambda_{\text{haz}}, V_{50}$ | $-, \text{m}^{-3}, \text{m}^3$ | Cumulative rebar-cage blocking probability at pour volume $V$, filtration hazard per $\text{m}^3$, and median unblocked volume | 21 |
| $k_n, k_t, \gamma_n, \mu_{\text{fric}}, e_n$ | $\text{N}\cdot\text{m}^{-1}, \text{kg}\cdot\text{s}^{-1}, -$ | Soft-sphere DEM normal/tangential stiffnesses, normal dashpot, Coulomb friction coefficient, and restitution factor | 21 |
| $R_b / R, L_{\text{eq}}$ | $-, \text{m}$ | Pipeline elbow bend-to-bore radius ratio and equivalent straight-pipe friction length | 22 |
| $\alpha_{\text{air}}, K_{\text{eff}}, c_{\text{wave}}, B$ | $-, \text{Pa}, \text{m}\cdot\text{s}^{-1}, \text{Pa}\cdot\text{s}\cdot\text{m}^{-3}$ | Entrapped air volume fraction, Wood mixture bulk modulus, pressure wave speed $\sqrt{K_{\text{eff}}/\rho}$, and surge impedance $\rho c_{\text{wave}}/A$ | 22 |
| $N_c^{\text{LB}}, N_c^{\text{UB}}, \Delta_{\text{dual}}$ | $-$ | Certified lower-bound and upper-bound bearing factors ($N_c^{\text{LB}} \le N_c^* \le N_c^{\text{UB}}$) and relative duality gap | 20, 23 |
