# Interactive Virtual Labs (Zero-Server Browser Explorers)

Build physical intuition across all five parts of the book directly in your browser before running a single line of Python. Each virtual lab executes the **exact governing mathematical equations and finite-volume / finite-element discretizations** of `engrheoconcrete` client-side in pure HTML5 Canvas + ES6 JavaScript (zero external servers or plugins, verified against the Python solvers in `tests/test_widgets_and_animations.py`).

---

## Lab 1 · Coaxial Couette Partial-Plug & Inverse Viscometry (`Part I · Chapters 03–04`)

Switch between wide-gap concrete rheometers (`ConTec Visco5`, `ICAR Vane`) and narrow-gap paste geometry (`Anton Paar CC27`), and drag $\tau_0$, $K$, $n$, and shaft torque $T$ to watch the unyielded outer plug ring $[R_p, R_2]$ expand or disappear across the full-gap threshold $T_{\text{plug}} = 2\pi h R_2^2 \tau_0$.

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/couette_plug_explorer.html
:width: 100%
:title: Interactive Couette Partial-Plug and Inverse Viscometry Explorer

Part I Virtual Lab — [Open Full-Screen Explorer](https://ktwyw.github.io/engrheoconcrete/widgets/couette_plug_explorer.html) · Companion chapters: [Chapter 03](../notebooks/ch03_couette_inverse_and_asymptotics.ipynb) and [Chapter 04](../notebooks/ch04_partial_plug_tikhonov_and_uncertainty.ipynb).
:::

**Three physical experiments to try:**
1. **Partial-plug trapping:** On `ConTec Visco5` ($\tau_0 = 95\,\text{Pa}$), lower shaft torque below $T_{\text{plug}} = 1.57\,\text{N}\cdot\text{m}$ and watch the outer rigid plug ring freeze while the inner sheared zone stays active.
2. **Wide-gap vs narrow-gap bias:** Switch from `ICAR Vane` ($R_2/R_1 = 2.25$) to `Narrow CC27` ($R_2/R_1 = 1.08$) and observe how the dashed Heirman decoupled curve collapses onto the exact Krieger–Elrod curve as $\kappa = R_1/R_2 \to 1$.
3. **Shear-thinning vs shear-thickening curvature:** Drag $n$ from $0.65$ (3DCP paste) through $1.00$ (Bingham) to $1.40$ (powder-type SCC) and observe how high-speed torque curvature reverses sign.

---

## Lab 2 · Axisymmetric Slump-Flow $T_{500}$ & Roussel–Coussot Arrest (`Part II · Chapter 07`)

Solve the conservative 1D axisymmetric viscoplastic lubrication PDE in real time after lifting an Abrams slump cone, comparing transient spreading $2R(t)$ and $T_{500}$ against the exact static Roussel–Coussot yield-arrest dome $h_\infty(r)$.

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/slump_flow_t500_explorer.html
:width: 100%
:title: Interactive Axisymmetric Slump-Flow T500 and Yield-Arrest Explorer

Part II Virtual Lab — [Open Full-Screen Explorer](https://ktwyw.github.io/engrheoconcrete/widgets/slump_flow_t500_explorer.html) · Companion chapter: [Chapter 07](../notebooks/ch07_slump_flow_spreading_and_t500.ipynb).
:::

**Three physical experiments to try:**
1. **Orthogonal control of $SF_\infty$ vs $T_{500}$:** Hold $\tau_0 = 38\,\text{Pa}$ fixed and double $\mu_p$ from $20$ to $40\,\text{Pa}\cdot\text{s}$: notice that final spread $SF_\infty \approx 637\,\text{mm}$ stays invariant while $T_{500}$ doubles linearly.
2. **Time scrubbing onto the analytical dome:** Drag snapshot time $t$ from $0.4\,\text{s}$ to $30\,\text{s}$ to watch the finite-volume free-surface patty relax onto the dashed Roussel–Coussot arrest profile.
3. **Sub-$500\,\text{mm}$ yield arrest:** Click `Stiff Mix` ($\tau_0 = 110\,\text{Pa}$) to observe gravitational arrest before the patty ever reaches the $R = \pm 250\,\text{mm}$ ($T_{500}$) benchmark ring.

---

## Lab 3 · Two-Fluid Coaxial Pipeline Concrete Pumping (`Part III · Chapter 12`)

Explore exact Zhaidarbek & Wang (2023) coaxial two-fluid superposition in a `DN125` steel pipeline ($R = 62.5\,\text{mm}$), tracking how a millimeter-thin mortar lubrication layer ($\ell, \mu_{\text{LL}}$) governs plug slip, regime transitions (`Case I` rigid CVC plug vs `Case II` sheared SCC core), and required pumping pressure gradient $G = -\Delta\mathcal{P}/L$.

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/twofluid_pumping_explorer.html
:width: 100%
:title: Interactive Two-Fluid Coaxial Pipeline Concrete Pumping Explorer

Part III Virtual Lab — [Open Full-Screen Explorer](https://ktwyw.github.io/engrheoconcrete/widgets/twofluid_pumping_explorer.html) · Companion chapter: [Chapter 12](../notebooks/ch12_twofluid_pumping_unification_and_field.ipynb).
:::

**Three physical experiments to try:**
1. **Lubrication-layer depletion crisis:** Starting from `CVC Case I` ($\ell = 2.2\,\text{mm}$), drag $\ell$ down toward $0.2\,\text{mm}$ to see why paste depletion causes an immediate multi-fold drop in discharge (or pipeline blockage at fixed pump pressure).
2. **`Case I` $\to$ `Case II` core yielding:** Click `SCC Case II` ($\tau_{0,b} = 55\,\text{Pa}$) and drag $G$ across the vertical dashed threshold $G^* = 2\tau_{0,b}/(R-\ell)$ to watch the flat rigid plug crown curve into internal bulk shear.
3. **Kaplan convexity bound:** Notice in Panel (b) that the green dashed Extended Kaplan wall-tangent approximation always lies slightly above exact coaxial superposition due to cylindrical wall curvature.

---

## Lab 4 · Suiker 3DCP Wall Buckling vs Plastic Collapse (`Part IV · Chapter 18`)

Assemble and solve the 1D $C^1$ cubic Hermite self-weight Euler–Bernoulli buckling eigenproblem alongside thixotropic von Mises basal plastic collapse across **Earth ($9.81\,\text{m/s}^2$)**, **Mars ($3.71\,\text{m/s}^2$)**, and **Moon ($1.62\,\text{m/s}^2$)** gravities.

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/wall_buckling_explorer.html
:width: 100%
:title: Interactive Suiker 3DCP Wall Buckling vs Plastic Collapse Explorer

Part IV Virtual Lab — [Open Full-Screen Explorer](https://ktwyw.github.io/engrheoconcrete/widgets/wall_buckling_explorer.html) · Companion chapter: [Chapter 18](../notebooks/ch18_curing_offearth_3dp_and_wall_buckling.ipynb).
:::

**Three physical experiments to try:**
1. **Buckling-to-collapse crossover width $w^*$:** On `Earth 9.81`, lower $\tau_0$ to $900\,\text{Pa}$ and sweep wall width $w$ from $25\,\text{mm}$ to $90\,\text{mm}$ to watch the governing failure mode switch from slender cantilever sway $u(z)$ to basal plastic barreling.
2. **Earth vs Moon gravity asymmetry ($g^{-1/3}$ vs $g^{-1}$):** Click `Moon 1.62` and compare against the dotted Earth reference curve: lunar gravity boosts plastic collapse height $6\times$ while boosting elastic buckling height only $6^{1/3} \approx 1.82\times$, shifting off-Earth prints decisively into buckling governance.
3. **Chemical/thixotropic curing stabilization:** Increase $dE/dt$ and $A_{\text{thix}}$ from $0$ upward to quantify how rapid post-extrusion modulus and yield-stress build-up expand the green safe-printing envelope.

---

## Lab 5 · Discrete Rebar Blocking & Dual UB/LB 3DCP Plasticity (`Part V · Chapters 21 & 23`)

Evaluate Roussel, Nguyen, Yazoghli & Coussot (2009) volume-dependent multi-class rebar filtration probability $P_{\text{block}}(b/D_{\max}, V)$ alongside the certified Sloan Lower-Bound + Sloan–Kleeman Upper-Bound anisotropic 3DCP bearing corridor $[N_c^{\text{LB}}(\chi), N_c^{\text{UB}}(\chi)]$ and directional slip-cohesion rose $c_{\text{edge}}(\theta; \chi)/c_u$.

:::{iframe} https://ktwyw.github.io/engrheoconcrete/widgets/rebar_and_fela_explorer.html
:width: 100%
:title: Interactive Rebar Filtration and Anisotropic 3DCP Dual Plasticity Explorer

Part V Virtual Lab — [Open Full-Screen Explorer](https://ktwyw.github.io/engrheoconcrete/widgets/rebar_and_fela_explorer.html) · Companion chapters: [Chapter 21](../notebooks/ch21_aggregate_jamming_and_rebar_dem.ipynb) and [Chapter 23](../notebooks/ch23_upper_bound_fela_and_duality.ipynb).
:::

**Three physical experiments to try:**
1. **Laboratory L-box vs full-scale wall pour:** At $b = 34\,\text{mm}$ and $D_{\max} = 16\,\text{mm}$ ($b/D_{\max} = 2.13$), drag poured volume $V$ from $6\,\text{L}$ (`L-box`) to $500\,\text{L}$ (`wall pour`) to see why a mixture that passes a small laboratory test can jam with near-certainty at structural scale.
2. **Coarse-aggregate crowding sensitivity:** Increase $\phi_{\text{coarse}}$ from $0.24$ to $0.42$ at fixed $b / D_{\max} = 2.5$ to observe how multi-particle arch-bridging hazard escalates as $\phi_{\text{coarse}} \to \phi_{\max}$.
3. **Anisotropic 3DCP cold joints & directional slip rose:** Drag interlayer bond ratio $c_{\text{int}}/c_u$ from $1.00$ (monolithic circle, Prandtl $2 + \pi \approx 5.14$) down to $0.10$ (`Cold-Joint 3DCP`) to watch the green directional slip rose pinch along horizontal planes ($\theta = 0^\circ, 90^\circ$) while $45^\circ$ diagonal filament shear stays at $1.00$ and $[N_c^{\text{LB}}, N_c^{\text{UB}}]$ approaches the $4.0$ laminate floor.
