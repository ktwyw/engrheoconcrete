# Stratified Independent Validation Checks

Generated reproducibly by `python scripts/validate.py` and verified in CI (`python scripts/validate.py --check`).

- **Tier 1:** Independent mathematical, analytical, multi-grid convergence, symmetry, or scale-invariance check.
- **Tier 2:** Synthetic forward-inverse identifiability and noisy parameter-recovery check.
- **Tier 3:** Quoted primary experimental or high-resolution literature benchmark comparison.

| Chapter | Tier | Observable & Verification Test | Computed | Reference | Agreement | Unit |
|---|---|---|---:|---:|---:|---|
| Ch 00 | **Tier 1** | Planar Bingham slit normalized discharge $\hat{Q}(\xi_p = 0.40)$ | `0.432` | `0.432` | 0% (0.00e+00) | $-$ |
| Ch 01 | **Tier 1** | Signed odd stress parity $\tau(-2) + \tau(+2)$ | `0` | `0` | 0.00e+00 | $\text{Pa}$ |
| Ch 01 | **Tier 1** | Krieger–Dougherty dilute Einstein limit $d\eta_r/d\phi$ | `2.50001` | `2.5` | 0.000203% (5.08e-06) | $-$ |
| Ch 02 | **Tier 1** | Roussel thixotropy RK4 convergence order $O(\Delta t^4)$ | `4.03761` | `4` | 0.94% (3.76e-02) | $-$ |
| Ch 02 | **Tier 1** | Perzyna EVP steady viscoplastic plateau $\tau_\infty$ | `130` | `130` | 0% (0.00e+00) | $\text{Pa}$ |
| Ch 03 | **Tier 1** | Modified Bingham Couette speed ($A > 0$) | `0.789715` | `0.789715` | 3.23e-13% (2.55e-15) | $\text{s}^{-1}$ |
| Ch 03 | **Tier 1** | Modified Bingham Couette speed ($A = 0$) | `0.530935` | `0.530935` | 4.18e-14% (2.22e-16) | $\text{s}^{-1}$ |
| Ch 03 | **Tier 1** | Modified Bingham Couette speed ($A < 0$) | `0.463586` | `0.463586` | 5.99e-14% (2.78e-16) | $\text{s}^{-1}$ |
| Ch 04 | **Tier 3** | Heirman et al. (2009) Table 3 SCC202 yield-stress conversion | `171.602` | `171.16` | 0.258% (4.42e-01) | $\text{Pa}$ |
| Ch 04 | **Tier 2** | Monotone Tikhonov Couette forward-inverse speed RMSE | `5.39593e-07` | `0` | 5.40e-07 | $\text{s}^{-1}$ |
| Ch 05 | **Tier 1** | 2D polar PDE torque vs 1D Margules Couette (smooth limit) | `1.68865` | `1.68912` | 0.0275% (4.65e-04) | $\text{N}\cdot\text{m}$ |
| Ch 06 | **Tier 1** | 1D frustum slump quadrature vs Pashias cylindrical formula | `0.338808` | `0.338808` | 3.28e-14% (1.11e-16) | $-$ |
| Ch 07 | **Tier 1** | 1D lubrication PDE front vs Huppert (1982) $t^{1/8}$ radius | `0.0862098` | `0.0835855` | 3.14% (2.62e-03) | $\text{m}$ |
| Ch 07 | **Tier 1** | 1D lubrication PDE arrest vs Roussel–Coussot (2005) $R_\infty$ | `0.0763368` | `0.0758105` | 0.694% (5.26e-04) | $\text{m}$ |
| Ch 08 | **Tier 1** | Ovarlez–Roussel formwork pressure hydrostatic limit at $4.5\,\text{m}$ | `103741` | `103741` | 0% (0.00e+00) | $\text{Pa}$ |
| Ch 08 | **Tier 1** | Ovarlez–Roussel self-supporting formwork plateau ($V = 1.5\,\text{m/h}$) | `34.0028` | `34.0005` | 0.00666% (2.26e-03) | $\text{kPa}$ |
| Ch 09 | **Tier 1** | V-funnel inviscid efflux vs exact Torricelli integral | `0.838465` | `0.838362` | 0.0123% (1.03e-04) | $\text{s}$ |
| Ch 10 | **Tier 1** | No-slip lubrication squeeze vs Stefan (1874) formula | `1.59043` | `1.59043` | 8.38e-14% (1.33e-15) | $\text{N}$ |
| Ch 10 | **Tier 1** | BTRHEOM torque quadrature vs Hu et al. (1996) closed form | `0.801192` | `0.801192` | 4.16e-14% (3.33e-16) | $\text{N}\cdot\text{m}$ |
| Ch 11 | **Tier 1** | Tozzi–Hartt 32-pt quadrature vs Buckingham–Reiner closed form | `0.0032588` | `0.0032588` | 1.86e-13% (6.07e-18) | $\text{m}^3/\text{s}$ |
| Ch 12 | **Tier 1** | Zhaidarbek–Wang two-fluid $Q$ vs Kwon et al. (2013) Bingham $Q$ | `0.00750146` | `0.00750146` | 5.78e-14% (4.34e-18) | $\text{m}^3/\text{s}$ |
| Ch 12 | **Tier 3** | 576 m vertical Burj Khalifa pumping discharge prediction | `20.6505` | `21.3` | 3.05% (6.50e-01) | $\text{m}^3/\text{h}$ |
| Ch 13 | **Tier 1** | Transient SIPM PDE long-time $L_2$ convergence to steady Phillips BVP | `0.000117316` | `0` | 1.17e-04 | $-$ |
| Ch 14 | **Tier 1** | $\text{Pa}$ vs $\text{MPa}$ scale invariance of pumping SD propagation | `1618.95` | `1618.95` | 7.19e-10% (1.16e-08) | $\text{Pa}/\text{m}$ |
| Ch 15 | **Tier 1** | 2D rectangular die FVM vs exact Navier Fourier series | `4.2324e-05` | `4.22439e-05` | 0.19% (8.01e-08) | $\text{m}^3/\text{s}$ |
| Ch 15 | **Tier 1** | Concentric annular FVM vs exact Lamb formula | `1.20221e-05` | `1.20226e-05` | 0.00406% (4.88e-10) | $\text{m}^3/\text{s}$ |
| Ch 16 | **Tier 3** | Q2–Q1 Newtonian planar extrudate swell vs Comminal (2018) | `1.19482` | `1.192` | 0.236% (2.82e-03) | $-$ |
| Ch 16 | **Tier 3** | Q2–Q1 Oldroyd-B ($Wi = 1.5$) planar swell vs Comminal (2018) Table 4 | `1.34519` | `1.335` | 0.764% (1.02e-02) | $-$ |
| Ch 16 | **Tier 1** | Q2–Q1 viscoelastic free-surface outlet mass conservation | `1.00084` | `1` | 0.0837% (8.37e-04) | $-$ |
| Ch 17 | **Tier 1** | B-bar Q1 3-layer EVP incompressible cross-section area ratio | `1.00028` | `1` | 0.028% (2.80e-04) | $-$ |
| Ch 18 | **Tier 1** | $C^1$ Hermite Greenhill wall-buckling FEM convergence order $O(h^4)$ | `3.96995` | `4` | 0.751% (3.01e-02) | $-$ |
| Ch 19 | **Tier 1** | $SO(2)$ $37^\circ$ frame invariance of Rankine–Hill equivalent stress | `2.93709e+06` | `2.93709e+06` | 0% (0.00e+00) | $\text{Pa}$ |
| Ch 20 | **Tier 1** | Constant Force Truss Maxwell reciprocal nodal closure error | `5.55112e-17` | `0` | 5.55e-17 | $\text{N}$ |
| Ch 20 | **Tier 1** | Sloan 2D discontinuous-stress LB FELA factor at $c_u = 1\,\text{MPa}$ vs $2 + \pi$ | `4.98097` | `5.14159` | 3.12% (1.61e-01) | $-$ |
| Ch 21 | **Tier 1** | 2D Velocity-Verlet DEM damped collision restitution $e_n$ | `0.785599` | `0.776223` | 1.21% (9.38e-03) | $-$ |
| Ch 22 | **Tier 1** | 1D MOC transient pipeline steady inlet pressure vs exact two-fluid drop | `1.86087e+06` | `1.86087e+06` | 1.25e-14% (2.33e-10) | $\text{Pa}$ |
| Ch 23 | **Tier 1** | Certified LB/UB FELA dual midpoint $\frac{1}{2}(N_c^{\text{LB}}+N_c^{\text{UB}})$ vs $2+\pi$ | `5.12104` | `5.14159` | 0.4% (2.06e-02) | $-$ |
