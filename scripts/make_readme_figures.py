"""Generate the two README and MyST Book overview figures:
1. docs/images/checks_overview.png — 3-panel multi-method verification showcase
2. docs/images/curriculum_map.png  — 24-tile architectural roadmap (Ch 00-23 across Primer & Parts I-V)
"""

from __future__ import annotations

from pathlib import Path
import sys

import matplotlib as mpl

mpl.use("Agg")
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullFormatter
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import engrheoconcrete as erc  # noqa: E402


def build_checks_overview_figure(out_path: Path | None = None) -> Path:
    """Render the 3-panel flagship verification showcase across Parts I-V."""
    erc.set_plot_style()
    target = out_path or (REPO_ROOT / "docs" / "images" / "checks_overview.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.4))

    # --- Panel (a): High-order numerical convergence across ODE, 2D FVM, and C^1 Hermite FEM ---
    ax = axes[0]
    n_die_list = np.array([8, 12, 18, 28, 40], dtype=float)
    q_nav = erc.rectangular_duct_newtonian_exact_q(25.0, 0.050, 0.030, 15_000.0)
    fl_newt = erc.UnifiedYieldStressFluid.newtonian(25.0)
    err_die = np.array([
        abs(
            float(
                erc.solve_2d_rectangular_die_viscoplastic(
                    fl_newt, 0.050, 0.030, 15_000.0, nx_half=int(n), ny_half=int(n), tol=1e-12
                )["q_m3_s"]
            )
            - q_nav
        )
        / q_nav
        for n in n_die_list
    ])

    n_rk_list = np.array([8, 12, 18, 28, 42], dtype=float)
    th_p = erc.RousselThixotropyParams(tau_0_dyn=40.0, a_thix_pa_s=0.8, alpha_break=0.08, mu_p=20.0)
    lam_ex = float(th_p.exact_constant_rate_lambda(6.0, 10.0))
    err_rk4 = np.array([
        abs(
            float(
                erc.simulate_roussel_thixotropy(th_p, np.linspace(0.0, 10.0, int(n) + 1), lambda _t: 6.0)["lambda"][-1]
            )
            - lam_ex
        )
        / lam_ex
        for n in n_rk_list
    ])

    n_beam_list = np.array([3, 4, 6, 9, 14], dtype=float)
    h_gr = erc.greenhill_uniform_wall_critical_height(2.0e5, 0.04, 2150.0)
    err_beam = np.array([
        abs(float(erc.solve_suiker_wall_stability(0.04, 2150.0, 2.0e5, 5.0e4, n_elem=int(n))["h_buckling_m"]) - h_gr)
        / h_gr
        for n in n_beam_list
    ])

    ax.loglog(1.0 / n_die_list, err_die, "o-", color=erc.PALETTE["blue"], label="2D die FVM vs Navier ($O(h^2)$, Ch. 15)")
    ax.loglog(1.0 / n_rk_list, err_rk4, "s-", color=erc.PALETTE["green"], label="Roussel RK4 ODE ($O(\\Delta t^4)$, Ch. 02)")
    ax.loglog(1.0 / n_beam_list, err_beam, "^-", color=erc.PALETTE["vermilion"], label="Hermite buckling FEM ($O(h^4)$, Ch. 18)")
    erc.slope_triangle(ax, x0=0.033, y0=8.5e-4, order=2.0, decade_span=0.26, color=erc.PALETTE["blue"])
    erc.slope_triangle(ax, x0=0.032, y0=2.8e-6, order=4.0, decade_span=0.24, color=erc.PALETTE["green"])
    ax.set_xlim(1.8e-2, 4.8e-1)
    ax.set_ylim(9.0e-8, 4.8e-2)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.4])
    ax.set_xticklabels(["0.02", "0.05", "0.1", "0.2", "0.4"])
    ax.set_xlabel("Normalized mesh / step size $h$ or $\\Delta t / T$ [-]")
    ax.set_ylabel("Relative error vs exact solution [-]")
    ax.set_title("Tier 1: Multi-Method Convergence")
    ax.legend(loc="lower right", fontsize=7.2)
    erc.panel_label(ax, "(a)")

    # --- Panel (b): Full-scale two-fluid pipeline pumping parity (23 Kwon tests + 576 m Burj Khalifa) ---
    ax = axes[1]
    q_meas_350, q_pred_350 = [], []
    q_meas_548, q_pred_548 = [], []
    for row in erc.KWON_2013_FIELD_TESTS:
        _, l_m, _tp0i, _mupi, ts0, mus, tpa, mupa, g_kpa_m, q_exp, _qc1, _qc4 = row
        cfg_k = erc.TwoFluidPipeConfig(
            erc.UnifiedYieldStressFluid.bingham(float(tpa), float(mupa)),
            erc.UnifiedYieldStressFluid.bingham(float(ts0), float(mus)),
            pipe_radius_m=0.0625,
            ll_thickness_m=0.0020,
        )
        qp = erc.two_fluid_flow_rate(cfg_k, float(g_kpa_m) * 1e3) * 3600.0
        if float(l_m) < 400.0:
            q_meas_350.append(float(q_exp))
            q_pred_350.append(qp)
        else:
            q_meas_548.append(float(q_exp))
            q_pred_548.append(qp)

    bk = erc.BURJ_KHALIFA_VERTICAL_TEST
    cfg_bk = erc.TwoFluidPipeConfig(
        erc.UnifiedYieldStressFluid.bingham(bk["tau_p0_pa"], bk["mu_p_pa_s"]),
        erc.UnifiedYieldStressFluid.bingham(bk["tau_s0_pa"], bk["mu_s_pa_s"]),
        pipe_radius_m=bk["pipe_radius_m"],
        ll_thickness_m=bk["ll_thickness_m"],
    )
    q_bk_pred = erc.two_fluid_flow_rate(cfg_bk, bk["p_net_pa"] / (bk["l_horiz_m"] + bk["h_vert_m"])) * 3600.0

    q_line = np.linspace(5.0, 75.0, 50)
    ax.fill_between(q_line, 0.85 * q_line, 1.15 * q_line, color=erc.PALETTE["sky"], alpha=0.22, label="$\\pm 15\\%$ field band")
    ax.plot(q_line, q_line, "--", color="black", lw=1.2, label="1:1 exact parity")
    ax.plot(q_meas_350, q_pred_350, "o", color=erc.PALETTE["blue"], ms=5.5, label="Kwon (2013) $350$ m horizontal")
    ax.plot(q_meas_548, q_pred_548, "s", color=erc.PALETTE["green"], ms=5.5, label="Kwon (2013) $548$ m horizontal")
    ax.plot([bk["q_measured_m3_h"]], [q_bk_pred], "*", color=erc.PALETTE["vermilion"], ms=11.5, label="Burj Khalifa $576$ m vertical")
    ax.set_xlim(7.0, 72.0)
    ax.set_ylim(7.0, 72.0)
    ax.set_xlabel("Field measured discharge $Q_{\\mathrm{exp}}$ [m$^3$/h]")
    ax.set_ylabel("Two-fluid predicted $Q_{\\mathrm{pred}}$ [m$^3$/h]")
    ax.set_title("Tier 3: 350-576 m Field Pumping Parity")
    ax.legend(loc="upper left", fontsize=7.1)
    erc.panel_label(ax, "(b)")

    # --- Panel (c): Certified Sloan LB + Sloan-Kleeman UB FELA two-sided pinch onto Prandtl 2 + pi ---
    ax = axes[2]
    specs = [(2, 3, 3, 16), (4, 5, 5, 24), (6, 8, 8, 32), (8, 10, 10, 40)]
    n_tris, lbs, ubs, mids = [], [], [], []
    for nxp, nxf, ny_m, p_pl in specs:
        br = erc.bracket_2d_fela_punch(1.0, 1.0, nx_punch=nxp, nx_free=nxf, ny=ny_m, n_yield_planes=p_pl)
        n_tris.append(4 * (nxp + nxf) * ny_m)
        lbs.append(float(br["nc_lower_bound"]))
        ubs.append(float(br["nc_upper_bound"]))
        mids.append(float(br["nc_midpoint"]))

    ax.fill_between(n_tris, lbs, ubs, color=erc.PALETTE["sky"], alpha=0.30, label="Certified $[N_c^{\\mathrm{LB}}, N_c^{\\mathrm{UB}}]$")
    ax.plot(n_tris, ubs, "s-", color=erc.PALETTE["vermilion"], lw=2.0, label="Sloan-Kleeman $N_c^{\\mathrm{UB}}$ (Ch. 23)")
    ax.plot(n_tris, mids, "^--", color=erc.PALETTE["green"], lw=1.6, label="Dual midpoint ($0.26\\%$ err)")
    ax.axhline(erc.PRANDTL_EXACT_NC, color="black", ls=":", lw=1.3, label="Prandtl $2 + \\pi = 5.1416$")
    ax.plot(n_tris, lbs, "o-", color=erc.PALETTE["navy"], lw=2.0, label="Sloan $N_c^{\\mathrm{LB}}$ (Ch. 20)")
    ax.set_xscale("log")
    ax.set_xlim(52.0, 820.0)
    ax.set_ylim(4.64, 5.38)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xticks([60, 100, 200, 400, 720])
    ax.set_xticklabels(["60", "100", "200", "400", "720"])
    ax.set_xlabel("Triangular elements $N_{\\mathrm{tri}}$ [-]")
    ax.set_ylabel("Collapse bearing factor $N_c$ [-]")
    ax.set_title("Tier 1: Dual FELA Plasticity Bracket")
    ax.legend(loc="lower right", fontsize=7.0, ncol=1)
    erc.panel_label(ax, "(c)")

    fig.tight_layout()
    fig.savefig(target, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {target}")
    return target


def build_curriculum_map_figure(out_path: Path | None = None) -> Path:
    """Render the 24-tile architectural roadmap across Foundations + Parts I-V (zero text overflow)."""
    target = out_path or (REPO_ROOT / "docs" / "images" / "curriculum_map.png")
    target.parent.mkdir(parents=True, exist_ok=True)

    # Use max 5 spacious tiles per row (putting Ch 00 Primer + Part V together or Primer as a dedicated top banner + 5 rows!)
    # Even cleaner: 6 horizontal bands:
    #   Row 0 (1 wide banner + 3 guided tracks): Ch 00 Foundations Primer + 5 Virtual Labs
    #   Rows 1-4 (5 tiles each): Parts I, II, III, IV
    #   Row 5 (3 wide tiles): Part V Capstone Extensions
    bands = [
        (
            "Foundations Primer & Onboarding (Zero Rheology Prerequisites)",
            "#334155",
            "#F1F5F9",
            [
                ("Ch 00 · Foundations Primer", "Yield stress in Pa, $Bn, \\tau_0^*, Re, \\Lambda_{\\mathrm{thix}}$ & planar slit plug", "Split Gauss-Legendre + brentq"),
                ("5 Browser Virtual Labs", "Zero-server HTML5 Canvas sliders across Parts I-V (Node.js verified)", "docs/widgets/*.html"),
                ("3 Guided Reading Tracks", "Track A (Undergrad Core) · Track B (Lab & Field) · Track C (Research)", "48 notebooks · 72 exercises"),
            ],
        ),
        (
            "Part I — Constitutive Rheology & Inverse Viscometry (Chapters 01-05)",
            "#1B365D",
            "#EEF4FA",
            [
                ("Ch 01 · Suspensions", "Krieger-Dougherty & 4-param law", "erc.UnifiedYieldStressFluid"),
                ("Ch 02 · Thixotropy & EVP", "Roussel $\\lambda(t)$ & Perzyna EVP", "erc.simulate_roussel_thixotropy"),
                ("Ch 03 · Couette Inverse", "3-branch Mod-Bingham & $G_\\infty$", "erc.couette_speed_rps"),
                ("Ch 04 · Plug & Tikhonov", "Skadsem + monotone Yeow-Ko-Tang", "erc.tikhonov_couette_nonparametric"),
                ("Ch 05 · Ribs & Tribometry", "2D polar FVM + 2-fluid Couette", "erc.solve_2d_polar_ribbed_couette"),
            ],
        ),
        (
            "Part II — Physics & Simulation of Flowability Tests (Chapters 06-10)",
            "#0072B2",
            "#EDF7FC",
            [
                ("Ch 06 · Tall-Cone Slump", "Pashias & 1D conical frustum", "erc.conical_slump_1d_exact"),
                ("Ch 07 · Slump-Flow & T500", "Roussel-Coussot & $T_{500}$ PDE", "erc.simulate_axisymmetric_slump_flow_pde"),
                ("Ch 08 · LCPC & Formwork", "Sidewall drag & Janssen $z^*$", "erc.ovarlez_roussel_formwork_pressure"),
                ("Ch 09 · V-Funnel & L-Box", "Torricelli + rebar screen PDE", "erc.simulate_vfunnel_efflux"),
                ("Ch 10 · Squeeze & BTRHEOM", "Stefan, Scott & parallel-plate", "erc.squeeze_force_noslip_lubrication"),
            ],
        ),
        (
            "Part III — Pipeline Concrete Pumping & Printhead Delivery (Chapters 11-15)",
            "#009E73",
            "#ECFDF5",
            [
                ("Ch 11 · Single-Fluid Pipe", "32-pt Tozzi-Hartt & Rabinowitsch", "erc.q_hp_tozzi_hartt"),
                ("Ch 12 · Two-Fluid Pumping", "Zhaidarbek-Wang (23 + 576 m)", "erc.two_fluid_flow_rate"),
                ("Ch 13 · Particle Migration", "Phillips BVP & transient PDE", "erc.solve_phillips_sipm_steady_bvp"),
                ("Ch 14 · LL Identifiability", "2-pipe FIM & profile likelihood", "erc.pumping_ll_fisher_information"),
                ("Ch 15 · Nozzles & 2D Dies", "2D Mosolov FVM & helical mixer", "erc.solve_2d_rectangular_die_viscoplastic"),
            ],
        ),
        (
            "Part IV — 3D Concrete Printing & Hardened Mechanics (Chapters 16-20)",
            "#C2410C",
            "#FFF5EE",
            [
                ("Ch 16 · Extrudate Swell", "Q2-Q1 Stokes + SPD Lie-group", "erc.solve_viscoelastic_swell"),
                ("Ch 17 · Multi-Layer EVP", "B-bar Q1 + core-shell memory", "erc.simulate_multilayer_3dcp"),
                ("Ch 18 · Off-Earth Buckling", "$C^1$ Hermite + lunar LMS-1", "erc.solve_suiker_wall_stability"),
                ("Ch 19 · Reinforced Beams", "Rankine-Hill CM-2D & IFM-2D", "erc.solve_beam_fem"),
                ("Ch 20 · Minimass & LB-FELA", "CFT graphic statics + Sloan LP", "erc.solve_2d_lower_bound_fela_punch"),
            ],
        ),
        (
            "Part V — Capstone Extensions: Discrete Jamming, Boom Networks & Dual Plasticity (Chapters 21-23)",
            "#6B21A8",
            "#F6F0FC",
            [
                ("Ch 21 · Rebar Jamming & DEM", "Roussel (2009) filtration + 2D Velocity-Verlet DEM", "erc.simulate_rebar_gate_dem"),
                ("Ch 22 · Boom Networks & MOC", "Reducers, $90^\\circ$ elbows ($L_{\\mathrm{eq}}$), Wood $c_{\\mathrm{wave}}$ & 1D MOC", "erc.simulate_1d_moc_piston_pumping"),
                ("Ch 23 · UB-FELA & Dual Bracket", "Sloan-Kleeman 2D UB-FELA & certified [LB, UB] bracket", "erc.bracket_2d_fela_punch"),
            ],
        ),
    ]

    fig, ax = plt.subplots(figsize=(16.2, 10.6), dpi=200)
    ax.set_xlim(0.0, 100.0)
    ax.set_ylim(0.0, 100.0)
    ax.axis("off")

    ax.text(
        50.0,
        98.0,
        "Computational Rheology and Processing of Concrete — 24-Chapter Curriculum & Solver Architecture",
        ha="center",
        va="center",
        fontsize=13.4,
        fontweight="bold",
        color="#0F172A",
    )
    ax.text(
        50.0,
        95.6,
        "48 Executed Notebooks (24 Chapters + 24 Worked Solutions, 72 Exercises) · 5 Zero-Server Browser Virtual Labs · Minimal NumPy + SciPy Core",
        ha="center",
        va="center",
        fontsize=9.4,
        color="#475569",
    )

    row_h = 14.3
    gap_y = 1.35
    y_cursor = 93.4

    for sec_title, hdr_col, bg_col, tiles in bands:
        y_top = y_cursor
        y_bot = y_top - row_h
        y_cursor = y_bot - gap_y

        band = FancyBboxPatch(
            (1.0, y_bot),
            98.0,
            row_h,
            boxstyle="round,pad=0.25,rounding_size=0.9",
            facecolor=bg_col,
            edgecolor=hdr_col,
            linewidth=1.25,
        )
        ax.add_patch(band)
        ax.text(
            2.1,
            y_top - 1.85,
            sec_title,
            ha="left",
            va="center",
            fontsize=9.9,
            fontweight="bold",
            color=hdr_col,
        )

        n_t = len(tiles)
        gap_x = 1.05
        usable_w = 95.8 - gap_x * (n_t - 1)
        tile_w = usable_w / n_t
        tile_h = 9.7
        tile_y = y_bot + 0.95

        for j, (t_head, t_phys, t_fn) in enumerate(tiles):
            tx = 2.1 + j * (tile_w + gap_x)
            card = FancyBboxPatch(
                (tx, tile_y),
                tile_w,
                tile_h,
                boxstyle="round,pad=0.18,rounding_size=0.65",
                facecolor="#FFFFFF",
                edgecolor="#CBD5E1",
                linewidth=0.95,
            )
            ax.add_patch(card)
            ax.text(
                tx + 0.75,
                tile_y + tile_h - 1.9,
                t_head,
                ha="left",
                va="center",
                fontsize=8.6 if n_t == 5 else 9.2,
                fontweight="bold",
                color="#0F172A",
                clip_on=True,
            )
            ax.text(
                tx + 0.75,
                tile_y + 4.85,
                t_phys,
                ha="left",
                va="center",
                fontsize=7.4 if n_t == 5 else 8.0,
                color="#334155",
                clip_on=True,
            )
            fn_fs = 6.35 if (n_t == 5 and len(t_fn) > 34) else (6.9 if n_t == 5 else 7.8)
            ax.text(
                tx + 0.75,
                tile_y + 1.85,
                t_fn,
                ha="left",
                va="center",
                fontsize=fn_fs,
                family="monospace",
                color=hdr_col,
                clip_on=True,
            )

    fig.savefig(target, dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Wrote {target}")
    return target


if __name__ == "__main__":
    build_checks_overview_figure()
    build_curriculum_map_figure()
