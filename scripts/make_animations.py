"""Generate the README and MyST Book 'Physics in Motion' hero animations:
1. docs/images/slump_and_pumping.gif (Parts II & III: Ch. 07 slump-flow & Ch. 12 two-fluid pumping)
2. docs/images/printing_and_buckling.gif (Part IV: Ch. 17 B-bar EVP 3DCP & Ch. 18 Earth/Moon wall buckling)
"""

from __future__ import annotations

import io
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import engrheoconcrete as erc  # noqa: E402


def build_slump_and_pumping_gif(out_path: Path | None = None) -> Path:
    """Render the two-panel slump-flow arrest and two-fluid pipeline pumping GIF."""
    erc.set_plot_style()
    target = out_path or (REPO_ROOT / "docs" / "images" / "slump_and_pumping.gif")
    target.parent.mkdir(parents=True, exist_ok=True)

    # --- Left panel physics: axisymmetric viscoplastic lubrication slump-flow snapshots ---
    vol_abrams = erc.SlumpConeGeometry.abrams_cone().volume_m3
    rho_scc = 2350.0
    tau0_scc = 38.0
    mu_scc = 24.0
    r_grid = np.linspace(0.0, 0.36, 300)
    h_arrest = erc.roussel_coussot_arrest_profile(r_grid, tau0_scc, vol_abrams, rho_scc)
    r_inf_mm = erc.roussel_coussot_arrest_radius(tau0_scc, vol_abrams, rho_scc) * 1e3

    snap_times = np.concatenate([
        np.linspace(0.08, 1.4, 10),
        np.linspace(1.8, 14.0, 14),
    ])
    slump_snaps = []
    for t_end in snap_times:
        sol = erc.simulate_axisymmetric_slump_flow_pde(
            volume_m3=vol_abrams,
            r_init_m=0.10,
            tau_0_pa=tau0_scc,
            k_cons=mu_scc,
            n_idx=1.0,
            rho_kg_m3=rho_scc,
            t_end_s=float(t_end),
            r_domain_m=0.38,
            nr=110,
        )
        slump_snaps.append((float(t_end), sol["r_m"] * 1e3, sol["h_m"] * 1e3, sol["r_final_m"] * 1e3))

    # --- Right panel physics: two-fluid DN125 pipeline velocity profiles across G ---
    bulk_fl = erc.UnifiedYieldStressFluid.modified_bingham(tau_0=65.0, mu_p=28.0, c_quad=0.45)
    ll_fl = erc.UnifiedYieldStressFluid.herschel_bulkley(tau_0=12.0, k_cons=2.6, n_idx=1.08)
    r_pipe = 0.0625
    e_ll = 0.0025
    cfg = erc.TwoFluidPipeConfig(
        bulk=bulk_fl,
        lubrication=ll_fl,
        pipe_radius_m=r_pipe,
        ll_thickness_m=e_ll,
    )
    g_vals = np.linspace(1.2e3, 38.0e3, len(snap_times))
    pump_snaps = [erc.compute_twofluid_radial_profiles(cfg, float(g), n_bulk_pts=140, n_ll_pts=60) for g in g_vals]
    u_max_plot = max(float(np.max(p.uz_m_s)) for p in pump_snaps) * 1.30

    frames: list[Image.Image] = []
    for idx, ((t_s, r_mm, h_mm, rf_mm), prof, g_pa_m) in enumerate(zip(slump_snaps, pump_snaps, g_vals)):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.8, 3.85), dpi=110)
        fig.subplots_adjust(left=0.075, right=0.968, bottom=0.145, top=0.885, wspace=0.22)

        # Panel (a): mirror radial thickness profile [-r, +r]
        r_sym = np.concatenate([-r_mm[::-1], r_mm])
        h_sym = np.concatenate([h_mm[::-1], h_mm])
        r_arr_sym = np.concatenate([-r_grid[::-1] * 1e3, r_grid * 1e3])
        h_arr_sym = np.concatenate([h_arrest[::-1] * 1e3, h_arrest * 1e3])

        ax_l.fill_between(r_sym, 0.0, h_sym, color=erc.PALETTE["blue"], alpha=0.28)
        ax_l.plot(r_sym, h_sym, color=erc.PALETTE["navy"], lw=2.1, label=f"1D lubrication PDE ($t = {t_s:.2f}$ s)")
        ax_l.plot(
            r_arr_sym,
            h_arr_sym,
            "--",
            color=erc.PALETTE["vermilion"],
            lw=1.7,
            label=f"Roussel-Coussot arrest ($R_\\infty = {r_inf_mm:.0f}$ mm)",
        )
        ax_l.axvline(250.0, color=erc.PALETTE["slate"], ls=":", lw=1.1)
        ax_l.axvline(-250.0, color=erc.PALETTE["slate"], ls=":", lw=1.1, label="$T_{500}$ target ($R = 250$ mm)")
        ax_l.set_xlim(-355.0, 355.0)
        ax_l.set_ylim(0.0, 154.0)
        ax_l.set_xlabel("Radial position $r$ [mm]")
        ax_l.set_ylabel("Free-surface height $h(r, t)$ [mm]")
        ax_l.set_title(f"(a) Slump-Flow Spreading & Arrest ($SF = {2.0 * rf_mm:.0f}$ mm)", fontsize=10.1)
        ax_l.legend(loc="upper center", fontsize=7.2)

        # Panel (b): two-fluid DN125 coaxial velocity profile u(r) across [-R, +R]
        rr_mm = prof.r_m * 1e3
        uu = prof.uz_m_s
        r_pipe_mm = r_pipe * 1e3
        r_int_mm = (r_pipe - e_ll) * 1e3
        rp_mm = min(prof.r_plug_m * 1e3, r_pipe_mm)

        ax_r.axvspan(r_int_mm, r_pipe_mm, color=erc.PALETTE["orange"], alpha=0.26, label="Mortar LL ($\\ell = 2.5$ mm)")
        ax_r.axvspan(-r_pipe_mm, -r_int_mm, color=erc.PALETTE["orange"], alpha=0.26)
        if uu[0] > 1e-5 and rp_mm > 0.5:
            ax_r.axvspan(-rp_mm, rp_mm, color=erc.PALETTE["sky"], alpha=0.20, label=f"Rigid plug ($r_p = {rp_mm:.1f}$ mm)")

        r_full = np.concatenate([-rr_mm[::-1], rr_mm])
        u_full = np.concatenate([uu[::-1], uu])
        ax_r.plot(r_full, u_full, color=erc.PALETTE["green"], lw=2.2, label=f"$G = {g_pa_m / 1e3:.1f}$ kPa/m")
        ax_r.set_xlim(-r_pipe_mm, r_pipe_mm)
        ax_r.set_ylim(0.0, u_max_plot)
        ax_r.set_xlabel("Pipe radial coordinate $r$ [mm]")
        ax_r.set_ylabel("Axial velocity $u_z(r)$ [m/s]")
        q_ls = prof.flow_rate_m3_s * 1e3
        ax_r.set_title(f"(b) Two-Fluid DN125 Pumping ($Q = {q_ls:.1f}$ L/s)", fontsize=10.1)
        ax_r.legend(loc="upper right", fontsize=7.5)

        buf = io.BytesIO()
        with plt.rc_context({"savefig.bbox": None}):
            fig.savefig(buf, format="png", dpi=110)
        plt.close(fig)
        buf.seek(0)
        im = Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)
        frames.append(im)
        if idx in (len(snap_times) - 1,):
            for _ in range(7):
                frames.append(im.copy())

    durations = [110] * len(frames)
    frames[0].save(
        target,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {target} ({target.stat().st_size / 1024:.1f} KB, {len(frames)} frames)")
    return target


def build_printing_and_buckling_gif(out_path: Path | None = None) -> Path:
    """Render the Part IV two-panel multi-layer B-bar EVP 3DCP & Earth/Moon wall stability GIF."""
    erc.set_plot_style()
    target = out_path or (REPO_ROOT / "docs" / "images" / "printing_and_buckling.gif")
    target.parent.mkdir(parents=True, exist_ok=True)

    # --- Left panel physics (Ch. 17): 3-layer Updated-Lagrangian B-bar Q1 Perzyna EVP deposition ---
    snaps = erc.simulate_multilayer_3dcp(n_layers_max=3, nx_l=16, nz_l=5, n_weld=11)

    # Build 24 animation keyframes across Layers 1 -> 2 -> 3 (squeeze phase + relaxation phase per layer)
    evp_frames_data: list[tuple[int, str, np.ndarray, np.ndarray, np.ndarray, float]] = []
    for k_idx, sn in enumerate(snaps):
        layer_num = k_idx + 1
        c_sq = sn.coords_squeeze * 1e3
        c_rel = sn.coords_relaxed * 1e3
        # 5 frames approaching peak nozzle squeeze, 3 frames relaxing after nozzle passes
        for alpha in (0.35, 0.55, 0.75, 0.90, 1.00):
            # Mild vertical/lateral interpolation toward full squeeze state on top layer
            c_blend = (1.0 - 0.22 * (1.0 - alpha)) * c_sq
            evp_frames_data.append(
                (layer_num, "Active nozzle squeeze", c_blend, sn.elems, sn.yielded_squeeze, sn.nozzle_total_load_pa)
            )
        for beta in (0.35, 0.70, 1.00):
            c_blend = (1.0 - beta) * c_sq + beta * c_rel
            y_flag = sn.yielded_squeeze if beta < 0.85 else np.zeros_like(sn.yielded_squeeze, dtype=bool)
            load_now = (1.0 - beta) * sn.nozzle_total_load_pa
            evp_frames_data.append(
                (layer_num, "Post-pass stress relaxation", c_blend, sn.elems, y_flag, load_now)
            )

    # --- Right panel physics (Ch. 18): Suiker C^1 Hermite buckling vs plastic collapse (Earth vs Moon) ---
    w_grid_mm = np.linspace(20.0, 100.0, 25)
    e0_c, edot_c, t0_c, ath_c, v_up = 6.5e4, 60.0, 2600.0, 1.8, 0.0025
    hb_earth, hp_earth, hb_moon = [], [], []
    for wm in w_grid_mm:
        se = erc.solve_suiker_wall_stability(float(wm) * 1e-3, 2150.0, e0_c, t0_c, v_up, edot_c, ath_c, g_m_s2=9.81, n_elem=18)
        sm = erc.solve_suiker_wall_stability(float(wm) * 1e-3, 2150.0, e0_c, t0_c, v_up, edot_c, ath_c, g_m_s2=1.62, n_elem=18)
        hb_earth.append(float(se["h_buckling_m"]))
        hp_earth.append(float(se["h_plastic_m"]))
        hb_moon.append(float(sm["h_buckling_m"]))

    w_ref_mm = 45.0
    se_ref = erc.solve_suiker_wall_stability(w_ref_mm * 1e-3, 2150.0, e0_c, t0_c, v_up, edot_c, ath_c, g_m_s2=9.81, n_elem=18)
    sm_ref = erc.solve_suiker_wall_stability(w_ref_mm * 1e-3, 2150.0, e0_c, t0_c, v_up, edot_c, ath_c, g_m_s2=1.62, n_elem=18)
    h_cr_earth = min(float(se_ref["h_buckling_m"]), float(se_ref["h_plastic_m"]))
    h_cr_moon = min(float(sm_ref["h_buckling_m"]), float(sm_ref["h_plastic_m"]))
    h_build_targets = np.linspace(0.03, 0.42, len(evp_frames_data))

    frames: list[Image.Image] = []
    for idx, ((l_num, phase_lbl, coords_mm, elems, y_mask, p_noz), h_cmd) in enumerate(
        zip(evp_frames_data, h_build_targets)
    ):
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.8, 3.85), dpi=110)
        fig.subplots_adjust(left=0.075, right=0.968, bottom=0.145, top=0.885, wspace=0.22)

        # Panel (a): B-bar EVP cross-section & von Mises plastification map
        for eid, el in enumerate(elems):
            poly_r = coords_mm[el]
            poly_l = poly_r.copy()
            poly_l[:, 0] *= -1.0
            is_y = bool(y_mask[eid])
            col = erc.PALETTE["vermilion"] if is_y else erc.PALETTE["sky"]
            alp = 0.80 if is_y else 0.45
            ax_l.fill(poly_r[:, 0], poly_r[:, 1], color=col, alpha=alp, edgecolor="white", lw=0.22)
            ax_l.fill(poly_l[:, 0], poly_l[:, 1], color=col, alpha=alp, edgecolor="white", lw=0.22)

        z_top = float(np.max(coords_mm[:, 1]))
        if p_noz > 50.0:
            ax_l.plot([-13.5, 13.5], [z_top + 0.6, z_top + 0.6], color=erc.PALETTE["navy"], lw=3.2)

        ax_l.fill([], [], color=erc.PALETTE["vermilion"], alpha=0.80, label="Yielded ($\\tau_{II} > \\tau_0$)")
        ax_l.fill([], [], color=erc.PALETTE["sky"], alpha=0.45, label="Elastic core ($\\tau_{II} \\leq \\tau_0$)")
        ax_l.set_aspect("equal")
        ax_l.set_xlim(-27.0, 27.0)
        ax_l.set_ylim(0.0, 56.0)
        ax_l.set_xlabel("Transverse coordinate $Y$ [mm]")
        ax_l.set_ylabel("Wall elevation $Z$ [mm]")
        ax_l.set_title(f"(a) Layer {l_num}/3 B-bar EVP ({phase_lbl})", fontsize=9.9)
        ax_l.legend(loc="upper right", fontsize=7.4)

        # Panel (b): Suiker Earth vs Moon critical height map & live vertical build trajectory at w = 45 mm
        ax_r.plot(w_grid_mm, hb_moon, "-", color=erc.PALETTE["orange"], lw=2.1, label="Moon $H_{\\mathrm{buckle}}$ ($1.62$ m/s$^2$)")
        ax_r.plot(w_grid_mm, hp_earth, "--", color=erc.PALETTE["slate"], lw=1.5, label="Earth $H_{\\mathrm{plastic}}$ ($9.81$ m/s$^2$)")
        ax_r.plot(w_grid_mm, hb_earth, "-", color=erc.PALETTE["navy"], lw=2.1, label="Earth $H_{\\mathrm{buckle}}$ ($9.81$ m/s$^2$)")

        h_earth_now = min(float(h_cmd), h_cr_earth)
        h_moon_now = min(float(h_cmd), h_cr_moon)
        ax_r.vlines(w_ref_mm - 1.4, 0.0, h_earth_now, colors=erc.PALETTE["navy"], lw=4.0, alpha=0.85)
        ax_r.vlines(w_ref_mm + 1.4, 0.0, h_moon_now, colors=erc.PALETTE["orange"], lw=4.0, alpha=0.85)
        if h_cmd >= h_cr_earth:
            ax_r.plot([w_ref_mm - 1.4], [h_cr_earth], "x", color=erc.PALETTE["vermilion"], ms=8, mew=2.2)
        if h_cmd >= h_cr_moon:
            ax_r.plot([w_ref_mm + 1.4], [h_cr_moon], "x", color=erc.PALETTE["vermilion"], ms=8, mew=2.2)

        ax_r.plot([], [], "x", color=erc.PALETTE["vermilion"], ms=7, mew=2.0, label="Built $H(t)$ & buckle onset")
        ax_r.set_xlim(20.0, 100.0)
        ax_r.set_ylim(0.0, 0.74)
        ax_r.set_xlabel("Printed wall width $w$ [mm]")
        ax_r.set_ylabel("Critical / built wall height $H$ [m]")
        status_txt = "Moon stable" if h_cmd < h_cr_moon else "Moon buckles"
        ax_r.set_title(f"(b) Wall Stability ($H={h_moon_now:.2f}$ m: {status_txt})", fontsize=9.6)
        ax_r.legend(loc="upper left", fontsize=7.3)

        buf = io.BytesIO()
        with plt.rc_context({"savefig.bbox": None}):
            fig.savefig(buf, format="png", dpi=110)
        plt.close(fig)
        buf.seek(0)
        im = Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)
        frames.append(im)
        if idx == len(evp_frames_data) - 1:
            for _ in range(7):
                frames.append(im.copy())

    durations = [125] * len(frames)
    frames[0].save(
        target,
        save_all=True,
        append_images=frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    print(f"Wrote {target} ({target.stat().st_size / 1024:.1f} KB, {len(frames)} frames)")
    return target


if __name__ == "__main__":
    build_slump_and_pumping_gif()
    build_printing_and_buckling_gif()
