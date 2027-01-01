"""Generate the README 'Physics in Motion' hero animation (docs/images/slump_and_pumping.gif).

Left panel  (Part II, Ch. 07): Axisymmetric viscoplastic slump-flow spreading h(r, t) from the
    conservative 1D lubrication PDE (simulate_axisymmetric_slump_flow_pde), converging onto the
    exact Roussel-Coussot yield-arrest dome h_inf(r) while contrasting viscous gravity spreading.
Right panel (Part III, Ch. 12): Exact Zhaidarbek & Wang (2023) two-fluid coaxial pipeline pumping
    velocity profile u(r; G) in a DN125 steel line as modified pressure gradient G ramps up,
    showing the translating unyielded concrete plug core riding on the high-shear mortar
    lubrication layer near r = R.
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
        fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(9.4, 3.85), dpi=110)
        fig.subplots_adjust(left=0.075, right=0.98, bottom=0.16, top=0.86, wspace=0.25)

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
        ax_l.set_ylim(0.0, 145.0)
        ax_l.set_xlabel("Radial position $r$ [mm]")
        ax_l.set_ylabel("Free-surface height $h(r, t)$ [mm]")
        ax_l.set_title(f"(a) Slump-Flow Spreading & Arrest ($SF = {2.0 * rf_mm:.0f}$ mm)", fontsize=10.1)
        ax_l.legend(loc="upper right", fontsize=7.5)

        # Panel (b): two-fluid DN125 coaxial velocity profile u(r) across [-R, +R]
        rr_mm = prof.r_m * 1e3
        uu = prof.uz_m_s
        r_pipe_mm = r_pipe * 1e3
        r_int_mm = (r_pipe - e_ll) * 1e3
        rp_mm = min(prof.r_plug_m * 1e3, r_pipe_mm)

        ax_r.axvspan(r_int_mm, r_pipe_mm, color=erc.PALETTE["orange"], alpha=0.26, label="Mortar LL ($e = 2.5$ mm)")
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


if __name__ == "__main__":
    build_slump_and_pumping_gif()
