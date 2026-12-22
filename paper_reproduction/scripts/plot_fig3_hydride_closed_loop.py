"""Fig. 3 (Nature Computational Science): Stacked epoch-by-epoch force & density trajectories,
valence density ablation, VJP force attribution, and 1D H3S S-H-S bond-axis profile + residual.

100% raw experimental data (hydride_epoch_trajectories.json, h3s_realspace_drho.npz).
Full 4-sided closed frames, pure white grid-free interiors, inward ticks on all 4 sides.
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from _ncs_style import FIG_WIDTH_DOUBLE, INK, MUTED, apply_ncs_style

NCS_ROOT = Path(__file__).resolve().parents[1]
DATA = NCS_ROOT / "data"
PREVIEW = NCS_ROOT / "scripts" / "previews"
STEM = "fig3_hydride_closed_loop"

SLATE = "#7A8694"
NAVY = "#1F4E78"
TEAL = "#258C87"
GOLD = "#DCA232"
GOLD_DARK = "#9E6D10"
CORAL = "#C83E37"

# Exact validation E_rho (%) from Extended Data Table 1 & res_arm1/2/3.json
DENSITY = np.array([
    [2.311, 2.355, 1.729, 0.700],  # CaH6
    [3.323, 3.284, 2.761, 0.869],  # LaH10
    [5.072, 5.074, 4.397, 1.285],  # H3S
    [3.569, 3.571, 2.962, 0.952],  # Pooled (all 18)
])
ARM2_FINAL_DENSITY = 3.883  # Epoch 8 pooled density error of Closed-loop (F only)

# Exact VJP force attribution (meV A^-1) from Extended Data Table 1 & res_arm3.json
PRESSURE = [140, 175, 210, 150, 185, 215, 165, 195, 225]
FEEDBACK = np.array([1.88527, 3.02596, 5.20421, 1.14446, 1.24265, 0.94796,
                     10.10303, 10.96538, 11.61054])
DIRECT = np.array([0.21505, 0.21909, 0.20297, 0.17457, 0.08905, 0.013737,
                   0.22746, 0.25631, 0.26789])


def panel_a_stacked(ax_top: plt.Axes, ax_bot: plt.Axes, traj: dict) -> None:
    """Stacked epoch-by-epoch (0..8) Force MAE and Valence Density Error with ALL raw data points."""
    epochs = np.arange(0, 9)
    zs_f = traj["zero_shot"]["force_mae_meV_A"]
    zs_r = traj["zero_shot"]["E_rho_pct"]

    a1_f = [zs_f] + [e["force_mae_meV_A"] for e in traj["arm1_open_loop"]["epochs"]]
    a1_r = [zs_r] + [e["E_rho_pct"] for e in traj["arm1_open_loop"]["epochs"]]
    a2_f = [zs_f] + [e["force_mae_meV_A"] for e in traj["arm2_force_only"]["epochs"]]
    a2_r = [zs_r] + [e["E_rho_pct"] for e in traj["arm2_force_only"]["epochs"]]
    a3_f = [zs_f] + [e["force_mae_meV_A"] for e in traj["arm3_joint"]["epochs"]]
    a3_r = [zs_r] + [e["E_rho_pct"] for e in traj["arm3_joint"]["epochs"]]

    # Top subpanel: Force MAE (all 9 points plotted with crisp markers)
    ax_top.plot(epochs, a1_f, "-s", color=NAVY, lw=1.15, ms=2.9, mfc="white", mew=0.85,
                label="Open-loop (F only)", zorder=3)
    ax_top.plot(epochs, a2_f, "-D", color=GOLD, lw=1.20, ms=3.1, mfc=GOLD, mec="white", mew=0.35,
                label="Closed-loop (F only)", zorder=4)
    ax_top.plot(epochs, a3_f, "-o", color=CORAL, lw=1.25, ms=3.3, mfc=CORAL, mec="white", mew=0.35,
                label="PxD-Echo (F + \u03c1)", zorder=5)

    ax_top.set(xlim=(-0.4, 8.52), ylim=(15.0, 38.0),
               yticks=[15, 20, 25, 30, 35])
    ax_top.set_ylabel(r"Force MAE (meV $\mathrm{\AA}^{-1}$)", fontsize=6.4)
    ax_top.set_xticks([0, 2, 4, 6, 8])
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.grid(False)
    ax_top.legend(loc="upper right", fontsize=5.8, handlelength=1.5, handletextpad=0.35,
                  frameon=False, labelspacing=0.20, borderpad=0.25)

    # Bottom subpanel: Valence density error E_rho (%) (all 9 points plotted with crisp markers)
    ax_bot.plot(epochs, a1_r, "-s", color=NAVY, lw=1.15, ms=2.9, mfc="white", mew=0.85,
                label="Open-loop (F only)", zorder=3)
    ax_bot.plot(epochs, a2_r, "-D", color=GOLD, lw=1.20, ms=3.1, mfc=GOLD, mec="white", mew=0.35,
                label="Closed-loop (F only)", zorder=4)
    ax_bot.plot(epochs, a3_r, "-o", color=CORAL, lw=1.25, ms=3.3, mfc=CORAL, mec="white", mew=0.35,
                label="PxD-Echo (F + \u03c1)", zorder=5)

    # Drift and reduction callout arrows offset cleanly to x=8.24 to avoid Epoch-8 markers
    ax_bot.plot([1.0, 8.24], [a2_r[1], a2_r[1]], ls=":", lw=0.65, color=GOLD_DARK, zorder=2)
    ax_bot.plot([8.0, 8.24], [a2_r[-1], a2_r[-1]], ls=":", lw=0.65, color=GOLD_DARK, zorder=2)
    ax_bot.annotate("", xy=(8.24, a2_r[-1]), xytext=(8.24, a2_r[1]),
                    arrowprops=dict(arrowstyle="-|>", color=GOLD_DARK, lw=0.9, mutation_scale=7,
                                    shrinkA=0, shrinkB=0))
    ax_bot.text(8.04, 3.25, "Force-only drift (+31%)", ha="right", va="center",
                fontsize=5.8, fontweight="bold", color=GOLD_DARK)

    ax_bot.annotate("", xy=(8.24, a3_r[-1]), xytext=(8.24, 1.92),
                    arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.9, mutation_scale=7,
                                    shrinkA=0, shrinkB=0))
    ax_bot.text(8.04, 1.56, "Joint: 0.95% (\u221273%)", ha="right", va="center",
                fontsize=5.8, fontweight="bold", color=CORAL)

    ax_bot.set(xlim=(-0.4, 8.52), ylim=(0.65, 4.35),
               yticks=[1.0, 2.0, 3.0, 4.0],
               xlabel="Training epoch")
    ax_bot.set_ylabel(r"Density error $E_\rho$ (%)", fontsize=6.4)
    ax_bot.set_xticks([0, 2, 4, 6, 8])
    ax_bot.grid(False)
    ax_bot.legend(loc="lower left", fontsize=5.7, handlelength=1.5, handletextpad=0.35,
                  frameon=False, labelspacing=0.18, borderpad=0.25)


def panel_b_bars(ax: plt.Axes) -> None:
    """Exact full-grid valence density error E_rho (%) across hydride compounds and pooled."""
    colors = (SLATE, NAVY, GOLD, CORAL)
    arms = (
        "Zero-shot",
        "Open-loop (F only, ep. 2)",
        "Closed-loop (F only, ep. 1)",
        "PxD-Echo (F + \u03c1, ep. 8)",
    )
    x = np.arange(4)
    bar_handles = []
    for j, (color, arm) in enumerate(zip(colors, arms)):
        offset = (j - 1.5) * 0.195
        bc = ax.bar(x + offset, DENSITY[:, j], width=0.175, color=color, label=arm, zorder=3)
        bar_handles.append(bc)

    # Mark Epoch-8 drifted density of Closed-loop (F only) directly above Pooled gold bar
    x_pool_arm2 = x[3] + (2 - 1.5) * 0.195
    ax.plot([x_pool_arm2, x_pool_arm2], [DENSITY[3, 2], ARM2_FINAL_DENSITY],
            color=GOLD_DARK, lw=0.75, ls=":", zorder=4)
    ep8_h, = ax.plot(x_pool_arm2, ARM2_FINAL_DENSITY, marker="D", ms=3.8, mfc="white",
                     mec=GOLD_DARK, mew=0.95, ls="none", label="Closed-loop (F only, ep. 8)", zorder=5)

    handles = bar_handles + [ep8_h]
    labels = list(arms) + ["Closed-loop (F only, ep. 8)"]
    ax.set_xticks(x, [r"$\mathrm{CaH_6}$", r"$\mathrm{LaH_{10}}$", r"$\mathrm{H_3S}$", "Pooled"])
    ax.set(xlim=(-0.58, 3.58), ylim=(0.0, 6.25),
           yticks=[0, 1, 2, 3, 4, 5, 6],
           ylabel=r"Density error $E_\rho$ (%)")
    ax.grid(False)
    ax.legend(handles, labels, ncol=2, loc="upper left", fontsize=5.35, columnspacing=0.55,
              handlelength=1.05, handletextpad=0.30, frameon=False, labelspacing=0.20)


def panel_c_vjp(ax: plt.Axes) -> None:
    """Exact VJP force attribution (electronic feedback vs direct geometric)."""
    xpos = np.arange(9) + np.repeat([0.0, 0.45, 0.90], 3)
    ax.set_yscale("log")
    ax.grid(False)
    ax.vlines(xpos, DIRECT, FEEDBACK, lw=1.05, color=TEAL, alpha=0.80, zorder=2)
    ax.plot(xpos, FEEDBACK, "o", color=TEAL, ms=4.8, label=r"Multipole feedback ($\mathbf{F}_{\mathrm{coeff}}$)", zorder=4)
    ax.plot(xpos, DIRECT, "s", color=TEAL, mfc="white", mew=1.05, ms=4.4, label=r"Direct geometric ($\mathbf{F}_{\mathrm{dir}}$)", zorder=4)
    for x, f, ratio in zip(xpos, FEEDBACK, FEEDBACK / DIRECT):
        ax.annotate(f"{ratio:.0f}\u00d7", (x, f), xytext=(0, 4.0), textcoords="offset points",
                    size=6.4, ha="center", va="bottom", color=INK)

    ax.set_xticks(xpos, [str(p) for p in PRESSURE], fontsize=6.2)
    ax.set(xlim=(-0.65, 9.65), ylim=(0.008, 65.0), ylabel=r"Force RMS (meV $\mathrm{\AA}^{-1}$)")
    ax.set_yticks([0.01, 0.1, 1, 10, 50], ["0.01", "0.1", "1", "10", "50"])
    ax.minorticks_off()

    # Underline brackets + compound names below pressure ticks
    groups = [
        (xpos[0] - 0.30, xpos[2] + 0.30, xpos[1], r"$\mathrm{H_3S}$"),
        (xpos[3] - 0.30, xpos[5] + 0.30, xpos[4], r"$\mathrm{CaH_6}$"),
        (xpos[6] - 0.30, xpos[8] + 0.30, xpos[7], r"$\mathrm{LaH_{10}}$"),
    ]
    for x0, x1, xm, chem in groups:
        ax.plot([x0, x1], [-0.115, -0.115], transform=ax.get_xaxis_transform(),
                color=INK, lw=0.65, clip_on=False)
        ax.text(xm, -0.145, chem, transform=ax.get_xaxis_transform(),
                ha="center", va="top", fontsize=6.8, color=INK, clip_on=False)

    ax.text(0.82, 0.08, "Pressure (GPa)", transform=ax.transAxes,
            ha="center", va="bottom", fontsize=6.3, color=INK)
    ax.text(0.06, 0.04, "Direct geometric force", transform=ax.transAxes,
            ha="left", va="bottom", fontsize=5.8, color=TEAL)
    ax.legend(ncol=1, loc="upper left", fontsize=6.0, handlelength=1.2, handletextpad=0.35,
              frameon=False, labelspacing=0.22)


def panel_d_stacked(ax_top: plt.Axes, ax_bot: plt.Axes, h3s: np.lib.npyio.NpzFile) -> None:
    """Exact 1D S-H-S bond-axis redistribution profile + bottom residual subpanel."""
    a_lat = float(h3s["cell"][0, 0])
    nx = int(h3s["grid"][0])
    x_grid = np.linspace(0, a_lat, nx, endpoint=False)
    dft_1d = h3s["drho_dft"][:, 0, 0]
    arm1_1d = h3s["drho_arm1"][:, 0, 0]
    arm3_1d = h3s["drho_arm3"][:, 0, 0]
    res1 = arm1_1d - dft_1d
    res3 = arm3_1d - dft_1d

    # Top subpanel: Δρ_pair(x)
    ax_top.axhline(0.0, color=SLATE, lw=0.60, zorder=1)
    ax_top.axvline(a_lat / 2.0, color=MUTED, lw=0.75, ls="--", zorder=1)
    ax_top.plot(x_grid, dft_1d, color=INK, lw=1.25, label="DFT", zorder=4)
    ax_top.plot(x_grid, arm1_1d, color=NAVY, lw=1.10, ls="--", label="Open-loop (F only)", zorder=3)
    ax_top.plot(x_grid, arm3_1d, color=CORAL, lw=1.15, ls="-", label="PxD-Echo (F + \u03c1)", zorder=5)
    ax_top.set(xlim=(0.0, a_lat), ylim=(-0.46, 0.48),
               yticks=[-0.4, -0.2, 0.0, 0.2, 0.4],
               ylabel=r"$\Delta\rho_{\mathrm{pair}}$ ($e\,\mathrm{\AA}^{-3}$)")
    ax_top.tick_params(axis="x", labelbottom=False)
    ax_top.grid(False)
    ax_top.text(a_lat / 2.0 - 0.07, 0.41, "H site", fontsize=6.3, color=MUTED, ha="right", va="top")
    ax_top.legend(ncol=1, loc="lower left", fontsize=5.8, handlelength=1.6, handletextpad=0.35,
                  frameon=False, labelspacing=0.18, borderpad=0.25)

    # Bottom subpanel: Residual (pred - DFT)
    ax_bot.axhline(0.0, color=SLATE, lw=0.55, zorder=1)
    ax_bot.axvline(a_lat / 2.0, color=MUTED, lw=0.75, ls="--", zorder=1)
    ax_bot.plot(x_grid, res1, color=NAVY, lw=1.05, ls="--", zorder=3)
    ax_bot.plot(x_grid, res3, color=CORAL, lw=1.10, ls="-", zorder=4)

    # Clean callouts pointing to bond-region residuals (away from H-core cusp)
    idx_left = int(0.32 * nx)   # x ~ 0.95 A
    idx_right = int(0.68 * nx)  # x ~ 2.03 A
    ax_bot.annotate("PxD-Echo residual", (x_grid[idx_right], res3[idx_right]),
                    xytext=(2.18, 0.048), ha="center", va="bottom", fontsize=5.7, color=CORAL,
                    arrowprops=dict(arrowstyle="-|>", color=CORAL, lw=0.65, mutation_scale=6, shrinkB=2))
    ax_bot.annotate("Open-loop residual", (x_grid[idx_right], res1[idx_right]),
                    xytext=(2.25, -0.068), ha="center", va="top", fontsize=5.7, color=NAVY,
                    arrowprops=dict(arrowstyle="-|>", color=NAVY, lw=0.65, mutation_scale=6, shrinkB=2))
    ax_bot.text(0.04, 0.88, "1D $L_1$: 12.1% \u2192 7.3%", transform=ax_bot.transAxes,
                ha="left", va="top", fontsize=5.7, color=INK)

    ax_bot.set(xlim=(0.0, a_lat), ylim=(-0.105, 0.085),
               yticks=[-0.08, 0.0, 0.08],
               xlabel=r"Coordinate $x$ along S–H–S bond ($\mathrm{\AA}$)")
    ax_bot.set_ylabel(r"Residual ($e\,\mathrm{\AA}^{-3}$)", fontsize=6.4)
    ax_bot.grid(False)


def main() -> None:
    traj = json.loads((DATA / "hydride_epoch_trajectories.json").read_text(encoding="utf-8"))
    h3s = np.load(DATA / "h3s_realspace_drho.npz")

    apply_ncs_style(keep_top_right=True)
    plt.rcParams.update({
        "font.size": 6.6,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
    })

    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 5.45), facecolor="white")

    # Panel a: stacked top (Force MAE) + bottom (Density E_rho)
    ax_a_top = fig.add_axes([0.088, 0.774, 0.390, 0.170])
    ax_a_bot = fig.add_axes([0.088, 0.568, 0.390, 0.180])

    # Panel b: grouped density bars
    ax_b = fig.add_axes([0.578, 0.568, 0.402, 0.376])

    # Panel c: VJP force attribution
    ax_c = fig.add_axes([0.088, 0.115, 0.390, 0.350])

    # Panel d: stacked top (Δρ_pair) + bottom (Residual)
    ax_d_top = fig.add_axes([0.578, 0.240, 0.402, 0.225])
    ax_d_bot = fig.add_axes([0.578, 0.115, 0.402, 0.108])

    for x, y, ltr in [(0.010, 0.968, "a"), (0.502, 0.968, "b"),
                      (0.010, 0.488, "c"), (0.502, 0.488, "d")]:
        fig.text(x, y, ltr, fontsize=8.8, fontweight="bold", color=INK, va="center")

    panel_a_stacked(ax_a_top, ax_a_bot, traj)
    panel_b_bars(ax_b)
    panel_c_vjp(ax_c)
    panel_d_stacked(ax_d_top, ax_d_bot, h3s)

    PREVIEW.mkdir(parents=True, exist_ok=True)
    out_dir = NCS_ROOT / "figures"; out_dir.mkdir(exist_ok=True); fig.savefig(out_dir / f"{STEM}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(PREVIEW / f"{STEM}.png", dpi=600)
    plt.close(fig)
    print(f"Saved redesigned raw-data NCS {STEM}.pdf cleanly!")


if __name__ == "__main__":
    main()
