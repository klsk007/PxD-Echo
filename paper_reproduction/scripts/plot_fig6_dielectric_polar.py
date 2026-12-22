"""Fig. 6 (Nature Computational Science): Polar insulator transfer, boundary switching, and end-to-end IR spectroscopy.

Panels (all 6 use full 4-sided closed frames, pure white grid-free interiors, inward ticks):
  a  Stage A validation ablation (Geometry vs On-site frozen vs Bond flux, n=502)
  b  Stage A locked blind-test cumulative error distributions (n=545)
  c  Stage B polar supercell force RMSE showing 23x/33x error surge when retaining metallic baseline
  d  Static permittivity parity across 10 held-out NIMS supercells
  e  End-to-end ML vs DFT complex IR permittivity of held-out wurtzite AlP with Reststrahlen shading
  f  End-to-end ML vs DFT complex IR permittivity of blind-test zincblende BeO with Reststrahlen shading
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

from _ncs_style import FIG_WIDTH_DOUBLE, INK, MUTED, add_panel_label, apply_ncs_style

NCS_ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = NCS_ROOT / "data"
TRAINED = DATA_ROOT / "dielectric_trained_results.json"
SPECTRA = DATA_ROOT / "blind_ir_spectra.json"
STEM = "fig6_dielectric_polar"

# Harmonized Nature Portfolio palette
SLATE = "#7A8694"
NAVY = "#1F4E78"
TEAL = "#2B938D"
CORAL = "#D94E48"
PURPLE = "#8E5E9D"
GREEN = "#3F9359"
TAUPE = "#8C6D62"
GOLD_SHADE = "#FCE6A8"
GOLD_TEXT = "#B57B1C"


def _apply_fig6_style() -> None:
    apply_ncs_style(keep_top_right=True)
    plt.rcParams.update({
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.grid": False,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": True,
        "ytick.right": True,
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "font.size": 6.6,
        "axes.labelsize": 7.0,
        "xtick.labelsize": 6.1,
        "ytick.labelsize": 6.1,
        "legend.fontsize": 5.8,
        "axes.linewidth": 0.60,
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
    })


def panel_a_ablation(ax: plt.Axes, stage_a: dict) -> None:
    metrics = ["loss", "born_mae", "n_mae", "asr_raw"]
    variants = [
        ("geometry_val", "Geometry", SLATE, "o", -0.22),
        ("onsite_tp_val", "On-site frozen", TEAL, "s", 0.0),
        ("bond_tp_val", "Bond flux (\u221248.5% vs geom.)", CORAL, "D", 0.22),
    ]
    # Custom per-(variant, metric) label offsets (dx_pt, dy_pt, ha, va) to prevent any overlap
    label_offsets = {
        (0, 0): (4.0, 2.5, "left", "bottom"),
        (1, 0): (4.0, 1.0, "left", "bottom"),
        (2, 0): (0.0, -10.5, "center", "top"),
        (0, 1): (0.0, 6.5, "center", "bottom"),
        (1, 1): (4.0, 1.5, "left", "bottom"),
        (2, 1): (4.0, -2.0, "left", "center"),
        (0, 2): (0.0, 7.5, "center", "bottom"),
        (1, 2): (0.0, -11.0, "center", "top"),
        (2, 2): (4.0, -1.5, "left", "center"),
        (0, 3): (4.0, 2.0, "left", "bottom"),
        (1, 3): (4.0, 1.5, "left", "bottom"),
        (2, 3): (0.0, -9.5, "center", "top"),
    }

    for j, (key, label, color, marker, dx) in enumerate(variants):
        summary = stage_a[key]["summary"]["all"]
        vals = np.array([summary[m]["value"] for m in metrics], dtype=float)
        ci = np.array([summary[m]["bootstrap95"] for m in metrics], dtype=float).T
        yerr = np.abs(ci - vals)
        xs = np.arange(len(metrics)) + dx
        ax.errorbar(
            xs, vals, yerr=yerr, fmt=marker, color=color,
            ms=3.6, elinewidth=0.95, capsize=1.8, capthick=0.8,
            label=label, zorder=3 + j,
        )
        for i, (x_i, v_i) in enumerate(zip(xs, vals)):
            ox, oy, ha, va = label_offsets[(j, i)]
            txt = f"{v_i:.3f}" if (i == 2 and j >= 1) else f"{v_i:.2f}"
            ax.annotate(
                txt, (x_i, v_i), xytext=(ox, oy), textcoords="offset points",
                fontsize=5.4, color=INK, ha=ha, va=va,
            )

    ax.set_yscale("log")
    ax.set_xlim(-0.55, 3.65)
    ax.set_ylim(0.048, 1.45)
    ax.set_xticks(range(4))
    ax.set_xticklabels(["Loss", r"$Z^*$ ($e$)", r"$n$", r"Raw ASR ($e$)"])
    ax.yaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel("Validation metric (MAE / loss)")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.35, borderpad=0.25, labelspacing=0.25)


def panel_b_cdf(ax: plt.Axes, records: list[dict]) -> None:
    curves = [
        ("born_1e_mae", r"$1e$ skew", PURPLE, ":", 1.15),
        ("n_mae", r"$n$ (median 0.035)", GREEN, "--", 1.15),
        ("born_mae", r"$Z^*$ (median 0.075 $e$)", NAVY, "-", 1.20),
        ("eps_inf_mae", r"$\varepsilon_\infty$ (median 0.072)", CORAL, "-", 1.20),
    ]
    n_rec = len(records)
    x_min, x_max = 1e-3, 1e2
    for metric, label, color, ls, lw in curves:
        raw = np.sort(np.array([r["metrics"][metric] for r in records], dtype=float))
        x = np.r_[x_min, np.clip(raw, x_min, x_max), x_max]
        y = np.r_[0.0, np.arange(1, n_rec + 1) / n_rec, 1.0]
        ax.step(x, y, where="post", color=color, ls=ls, lw=lw, label=label)

    ax.set_xscale("log")
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(-0.02, 1.05)
    ax.xaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1e0, 1e1, 1e2]))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlabel("Crystal MAE")
    ax.set_ylabel("Cumulative fraction")
    ax.legend(
        loc="lower right", frameon=True, facecolor="white", edgecolor="#D8E0E8",
        framealpha=0.92, handlelength=1.5, handletextpad=0.4, borderpad=0.35, labelspacing=0.25,
    )


def panel_c_forces(ax: plt.Axes, stage_b: dict) -> None:
    groups = ["Val (n = 6)", "Test (n = 4)"]
    ind_v, ind_t = stage_b["independent_val"], stage_b["independent_test"]
    ret_v, ret_t = stage_b["retained_val"], stage_b["retained_test"]

    ind_ref = [ind_v["summary"]["reference_force_eV_A_rmse"]["value"] * 1000.0,
               ind_t["summary"]["reference_force_eV_A_rmse"]["value"] * 1000.0]
    ind_pred = [ind_v["summary"]["predicted_force_eV_A_rmse"]["value"] * 1000.0,
                ind_t["summary"]["predicted_force_eV_A_rmse"]["value"] * 1000.0]
    ret_pred = [ret_v["summary"]["predicted_force_eV_A_rmse"]["value"] * 1000.0,
                ret_t["summary"]["predicted_force_eV_A_rmse"]["value"] * 1000.0]

    # Per-crystal individual supercell RMSEs (meV/A)
    dots_ref = [
        [c["metrics"]["reference_force_eV_A_rmse"] * 1000.0 for c in ind_v["crystals"]],
        [c["metrics"]["reference_force_eV_A_rmse"] * 1000.0 for c in ind_t["crystals"]],
    ]
    dots_pred = [
        [c["metrics"]["predicted_force_eV_A_rmse"] * 1000.0 for c in ind_v["crystals"]],
        [c["metrics"]["predicted_force_eV_A_rmse"] * 1000.0 for c in ind_t["crystals"]],
    ]
    dots_ret = [
        [c["metrics"]["predicted_force_eV_A_rmse"] * 1000.0 for c in ret_v["crystals"]],
        [c["metrics"]["predicted_force_eV_A_rmse"] * 1000.0 for c in ret_t["crystals"]],
    ]

    x = np.array([0.0, 1.0])
    w = 0.24
    ax.bar(x - w, ind_ref, width=w, color=SLATE, alpha=0.92,
           label=r"Indep. (DFT $Z^*,\,\varepsilon_\infty$)", zorder=2)
    ax.bar(x, ind_pred, width=w, color=TEAL, alpha=0.92,
           label=r"Indep. (ML $Z^*,\,\varepsilon_\infty$)", zorder=2)
    ax.bar(x + w, ret_pred, width=w, color=CORAL, alpha=0.92,
           label=r"Retained ($\chi_{\rm ret}=1$)", zorder=2)

    # Overlay exact per-supercell dots with deterministic slight horizontal spread
    for gi in range(2):
        for offset, ys, dcol in [
            (-w, dots_ref[gi], "#495460"),
            (0.0, dots_pred[gi], "#145A56"),
            (w, dots_ret[gi], "#8E221D"),
        ]:
            ys_arr = np.sort(np.array(ys))
            spread = np.linspace(-0.055, 0.055, len(ys_arr))
            ax.scatter(
                np.full_like(ys_arr, x[gi] + offset) + spread, ys_arr,
                s=10, color=dcol, edgecolors="white", linewidths=0.35, zorder=4,
            )

    # Bar value annotations
    for gi in range(2):
        ax.text(x[gi] - w, max(ind_ref[gi], max(dots_ref[gi])) * 1.18, f"{ind_ref[gi]:.2f}",
                ha="center", va="bottom", fontsize=5.6, color=INK)
        ax.text(x[gi], max(ind_pred[gi], max(dots_pred[gi])) * 1.18, f"{ind_pred[gi]:.2f}",
                ha="center", va="bottom", fontsize=5.6, color=INK)

    # Bold surge callouts for Retained bars (placed cleanly above max individual dot)
    ax.text(x[0] + w, max(ret_pred[0], max(dots_ret[0])) * 1.16, "60.01\n(23\u00d7)",
            ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=INK, linespacing=1.02)
    ax.text(x[1] + w, max(ret_pred[1], max(dots_ret[1])) * 1.16, "158.01\n(33\u00d7)",
            ha="center", va="bottom", fontsize=5.6, fontweight="bold", color=INK, linespacing=1.02)

    ax.set_yscale("log")
    ax.set_xlim(-0.50, 1.50)
    ax.set_ylim(0.18, 8500.0)
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 5, 20, 100, 500, 5000]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_ylabel(r"Force RMSE (meV $\mathrm{\AA}^{-1}$)")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.01), frameon=False,
              handlelength=1.05, handletextpad=0.35, borderpad=0.25, labelspacing=0.18, fontsize=5.4)


def panel_d_parity(ax: plt.Axes, stage_b: dict) -> None:
    val = stage_b["independent_val"]["crystals"]
    test = stage_b["independent_test"]["crystals"]
    all_pts = val + test

    lim = (0.0, 26.0)
    ax.plot(lim, lim, color=SLATE, ls="--", lw=0.85, zorder=1)
    ax.text(17.2, 18.8, "Identity (y = x)", rotation=40, fontsize=5.6, color=SLATE,
            ha="center", va="center")

    # Open circles: Stage A + Phi_DFT
    x_a = [r["eps0_ref"] for r in all_pts]
    y_a = [r["eps0_zpred_phiref"] for r in all_pts]
    ax.scatter(x_a, y_a, s=26, facecolors="none", edgecolors=NAVY, linewidths=0.85,
               marker="o", label=r"A + $\Phi_{\rm DFT}$", zorder=3)

    # Filled circles: A + B val
    ax.scatter([r["eps0_ref"] for r in val], [r["eps0_full_pred"] for r in val],
               s=20, color=NAVY, edgecolors="white", linewidths=0.35,
               marker="o", label="A + B val", zorder=4)

    # Filled diamonds: A + B test
    ax.scatter([r["eps0_ref"] for r in test], [r["eps0_full_pred"] for r in test],
               s=22, color=CORAL, edgecolors="white", linewidths=0.35,
               marker="D", label="A + B test", zorder=5)

    # Clean non-overlapping crystal labels
    label_pos = {
        "RbF":  (3.4, 8.2, "center", "bottom"),
        "BeO":  (6.2, 2.2, "center", "top"),
        "BAs":  (11.3, 6.2, "left", "top"),
        "AlP":  (7.5, 11.4, "right", "bottom"),
        "GaN":  (9.6, 15.2, "right", "bottom"),
        "AlSb": (12.8, 16.6, "right", "bottom"),
        "InP":  (15.3, 9.5, "left", "top"),
        "GaAs": (18.4, 15.0, "left", "center"),
        "GaSb": (20.8, 23.8, "center", "bottom"),
    }
    for r in all_pts:
        name = r["id"].split("-")[-1]
        xr, yp = r["eps0_ref"], r["eps0_full_pred"]
        if name == "InN":
            ax.annotate(
                "InN\n(PBE gap = 0)", (xr, yp), xytext=(20.8, 6.8),
                ha="center", va="center", fontsize=5.6, color=INK,
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.6, shrinkA=1, shrinkB=4,
                                mutation_scale=6),
            )
        elif name in label_pos:
            tx, ty, ha, va = label_pos[name]
            ax.annotate(
                name, (xr, yp), xytext=(tx, ty), ha=ha, va=va,
                fontsize=5.4, color=INK,
                arrowprops=dict(arrowstyle="-", color="#9AA6B2", lw=0.45, shrinkA=0.5, shrinkB=3),
            )

    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xticks([0, 5, 10, 15, 20, 25])
    ax.set_yticks([0, 5, 10, 15, 20, 25])
    ax.set_xlabel(r"DFT $\bar{\varepsilon}_0$")
    ax.set_ylabel(r"Predicted $\bar{\varepsilon}_0$")
    ax.legend(loc="upper left", frameon=False, handletextpad=0.35, borderpad=0.25, labelspacing=0.25)


def _plot_ir_panel(
    ax: plt.Axes,
    spec: dict,
    xlim: tuple[float, float],
    ylim: tuple[float, float],
    yticks: list[float],
    crystal_label: str,
    eps0_text: str,
    rs_text_xy: tuple[float, float],
    to_x_offset: float,
    lo_x_offset: float,
    show_ylabel: bool = True,
) -> None:
    w = np.array(spec["omega_meV"], dtype=float)
    re_dft = np.array(spec["dft"]["re"], dtype=float)
    im_dft = np.array(spec["dft"]["im"], dtype=float)
    re_ml = np.array(spec["end2end_ml"]["re"], dtype=float)

    # Exact Reststrahlen band where Re eps_DFT(omega) < 0
    neg = w[re_dft < 0.0]
    w_to, w_lo = float(neg[0]), float(neg[-1])
    ax.axvspan(w_to, w_lo, color=GOLD_SHADE, alpha=0.50, lw=0, zorder=0)
    ax.axhline(0.0, color=SLATE, lw=0.55, zorder=1)

    ax.plot(w, re_dft, color=NAVY, lw=1.15, ls="-", label=r"Re $\varepsilon$ (DFT)", zorder=3)
    ax.plot(w, im_dft, color=TAUPE, lw=1.05, ls=":", label=r"Im $\varepsilon$ (DFT)", zorder=2)
    ax.plot(w, re_ml, color=CORAL, lw=1.10, ls="--", label=r"Re $\varepsilon$ (A+B)", zorder=4)

    # TO / LO labels at top of Reststrahlen edges
    y_top = ylim[1] - 0.055 * (ylim[1] - ylim[0])
    ax.text(w_to + to_x_offset, y_top, "TO", fontsize=5.8, color=INK, ha="right", va="top")
    ax.text(w_lo + lo_x_offset, y_top, "LO", fontsize=5.8, color=INK, ha="left", va="top")

    # Reststrahlen callout
    ax.text(
        rs_text_xy[0], rs_text_xy[1], "Reststrahlen\n" + r"(Re $\varepsilon < 0$)",
        fontsize=5.5, color=GOLD_TEXT, ha="left", va="center", linespacing=1.15,
    )

    # Bottom-left crystal & static permittivity tag
    ax.text(
        0.04, 0.05, f"{crystal_label}\n{eps0_text}",
        transform=ax.transAxes, ha="left", va="bottom",
        fontsize=5.8, color=INK, linespacing=1.18,
    )

    ax.set_xlim(xlim)
    ax.set_ylim(ylim)
    ax.set_yticks(yticks)
    ax.set_xlabel(r"Photon energy $\hbar\omega$ (meV)")
    if show_ylabel:
        ax.set_ylabel(r"Permittivity $\varepsilon(\omega)$")
    ax.legend(loc="upper left", frameon=False, handlelength=1.45, handletextpad=0.35,
              borderpad=0.25, labelspacing=0.22)


def main() -> None:
    trained = json.loads(TRAINED.read_text(encoding="utf-8"))
    spectra = json.loads(SPECTRA.read_text(encoding="utf-8"))
    stage_a, stage_b = trained["stageA"], trained["stageB"]
    test_records = stage_a["bond_tp_test"]["records_compact"]

    _apply_fig6_style()
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 4.45), facecolor="white")
    gs = fig.add_gridspec(
        2, 3,
        left=0.072, right=0.985, top=0.935, bottom=0.095,
        wspace=0.28, hspace=0.33,
    )
    axes = [fig.add_subplot(gs[r, c]) for r in range(2) for c in range(3)]

    panel_a_ablation(axes[0], stage_a)
    panel_b_cdf(axes[1], test_records)
    panel_c_forces(axes[2], stage_b)
    panel_d_parity(axes[3], stage_b)

    _plot_ir_panel(
        axes[4], spectra["nims:wurtzite-AlP"],
        xlim=(10.0, 78.0), ylim=(-38.0, 76.0), yticks=[-25, 0, 25, 50, 75],
        crystal_label="Wurtzite AlP",
        eps0_text=r"$\bar{\varepsilon}_0$: $10.51$ DFT vs $10.27$ ML",
        rs_text_xy=(60.2, 42.0), to_x_offset=-1.2, lo_x_offset=1.0,
        show_ylabel=True,
    )
    _plot_ir_panel(
        axes[5], spectra["nims:zincblende-BeO"],
        xlim=(20.0, 152.0), ylim=(-75.0, 152.0), yticks=[-50, 0, 50, 100, 150],
        crystal_label="Zincblende BeO",
        eps0_text=r"$\bar{\varepsilon}_0$: $7.01$ DFT vs $5.34$ ML",
        rs_text_xy=(92.0, 96.0), to_x_offset=-2.5, lo_x_offset=2.0,
        show_ylabel=False,
    )

    for ax, ltr in zip(axes, ["a", "b", "c", "d", "e", "f"]):
        add_panel_label(ax, ltr, dx_pt=-22.0, dy_pt=5.5, fontsize=8.5)

    previews = NCS_ROOT / "scripts" / "previews"
    previews.mkdir(exist_ok=True)
    out_dir = NCS_ROOT / "figures"; out_dir.mkdir(exist_ok=True); fig.savefig(out_dir / f"{STEM}.pdf")
    fig.savefig(previews / f"{STEM}.png", dpi=600)
    plt.close(fig)
    print(f"Saved NCS {STEM}.pdf and previews/{STEM}.png")


if __name__ == "__main__":
    main()
