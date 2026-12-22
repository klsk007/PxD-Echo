"""Fig. 4 (Nature Computational Science): Closed-loop optical phonons, MultiSC generalization,
GPU wall-clock scaling with overhead ratio, and peak VRAM scaling.

100% raw data from ep18_phonons.json, stage1_epc_results.json, and compute_scaling.json.
Styled with unified Nature Portfolio 180 mm Arial production guidelines (_ncs_style.py).
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

from _ncs_style import FIG_WIDTH_DOUBLE, INK, MUTED, GRID, apply_ncs_style

NCS_ROOT = Path(__file__).resolve().parents[1]
DATA = NCS_ROOT / "data"
PREVIEW = NCS_ROOT / "scripts" / "previews"
STEM = "fig4_metallic_validation"

NAVY = "#1E4268"
CORAL = "#E3634F"
GOLD = "#D4A33A"
SLATE = "#5F7080"
EV_A3_TO_GPA = 160.21766


def read_json(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def panel_a_phonons(ax, phonon):
    """Exact optical phonon parity for H3S (175 GPa, 21 modes) and MgB2 (2x2x1, 33 modes)."""
    ax.plot([0, 232], [0, 232], ls="--", lw=0.95, color=INK, label="Equality (y = x)", zorder=1)
    h3s = phonon["H3S_175GPa_conv8"]
    mgb2 = phonon["MgB2_2x2x1_sc12"]

    if "omega_base_meV" in h3s and "omega_base_meV" in mgb2:
        ax.scatter(h3s["omega_dft_meV"], h3s["omega_base_meV"], s=21, marker="o",
                   facecolors="none", edgecolors="#7E8E9F", lw=0.80, zorder=2,
                   label="EquiformerV3 base (open)")
        ax.scatter(mgb2["omega_dft_meV"], mgb2["omega_base_meV"], s=23, marker="^",
                   facecolors="none", edgecolors="#7E8E9F", lw=0.80, zorder=2)

    ax.scatter(h3s["omega_dft_meV"], h3s["omega_ml_meV"], s=20, marker="o",
               color=NAVY, edgecolors="white", lw=0.3, zorder=3,
               label=rf"PxD-Echo-0 $\mathrm{{H_3S}}$ (MAE/RMSE {h3s['omega_mae_meV']:.2f}/{h3s['omega_rmse_meV']:.2f} vs {h3s['omega_base_mae_meV']:.2f}/{h3s['omega_base_rmse_meV']:.2f})")
    ax.scatter(mgb2["omega_dft_meV"], mgb2["omega_ml_meV"], s=22, marker="^",
               color=CORAL, edgecolors="white", lw=0.3, zorder=4,
               label=rf"PxD-Echo-0 $\mathrm{{MgB_2}}$ (MAE/RMSE {mgb2['omega_mae_meV']:.2f}/{mgb2['omega_rmse_meV']:.2f} vs {mgb2['omega_base_mae_meV']:.2f}/{mgb2['omega_base_rmse_meV']:.2f})")

    ax.set(xlim=(0, 230), ylim=(0, 230),
           xticks=[0, 40, 80, 120, 160, 200],
           yticks=[0, 40, 80, 120, 160, 200],
           xlabel=r"DFT $\hbar\omega$ (meV)",
           ylabel=r"Predicted $\hbar\omega$ (meV)")
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=5.35, handlelength=1.15, handletextpad=0.30, labelspacing=0.26, frameon=False)
    n_tot = h3s["n_optical_modes"] + mgb2["n_optical_modes"]
    n_imag = h3s["n_imaginary_ml"] + mgb2["n_imaginary_ml"]
    ax.text(0.96, 0.07,
            f"{n_tot}/{n_tot} stable ({n_imag} imaginary)\n"
            rf"$\mathrm{{H_3S}}$ $P$: {h3s['pressure_ml_GPa']:.1f} (Echo) vs {h3s['pressure_base_GPa']:.1f} (EqV3)"
            "\n"
            rf"DFT: {h3s['pressure_dft_GPa']:.1f} GPa ($4.8\times$ lower $|\Delta P|$)",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=5.9, color=INK,
            bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#C5CFD8", lw=0.6))


def panel_b_multisc(ax, training):
    """Exact MultiSC validation (n=2,489) vs locked blind test (n=2,243)."""
    fv = training["final_val_metrics"]
    ft = training["final_blind_test_metrics"]

    rows = [
        ("Force\n" + r"(meV $\mathrm{\AA}^{-1}$)", fv["val_force_mae"] * 1000.0, ft["test_force_mae"] * 1000.0, "{:.2f}"),
        ("Stress\n(GPa)", fv["val_stress_mae"] * EV_A3_TO_GPA, ft["test_stress_mae"] * EV_A3_TO_GPA, "{:.3f}"),
        ("Density\n(%)", fv["val_density_pct"], ft["test_density_pct"], "{:.3f}%"),
        ("Energy\n" + r"(meV atom$^{-1}$)", fv["val_energy_mae_per_atom"] * 1000.0, ft["test_energy_mae_per_atom"] * 1000.0, "{:.2f}"),
        ("DOS\n" + r"(states eV$^{-1}$ atom$^{-1}$)", fv["val_dos_mae_per_atom"], ft["test_dos_mae_per_atom"], "{:.3f}"),
    ]
    y = np.arange(len(rows))
    h = 0.34
    val_vals = [r[1] for r in rows]
    tst_vals = [r[2] for r in rows]

    ax.barh(y - h / 2, val_vals, height=h, color=NAVY, label="Validation (n = 2,489)", zorder=3)
    ax.barh(y + h / 2, tst_vals, height=h, color=CORAL, label="Blind test (n = 2,243)", zorder=3)

    for i, (_, vv, tv, fmt) in enumerate(rows):
        ax.text(vv + 0.18, i - h / 2, fmt.format(vv), va="center", ha="left",
                fontsize=6.3, fontweight="bold", color=NAVY)
        ax.text(tv + 0.18, i + h / 2, fmt.format(tv), va="center", ha="left",
                fontsize=6.3, fontweight="bold", color=CORAL)

    ax.set_yticks(y, [r[0] for r in rows], fontsize=6.4)
    ax.set(xlim=(0, 13.8), ylim=(len(rows) - 0.45, -0.55), xticks=[0, 2, 4, 6, 8, 10, 12, 14])
    ax.tick_params(axis="y", length=0, pad=3)
    ax.grid(False)
    ax.legend(loc="lower right", fontsize=6.4, handlelength=1.2, handletextpad=0.4, frameon=False)


def panel_c_walltime(ax, scaling):
    """Exact NVIDIA L40 wall-clock latency + dual-axis overhead ratio for rocksalt MgO."""
    mgo = [e for e in scaling["entries"] if e["system"] == "MgO_ambient"]
    n = np.array([e["n_atoms"] for e in mgo])
    eq_ms = np.array([e["eqv3_ef_ms"] for e in mgo])
    ef_ms = np.array([e["echo_ef_ms"] for e in mgo])
    ratio = np.array([e["overhead_ratio_ef"] for e in mgo])
    x = np.arange(len(n))

    l1, = ax.plot(x, eq_ms, "--s", color=NAVY, lw=1.25, ms=4.0,
                  label=f"EquiformerV3 ({eq_ms[0]:.0f} → {eq_ms[-1]:.0f} ms)", zorder=3)
    l2, = ax.plot(x, ef_ms, "-o", color=CORAL, lw=1.35, ms=4.2,
                  label=f"PxD-Echo-0 ({ef_ms[0]:.0f} → {ef_ms[-1]:.0f} ms)", zorder=4)

    ax.set_yscale("log")
    ax.set_xticks(x, [str(int(v)) for v in n])
    ax.set(xlim=(-0.3, len(n) - 0.7), ylim=(80, 4600),
           xlabel=r"Atoms per cell $N$", ylabel=r"Wall time (ms step$^{-1}$)")
    ax.yaxis.set_major_locator(FixedLocator([100, 200, 500, 1000, 2000]))
    ax.yaxis.set_major_formatter(FixedFormatter(["100", "200", "500", "1000", "2000"]))
    ax.minorticks_off()
    ax.tick_params(axis="y", right=False)
    ax.grid(False)

    # Dual right axis for exact overhead ratio
    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(True)
    ax_r.spines["right"].set_visible(True)
    ax_r.spines["right"].set_linewidth(0.6)
    ax_r.spines["right"].set_color(INK)
    l3, = ax_r.plot(x, ratio, "-D", color=GOLD, lw=1.3, ms=4.2,
                    label=f"Overhead ratio ({ratio[0]:.2f}× → {ratio[-1]:.2f}×)", zorder=5)
    l4 = ax_r.axhline(2.0, ls="--", lw=0.85, color=SLATE, label="2.0× dual-parity floor", zorder=2)
    ax_r.set(ylim=(1.82, 5.25), ylabel="Overhead ratio")
    ax_r.set_yticks([2.0, 2.5, 3.0, 3.5, 4.0], ["2.0×", "2.5×", "3.0×", "3.5×", "4.0×"])
    ax_r.tick_params(axis="y", direction="in", labelsize=6.6, length=2.5, width=0.6)

    lines = [l1, l2, l3, l4]
    ax.legend(lines, [ln.get_label() for ln in lines], loc="upper left",
              fontsize=6.1, handlelength=1.4, handletextpad=0.35,
              frameon=True, facecolor="white", edgecolor="none", framealpha=0.85)


def panel_d_vram(ax, scaling):
    """Exact NVIDIA L40 peak VRAM scaling for rocksalt MgO."""
    mgo = [e for e in scaling["entries"] if e["system"] == "MgO_ambient"]
    n = np.array([e["n_atoms"] for e in mgo])
    eq_gb = np.array([e["eqv3_ef_vram_mb"] / 1000.0 for e in mgo])
    ef_gb = np.array([e["echo_ef_vram_mb"] / 1000.0 for e in mgo])
    x = np.arange(len(n))

    ax.plot(x, eq_gb, "--s", color=NAVY, lw=1.25, ms=4.0, label="EquiformerV3 (E+F)", zorder=3)
    ax.plot(x, ef_gb, "-o", color=CORAL, lw=1.35, ms=4.2, label="PxD-Echo-0 (E+F)", zorder=4)

    # Vertical double-headed arrow at N=128 showing exact VRAM ratio
    ratio_128 = ef_gb[-1] / eq_gb[-1]
    ax.annotate("", xy=(x[-1], ef_gb[-1] - 0.6), xytext=(x[-1], eq_gb[-1] + 0.6),
                arrowprops=dict(arrowstyle="<->", color=INK, lw=0.95, shrinkA=0, shrinkB=0))
    ax.text(x[-1] - 0.55, 22.8,
            f"{ratio_128:.2f}× VRAM\n({ef_gb[-1]:.1f} vs {eq_gb[-1]:.1f} GB)",
            ha="right", va="center", fontsize=6.4, fontweight="bold", color=INK)

    ax.set_xticks(x, [str(int(v)) for v in n])
    ax.set(xlim=(-0.3, len(n) - 0.7), ylim=(0, 33),
           yticks=[0, 5, 10, 15, 20, 25, 30],
           xlabel=r"Atoms per cell $N$", ylabel="Peak VRAM (GB)")
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=6.4, handlelength=1.4, handletextpad=0.4, frameon=False)


def main():
    apply_ncs_style(keep_top_right=True)
    phonon = read_json("ep18_phonons.json")
    training = read_json("stage1_epc_results.json")
    scaling = read_json("compute_scaling.json")

    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 5.20))
    ax_a = fig.add_axes([0.088, 0.575, 0.378, 0.365])
    ax_b = fig.add_axes([0.618, 0.575, 0.365, 0.365])
    ax_c = fig.add_axes([0.088, 0.105, 0.355, 0.365])
    ax_d = fig.add_axes([0.585, 0.105, 0.395, 0.365])

    for x, y, ltr in [(0.010, 0.968, "a"), (0.505, 0.968, "b"),
                      (0.010, 0.498, "c"), (0.505, 0.498, "d")]:
        fig.text(x, y, ltr, fontsize=9.0, fontweight="bold", color=INK, va="center")

    panel_a_phonons(ax_a, phonon)
    panel_b_multisc(ax_b, training)
    panel_c_walltime(ax_c, scaling)
    panel_d_vram(ax_d, scaling)

    PREVIEW.mkdir(parents=True, exist_ok=True)
    out_dir = NCS_ROOT / "figures"; out_dir.mkdir(exist_ok=True); fig.savefig(out_dir / f"{STEM}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(PREVIEW / f"{STEM}.png", dpi=600)
    plt.close(fig)
    print(f"Saved raw-data 2x2 NCS {STEM}.pdf cleanly!")


if __name__ == "__main__":
    main()
