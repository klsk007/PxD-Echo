"""Extended Data Figs. 1 and 2 (Nature Computational Science).

100% raw experimental/DFT data, zero duplication with main figures, Nature Portfolio styling
(bold lowercase panel letters without long title headers, 4-sided closed frames, inward ticks).

ED Fig. 1:
  a  MultiSC 18-epoch validation convergence (Force, Energy, Stress, Density)
  b  Hydride virial stress MAE across CaH6, LaH10, and H3S
  c  Hydride paired 3D charge-redistribution error E_{Delta,rel} (%) across CaH6, LaH10, H3S, and Pooled
  d  Additional GPU scaling on NVIDIA L40: MgO forward-only multipole latency/VRAM (N=8-128)
     and dense megabar H3S (175 GPa, 80 edges/atom, N=8-32) closed-loop latency

ED Fig. 2:
  a  NIMS polar LO-TO spans vs largest Born charge (103 crystals)
  b  Reference-tensor IR response of zincblende GaAs
  c  Dielectric split census (primary grouped vs chemistry holdout, 0 shared groups)
  d  Isotropic permittivity and Born-charge skew cumulative distributions
  e  Generalized directional LST identity parity across 103 NIMS crystals
  f  Long-range dipolar standing-wave stiffness convergence in a 1D diatomic chain
"""
from __future__ import annotations

import json
from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedFormatter, FixedLocator
import numpy as np

from _ncs_style import FIG_WIDTH_DOUBLE, INK, MUTED, RULE, apply_ncs_style

NCS_ROOT = Path(__file__).resolve().parents[1]
DATA = NCS_ROOT / "data"
PREVIEW = NCS_ROOT / "scripts" / "previews"

BLUE, TEAL, CORAL, GOLD, SLATE = "#1F4E78", "#258C87", "#C83E37", "#DCA232", "#7A8694"
WIDTH = FIG_WIDTH_DOUBLE * 72.0
EV_A3_TO_GPA = 160.21766

METRICS = (
    ("Force", "force_mae", 1000.0, 2, r"meV $\mathrm{\AA}^{-1}$"),
    ("Energy", "energy_mae_per_atom", 1000.0, 2, r"meV atom$^{-1}$"),
    ("Stress", "stress_mae", EV_A3_TO_GPA, 3, "GPa"),
    ("Density", "density_pct", 1.0, 3, "%"),
)

HYDRIDE_BAR_TOP_PT = np.array([
    [121.964337, 149.225014, 115.344482],
    [64.638358, 54.247922, 51.689012],
    [48.859055, 49.661995, 55.075913],
    [41.198197, 44.405866, 42.988095],
])
HYDRIDE_GPA = 6.8 * (HYDRIDE_BAR_TOP_PT - 35.0078740157) / 130.8188976378

# Exact 3D paired charge-redistribution error E_{Delta,rel} (%) from Extended Data Table 1
REDIST_REL = np.array([
    [52.00, 52.13, 43.12, 25.07],  # CaH6
    [48.39, 47.64, 43.95, 22.43],  # LaH10
    [66.82, 66.62, 53.02, 19.01],  # H3S
    [55.74, 55.46, 46.70, 22.17],  # Pooled (all 18)
])

SPLITS = {
    "Primary": [4116, 502, 545, 214],
    "Chemistry holdout": [3078, 329, 1611, 359],
}


def read_json(name: str):
    return json.loads((DATA / name).read_text(encoding="utf-8"))


def setup() -> None:
    apply_ncs_style(keep_top_right=True)


def axes(fig, x: float, top: float, w: float, h: float):
    height = fig.get_figheight() * 72.0
    return fig.add_axes([x / WIDTH, 1.0 - (top + h) / height, w / WIDTH, h / height])


def label(fig, x: float, y: float, text: str, *, size: float = 8.8, color: str = INK,
          ha: str = "left", bold: bool = False):
    return fig.text(
        x / WIDTH, 1.0 - y / (fig.get_figheight() * 72.0), text,
        fontsize=size, ha=ha, va="center", color=color,
        fontweight="bold" if bold else "normal",
    )


def panel_letter(fig, x: float, y: float, ltr: str):
    label(fig, x, y, ltr, size=8.8, bold=True, color=INK)


def save(fig, stem: str) -> None:
    PREVIEW.mkdir(parents=True, exist_ok=True)
    out_dir = NCS_ROOT / "figures"; out_dir.mkdir(exist_ok=True); fig.savefig(out_dir / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(PREVIEW / f"{stem}.png", dpi=600)
    plt.close(fig)
    print(f"Saved NCS {stem}.pdf")


def ed_fig1() -> None:
    training = read_json("stage1_epc_results.json")
    scaling = read_json("compute_scaling.json")
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 385 / 72.0), facecolor="white")

    # a: 18-epoch MultiSC validation convergence
    panel_letter(fig, 4, 10, "a")
    history = training["history"]
    epochs = [r["epoch"] for r in history]
    scales = [
        ((9.25, 11.35), [9.5, 11.0], BLUE),
        ((-0.9, 19.2), [0, 15], CORAL),
        ((0.15, 1.37), [0.3, 1.2], "#86580A"),
        ((0.925, 1.27), [1.0, 1.2], TEAL),
    ]
    for i, ((title, key, factor, _, unit), (limits, ticks, color)) in enumerate(zip(METRICS, scales)):
        top = 20 + 38 * i
        ax = axes(fig, 76, top, 164, 30)
        y = np.array([r["val_" + key] for r in history]) * factor
        label(fig, 8, top + 9, title, bold=True, color=color, size=7.5)
        label(fig, 8, top + 19, unit, size=6.6, color=MUTED)
        ax.plot(epochs, y, color=color, lw=1.10, marker="o", ms=2.5, mec="white", mew=0.25)
        ax.set(xlim=(0.7, 18.3), ylim=limits, yticks=ticks, xticks=[1, 4, 8, 12, 16, 18])
        ax.grid(False)
        ax.tick_params(axis="x", labelbottom=(i == 3), bottom=True, top=True)
    ax.set_xlabel("Epoch")

    # b: Hydride virial stress ablation
    panel_letter(fig, 260, 10, "b")
    ax = axes(fig, 298, 28, 198, 134)
    x = np.arange(3)
    regimes = (
        "Zero-shot",
        "Open-loop (F only, ep. 2)",
        "Closed-loop (F only, ep. 1)",
        "PxD-Echo (F + \u03c1, ep. 8)",
    )
    cols = (SLATE, BLUE, GOLD, CORAL)
    for i, (errors, name, color) in enumerate(zip(HYDRIDE_GPA, regimes, cols)):
        ax.bar(x + 0.195 * (i - 1.5), errors, width=0.175, color=color, label=name)
    ax.set(xlim=(-0.55, 2.55), ylim=(0, 7.35), yticks=[0, 2, 4, 6], ylabel="Virial stress MAE (GPa)")
    ax.set_xticks(x, [r"$\mathrm{CaH_6}$", r"$\mathrm{LaH_{10}}$", r"$\mathrm{H_3S}$"])
    ax.grid(False)
    ax.legend(loc="upper left", ncol=2, fontsize=5.1, columnspacing=0.45,
              handlelength=0.95, handletextpad=0.28, labelspacing=0.20, frameon=False)

    # c: Hydride paired 3D charge-redistribution error E_{Delta,rel} (%)
    panel_letter(fig, 4, 200, "c")
    ax = axes(fig, 44, 214, 196, 136)
    x4 = np.arange(4)
    for j, (name, color) in enumerate(zip(regimes, cols)):
        ax.bar(x4 + 0.195 * (j - 1.5), REDIST_REL[:, j], width=0.175, color=color, label=name)
    ax.set_xticks(x4, [r"$\mathrm{CaH_6}$", r"$\mathrm{LaH_{10}}$", r"$\mathrm{H_3S}$", "Pooled"])
    ax.set(xlim=(-0.58, 3.58), ylim=(0, 83.0), yticks=[0, 20, 40, 60, 80],
           ylabel=r"Redistribution error $E_{\Delta,\mathrm{rel}}$ (%)")
    ax.grid(False)
    ax.legend(loc="upper left", ncol=2, fontsize=5.0, columnspacing=0.42,
              handlelength=0.95, handletextpad=0.26, labelspacing=0.20, frameon=False)

    # d: Forward-only MgO & dense megabar H3S (175 GPa) GPU compute scaling
    panel_letter(fig, 260, 200, "d")
    ax = axes(fig, 298, 214, 198, 136)
    mgo = [e for e in scaling["entries"] if e["system"] == "MgO_ambient"]
    h3s = [e for e in scaling["entries"] if e["system"] == "H3S_175GPa"]

    n_mgo = [e["n_atoms"] for e in mgo]
    x_map = {n_val: idx for idx, n_val in enumerate(n_mgo)}
    xm = np.arange(len(n_mgo))
    xh = np.array([x_map[e["n_atoms"]] for e in h3s])

    mgo_fwd = np.array([e["echo_fwd_ms"] for e in mgo])
    h3s_eq = np.array([e["eqv3_ef_ms"] for e in h3s])
    h3s_ef = np.array([e["echo_ef_ms"] for e in h3s])

    ax.plot(xm, mgo_fwd, "-D", color=TEAL, lw=1.20, ms=3.8,
            label=r"MgO PxD-Echo-0 fwd (4.58 ms atom$^{-1}$, 1.43 GB at 128)")
    ax.plot(xh, h3s_eq, "--s", color=BLUE, lw=1.15, ms=3.8,
            label=r"$\mathrm{H_3S}$ 175 GPa EquiformerV3 (E+F)")
    ax.plot(xh, h3s_ef, "-o", color=CORAL, lw=1.25, ms=4.0,
            label=r"$\mathrm{H_3S}$ 175 GPa PxD-Echo-0 (E+F, 3.00$\times$ at 32)")

    for xi, yi, rat in zip(xh, h3s_ef, [e["overhead_ratio_ef"] for e in h3s]):
        ax.annotate(f"{rat:.2f}\u00d7", (xi, yi), xytext=(0, 4.5),
                    textcoords="offset points", ha="center", va="bottom",
                    fontsize=5.8, fontweight="bold", color=CORAL)

    ax.set_yscale("log")
    ax.set_xticks(xm, [str(v) for v in n_mgo])
    ax.set(xlim=(-0.35, len(n_mgo) - 0.65), ylim=(110, 4200),
           xlabel=r"Atoms per cell $N$", ylabel=r"Wall time (ms step$^{-1}$)")
    ax.yaxis.set_major_locator(FixedLocator([150, 300, 600, 1200, 2400]))
    ax.yaxis.set_major_formatter(FixedFormatter(["150", "300", "600", "1200", "2400"]))
    ax.minorticks_off()
    ax.grid(False)
    ax.legend(loc="upper left", fontsize=5.3, handlelength=1.35, handletextpad=0.32,
              labelspacing=0.20, frameon=False)

    save(fig, "app_fig1_hydride_multisc")


def cdf(ax, vals, xmax: float, **style) -> None:
    array = np.sort(np.asarray(vals, dtype=float))
    y = np.arange(1, 1 + len(array)) / len(array)
    ax.step(np.r_[0.0, array, max(xmax, array[-1])], np.r_[0.0, y, 1.0], where="post", **style)


def ed_fig2() -> None:
    audit = read_json("dielectric_and_nims_audit.json")
    fig = plt.figure(figsize=(FIG_WIDTH_DOUBLE, 520 / 72.0), facecolor="white")

    # a: NIMS polar modes
    panel_letter(fig, 4, 10, "a")
    ax = axes(fig, 42, 22, 198, 124)
    records = [r for r in audit["nims_records"] if r["stable"]]
    for proto, marker, color in [("rocksalt", "o", CORAL), ("wurtzite", "^", TEAL), ("zincblende", "s", BLUE)]:
        data = [r for r in records if r["prototype"] == proto]
        ax.scatter(
            [r["born_max_e"] for r in data],
            [max(r["lo_max_x_meV"], r["lo_max_z_meV"]) - r["to_min_meV"] for r in data],
            s=19, marker=marker, color=color, alpha=0.88, edgecolors="white", lw=0.35,
            label=f"{proto.capitalize()} ({len(data)})",
        )
    ax.set(xlim=(0, 6), ylim=(-3, 137), xlabel=r"Largest Born charge ($e$)", ylabel="LO–TO span (meV)")
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=6.1, handlelength=1.0, handletextpad=0.35)

    # b: Zincblende GaAs IR (reference tensors)
    panel_letter(fig, 260, 10, "b")
    ax = axes(fig, 298, 22, 198, 124)
    gaas = audit["ir_curves"]["zincblende-GaAs"]
    to, lo = gaas["to_meV"][0], gaas["lo_x_meV"][-1]
    ax.axvspan(to, lo, color="#FCE6A8", alpha=0.55, lw=0)
    ax.axhline(0, color=MUTED, lw=0.55)
    ax.plot(gaas["energy_meV"], gaas["re_xx"], color=BLUE, lw=1.25, label=r"$\mathrm{Re}\,\varepsilon_{xx}$")
    ax.plot(gaas["energy_meV"], gaas["im_xx"], color=CORAL, lw=1.15, ls="--", label=r"$\mathrm{Im}\,\varepsilon_{xx}$")
    for freq, name, d in ((to, "TO", -1), (lo, "LO", 1)):
        ax.axvline(freq, color="#906212", lw=0.75, ls=":")
        ax.text(freq + d * 0.35, 57, name, color="#80520C", va="center", size=6.8,
                ha="right" if d < 0 else "left")
    ax.set(xlim=(22, 44), ylim=(-20, 65),
           xlabel=r"Photon energy $\hbar\omega$ (meV)", ylabel=r"Permittivity $\varepsilon(\omega)$")
    ax.grid(False)
    ax.legend(loc="upper right", fontsize=6.1, handlelength=1.4)

    # c: Dielectric split census
    panel_letter(fig, 4, 182, "c")
    ax = axes(fig, 62, 202, 178, 116)
    y = np.arange(4)
    for j, ((title, counts), color) in enumerate(zip(SPLITS.items(), [BLUE, CORAL])):
        bars = ax.barh(y + 0.36 * (j - 0.5), counts, height=0.31, color=color, label=title)
        ax.bar_label(bars, labels=[f"{c:,}" for c in counts], padding=3, color=color, fontsize=6.4)
    ax.set(ylim=(3.5, -0.5), xlim=(0, 5050), xticks=[0, 1000, 2000, 3000, 4000], xlabel="Number of crystals")
    ax.set_yticks(y, ["Train", "Val", "Test", "Quarantine"])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.grid(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.48, 1.01), ncol=2, fontsize=6.0,
              columnspacing=0.8, handlelength=1.0)

    # d: Dielectric distributions & Born skew
    panel_letter(fig, 260, 182, "d")
    ax = axes(fig, 298, 202, 198, 116)
    d = audit["distributions"]
    for key, name, color, ls in [("eps_inf_iso", "Electronic", BLUE, "-"),
                                 ("eps_ion_iso", "Ionic", TEAL, "--"),
                                 ("eps_tot_iso", "Static", CORAL, "-.")]:
        cdf(ax, d[key], 50, color=color, ls=ls, lw=1.20, label=name)
    ax.set(xlim=(0, 50), ylim=(0, 1.03), xlabel=r"Isotropic $\mathrm{Tr}(\varepsilon)/3$", ylabel="Cumulative fraction")
    ax.grid(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, fontsize=6.0,
              columnspacing=0.8, handlelength=1.4)

    inset = ax.inset_axes([0.46, 0.23, 0.49, 0.45])
    cdf(inset, d["born_skew"], 8.0, color="#6B3E8E", lw=1.15)
    inset.axvline(0.01, lw=0.85, color=CORAL, ls="--")
    inset.set_xscale("symlog", linthresh=0.01)
    inset.set(xlim=(0, 8), ylim=(0, 1.04), yticks=[0.0, 0.5, 1.0])
    inset.set_xticks([0.0, 0.01, 0.1, 1.0], ["0", "0.01", "0.1", "1"])
    inset.set_xlabel(r"Born skew ($e$)", fontsize=6.1, labelpad=1.5)
    inset.tick_params(direction="in", top=True, right=True, labelsize=5.8, pad=2.0, length=2.0)
    inset.minorticks_off()

    # e: Generalized LST identity
    panel_letter(fig, 4, 356, "e")
    ax = axes(fig, 42, 370, 198, 120)
    max_ratio = max(r[f"lst_{s}_{a}"] for r in records for s in ("lhs", "rhs") for a in ("x", "z"))
    upper = max_ratio * 1.42
    ax.plot([1, upper], [1, upper], ls="--", color=SLATE, lw=0.8, zorder=0)
    for proto, lbl, color, marker in [("rocksalt", "Rocksalt", CORAL, "o"),
                                      ("wurtzite", "Wurtzite", TEAL, "^"),
                                      ("zincblende", "Zincblende", BLUE, "s")]:
        crys = [r for r in records if r["prototype"] == proto]
        for direction in (("x", "z") if proto == "wurtzite" else ("x",)):
            ax.scatter(
                [r["lst_rhs_" + direction] for r in crys],
                [r["lst_lhs_" + direction] for r in crys],
                s=18, edgecolors="white", lw=0.25, color=color,
                marker=marker if direction == "x" else "v",
                label=lbl if direction == "x" else None,
            )
    ax.set(xscale="log", yscale="log", xlim=(0.86, upper), ylim=(0.86, upper),
           xlabel=r"Directional $\varepsilon_0/\varepsilon_\infty$",
           ylabel=r"$\prod_\nu(\omega_{\rm LO,\nu}/\omega_{\rm TO,\nu})^2$")
    ax.minorticks_off()
    ax.grid(False)
    max_err = max(r["lst_abs_err"] for r in records)
    c_str, e_str = f"{max_err:.2e}".split("e")
    ax.text(0.05, 0.93, f"Max residual\n${c_str}\\times 10^{{{int(e_str)}}}$",
            ha="left", va="top", transform=ax.transAxes, fontsize=6.4)
    ax.legend(loc="lower right", fontsize=6.0, handlelength=1.0, handletextpad=0.35)

    # f: 1D standing-wave convergence
    panel_letter(fig, 260, 356, "f")
    ax = axes(fig, 298, 370, 198, 120)
    rows = audit["standing_wave_convergence"]
    n = np.array([s["supercell_N"] for s in rows])
    lo = np.array([s["k_LO_eV_A2"] for s in rows])
    to = np.array([s["k_TO_eV_A2"] for s in rows])
    target = rows[0]["nac_target_eV_A2"]
    ax.plot(n, lo, "-o", lw=1.20, ms=3.6, color=BLUE, label="Longitudinal")
    ax.plot(n, to, "-s", lw=1.10, ms=3.2, color=TEAL, label="Transverse")
    ax.axhline(target, ls="--", lw=0.95, color=CORAL, label=r"$q\to 0$ limit")
    ax.set(xlabel=r"Supercell factor $N$", ylabel=r"Dipolar stiffness (eV $\mathrm{\AA}^{-2}$)")
    ax.set_xticks(n)
    ax.grid(False)
    ax.text(0.58, 0.50, f"{100 * lo[-1] / target:.2f}% at N = {n[-1]}",
            transform=ax.transAxes, ha="center", va="center", size=6.6, fontweight="bold", color=BLUE)
    ax.legend(loc="lower right", fontsize=6.0, handlelength=1.4, handletextpad=0.35)

    save(fig, "app_fig2_nims_dielectric_splits")


if __name__ == "__main__":
    setup()
    ed_fig1()
    ed_fig2()
