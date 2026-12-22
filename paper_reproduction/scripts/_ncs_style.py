"""Unified Nature Portfolio / Nature Computational Science Matplotlib production style.

- Double-column width: 180 mm (~7.087 in)
- Sans-serif Arial / Helvetica with TrueType embedding (pdf.fonttype=42)
- Custom Arial mathtext (rm/it/bf) with stixsans fallback for physics glyphs
- Print-calibrated font sizes (6.5 pt ticks, 7.5 pt labels, 8.5-9 pt bold panel letters)
  so after 90% LaTeX textwidth scaling they land squarely in Nature's 5.8-8.0 pt window.
"""
from __future__ import annotations

import matplotlib as mpl
from matplotlib.transforms import ScaledTranslation

MM_TO_INCH = 1.0 / 25.4
FIG_WIDTH_DOUBLE = 180.0 * MM_TO_INCH  # 7.0866 in
FIG_WIDTH_PT = FIG_WIDTH_DOUBLE * 72.0  # 510.24 pt

INK = "#162436"
MUTED = "#4A5D70"
RULE = "#D5DEE6"
GRID = "#E2E8EE"


def apply_ncs_style(*, keep_top_right: bool = True) -> None:
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "mathtext.fontset": "custom",
        "mathtext.rm": "Arial",
        "mathtext.it": "Arial:italic",
        "mathtext.bf": "Arial:bold",
        "mathtext.fallback": "stixsans",
        "font.size": 7.2,
        "axes.labelsize": 7.6,
        "axes.titlesize": 7.6,
        "xtick.labelsize": 6.6,
        "ytick.labelsize": 6.6,
        "legend.fontsize": 6.6,
        "axes.linewidth": 0.60,
        "grid.linewidth": 0.42,
        "grid.color": GRID,
        "axes.grid": False,
        "lines.linewidth": 1.15,
        "lines.markersize": 3.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": keep_top_right,
        "ytick.right": keep_top_right,
        "xtick.major.width": 0.60,
        "ytick.major.width": 0.60,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "xtick.major.pad": 2.6,
        "ytick.major.pad": 2.6,
        "axes.labelpad": 2.8,
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.axisbelow": True,
        "axes.spines.top": keep_top_right,
        "axes.spines.right": keep_top_right,
        "legend.frameon": False,
        "axes.unicode_minus": True,
        "path.simplify": False,
    })


def add_panel_label(ax, letter: str, dx_pt: float = -24.0, dy_pt: float = 6.0, fontsize: float = 8.8):
    """Add Nature lowercase bold panel letter at a fixed physical offset in points."""
    offset = ScaledTranslation(dx_pt / 72.0, dy_pt / 72.0, ax.figure.dpi_scale_trans)
    return ax.text(
        0.0, 1.0, letter,
        transform=ax.transAxes + offset,
        fontsize=fontsize, fontweight="bold", color=INK,
        va="bottom", ha="left",
    )
