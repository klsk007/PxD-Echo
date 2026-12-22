"""Fig. 1 (Nature Computational Science): Unified closed-loop electroatomic paradigm and dual-boundary architecture.

100% programmatic vector figure (Matplotlib + NumPy, zero AI-generated pixels).
Run: python scripts/plot_fig1_closed_loop_paradigm.py
"""
from __future__ import annotations

from pathlib import Path
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (
    Arc, Circle, FancyArrowPatch, FancyBboxPatch, PathPatch, Polygon, Rectangle
)
from matplotlib.path import Path as MplPath
import numpy as np

NCS_ROOT = Path(__file__).resolve().parents[1]
PREVIEW = NCS_ROOT / "scripts" / "previews"

WIDTH = 504.0   # 7.0 in in pt
HEIGHT = 338.0  # crisp aspect ratio matching Nature double-column Fig. 1

INK = "#162436"
MUTED = "#4A5D70"
NAVY = "#1E3A5F"
BLUE = "#255C94"
TEAL = "#1A6B66"
CORAL = "#B84030"
GOLD = "#9A6212"

BG_NEUTRAL = "#FAFBFC"
EC_NEUTRAL = "#8FA0B2"
BG_BLUE = "#EDF4FA"
EC_BLUE = "#1E3A5F"
BG_TEAL = "#EAF5F3"
EC_TEAL = "#2E7D78"
BG_GOLD = "#FDF5E6"
EC_GOLD = "#C88E2B"
BG_ROSE = "#FDF1EE"
EC_ROSE = "#C05647"


def rbox(ax, x, y, w, h, fc, ec, lw=1.0, r=7.0, z=2):
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0.0,rounding_size={r}",
        facecolor=fc, edgecolor=ec, linewidth=lw, zorder=z,
    )
    ax.add_patch(patch)
    return patch


def arrow(ax, p0, p1, color=INK, lw=1.1, ls="-", rad=0.0, z=6, ms=8.0):
    style = f"arc3,rad={rad}" if rad != 0.0 else "arc3,rad=0.0"
    a = FancyArrowPatch(
        p0, p1, arrowstyle="-|>", mutation_scale=ms,
        shrinkA=0, shrinkB=0, color=color, linewidth=lw,
        linestyle=ls, connectionstyle=style, zorder=z,
    )
    ax.add_patch(a)
    return a


def draw_padlock(ax, cx, cy, scale=1.0, color=CORAL):
    """Crisp vector padlock icon (body + shackle + keyhole)."""
    w, h = 9.5 * scale, 8.0 * scale
    # Shackle arc (inverted y-axis: theta1=180..360 is upward arch)
    shackle = Arc(
        (cx, cy - h * 0.42), w * 0.64, h * 0.85,
        angle=0, theta1=180, theta2=360,
        color=color, lw=1.6 * scale, zorder=8,
    )
    ax.add_patch(shackle)
    # Body
    rbox(ax, cx - w / 2, cy - h * 0.42, w, h, fc=color, ec=color, lw=0.5, r=1.4 * scale, z=8)
    # Keyhole
    ax.add_patch(Circle((cx, cy - h * 0.05), 1.15 * scale, fc="white", ec="none", zorder=9))
    ax.plot([cx, cx], [cy - h * 0.05, cy + h * 0.24], color="white", lw=1.1 * scale, zorder=9)


def draw_panel_a(ax):
    ax.text(4, 10, "a", fontsize=11.5, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(17, 10, "Architectural paradigm: open-loop vs latent world model vs PxD-Echo (closed loop)",
            fontsize=9.3, fontweight="bold", color=INK, ha="left", va="center")

    y0, h = 24, 100
    cards = [
        (4, 155, BG_NEUTRAL, EC_NEUTRAL, 1.0),
        (171, 155, BG_NEUTRAL, EC_NEUTRAL, 1.0),
        (338, 162, BG_BLUE, EC_BLUE, 1.35),
    ]
    for x, w, fc, ec, lw in cards:
        rbox(ax, x, y0, w, h, fc=fc, ec=ec, lw=lw, r=7.5, z=1)

    # --- Left card: Open-loop MLIP + detached readout ---
    cx1 = 4 + 155 / 2
    ax.text(cx1, 37, "Open-loop MLIP", fontsize=8.8, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(cx1, 48, "+ detached readout", fontsize=8.8, fontweight="bold", color=INK, ha="center", va="center")

    ym = 70
    ax.text(24, ym, r"$\mathbf{R}$", fontsize=9.8, fontweight="bold", color=INK, ha="center", va="center")
    arrow(ax, (33, ym), (49, ym), INK, lw=1.15, ms=7.5)
    ax.text(63, ym, r"$E(\mathbf{R})$", fontsize=9.4, color=INK, ha="center", va="center")
    ax.plot([79, 92], [ym, ym], color=MUTED, ls="--", lw=1.0, zorder=5)
    draw_padlock(ax, 100, ym + 0.5, scale=0.95, color=CORAL)
    arrow(ax, (108, ym), (124, ym), MUTED, lw=1.0, ls="--", ms=7.0)
    ax.text(138, ym, r"$\rho(\mathbf{R})$", fontsize=9.4, fontweight="bold", color=INK, ha="center", va="center")

    ax.text(100, 84, r"$\partial E / \partial \mathbf{c}_\rho = 0$", fontsize=7.9, color=MUTED, ha="center", va="center")
    ax.text(cx1, 103, "Forces blind to", fontsize=7.9, color=INK, ha="center", va="center")
    ax.text(cx1, 113, "density supervision", fontsize=7.9, color=INK, ha="center", va="center")

    # --- Middle card: JEPA ---
    cx2 = 171 + 155 / 2
    ax.text(cx2, 37, "JEPA", fontsize=8.8, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(cx2, 48, "(latent world model)", fontsize=8.6, fontweight="bold", color=INK, ha="center", va="center")

    ax.text(cx2 - 24, ym, r"$\mathbf{z}_{\mathrm{ctx}}$", fontsize=9.8, fontweight="bold", color=INK, ha="center", va="center")
    arrow(ax, (cx2 - 11, ym), (cx2 + 12, ym), INK, lw=1.15, ms=7.5)
    ax.text(cx2 + 25, ym, r"$\mathbf{z}_{\mathrm{tgt}}$", fontsize=9.8, fontweight="bold", color=INK, ha="center", va="center")

    ax.text(cx2, 103, "Latent transition only", fontsize=7.9, color=INK, ha="center", va="center")
    ax.text(cx2, 113, "No conservative force derivative", fontsize=7.9, color=INK, ha="center", va="center")

    # --- Right card: PxD-Echo (closed loop) ---
    cx3 = 338 + 162 / 2
    ax.text(cx3, 37, "PxD-Echo", fontsize=8.8, fontweight="bold", color=NAVY, ha="center", va="center")
    ax.text(cx3, 48, "(closed loop)", fontsize=8.8, fontweight="bold", color=NAVY, ha="center", va="center")

    yr = 66
    xs = [354, 381, 408, 437, 476]
    lbls = [r"$\mathbf{R}$", r"$\mathbf{h}_0$", r"$\mathbf{h}_1$", r"$\mathbf{c}_\rho$", r"$E_{\mathrm{M}}$"]
    for xi, lb in zip(xs, lbls):
        ax.text(xi, yr, lb, fontsize=9.3, fontweight="bold", color=NAVY, ha="center", va="center")
    for x0, x1 in [(361, 373), (389, 400), (416, 429), (446, 466)]:
        arrow(ax, (x0, yr), (x1, yr), NAVY, lw=1.1, ms=7.0)

    # Red dashed feedback arrow from E_M back to R
    ax.plot([476, 476, 354], [yr + 7, yr + 18, yr + 18], color=CORAL, ls="--", lw=1.15, zorder=5)
    arrow(ax, (354, yr + 18), (354, yr + 7), CORAL, lw=1.15, ms=7.5)
    ax.text(416, yr + 26, r"$\mathbf{F}_I = -\nabla_I E_{\mathrm{M}}$",
            fontsize=8.6, fontweight="bold", color=CORAL, ha="center", va="center")

    ax.text(cx3, 105, "Supervised multipoles drive", fontsize=7.9, color=NAVY, ha="center", va="center")
    ax.text(cx3, 115, "conservative forces", fontsize=7.9, color=NAVY, ha="center", va="center")


def draw_h3s_crystal(ax, cx, cy, size=24.0):
    """True 3D orthographic projection of Im-3m H3S cubic unit cell with depth-sorted spheres."""
    # Rotation matrix for clean isometric crystal view
    az, el = np.deg2rad(26), np.deg2rad(19)
    Rz = np.array([[np.cos(az), -np.sin(az), 0], [np.sin(az), np.cos(az), 0], [0, 0, 1]])
    Rx = np.array([[1, 0, 0], [0, np.cos(el), -np.sin(el)], [0, np.sin(el), np.cos(el)]])
    R = Rx @ Rz

    def proj(p):
        q = R @ (np.asarray(p, float) - 0.5)
        return cx + q[0] * size, cy - q[2] * size, q[1]  # (screen_x, screen_y, depth)

    # Cube edges
    corners = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
    for i, a in enumerate(corners):
        for b in corners[i + 1:]:
            if sum(abs(u - v) for u, v in zip(a, b)) == 1:
                xa, ya, da = proj(a)
                xb, yb, db = proj(b)
                back = (da + db) / 2 < 0
                ax.plot([xa, xb], [ya, yb], color="#9AA9B8" if back else "#5E7287",
                        lw=0.75 if back else 0.95, zorder=2.5 if back else 3.2)

    # Internal S-H bonds from body center (0.5, 0.5, 0.5) to face centers
    face_h = [(0.5, 0.5, 0), (0.5, 0.5, 1), (0.5, 0, 0.5), (0.5, 1, 0.5), (0, 0.5, 0.5), (1, 0.5, 0.5)]
    xc, yc, _ = proj((0.5, 0.5, 0.5))
    for fh in face_h:
        xh, yh, _ = proj(fh)
        ax.plot([xc, xh], [yc, yh], color="#8B9EB0", lw=0.75, zorder=3.0)

    # Atoms: corners + body center = S (gold); face centers + selected edge centers = H (steel blue)
    atoms = [("S", c) for c in corners] + [("S", (0.5, 0.5, 0.5))] + [("H", fh) for fh in face_h]
    projected = []
    for sp, pos in atoms:
        sx, sy, depth = proj(pos)
        projected.append((depth, sp, sx, sy))
    projected.sort(key=lambda t: t[0])  # painter's algorithm back-to-front

    for idx, (depth, sp, sx, sy) in enumerate(projected):
        z_ord = 4.0 + idx * 0.05
        if sp == "S":
            rad, fc, ec, hi = 3.5, "#E0B85A", "#6E541E", "#F8E7B5"
        else:
            rad, fc, ec, hi = 2.6, "#7A9AB8", "#354B60", "#CFE0F0"
        ax.add_patch(Circle((sx, sy), rad, fc=fc, ec=ec, lw=0.65, zorder=z_ord))
        ax.add_patch(Circle((sx - rad * 0.3, sy - rad * 0.3), rad * 0.32, fc=hi, ec="none", zorder=z_ord + 0.01))

    ax.text(cx - size * 0.96, cy - size * 0.42, "S", fontsize=8.0, color=INK, ha="center", va="center")
    ax.text(cx - size * 0.72, cy + size * 0.92, "H", fontsize=8.0, color=INK, ha="center", va="center")


def draw_orbital_clover(ax, cx, cy, scale=11.0, flip=False):
    """Draw a shaded 4-lobe spherical-harmonic multipole (d_xy / l<=6 icon)."""
    angles = [45, 135, 225, 315]
    colors = [("#C94A38", "#F2A89C"), ("#3E73A8", "#A5C8E8")]
    t = np.linspace(0, 2 * np.pi, 90)
    for idx, ang_deg in enumerate(angles):
        ang = np.deg2rad(ang_deg)
        c_idx = (idx + (1 if flip else 0)) % 2
        fc, hi = colors[c_idx]
        # Tear-drop / lemniscate lobe r(theta) = cos^2
        u = np.linspace(-np.pi / 2, np.pi / 2, 60)
        r = scale * (np.cos(u) ** 1.65)
        lx = r * np.cos(u)
        ly = r * np.sin(u) * 0.62
        rx = cx + lx * np.cos(ang) - ly * np.sin(ang)
        ry = cy + lx * np.sin(ang) + ly * np.cos(ang)
        ax.add_patch(Polygon(np.column_stack([rx, ry]), closed=True,
                             fc=fc, ec="#2A3A4A", lw=0.55, alpha=0.92, zorder=5))
        # Subtle inner highlight lobe
        rx_h = cx + (lx * 0.55 + scale * 0.12) * np.cos(ang) - (ly * 0.42) * np.sin(ang)
        ry_h = cy + (lx * 0.55 + scale * 0.12) * np.sin(ang) + (ly * 0.42) * np.cos(ang)
        ax.add_patch(Polygon(np.column_stack([rx_h, ry_h]), closed=True,
                             fc=hi, ec="none", alpha=0.55, zorder=5.2))


def draw_latent_manifold(ax, x0, y0, w, h):
    """Smooth shaded 2D curved manifold ribbon + bold Heun trajectory (t=0 -> 1/2 -> 1)."""
    # Build curved ribbon polygon via cubic Beziers
    xs = np.linspace(0, 1, 60)
    # Top and bottom wavy edges of a tilted perspective manifold sheet
    top_x = x0 + 14 + xs * (w - 14)
    top_y = y0 + 18 - 10 * np.sin(np.pi * xs * 1.15) - 9 * xs
    bot_x = x0 + xs * (w - 14)
    bot_y = y0 + h - 8 - 8 * np.sin(np.pi * xs * 1.15) - 6 * xs

    poly_x = np.concatenate([top_x, bot_x[::-1]])
    poly_y = np.concatenate([top_y, bot_y[::-1]])
    ax.add_patch(Polygon(np.column_stack([poly_x, poly_y]), closed=True,
                         fc="#E6EDF4", ec="#7D90A4", lw=0.85, zorder=2.5))
    # Subtle iso-lines on manifold for 3D depth
    for frac in (0.33, 0.66):
        mx = top_x * (1 - frac) + bot_x * frac
        my = top_y * (1 - frac) + bot_y * frac
        ax.plot(mx, my, color="#C8D5E2", lw=0.55, zorder=2.8)

    # Heun trajectory curve across the manifold
    ts = np.linspace(0.12, 0.88, 50)
    tx = x0 + 6 + ts * (w - 14)
    ty = y0 + h * 0.60 - 11 * np.sin(np.pi * (ts - 0.08) * 1.45) - 10 * ts
    ax.plot(tx, ty, color=NAVY, lw=1.45, zorder=5)
    arrow(ax, (tx[-4], ty[-4]), (tx[-1], ty[-1]), NAVY, lw=1.45, ms=8.0, z=6)

    # Three states: t=0, t=1/2, t=1
    i0, i1, i2 = 0, len(ts) // 2, len(ts) - 1
    for idx in (i0, i1, i2):
        ax.add_patch(Circle((tx[idx], ty[idx]), 2.5, fc=NAVY, ec="white", lw=0.6, zorder=7))

    ax.text(tx[i0] + 1, ty[i0] + 13, r"$t = 0$", fontsize=7.6, color=INK, ha="center", va="center")
    ax.text(tx[i0] + 1, ty[i0] + 22, r"$(\mathbf{h}_0)$", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(tx[i1], ty[i1] - 14, r"$t = 1/2$", fontsize=7.5, color=INK, ha="center", va="center")
    ax.text(tx[i1], ty[i1] - 5.5, r"$(\mathbf{h}_{1/2})$", fontsize=7.4, color=INK, ha="center", va="center")
    ax.text(tx[i2] + 3, ty[i2] - 15, r"$t = 1$", fontsize=7.6, color=INK, ha="center", va="center")
    ax.text(tx[i2] + 3, ty[i2] - 6.5, r"$(\mathbf{h}_1)$", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center")

    return (tx[i2], ty[i2])


def draw_yukawa_funnel(fig, x_pt, top_pt, w_pt, h_pt):
    """True 3D mathematical Yukawa screened electrostatic potential well on a transparent Axes3D."""
    ax3d = fig.add_axes(
        [x_pt / WIDTH, 1.0 - (top_pt + h_pt) / HEIGHT, w_pt / WIDTH, h_pt / HEIGHT],
        projection="3d",
    )
    ax3d.patch.set_alpha(0.0)
    u = np.linspace(-2.2, 2.2, 34)
    X, Y = np.meshgrid(u, u)
    R = np.sqrt(X**2 + Y**2)
    Z = -1.65 * np.exp(-0.55 * R) / np.sqrt(R**2 + 0.16)
    ax3d.plot_surface(
        X, Y, Z, rstride=2, cstride=2,
        cmap="bone", alpha=0.88, edgecolor="#5D6D7E", linewidth=0.35, antialiased=True,
    )
    ax3d.view_init(elev=30, azim=-40)
    ax3d.set_xlim(-2.2, 2.2)
    ax3d.set_ylim(-2.2, 2.2)
    ax3d.set_zlim(-4.2, 0.2)
    ax3d.set_axis_off()


def draw_mini_plots(ax):
    """Crisp vector micro-schematics inside the metallic and insulating cards."""
    # 1. Mini phonon dispersion (top right of metallic card)
    px, py, pw, ph = 468, 198, 25, 19
    ax.plot([px, px, px + pw], [py, py + ph, py + ph], color=MUTED, lw=0.65, zorder=5)
    u = np.linspace(0, 1, 30)
    ax.plot(px + u * pw, py + ph - 11.5 * np.sin(np.pi * u) ** 0.85, color=TEAL, lw=0.9, zorder=6)
    ax.plot(px + u * pw, py + ph - 6.5 * np.sin(np.pi * u) ** 0.7, color="#5FA39E", lw=0.8, zorder=6)
    ax.plot(px + u * pw, py + 3.5 + 2.8 * np.cos(2 * np.pi * u), color=NAVY, lw=0.8, zorder=6)

    # 2. Mini electronic band structure (bottom right of metallic card)
    bx, by, bw, bh = 468, 224, 25, 19
    ax.plot([bx, bx, bx + bw], [by, by + bh, by + bh], color=MUTED, lw=0.65, zorder=5)
    ax.plot([bx, bx + bw], [by + bh * 0.5, by + bh * 0.5], color=MUTED, ls=":", lw=0.55, zorder=5)
    ax.plot(bx + u * bw, by + 4.5 + 3.8 * np.cos(np.pi * u), color=NAVY, lw=0.8, zorder=6)
    ax.plot(bx + u * bw, by + 10.5 - 3.8 * np.sin(np.pi * u), color=BLUE, lw=0.8, zorder=6)
    ax.plot(bx + u * bw, by + 14.5 + 2.8 * np.cos(1.6 * np.pi * u), color=TEAL, lw=0.8, zorder=6)

    # 3. Mini IR Reststrahlen spectrum (bottom right of insulating card)
    ix, iy, iw, ih = 461, 301, 32, 20
    ax.plot([ix, ix, ix + iw], [iy, iy + ih, iy + ih], color=MUTED, lw=0.65, zorder=5)
    w = np.linspace(0, 1, 60)
    peak = 13.0 / (1.0 + ((w - 0.40) / 0.085) ** 2) + 5.0 / (1.0 + ((w - 0.68) / 0.11) ** 2)
    ax.plot(ix + w * iw, iy + ih - 1.5 - peak, color=CORAL, lw=1.0, zorder=6)
    ax.text(ix + 0.40 * iw, iy + 0.5, "TO", fontsize=5.8, color=INK, ha="center", va="bottom")
    ax.text(ix + 0.80 * iw, iy + 9.5, "LO", fontsize=5.8, color=INK, ha="center", va="bottom")


def draw_panel_b(fig, ax):
    ax.text(4, 144, "b", fontsize=11.5, fontweight="bold", color=INK, ha="left", va="center")
    ax.text(17, 144, "Screened latent multipole refinement and dual-regime boundary bifurcation",
            fontsize=9.3, fontweight="bold", color=INK, ha="left", va="center")

    # Left: Encoder header + 3D H3S crystal + +/-R branching + orbitals
    ax.text(62, 165, "Encoder:", fontsize=8.0, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(62, 175.5, "EquiformerV3 dual-parity", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(62, 186, r"+ CG lifting ($\ell \leq 6$)", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center")

    draw_h3s_crystal(ax, cx=39, cy=252, size=23.5)
    arrow(ax, (67, 244), (88, 232), INK, lw=1.1, ms=7.0)
    arrow(ax, (67, 260), (88, 272), INK, lw=1.1, ms=7.0)
    ax.text(77, 229, r"$+\mathbf{R}$", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(77, 276, r"$-\mathbf{R}$", fontsize=7.6, fontweight="bold", color=INK, ha="center", va="center")

    draw_orbital_clover(ax, cx=103, cy=225, scale=11.0, flip=False)
    draw_orbital_clover(ax, cx=103, cy=277, scale=11.0, flip=True)
    ax.text(103, 309, r"$\ell \leq 6$ multipoles", fontsize=7.5, color=INK, ha="center", va="center")

    # Center-left: Yukawa screened field header + 3D funnel + curved manifold + Heun trajectory
    ax.text(173, 165, "Yukawa screened field", fontsize=8.0, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(173, 176.5, r"$(G^2 + k_{\mathrm{TF}}^2)^{-1}$", fontsize=8.0, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(173, 189, "Reciprocal-space", fontsize=7.2, color=MUTED, ha="center", va="center")
    ax.text(173, 198, "electrostatic screening", fontsize=7.2, color=MUTED, ha="center", va="center")

    # 3D Yukawa funnel positioned cleanly to the right of header
    draw_yukawa_funnel(fig, x_pt=222, top_pt=148, w_pt=78, h_pt=64)

    # Curved coupling arrows from Yukawa funnel to manifold and decoder
    arrow(ax, (246, 200), (221, 231), NAVY, lw=1.05, rad=0.22, ms=7.2)
    arrow(ax, (268, 202), (281, 231), NAVY, lw=1.05, rad=-0.18, ms=7.2)
    ax.text(294, 211, r"$\varphi_I,\,\vec{\mathcal{E}}_I$", fontsize=8.0, fontweight="bold", color=INK, ha="center", va="center")

    # Curved manifold + Heun trajectory
    draw_latent_manifold(ax, x0=128, y0=235, w=92, h=52)
    ax.text(174, 308, "Fixed-geometry", fontsize=7.5, color=INK, ha="center", va="center")
    ax.text(174, 318, "Heun refinement", fontsize=7.5, color=INK, ha="center", va="center")

    # Arrow from manifold into gold decoder box
    arrow(ax, (223, 255), (237, 255), NAVY, lw=1.15, ms=7.2)

    # Center-right: Gold multipole decoder box
    rbox(ax, 239, 232, 78, 46, fc=BG_GOLD, ec=EC_GOLD, lw=1.15, r=6.5, z=3)
    ax.text(278, 242.5, "EdenGNN-derived", fontsize=6.9, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(278, 252, "multipole decoder:", fontsize=6.9, fontweight="bold", color=INK, ha="center", va="center")
    ax.text(278, 262, r"$(\mathbf{h}_1,\,\mathbf{c}_\rho)$", fontsize=7.6, fontweight="bold", color=GOLD, ha="center", va="center")
    ax.text(278, 271, r"($3\times 49$ harmonics)", fontsize=6.4, color=MUTED, ha="center", va="center")

    # Smooth S-curve bifurcation arrows from gold decoder to Metallic (top) & Insulating (bottom)
    def bezier_branch(p0, c1, c2, p1, color):
        path = MplPath([p0, c1, c2, p1], [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4])
        ax.add_patch(PathPatch(path, facecolor="none", edgecolor=color, lw=1.5, zorder=4))
        arrow(ax, (p1[0] - 4, p1[1]), (p1[0] + 1, p1[1]), color, lw=1.5, ms=7.8, z=5)

    bezier_branch((317, 255), (329, 255), (321, 206), (334, 206), EC_TEAL)
    bezier_branch((317, 255), (329, 255), (321, 294), (334, 294), EC_ROSE)

    # Right Top Card: Active closed-loop metallic regime (PxD-Echo-0)
    rbox(ax, 336, 165, 164, 86, fc=BG_TEAL, ec=EC_TEAL, lw=1.2, r=7.0, z=2)
    ax.text(343, 175.5, "Active closed-loop metallic regime", fontsize=7.3, fontweight="bold", color=TEAL, ha="left", va="center")
    ax.text(343, 185, "(PxD-Echo-0)", fontsize=7.3, fontweight="bold", color=TEAL, ha="left", va="center")
    ax.text(343, 200, r"• 1. $\Delta E_{\mathrm{epc}}+E_{\mathrm{screen}}\rightarrow$ autograd forces", fontsize=6.1, color=INK, ha="left", va="center")
    ax.text(350, 210, "& 0-imaginary phonons", fontsize=6.1, color=INK, ha="left", va="center")
    ax.text(343, 226, r"• 2. Smooth grid $\Delta\rho(\mathbf{r})$ + external", fontsize=6.1, color=INK, ha="left", va="center")
    ax.text(350, 236, r"EdenGNN-Uni PAW $\rightarrow$ 0-SCF bands", fontsize=6.1, color=INK, ha="left", va="center")

    # Right Bottom Card: Frozen-feature insulating transfer (PxD-Echo-Uni)
    rbox(ax, 336, 259, 164, 72, fc=BG_ROSE, ec=EC_ROSE, lw=1.2, r=7.0, z=2)
    ax.text(343, 269, "Frozen-feature insulating transfer", fontsize=7.3, fontweight="bold", color=CORAL, ha="left", va="center")
    ax.text(343, 278.5, r"(PxD-Echo-Uni, freeze $\mathbf{h}_1,\mathbf{s}_1,\mathbf{c}_\rho$)", fontsize=7.0, fontweight="bold", color=CORAL, ha="left", va="center")
    ax.text(343, 291.5, r"• Stage A: Born charges $\mathbf{Z}^*$ ($0e\!\oplus\!1e\!\oplus\!2e$) & $\boldsymbol{\varepsilon}_\infty$", fontsize=6.0, color=INK, ha="left", va="center")
    ax.text(343, 304, r"• Stage B: Unscreened dipole $E_{\mathrm{LR}}^{\mathrm{sc}}$", fontsize=6.1, color=INK, ha="left", va="center")
    ax.text(350, 313, r"$\rightarrow$ LO–TO splitting & IR", fontsize=6.1, color=INK, ha="left", va="center")
    ax.text(350, 322, r"Reststrahlen spectra $\varepsilon(\omega)$", fontsize=6.1, color=INK, ha="left", va="center")

    draw_mini_plots(ax)


def main():
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Liberation Sans"],
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42,
        "text.color": INK,
    })
    fig = plt.figure(figsize=(WIDTH / 72, HEIGHT / 72), dpi=144)
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, WIDTH), ylim=(HEIGHT, 0))
    ax.set_axis_off()

    draw_panel_a(ax)
    draw_panel_b(fig, ax)

    PREVIEW.mkdir(parents=True, exist_ok=True)
    fig.savefig(NCS_ROOT / "figures" / "fig1_closed_loop_paradigm.pdf", dpi=600)
    fig.savefig(PREVIEW / "fig1_closed_loop_paradigm.png", dpi=600)
    plt.close(fig)
    print("Saved 100% vector Python Fig. 1 cleanly!")


if __name__ == "__main__":
    main()
