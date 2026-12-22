"""Build native editable PowerPoint Fig. 2 (fig2_unified_architecture.pptx) and export to PDF/PNG.

100% programmatic native PPTX shapes with true PowerPoint XML subscripts/superscripts
(zero AI-generated pixels), matching the five-panel closed-loop electroatomic architecture.
"""
from __future__ import annotations

import re
from pathlib import Path
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt
from pptx.oxml.xmlchemy import OxmlElement

NCS_ROOT = Path(__file__).resolve().parents[1]
PREVIEW = NCS_ROOT / "scripts" / "previews"
PPTX_OUT = NCS_ROOT / "fig2_unified_architecture.pptx"

INK = RGBColor(0x16, 0x24, 0x36)
MUTED = RGBColor(0x4A, 0x5D, 0x70)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
CARD_BG = RGBColor(0xFA, 0xFB, 0xFC)
BORDER = RGBColor(0x64, 0x74, 0x8B)

LAV_FILL = RGBColor(0xEA, 0xE2, 0xF5)
LAV_DARK = RGBColor(0x6B, 0x4E, 0x8E)

BLUE_FILL = RGBColor(0xE6, 0xF0, 0xFA)
BLUE_DARK = RGBColor(0x2B, 0x5B, 0x84)

TEAL_FILL = RGBColor(0xDC, 0xF0, 0xED)
TEAL_DARK = RGBColor(0x1A, 0x6B, 0x66)

GOLD_FILL = RGBColor(0xFC, 0xEC, 0xD2)
GOLD_DARK = RGBColor(0x9A, 0x62, 0x12)

ROSE_FILL = RGBColor(0xFC, 0xEA, 0xE5)
ROSE_DARK = RGBColor(0xB8, 0x40, 0x30)

SLATE_FILL = RGBColor(0xEB, 0xF0, 0xF5)
SLATE_DARK = RGBColor(0x3B, 0x53, 0x6B)

_SUBSUP_RE = re.compile(r"(_\{[^}]+\}|_[A-Za-z0-9ρ∞ℓ]+|\^\{[^}]+\}|\^[A-Za-z0-9+\-±*]+)")


def set_line_dash(shape, dash_val="dash"):
    ln = shape.line._get_or_add_ln()
    prstDash = OxmlElement("a:prstDash")
    prstDash.set("val", dash_val)
    ln.append(prstDash)


def set_arrow_end(connector, head="triangle", tail=None, sz="med"):
    ln = connector.line._get_or_add_ln()
    if head:
        end = OxmlElement("a:tailEnd")
        end.set("type", head)
        end.set("w", sz)
        end.set("len", sz)
        ln.append(end)
    if tail:
        st = OxmlElement("a:headEnd")
        st.set("type", tail)
        st.set("w", sz)
        st.set("len", sz)
        ln.append(st)


def add_rrect(slide, x, y, w, h, fill=WHITE, edge=BORDER, lw=1.1, radius=0.06, dash=None):
    sh = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    if fill is None:
        sh.fill.background()
    else:
        sh.fill.solid()
        sh.fill.fore_color.rgb = fill
    if edge is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = edge
        sh.line.width = Pt(lw)
        if dash:
            set_line_dash(sh, dash)
    sh.shadow.inherit = False
    return sh


def add_3d_box(slide, x, y, w, h, fill, edge, lw=1.2, depth=0.14):
    sh = slide.shapes.add_shape(MSO_SHAPE.CUBE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = min(0.25, depth / max(min(w, h), 0.1))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = edge
    sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    return sh


def _append_rich_runs(p, text, size_pt, bold, color, font="Arial", italic=False):
    """Parse _{...}/_x and ^{...}/^x into native PowerPoint XML subscript/superscript runs."""
    pos = 0
    for m in _SUBSUP_RE.finditer(text):
        if m.start() > pos:
            r = p.add_run()
            r.text = text[pos:m.start()]
            r.font.name = font
            r.font.size = Pt(size_pt)
            r.font.bold = bold
            r.font.italic = italic
            r.font.color.rgb = color
        tok = m.group(0)
        is_sub = tok.startswith("_")
        inner = tok[2:-1] if tok[1] == "{" else tok[1:]
        r = p.add_run()
        r.text = inner
        r.font.name = font
        r.font.size = Pt(size_pt)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color
        r._r.get_or_add_rPr().set("baseline", "-25000" if is_sub else "30000")
        pos = m.end()
    if pos < len(text):
        r = p.add_run()
        r.text = text[pos:]
        r.font.name = font
        r.font.size = Pt(size_pt)
        r.font.bold = bold
        r.font.italic = italic
        r.font.color.rgb = color


def add_text(slide, x, y, w, h, lines, align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, font="Arial"):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = valign
    tf.margin_left = Inches(0.03)
    tf.margin_right = Inches(0.03)
    tf.margin_top = Inches(0.01)
    tf.margin_bottom = Inches(0.01)
    for i, item in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.space_before = Pt(0)
        p.space_after = Pt(1.5)
        runs = item if isinstance(item, list) else [item]
        for run_spec in runs:
            txt, sz, bld, col = run_spec[:4]
            ital = run_spec[4] if len(run_spec) > 4 else False
            _append_rich_runs(p, txt, sz, bld, col, font=font, italic=ital)
    return tb


def add_arrow(slide, x1, y1, x2, y2, color=INK, lw=1.4, dash=None, head="triangle", sz="med"):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    conn.line.color.rgb = color
    conn.line.width = Pt(lw)
    if dash:
        set_line_dash(conn, dash)
    if head:
        set_arrow_end(conn, head=head, sz=sz)
    return conn


def add_circle(slide, cx, cy, r, fill, edge=INK, lw=1.0, text=None, text_sz=12):
    sh = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(cx - r), Inches(cy - r), Inches(2 * r), Inches(2 * r))
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    sh.line.color.rgb = edge
    sh.line.width = Pt(lw)
    sh.shadow.inherit = False
    if text:
        tf = sh.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        p = tf.paragraphs[0]
        p.alignment = PP_ALIGN.CENTER
        run = p.add_run()
        run.text = text
        run.font.name = "Arial"
        run.font.size = Pt(text_sz)
        run.font.bold = True
        run.font.color.rgb = INK
    return sh


def build_panel_a(slide):
    add_rrect(slide, 0.22, 0.18, 13.56, 4.28, fill=WHITE, edge=BORDER, lw=1.35, radius=0.04)
    add_text(slide, 0.36, 0.25, 8.8, 0.36, [
        [("a  ", 16, True, INK), ("Closed-loop electroatomic architecture and conservative autograd feedback", 14.5, True, INK)]
    ], align=PP_ALIGN.LEFT)
    add_text(slide, 9.25, 0.27, 4.35, 0.30, [
        ("VASP reads PAW augmentation occupancies separately", 11.0, False, MUTED)
    ], align=PP_ALIGN.RIGHT)

    # 1. Inversion pair card
    add_rrect(slide, 0.44, 1.06, 1.56, 1.18, fill=CARD_BG, edge=BORDER, lw=1.2, radius=0.10)
    add_text(slide, 0.46, 1.10, 1.52, 1.10, [
        ("Inversion pair", 11.5, True, INK),
        ("(R, C), (−R, C)", 10.8, False, INK),
        ("Shared site i", 10.2, False, MUTED),
        ("det C > 0", 10.2, False, MUTED),
    ])

    # 2. Frozen EqV3 OMat-G 7-slab stack
    add_text(slide, 1.95, 0.68, 2.75, 0.30, [
        ("Frozen EqV3 OMat-G (6 Å, ℓ ≤ 4)", 11.2, True, INK)
    ])
    slab_x0 = 2.30
    for idx in range(7):
        sx = slab_x0 + idx * 0.275
        is_tap = idx in (1, 3, 6)
        fill = LAV_FILL if is_tap else BLUE_FILL
        edge = LAV_DARK if is_tap else BLUE_DARK
        add_3d_box(slide, sx, 1.30, 0.23, 0.62, fill=fill, edge=edge, lw=1.0, depth=0.06)
        if idx == 1:
            add_text(slide, sx - 0.04, 0.99, 0.36, 0.26, [("B2", 10.5, True, INK)])
        elif idx == 3:
            add_text(slide, sx - 0.04, 0.99, 0.36, 0.26, [("B4", 10.5, True, INK)])
        elif idx == 6:
            add_text(slide, sx - 0.04, 0.99, 0.36, 0.26, [("B7", 10.5, True, INK)])

    add_arrow(slide, 2.00, 1.62, 2.28, 1.62, color=BLUE_DARK, lw=1.4)

    # Dashed bypass to E_base, F_base, sigma_base
    add_rrect(slide, 4.92, 0.98, 1.82, 0.44, fill=CARD_BG, edge=BORDER, lw=1.0, radius=0.16, dash="dash")
    add_text(slide, 4.94, 1.00, 1.78, 0.40, [
        ("E_{base}, F_{base}, σ_{base}", 10.8, True, INK)
    ])
    add_arrow(slide, 4.22, 1.48, 4.55, 1.48, color=BORDER, lw=1.1, dash="dash", head=None)
    add_arrow(slide, 4.55, 1.48, 4.55, 1.20, color=BORDER, lw=1.1, dash="dash", head=None)
    add_arrow(slide, 4.55, 1.20, 4.90, 1.20, color=BORDER, lw=1.1, dash="dash", head="triangle", sz="sm")

    for idx in (1, 3, 6):
        tx = slab_x0 + idx * 0.275 + 0.11
        add_arrow(slide, tx, 1.94, tx, 2.38, color=LAV_DARK, lw=1.2, sz="sm")

    # 3. Dual-parity Bridge 3D prism
    add_3d_box(slide, 2.22, 2.40, 2.38, 0.80, fill=LAV_FILL, edge=LAV_DARK, lw=1.3, depth=0.12)
    add_text(slide, 2.24, 2.52, 2.26, 0.62, [
        ("Dual-parity Bridge", 12.0, True, INK),
        ("0.76M trainable", 10.5, False, INK),
    ])
    add_text(slide, 2.04, 3.24, 2.82, 0.52, [
        ("X_i^+ (128×25) ⊕ X_i^{−} (128×24)", 10.2, True, INK),
        ("RMS-normalized, B7-anchored f_{i,ℓ}^±", 9.8, False, MUTED),
    ])

    add_arrow(slide, 4.62, 2.82, 5.76, 2.82, color=INK, lw=1.6)
    add_text(slide, 4.66, 2.48, 1.06, 0.28, [("h_0 (842)", 11.2, True, INK)])
    add_text(slide, 4.66, 2.88, 1.06, 0.28, [("O(3), ℓ ≤ 6", 10.2, False, MUTED)])

    # 4. Screened Heun Flow 3D prism
    add_3d_box(slide, 5.80, 2.30, 2.28, 0.92, fill=TEAL_FILL, edge=TEAL_DARK, lw=1.35, depth=0.14)
    add_text(slide, 5.82, 2.46, 2.14, 0.68, [
        ("Screened Heun Flow", 12.0, True, INK),
        ("(t: 0 → 1, 5× Yukawa)", 10.5, False, INK),
    ])
    add_arrow(slide, 7.66, 2.30, 7.66, 1.88, color=TEAL_DARK, lw=1.3, sz="sm")
    add_text(slide, 7.18, 1.62, 0.96, 0.26, [("E_{screen}", 11.2, True, INK)])

    add_arrow(slide, 8.10, 2.82, 9.04, 2.82, color=INK, lw=1.6)
    add_text(slide, 8.14, 2.48, 0.88, 0.28, [("h_1 (842)", 11.2, True, INK)])

    # 5. EdenGNN Multipole Decoder 3D tall prism
    add_3d_box(slide, 9.08, 1.48, 1.38, 1.94, fill=GOLD_FILL, edge=GOLD_DARK, lw=1.35, depth=0.14)
    add_text(slide, 9.08, 1.95, 1.28, 1.10, [
        ("EdenGNN", 11.8, True, INK),
        ("Multipole", 11.8, True, INK),
        ("Decoder", 11.8, True, INK),
        ("(c_ρ: 3×49)", 10.3, False, INK),
    ])

    # Upper output branch: real-space density -> 0-SCF bands
    add_arrow(slide, 10.48, 1.80, 12.02, 1.80, color=INK, lw=1.4, sz="sm")
    add_text(slide, 10.46, 1.46, 1.56, 0.30, [("c_{ikℓm} F_{kℓ}(r_i) Y_{ℓm}", 10.2, False, INK)])
    add_text(slide, 10.46, 1.84, 1.56, 0.28, [("Deformation Δρ(r)", 10.2, True, INK)])
    add_circle(slide, 12.16, 1.80, 0.14, fill=WHITE, edge=INK, lw=1.2, text="+", text_sz=13)
    add_arrow(slide, 12.16, 2.30, 12.16, 1.96, color=INK, lw=1.3, sz="sm")
    add_text(slide, 11.50, 2.32, 1.32, 0.28, [("Atomic ρ_{SAD}(r)", 10.2, True, INK)])
    add_arrow(slide, 12.31, 1.80, 12.70, 1.80, color=INK, lw=1.4, sz="sm")
    add_text(slide, 12.70, 1.66, 0.56, 0.28, [("ρ(r)", 11.5, True, INK)])
    add_text(slide, 11.86, 0.86, 1.76, 0.64, [
        ("External", 10.2, False, MUTED),
        ("EdenGNN-Uni PAW", 10.2, True, INK),
        ("→ 0-SCF bands", 10.2, False, INK),
    ])

    # Lower output branch: EPC Head -> Total energy E_M
    add_arrow(slide, 10.48, 3.12, 10.72, 3.12, color=INK, lw=1.4, sz="sm")
    add_text(slide, 10.40, 2.52, 0.95, 0.44, [
        ("EPC Head", 10.2, True, INK),
        ("ΔE_{epc}", 10.2, False, INK),
    ])
    add_circle(slide, 10.86, 3.12, 0.14, fill=WHITE, edge=INK, lw=1.2, text="+", text_sz=13)
    add_arrow(slide, 10.86, 3.56, 10.86, 3.28, color=INK, lw=1.3, sz="sm")
    add_text(slide, 9.85, 3.58, 2.00, 0.26, [("E_{base} + ΔE_{epc} + E_{screen}", 10.0, False, INK)])
    add_arrow(slide, 11.01, 3.12, 11.34, 3.12, color=INK, lw=1.4, sz="sm")
    add_text(slide, 11.32, 2.86, 2.34, 0.56, [
        ("Total energy", 11.8, True, INK),
        ("E_M = E_{base} + ΔE_{epc} + E_{screen}", 10.2, True, INK),
    ])

    # Red dashed conservative autograd feedback loop
    add_arrow(slide, 12.42, 3.44, 12.42, 4.02, color=ROSE_DARK, lw=1.7, dash="dash", head=None)
    add_arrow(slide, 12.42, 4.02, 1.22, 4.02, color=ROSE_DARK, lw=1.7, dash="dash", head=None)
    add_arrow(slide, 1.22, 4.02, 1.22, 2.28, color=ROSE_DARK, lw=1.7, dash="dash", head="triangle", sz="med")
    add_text(slide, 3.45, 4.06, 7.15, 0.32, [
        ("Reverse-mode autograd:  F_I = −∂E_M/∂R_I ,   σ_M = Ω^{−1}(∂E_M/∂ε)|_{ε=0}", 11.4, True, ROSE_DARK)
    ])

    # Dashed zoom lines connecting Screened Heun Flow to Panel b
    add_arrow(slide, 5.80, 3.22, 5.80, 4.38, color=BORDER, lw=1.1, dash="dash", head=None)
    add_arrow(slide, 5.80, 4.38, 0.36, 4.78, color=BORDER, lw=1.1, dash="dash", head=None)
    add_arrow(slide, 7.98, 3.22, 7.98, 4.38, color=BORDER, lw=1.1, dash="dash", head=None)
    add_arrow(slide, 7.98, 4.38, 6.46, 4.78, color=BORDER, lw=1.1, dash="dash", head=None)


def build_panel_b(slide):
    add_rrect(slide, 0.22, 4.78, 6.32, 4.82, fill=WHITE, edge=BORDER, lw=1.35, radius=0.04, dash="dash")
    add_text(slide, 0.38, 4.86, 5.8, 0.36, [
        [("b  ", 16, True, INK), ("Two-step screened Heun latent flow", 14.0, True, INK)]
    ], align=PP_ALIGN.LEFT)

    add_rrect(slide, 0.46, 5.32, 2.74, 0.62, fill=LAV_FILL, edge=LAV_DARK, lw=1.1, radius=0.10)
    add_text(slide, 0.56, 5.36, 2.54, 0.54, [
        ("h_0 (842, 13 irreps)", 11.2, True, INK),
        ("Initial latent state", 10.2, False, MUTED),
    ])
    add_rrect(slide, 3.44, 5.32, 2.84, 0.62, fill=SLATE_FILL, edge=SLATE_DARK, lw=1.1, radius=0.10)
    add_text(slide, 3.54, 5.36, 2.64, 0.54, [
        ("Yukawa kernel", 11.2, True, INK),
        ("(G^2 + k_{TF}^2)^{−1}", 10.8, False, INK),
    ])
    add_arrow(slide, 1.83, 5.94, 1.83, 6.20, color=INK, lw=1.3, sz="sm")
    add_arrow(slide, 4.86, 5.94, 4.86, 6.20, color=INK, lw=1.3, sz="sm")

    steps = [
        (6.22, LAV_FILL, LAV_DARK, "1. Neutral sources:  s_I → q_I (Σ q_I = 0),  1o → p_I",
         "Charge / dipole projection  q_I, p_I"),
        (7.00, TEAL_FILL, TEAL_DARK, "2. Screened Hartree fields:  φ_I = ∂E_{scr}/∂q_I,  E_I = −∂E_{scr}/∂p_I",
         "Reciprocal space:  φ(G) ∝ (G^2 + k_{TF}^2)^{−1} q(G)"),
        (7.78, ROSE_FILL, ROSE_DARK, "3. Predictor–corrector Heun (2 steps):  h_0 → h̃_{1/2} → h_{1/2} → h̃_1 → h_1",
         "t_0 → t_{1/2} → t_1,  5× Yukawa screening evaluations"),
        (8.56, BLUE_FILL, BLUE_DARK, "4. Terminal state:  h_1 (842) → c_ρ,  E_{screen},  N(E_F)",
         "Refined latent representation  h_1"),
    ]
    for idx, (sy, fill, accent, l1, l2) in enumerate(steps):
        add_rrect(slide, 0.46, sy, 5.82, 0.62, fill=fill, edge=accent, lw=1.15, radius=0.10)
        bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.46), Inches(sy + 0.04), Inches(0.10), Inches(0.54))
        bar.fill.solid()
        bar.fill.fore_color.rgb = accent
        bar.line.fill.background()
        add_text(slide, 0.66, sy + 0.04, 5.56, 0.54, [
            (l1, 10.6, True, INK),
            (l2, 9.9, False, MUTED),
        ], align=PP_ALIGN.LEFT)
        if idx < 3:
            add_arrow(slide, 3.37, sy + 0.62, 3.37, sy + 0.78, color=INK, lw=1.3, sz="sm")

    add_arrow(slide, 3.37, 9.18, 3.37, 9.34, color=INK, lw=1.3, sz="sm")
    add_text(slide, 0.46, 9.32, 5.82, 0.26, [
        ("Output h_1 (842 components) → Multipole Decoder", 11.2, True, INK)
    ])


def build_panels_cde(slide):
    rx, rw = 6.92, 6.86

    # --- Panel c ---
    add_rrect(slide, rx, 4.78, rw, 1.66, fill=WHITE, edge=BORDER, lw=1.3, radius=0.06)
    add_text(slide, rx + 0.16, 4.84, 6.4, 0.34, [
        [("c  ", 16, True, INK), ("Shared multipole invariants & ΔE_{epc}", 13.8, True, INK)]
    ], align=PP_ALIGN.LEFT)

    add_circle(slide, rx + 0.54, 5.52, 0.15, fill=ROSE_DARK, edge=INK, lw=0.9)
    add_circle(slide, rx + 0.80, 5.52, 0.15, fill=TEAL_DARK, edge=INK, lw=0.9)
    add_text(slide, rx + 0.36, 5.74, 0.64, 0.24, [("L_{ℓ1}", 10.5, True, INK)])

    add_text(slide, rx + 1.06, 5.38, 0.36, 0.28, [("⊗", 16, True, INK)])

    add_circle(slide, rx + 1.72, 5.40, 0.14, fill=TEAL_DARK, edge=INK, lw=0.9)
    add_circle(slide, rx + 1.72, 5.66, 0.14, fill=ROSE_DARK, edge=INK, lw=0.9)
    add_text(slide, rx + 1.40, 5.82, 0.64, 0.24, [("R_{ℓ2}", 10.5, True, INK)])

    add_arrow(slide, rx + 2.08, 5.52, rx + 3.24, 5.52, color=INK, lw=1.4, sz="sm")
    add_text(slide, rx + 2.12, 5.24, 1.12, 0.24, [("Wigner-3j", 10.2, True, INK)])

    qcx, qcy = rx + 3.68, 5.52
    for dx, dy, col in [(-0.12, -0.12, ROSE_DARK), (0.12, 0.12, ROSE_DARK),
                        (0.12, -0.12, TEAL_DARK), (-0.12, 0.12, TEAL_DARK)]:
        add_circle(slide, qcx + dx, qcy + dy, 0.11, fill=col, edge=INK, lw=0.8)
    add_text(slide, rx + 3.16, 5.82, 1.12, 0.24, [("T_ℓ^{lp} (e.g. 2e)", 10.0, False, INK)])

    add_text(slide, rx + 4.34, 5.26, 2.38, 0.60, [
        ("Site powers P_{I,c,ℓ} &", 10.5, False, INK),
        ("bond proj. B̃_{IJ,c,ℓ} → ΔE_{epc}", 10.5, True, INK),
    ], align=PP_ALIGN.LEFT)

    add_text(slide, rx + 0.16, 6.10, rw - 0.32, 0.28, [
        ("Clebsch–Gordan invariant multipoles:  h_1 → c_ρ ∈ ℝ^{N×3×49} → ΔE_{epc}", 10.5, True, INK)
    ])

    # --- Panel d ---
    add_rrect(slide, rx, 6.60, rw, 1.44, fill=WHITE, edge=BORDER, lw=1.3, radius=0.06)
    add_text(slide, rx + 0.16, 6.66, 6.4, 0.34, [
        [("d  ", 16, True, INK), ("Exact 5-term VJP force attribution", 13.8, True, INK)]
    ], align=PP_ALIGN.LEFT)
    add_text(slide, rx + 0.16, 7.00, rw - 0.32, 0.26, [
        ("F = F_{base} + F_{dir} + F_{coeff} + F_{scr} + F_{lat}", 11.2, True, INK)
    ])

    nodes_d = [
        (rx + 0.88, 1.06, "∂E_M/∂c_ρ"),
        (rx + 2.28, 1.18, "VJP chain"),
        (rx + 3.80, 0.68, "c_ρ"),
        (rx + 4.82, 1.24, "F_I feedback"),
    ]
    for nx, nw, lbl in nodes_d:
        add_rrect(slide, nx, 7.30, nw, 0.36, fill=SLATE_FILL, edge=SLATE_DARK, lw=1.0, radius=0.18)
        add_text(slide, nx + 0.02, 7.32, nw - 0.04, 0.32, [(lbl, 10.5, True, INK)])
    add_arrow(slide, rx + 1.94, 7.48, rx + 2.26, 7.48, color=INK, lw=1.2, sz="sm")
    add_arrow(slide, rx + 3.46, 7.48, rx + 3.78, 7.48, color=INK, lw=1.2, sz="sm")
    add_arrow(slide, rx + 4.48, 7.48, rx + 4.80, 7.48, color=INK, lw=1.2, sz="sm")

    add_text(slide, rx + 0.16, 7.72, rw - 0.32, 0.26, [
        ("Reverse VJP chain:  c_ρ → −(∂E_M/∂c_ρ)·(∂c_ρ/∂R_I) conservative force attribution", 10.0, False, MUTED)
    ])

    # --- Panel e ---
    add_rrect(slide, rx, 8.20, rw, 1.40, fill=WHITE, edge=BORDER, lw=1.3, radius=0.06)
    add_text(slide, rx + 0.16, 8.26, 6.4, 0.34, [
        [("e  ", 16, True, INK), ("Dual-regime polar transfer (PxD-Echo-Uni)", 13.8, True, INK)]
    ], align=PP_ALIGN.LEFT)

    boxes_e = [
        (rx + 0.18, 0.84, ["Frozen", "(h_1, c_ρ)"]),
        (rx + 1.24, 1.62, ["Born Z^*", "(0e ⊕ 1e ⊕ 2e + J_{IJ})", "& ε_∞ ≻ I"]),
        (rx + 3.08, 1.26, ["Stage B", "polar supercell", "ΔE_{fit} + E_{LR}^{sc}"]),
        (rx + 4.56, 1.00, ["Cholesky &", "LST solver"]),
    ]
    for bx, bw, blines in boxes_e:
        add_rrect(slide, bx, 8.66, bw, 0.78, fill=SLATE_FILL, edge=SLATE_DARK, lw=1.0, radius=0.12)
        add_text(slide, bx + 0.02, 8.68, bw - 0.04, 0.74,
                 [(ln, 9.6 if idx == 0 else 9.0, idx == 0, INK) for idx, ln in enumerate(blines)])
    for ax1, ax2 in [(rx + 1.02, rx + 1.22), (rx + 2.86, rx + 3.06), (rx + 4.34, rx + 4.54)]:
        add_arrow(slide, ax1, 9.05, ax2, 9.05, color=INK, lw=1.2, sz="sm")

    ix, iy, iw, ih = rx + 5.72, 8.68, 0.96, 0.44
    add_arrow(slide, ix, iy + ih, ix + iw, iy + ih, color=MUTED, lw=0.9, head=None)
    add_arrow(slide, ix, iy, ix, iy + ih, color=MUTED, lw=0.9, head=None)
    pts = [(0.0, 0.04), (0.20, 0.06), (0.34, 0.34), (0.46, 0.10), (0.62, 0.22), (0.76, 0.06), (0.94, 0.04)]
    for (p0x, p0y), (p1x, p1y) in zip(pts, pts[1:]):
        add_arrow(slide, ix + p0x * iw, iy + ih - p0y * ih,
                  ix + p1x * iw, iy + ih - p1y * ih, color=ROSE_DARK, lw=1.5, head=None)
    add_text(slide, ix + 0.05, iy - 0.04, 0.44, 0.20, [("TO", 8.5, True, INK)])
    add_text(slide, ix + 0.50, iy + 0.02, 0.44, 0.20, [("LO", 8.5, True, INK)])
    add_text(slide, rx + 5.62, 9.16, 1.18, 0.38, [
        ("LO–TO, ε_{ion}, Φ^{NA}", 8.4, False, INK),
        ("IR spectrum ε(ω)", 8.4, True, INK),
    ])


def main():
    prs = Presentation()
    prs.slide_width = Inches(14.0)
    prs.slide_height = Inches(9.8)
    slide = prs.slides.add_slide(prs.slide_layouts[6])

    build_panel_a(slide)
    build_panel_b(slide)
    build_panels_cde(slide)

    prs.save(str(PPTX_OUT))
    print(f"Saved native PowerPoint with XML sub/superscripts: {PPTX_OUT}")


if __name__ == "__main__":
    main()
