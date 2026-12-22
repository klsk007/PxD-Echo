"""Reproduce all 6 main figures and 2 Extended Data figures for the PxD-Echo manuscript.

Usage:
    python paper_reproduction/reproduce_all_figures.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON_SCRIPTS = [
    "plot_fig1_closed_loop_paradigm.py",
    "plot_fig3_hydride_closed_loop.py",
    "plot_fig4_metallic_validation.py",
    "plot_fig5_zeroscf_bands.py",
    "plot_fig6_dielectric_polar.py",
    "plot_app_figs.py",
]


def build_fig2(out_dir: Path) -> None:
    """Build native editable PowerPoint Fig. 2 (.pptx) and export/copy vector PDF."""
    pptx_script = ROOT / "scripts" / "build_fig2_pptx.py"
    print("Running build_fig2_pptx.py ...", flush=True)
    subprocess.run([sys.executable, str(pptx_script)], check=True)
    pre_exported = ROOT / "fig2_unified_architecture.pdf"
    if pre_exported.exists():
        shutil.copy2(pre_exported, out_dir / "fig2_unified_architecture.pdf")
        print("Copied vector fig2_unified_architecture.pdf to figures/", flush=True)


def main() -> None:
    out_dir = ROOT / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, script in enumerate(PYTHON_SCRIPTS):
        path = ROOT / "scripts" / script
        print(f"Running {script} ...", flush=True)
        subprocess.run([sys.executable, str(path)], check=True)
        if idx == 0:
            build_fig2(out_dir)
    print("\nAll 8 figures (Figs. 1-6 & Extended Data Figs. 1-2) regenerated in:", out_dir)


if __name__ == "__main__":
    main()
