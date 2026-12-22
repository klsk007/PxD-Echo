"""One-command master reproduction driver for the PxD-Echo manuscript.

Runs in ~25 seconds on any CPU (zero GPU or external downloads required):
  1. Checkpoints & Extended Data Tables 1-3 numerical verification (`reproduce_all_tables.py`)
  2. All 8 manuscript vector PDFs (`Figs. 1-6` & `Extended Data Figs. 1-2`, `reproduce_all_figures.py`)
  3. Live closed-loop autograd, 5-term VJP attribution & 3D grid quickstart (`examples/quickstart_demo.py`)

Usage:
    python paper_reproduction/reproduce_all.py
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

REPRO_ROOT = Path(__file__).resolve().parent
REPO_ROOT = REPRO_ROOT.parent


def run_step(label: str, script: Path) -> None:
    print(f"\n{'=' * 74}\n>>> {label}\n{'=' * 74}", flush=True)
    subprocess.run([sys.executable, str(script)], cwd=str(REPO_ROOT), check=True)


def main() -> None:
    run_step("STEP 1 / 3: Verify Checkpoints & Recompute All Manuscript Tables", REPRO_ROOT / "reproduce_all_tables.py")
    run_step("STEP 2 / 3: Regenerate Figs. 1-6 & Extended Data Figs. 1-2", REPRO_ROOT / "reproduce_all_figures.py")
    run_step("STEP 3 / 3: Run Closed-Loop Autograd, VJP & 3D Density Quickstart Demo", REPO_ROOT / "examples" / "quickstart_demo.py")
    print(f"\n{'=' * 74}\n[ALL PXD-ECHO MANUSCRIPT REPRODUCTION CHECKS PASSED]\n{'=' * 74}")


if __name__ == "__main__":
    main()
