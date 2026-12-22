# PxD-Echo: Universal Electroatomic Potentials Closing the Electron–Lattice Loop in Latent Space

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

Official open-source implementation, trained model weights, benchmark datasets, verification suite, and figure reproduction scripts for:

> **PxD-Echo: Universal Electroatomic Potentials Closing the Electron–Lattice Loop in Latent Space**  
> Xin Chen, Zhe He, Zhen Han, Peng Zhang & Xinyan Zhang  
> Contact: `xin.chen@iat.cn`

---

## Overview

**PxD-Echo** introduces a universal electroatomic potential that couples learned electronic multipoles back into a differentiable crystal total energy:

$$E_M(\mathbf{R}, C) = E_{\mathrm{base}}(\mathbf{R}, C) + \Delta E_{\mathrm{epc}}(\mathbf{R}, \mathbf{h}_0, \mathbf{h}_1, \mathbf{c}_\rho) + E_{\mathrm{screen}}(\mathbf{R}, q, \mathbf{p}, k_{\mathrm{TF}})$$

- **Dual-parity EquiformerV3 encoding** ($\pm \mathbf{R}$) preserves both natural-parity and opposite-parity ($1e, 2o, \dots$) $O(3)$ channels through $\ell \le 6$.
- **Reciprocal-space screened Hartree latent flow** advances an equivariant electronic state over two Heun steps at fixed nuclear geometry.
- **Shared multipole readout** simultaneously feeds $\Delta E_{\mathrm{epc}}$ (and conservative VJP forces $\mathbf{F}_I = -\nabla_I E_M$) and reconstructs real-space valence charge density $\Delta\rho(\mathbf{r})$.
- **Dual-regime polar transfer (`PxD-Echo-Uni`)** attaches $O(3)$-equivariant Born effective charge ($0e \oplus 1e \oplus 2e$ + bond flux + exact FP64 ASR projection) and clamped-ion permittivity ($\bm{\varepsilon}_\infty \succ \mathbf{I}$) heads to the frozen electronic representation, coupled to long-range dipolar supercell electrostatics.

---

## Repository Structure

```text
PxD-Echo/
├── src/pxd_epc/               # Core PyTorch + e3nn closed-loop model, Hartree solver, dielectric & polar operators
├── src/pxd_echo/              # Public package namespace alias
├── scripts/                   # Training, dataset curation, and evaluation entry points
├── tests/                     # 76 unit, equivariance, and polar-physics verification tests
├── checkpoints/release_ep18/  # Converged model weights:
│   ├── PxD-Echo-0.pt                # 18-epoch MultiSC closed-loop electroatomic trunk (12.8 MB)
│   ├── PxD-Echo-Uni-StageA.pt       # Frozen-feature Born-charge & eps_inf heads (480 KB)
│   └── PxD-Echo-Uni-StageB.pt       # Stage B polar supercell harmonic residual (528 KB)
└── paper_reproduction/        # Self-contained manuscript benchmark data & figure scripts
    ├── data/                  # All JSON/NPZ benchmark audits, scaling, bands, H3S delta-rho, & IR spectra
    ├── scripts/               # Publication figure scripts (Figs. 1–6 & Extended Data Figs. 1–2)
    └── reproduce_all_figures.py
```

---

## Installation

```bash
git clone https://github.com/klsk007/PxD-Echo.git
cd PxD-Echo
pip install -e .
```

Upstream pretrained weights required for full EquiformerV3 / PAW inference:
- **EquiformerV3 OMat-G** (`omat24_gradient.pt`) from FAIR Chemistry / Open Materials 2024
- **EdenGNN-Uni** PAW augmentation checkpoint (only needed for one-shot VASP `CHGCAR` generation)

---

## Reproducing Manuscript Results

### 1. Run the 76-Test Physics & Equivariance Verification Suite
```bash
pytest -q
```
Verifies $O(3)$ rotation/inversion/permutation/supercell equivariance ($<10^{-13}$ in FP64), exact acoustic sum rule projection, VJP force decomposition, Cholesky vs. modal ionic permittivity, and the generalized Lyddane–Sachs–Teller (LST) identity.

### 2. Reproduce All Manuscript Figures (Figs. 1–6 & Extended Data Figs. 1–2)
```bash
python paper_reproduction/reproduce_all_figures.py
```
All vector PDFs and 600-DPI previews are written to `paper_reproduction/figures/` directly from the archived benchmark datasets in `paper_reproduction/data/` (no HPC access required).

### 3. Train Stage A / B Dual-Regime Dielectric Models on `PxD-Echo-0.pt`
```bash
python scripts/train_dielectric_response.py \
  --base-ckpt checkpoints/release_ep18/PxD-Echo-0.pt \
  --stage A --variant bond --tensor-product \
  --output runs/dielectric_stageA_bond.pt
```

---

## License

Released under the [MIT License](LICENSE).
