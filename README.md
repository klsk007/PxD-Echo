# PxD-Echo: Universal Electroatomic Potentials Closing the Electron–Lattice Loop

[![Release](https://img.shields.io/badge/release-v1.0.0-blue.svg)](https://github.com/klsk007/PxD-Echo/releases/tag/v1.0.0)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](pyproject.toml)

Official open-source implementation, trained model weights, audited benchmark datasets, 76-test physics verification suite, and one-command table/figure reproduction scripts for:

> **PxD-Echo: Universal Electroatomic Potentials Closing the Electron–Lattice Loop**  
> Xin Chen\*, Zhe He, Zhen Han, Peng Zhang & Xinyan Zhang  
> Contact: `xin.chen@iat.cn`

For a step-by-step peer-review reproduction walkthrough across all four tiers (from 25-second CPU table/figure regeneration to full 89-element foundation inference and multi-domain training), see **[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md)**.

---

## 30-Second CPU Quickstart (Zero External Downloads)

Clone the repository, install with plotting and test extras, and reproduce **all manuscript tables, all 8 vector figures (`Figs. 1–6` & `Extended Data Figs. 1–2`), checkpoint SHA-256 checks, and a live closed-loop autograd + VJP demo** on any laptop CPU:

```bash
git clone https://github.com/klsk007/PxD-Echo.git
cd PxD-Echo
python -m pip install -e ".[plots,dev]"

# 1. Verify checkpoints, recompute Extended Data Tables 1-3, regenerate all 8 PDFs & run live VJP demo (~25 s)
python paper_reproduction/reproduce_all.py

# 2. Run the full 76-test O(3) equivariance, VJP conservation & polar-electrostatics test suite (~5 min)
pytest -q
```

Outputs are written to:
- `paper_reproduction/reproduced_tables.md` — exact recomputed Extended Data Tables 1–3, GPU scaling metrics, and zero-leakage audits.
- `paper_reproduction/figures/*.pdf` — publication vector PDFs for `Figs. 1–6` and `Extended Data Figs. 1–2`.

---

## Overview

**PxD-Echo** couples supervised electronic multipoles directly into a differentiable crystal total energy:

$$E_M(\mathbf{R}, C) = E_{\mathrm{base}}(\mathbf{R}, C) + \Delta E_{\mathrm{epc}}(\mathbf{R}, \mathbf{h}_0, \mathbf{h}_1, \mathbf{c}_\rho) + E_{\mathrm{screen}}(\mathbf{R}, q, \mathbf{p}, k_{\mathrm{TF}})$$

- **Dual-parity EquiformerV3 encoding ($\pm \mathbf{R}$)** retains both natural-parity and opposite-parity ($1e, 2o, \dots$) $O(3)$ channels through $\ell \le 6$ while keeping live coordinate and strain gradients.
- **Reciprocal-space screened Heun latent flow** refines an 842-component electronic state across two fixed-geometry predictor–corrector steps coupled to five reciprocal-space Yukawa Hartree field solves.
- **Shared multipole readout ($\mathbf{c}_\rho \in \mathbb{R}^{N\times 3\times 49}$)** simultaneously synthesizes three-dimensional smooth valence deformation densities $\Delta\rho(\mathbf{r})$, predicts Fermi-level DOS $N(E_{\mathrm{F}})$, and drives conservative autograd forces $\mathbf{F}_I = -\nabla_I E_M$ and virial stresses with exact five-term vector–Jacobian product (VJP) attribution.
- **Dual-regime polar transfer (`PxD-Echo-Uni`)** attaches double-precision $O(3)$-equivariant Born effective charge ($0e \oplus 1e \oplus 2e$ + conserving bond flux + acoustic sum rule projection to $\le 3.4\times 10^{-14}\,e$) and matrix-exponential permittivity ($\bm{\varepsilon}_\infty \succ \mathbf{I}$) heads to the frozen $(\mathbf{h}_1, \mathbf{s}_1, \mathbf{c}_\rho)$ state (Stage A), coupled to unscreened reciprocal-space dipolar supercell dynamics and Lyddane–Sachs–Teller / complex infrared Reststrahlen solvers (Stage B).

---

## Released Model Weights & Checksums

All three converged checkpoints are tracked directly in `checkpoints/release_ep18/` and attached as standalone assets on the [`v1.0.0` GitHub Release](https://github.com/klsk007/PxD-Echo/releases/tag/v1.0.0):

| Checkpoint | Role | Size | SHA-256 |
|---|---|---:|---|
| `PxD-Echo-0.pt` | 18-epoch MultiSC closed-loop foundation trunk (22,666 PBE structures) | 12.16 MB | `2a00f7deae69142afb58e8e8d4fe756abef5c8df8c228f7c9771b515db9131bf` |
| `PxD-Echo-Uni-StageA.pt` | Frozen-feature $0e\oplus 1e\oplus 2e$ + bond-flux $\mathbf{Z}^*$ & $\bm{\varepsilon}_\infty$ heads (5,163 insulators) | 0.46 MB | `e4576f31b7b46bf52873f84dafb0443fe59aac711bcd31f945535728b9377601` |
| `PxD-Echo-Uni-StageB.pt` | Range-separated polar supercell short-range harmonic residual (300–512 atoms) | 0.50 MB | `851f7a0d51d8bfae0c36db15a2351248c41c6768c989a5818b75f3fa19a853cb` |

Verify checksums at any time via `(cd checkpoints/release_ep18 && sha256sum -c SHA256SUMS.txt)` or `python examples/quickstart_demo.py`. The matching EdenGNN decoder topology (`src/pxd_epc/data/eden-readout.yaml`, SHA-256 `f125b145...`) is bundled inside the package and loaded automatically.

---

## Full 89-Element Foundation Inference (`pxd-echo-predict`)

To run `PxD-Echo-0.pt` on arbitrary crystals with the frozen EquiformerV3 OMat-G encoder and EdenGNN multipole decoder (see [`REPRODUCIBILITY.md`](REPRODUCIBILITY.md#tier-3-full-89-element-foundation-inference--vasp-chgcar-export) for pinned upstream installation):

```bash
# Download upstream frozen EquiformerV3 OMat-G encoder weights (SHA-256: 1c4b9139...8a2b)
curl -fL "https://huggingface.co/mirror-physics/equiformer_v3/resolve/ca3ce91a7109ecce14cd198b67616a9b290ef64a/checkpoint/omat24_gradient.pt" \
  -o omat24_gradient.pt

# Predict energy, conservative forces, virial stress (GPa), 5-term VJP attribution & 3D deformation CHGCAR
pxd-echo-predict examples/H3S_175GPa.vasp \
  --ckpt checkpoints/release_ep18/PxD-Echo-0.pt \
  --eqv3 omat24_gradient.pt \
  --decompose-forces \
  --grid 40 40 40 \
  --deform-chgcar-out H3S_deform.CHGCAR \
  --json-out H3S_pred.json
```

Pass `--potcar POTCAR --chgcar-out CHGCAR` to reconstruct the full smooth valence density $\rho_{\mathrm{SAD}}(\mathbf{r}) + \Delta\rho(\mathbf{r})$ directly in VASP5 format.

---

## Repository Structure

```text
PxD-Echo/
├── REPRODUCIBILITY.md         # Complete 4-tier peer-review reproduction guide
├── src/pxd_epc/               # Core PyTorch + e3nn closed-loop model, Yukawa solver, VJP, & polar operators
│   └── data/eden-readout.yaml # Bundled EdenGNN multipole decoder config (auto-loaded by PxD-Echo-0.pt)
├── src/pxd_echo/              # Public package namespace alias (`import pxd_echo`)
├── checkpoints/release_ep18/  # Converged weights (PxD-Echo-0.pt, StageA.pt, StageB.pt) + SHA256SUMS.txt
├── benchmarks/                # Raw JSON evaluation outputs for 4-arm hydride ablations & Stage A/B dielectrics
├── examples/                  # Example POSCARs (H3S_175GPa.vasp, Si.vasp), template manifest & quickstart_demo.py
├── paper_reproduction/        # One-command table & figure reproduction suite
│   ├── data/                  # Archived benchmark audits, GPU scaling, 0-SCF bands, 3D H3S drho & PbSiO3 dV_KS
│   ├── vasp_inputs/           # Legal POSCAR/INCAR/KPOINTS & PAW TITEL specs for 0-SCF bands & optical phonons
│   ├── scripts/               # Publication figure scripts (Figs. 1–6 & Extended Data Figs. 1–2)
│   ├── reproduce_all.py       # Master single-command reproduction driver (tables + figures + live VJP demo)
│   ├── reproduce_all_tables.py
│   └── reproduce_all_figures.py
├── scripts/                   # End-to-end dataset curation, MultiSC training, hydride ablation & Stage A/B scripts
└── tests/                     # 76 unit, equivariance, conservation & polar-physics verification tests
```

---

## License

Released under the [MIT License](LICENSE).
