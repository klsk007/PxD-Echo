# PxD-Echo Complete Reproducibility Guide (`v1.0.0`)

This document provides exact, copy-pasteable instructions to reproduce every benchmark table, figure, physics verification test, inference workflow, and training run reported in:

> **PxD-Echo: Universal Electroatomic Potentials Closing the Electron–Lattice Loop**  
> Xin Chen\*, Zhe He, Zhen Han, Peng Zhang & Xinyan Zhang

Reproducibility is organized into **four progressive tiers** so reviewers and readers can verify all manuscript claims on a standard laptop CPU in under one minute (Tiers 1–2) or run full 89-element foundation inference and multi-domain GPU training (Tiers 3–4).

---

## Hardware & Software Reference Environment

- **Reference OS / Python**: Linux (x86_64) or Windows 10/11 / macOS, Python `3.10`–`3.12`
- **Core Python dependencies** (installed automatically via `pip install -e .`):
  `torch >= 2.2` (tested on `2.5.1`), `e3nn >= 0.5.1` (`0.5.6`), `ase >= 3.22` (`3.28.0`), `numpy >= 1.24`, `scipy >= 1.10`
- **Plotting & test extras** (`pip install -e ".[plots,dev]"`):
  `matplotlib >= 3.8`, `python-pptx >= 0.6.23`, `pytest >= 7.4`
- **Reference GPU for wall-clock & VRAM benchmarks**: Single NVIDIA L40 (46 GB VRAM, CUDA 12.1, PyTorch `2.5.1+cu121`)

---

## Checksum Manifest (`SHA-256`)

| Artifact | Path / URL | SHA-256 |
|---|---|---|
| `PxD-Echo-0.pt` | `checkpoints/release_ep18/PxD-Echo-0.pt` | `2a00f7deae69142afb58e8e8d4fe756abef5c8df8c228f7c9771b515db9131bf` |
| `PxD-Echo-Uni-StageA.pt` | `checkpoints/release_ep18/PxD-Echo-Uni-StageA.pt` | `e4576f31b7b46bf52873f84dafb0443fe59aac711bcd31f945535728b9377601` |
| `PxD-Echo-Uni-StageB.pt` | `checkpoints/release_ep18/PxD-Echo-Uni-StageB.pt` | `851f7a0d51d8bfae0c36db15a2351248c41c6768c989a5818b75f3fa19a853cb` |
| `eden-readout.yaml` | `src/pxd_epc/data/eden-readout.yaml` (bundled) | `f125b1452e740f4556c62f7d7af8a4e7afeb10d25e88c51b6a7ffcd4298d80ab` |
| `omat24_gradient.pt` | [HuggingFace `mirror-physics/equiformer_v3`](https://huggingface.co/mirror-physics/equiformer_v3/resolve/ca3ce91a7109ecce14cd198b67616a9b290ef64a/checkpoint/omat24_gradient.pt) | `1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b` |

---

## Tier 1: One-Command Reproduction of All Tables, Figures & Live Autograd Demo (~25 s, CPU-only)

No GPU, VASP license, or external file download is required.

```bash
git clone https://github.com/klsk007/PxD-Echo.git
cd PxD-Echo
python -m pip install -e ".[plots,dev]"

python paper_reproduction/reproduce_all.py
```

This single command executes three deterministic steps:

1. **`python paper_reproduction/reproduce_all_tables.py` (~2 s)**
   - Verifies SHA-256 hashes of all three released `.pt` checkpoints.
   - Recomputes and asserts numerical agreement for **Extended Data Table 1** (117 megabar hydride four-arm ablation across epochs 0–8 and nine optical-mode VJP $\mathbf{F}_{\mathrm{coeff}} / \mathbf{F}_{\mathrm{dir}}$ decompositions), **Extended Data Table 2** (22,666-structure MultiSC census and val/blind-test MAEs, 54-mode $\mathrm{H_3S}$ & $\mathrm{MgB_2}$ optical phonons for EquiformerV3 vs. PxD-Echo-0, five deformed-crystal zero-SCF band MAEs, $\mathrm{PbSiO_3}$ $2\times 2$ crossover, 103-crystal NIMS directional LST/Cholesky audit, zero-leakage upstream EdenGNN-Uni split audit, and L40 GPU scaling), and **Extended Data Table 3** (Stage A dielectric response across 5,163 insulators and Stage B polar supercell dynamics across 300–512 atoms, including the $\chi_{\mathrm{ret}}=0$ vs. $\chi_{\mathrm{ret}}=1$ control).
   - Writes the formatted report to `paper_reproduction/reproduced_tables.md`.

2. **`python paper_reproduction/reproduce_all_figures.py` (~20 s)**
   - Regenerates all 8 vector PDFs in `paper_reproduction/figures/` directly from `paper_reproduction/data/`:
     - `fig1_closed_loop_paradigm.pdf` (`plot_fig1_closed_loop_paradigm.py`)
     - `fig2_unified_architecture.pdf` + editable `fig2_unified_architecture.pptx` (`build_fig2_pptx.py`)
     - `fig3_hydride_closed_loop.pdf` (`plot_fig3_hydride_closed_loop.py`)
     - `fig4_metallic_validation.pdf` (`plot_fig4_metallic_validation.py`)
     - `fig5_zeroscf_bands.pdf` (`plot_fig5_zeroscf_bands.py`)
     - `fig6_dielectric_polar.pdf` (`plot_fig6_dielectric_polar.py`)
     - `app_fig1_hydride_multisc.pdf` & `app_fig2_nims_dielectric_splits.pdf` (`plot_app_figs.py`)

3. **`python examples/quickstart_demo.py` (~3 s)**
   - Instantiates a standalone closed-loop `PxDEPCModel` in FP64 on `examples/H3S_175GPa.vasp`, verifies exact five-term VJP force additivity ($< 10^{-11}\text{ eV\,\AA}^{-1}$), verifies central finite-difference force conservation ($< 10^{-7}\text{ eV\,\AA}^{-1}$), verifies exact cell charge neutrality ($\sum_I q_I = 0$), and synthesizes a $16^3$ real-space deformation density grid $\Delta\rho(\mathbf{r})$.

---

## Tier 2: 76-Test Physics, Equivariance & Conservation Verification Suite (~5–6 min, CPU-only)

Run the complete `pytest` verification suite:

```bash
pytest -q
```

What the 76 tests audit:
- **`tests/test_pxd_epc_physics.py`**: $O(3)$ proper rotation and improper inversion equivariance of $(\mathbf{h}_0, \mathbf{h}_1, \mathbf{c}_\rho)$, exact energy invariance, force/stress covariance, central finite-difference force and virial stress agreement, supercell size consistency of $E_{\mathrm{screen}}$ ($< 10^{-12}\text{ eV}$), and exact five-pathway VJP attribution.
- **`tests/test_dielectric.py` & `tests/test_dielectric_physics.py`**: $0e \oplus 1e \oplus 2e$ Born effective charge equivariance under rotations and reflections, antisymmetric bond-flux conservation, double-precision acoustic sum rule projection ($\le 10^{-14}\,e$), $\bm{\varepsilon}_\infty \succ \mathbf{I}$ matrix-exponential bounds, modal vs. projected Cholesky $\bm{\varepsilon}_{\mathrm{ion}}$ agreement, directional Lyddane–Sachs–Teller (LST) identity, and 1D diatomic standing-wave $q \to 0$ dipolar stiffness convergence.
- **`tests/test_dielectric_dataset.py` & `tests/test_dielectric_training.py`**: Connected-component polymorph grouping, zero-leakage train/val/test quarantine enforcement, and Stage A / Stage B optimization invariants.
- **`tests/test_multisc_preflight_fixes.py`, `tests/test_public_db_pipeline.py`, `tests/test_codex_review_fixes.py`**: Frozen EquiformerV3 VJP/JVP replay equivalence, provenance SHA-256 guards, paired perturbation replay, and DFT-D3(BJ) analytical subtraction onto a pure-PBE baseline.

---

## Tier 3: Full 89-Element Foundation Inference & VASP `CHGCAR` Export

`PxD-Echo-0.pt` couples the frozen 7-block **EquiformerV3 OMat-G** foundation encoder with the **EdenGNN** spherical-harmonic multipole decoder (`src/pxd_epc/data/eden-readout.yaml` is bundled and auto-loaded).

### 3.1 Install Pinned Upstream Packages (`equiformer_v3` & `EdenGNN`)

```bash
# Install PyTorch 2.5.1 (CUDA 12.1 example; use CPU wheel if running on CPU) + PyG extensions
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install --no-index torch-scatter torch-sparse torch-cluster -f https://data.pyg.org/whl/torch-2.5.0+cu121.html
python -m pip install "e3nn==0.5.6" "torch-geometric==2.7.0" "timm==0.4.12"

# Clone & install pinned EquiformerV3 / fairchem-core
git clone https://github.com/atomicarchitects/equiformer_v3.git ../equiformer_v3
git -C ../equiformer_v3 checkout a7300c58df683dc99cb48027d5bfd4c887486c48
python -m pip install -e ../equiformer_v3/packages/fairchem-core
export EQV3_ROOT="$(cd ../equiformer_v3 && pwd)"
export PYTHONPATH="$EQV3_ROOT:$EQV3_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# Install pinned EdenGNN & PxD-Echo with full extras
python -m pip install "edengnn @ git+https://github.com/rubenlee11/EdenGNN.git@aee3b65d0a8ebfe7c0922351b82881165eee5244"
python -m pip install -e ".[full,dielectric,dev]"
```

### 3.2 Download & Verify Upstream `omat24_gradient.pt`

```bash
curl -fL "https://huggingface.co/mirror-physics/equiformer_v3/resolve/ca3ce91a7109ecce14cd198b67616a9b290ef64a/checkpoint/omat24_gradient.pt" \
  -o omat24_gradient.pt
echo "1c4b9139c1a14094ed724c3addd584ce07afaf0032e1ec77490d2c60ed8b8a2b  omat24_gradient.pt" | sha256sum -c -
```

### 3.3 Predict Energies, Forces, Stress, VJP Attribution & 3D `CHGCAR`

```bash
# Deformation density (rho - rho_SAD) + JSON mechanical & VJP report (no POTCAR needed)
pxd-echo-predict examples/H3S_175GPa.vasp \
  --ckpt checkpoints/release_ep18/PxD-Echo-0.pt \
  --eqv3 omat24_gradient.pt \
  --strict-sha256 \
  --decompose-forces \
  --grid 40 40 40 \
  --deform-chgcar-out H3S_deform.CHGCAR \
  --json-out H3S_report.json
```

*(Note: `pxd-echo-predict` loads the bundled `eden-readout.yaml` automatically; pass `--potcar POTCAR --chgcar-out CHGCAR` when a licensed VASP `POTCAR` is available to output total smooth valence density $\rho_{\mathrm{SAD}} + \Delta\rho$, and combine with external [`EdenGNN-Uni_vasp_aug.ckpt`](https://huggingface.co/TrueSavage/EdenGNN/resolve/99750f854c9fa93c81f180e17749ea37e38ac307/mp/vasp/EdenGNN-Uni_vasp_aug.ckpt) PAW augmentation occupancies for VASP `ICHARG=11` zero-SCF band diagonalization.)*

### 3.4 Python / ASE Calculator API

```python
from ase.io import read
from pxd_epc import PxDEPCCalculator, PxDEPCModel

atoms = read("examples/Si.vasp")
model = PxDEPCModel.from_checkpoint(
    "checkpoints/release_ep18/PxD-Echo-0.pt",
    eqv3_checkpoint="omat24_gradient.pt",
    strict_eqv3_sha256=True,
    device="cuda",
)
atoms.calc = PxDEPCCalculator(model=model, compute_stress=True)
energy = atoms.get_potential_energy()
forces = atoms.get_forces()
stress = atoms.get_stress()
```

---

## Tier 4: End-to-End Dataset Curation, VASP Protocols & Training Pipelines

### 4.0 Re-running VASP Zero-SCF Band (`Fig. 5`) & Finite-Displacement Phonon (`Fig. 4a`) Calculations

In accordance with the VASP Software GmbH license, proprietary `POTCAR` files are never redistributed; instead, [`paper_reproduction/vasp_inputs/`](paper_reproduction/vasp_inputs/README.md) provides all exact deformed `POSCAR`, `INCAR`, `KPOINTS`, and verified PAW PBE `TITEL` / `ZVAL` / `SHA-256` specifications (`POTCAR_SPEC.json`), plus a turnkey builder that concatenates and verifies your local licensed `potpaw_PBE` library:

```bash
# Materialize 15 SCF/0-SCF band directories (5 deformed crystals) + 122 phonon frames (H3S & MgB2):
python paper_reproduction/vasp_inputs/prepare_vasp_runs.py \
  --out-dir runs/vasp_repro \
  --potcar-dir /path/to/vasp/potpaw_PBE
```

### 4.1 Four-Arm Megabar Hydride Ablation (`Fig. 3` & `Extended Data Table 1`)

```bash
# 1. Generate 117 displaced hydride POSCARs (CaH6, LaH10, H3S across 9 pressures)
python scripts/generate_hydride_vasp_suite.py --out-dir data/hydride_117

# 2. After VASP 6.3.2 PBE static evaluations (ENCUT=650 eV, H_h/S_h/Ca_sv/La PAW), build JSON manifest
python scripts/build_hydride_manifest.py --suite-dir data/hydride_117 -o data/hydride_117_manifest.json

# 3. Run all 4 controlled arms (Zero-shot, Open-loop F-only, Closed-loop F-only, and PxD-Echo F+rho; 8 epochs)
python scripts/run_hydride_ablation.py \
  --manifest data/hydride_117_manifest.json \
  --eqv3 omat24_gradient.pt \
  --pxd-weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --epochs 8 --select-metric joint \
  --out-dir runs/hydride_117_ablation
```

### 4.2 Six-Domain MultiSC Corpus & 18-Epoch `PxD-Echo-0` Training (`Fig. 4` & `Extended Data Table 2`)

```bash
# 1. Fetch public PBE domains (Alexandria low-dim, NIMS PhononDB, MP charge grids, MatPES/OMat) & build group-isolated manifest
python scripts/fetch_public_epc_databases.py --db-root public_epc_databases
python scripts/build_multidomain_epc_manifest.py \
  --public-db-root public_epc_databases \
  -o data/multisc_manifest.json \
  --verify-load

# 2. Train PxD-Echo-0 for 18 epochs with frozen EqV3 JVP/VJP replay (~73 h on 1x NVIDIA L40)
python scripts/train_stage1_multisc_epc.py \
  --manifest data/multisc_manifest.json \
  --eqv3 omat24_gradient.pt \
  --pxd-weights pxd-bridge-eqv3-edengnn-dft1616.pt \
  --epochs 18 \
  --out-ckpt runs/PxD-Echo-0.pt \
  --results-out runs/stage1_epc_results.json
```

### 4.3 Zero-Leakage Dielectric Corpus & `PxD-Echo-Uni` Stage A / Stage B (`Fig. 6` & `Extended Data Table 3`)

```bash
# 1. Curate & audit the 5,163-crystal zero-leakage dielectric corpus (MP DFPT + 103 NIMS PhononDB)
python scripts/prepare_dielectric_dataset.py --root public_epc_databases

# 2. Train Stage A response heads (60 epochs, cosine decay from 2e-3; ~2 min on 1x L40)
python scripts/train_dielectric_response.py \
  --stage A --variant bond --tensor-product \
  --epochs 60 --lr 2e-3 --lr-schedule cosine --device cuda \
  --base-ckpt checkpoints/release_ep18/PxD-Echo-0.pt \
  --eqv3-checkpoint omat24_gradient.pt \
  --output runs/PxD-Echo-Uni-StageA.pt

# 3. Evaluate locked 545-crystal blind test set with the released Stage A checkpoint
python scripts/train_dielectric_response.py \
  --stage A --variant bond --tensor-product \
  --base-ckpt checkpoints/release_ep18/PxD-Echo-0.pt \
  --eqv3-checkpoint omat24_gradient.pt \
  --response-ckpt checkpoints/release_ep18/PxD-Echo-Uni-StageA.pt \
  --evaluate test --device cuda \
  --report runs/stageA_bond_tp.test.json

# 4. Fit & evaluate Stage B polar supercell harmonic residual (short-range independent vs retained control)
python scripts/train_dielectric_response.py \
  --stage B --short-range independent --lr-tensors predicted \
  --epochs 25 --lr 5e-3 --lr-schedule cosine --tol-k 0.0 --device cuda \
  --base-ckpt checkpoints/release_ep18/PxD-Echo-0.pt \
  --eqv3-checkpoint omat24_gradient.pt \
  --response-ckpt checkpoints/release_ep18/PxD-Echo-Uni-StageA.pt \
  --output runs/PxD-Echo-Uni-StageB.pt

python scripts/train_dielectric_response.py \
  --stage B \
  --base-ckpt checkpoints/release_ep18/PxD-Echo-0.pt \
  --eqv3-checkpoint omat24_gradient.pt \
  --response-ckpt checkpoints/release_ep18/PxD-Echo-Uni-StageB.pt \
  --tol-k 0.0 --evaluate test --device cuda \
  --report runs/stageB_bond_tp_independent.test.json
```
