# PxD-Echo Manuscript Table & Benchmark Verification Report

## 0. Released Checkpoint SHA-256 Integrity

| Checkpoint | Size (MB) | SHA-256 | Status |
|---|---:|---|---|
| `PxD-Echo-0.pt` | 12.20 | `2a00f7deae69142afb58e8e8d4fe756abef5c8df8c228f7c9771b515db9131bf` | PASS |
| `PxD-Echo-Uni-StageA.pt` | 0.46 | `e4576f31b7b46bf52873f84dafb0443fe59aac711bcd31f945535728b9377601` | PASS |
| `PxD-Echo-Uni-StageB.pt` | 0.50 | `851f7a0d51d8bfae0c36db15a2351248c41c6768c989a5818b75f3fa19a853cb` | PASS |

## 1. Extended Data Table 1 — 117 Compressed Hydride Ablation & Force Attribution

| Validation observable | Zero-shot | Open-loop (F only, ep.2 [ep.8]) | Closed-loop (F only, ep.1 [ep.8]) | PxD-Echo (F + rho, ep.8) |
|---|---:|---:|---:|---:|
| Force (meV A^-1) | 35.32 | 23.59 (20.72) | 26.38 (19.24) | 19.82 |
| Force difference dF (meV A^-1) | 34.56 | 23.51 | 24.98 | 19.59 |
| Virial stress (GPa) | 4.878 | 1.136 | 0.842 | 0.408 |
| Energy (meV atom^-1) | 25.19 | 13.92 | 12.60 | 2.22 |
| N(E_F) (states eV^-1 atom^-1) | 0.6662 | 0.6663 | 0.6736 | 0.0201 |
| E_rho (%), all 18 | 3.569 | 3.571 (3.586) | 2.962 (3.883) | 0.952 |
|   CaH6 E_rho (%) | 2.311 | 2.355 | 1.729 | 0.700 |
|   LaH10 E_rho (%) | 3.323 | 3.284 | 2.761 | 0.869 |
|   H3S E_rho (%) | 5.072 | 5.074 | 4.397 | 1.285 |
| E_delta,Ne (%), all 18 | 1.074 | 1.067 | 0.899 | 0.416 |
| E_delta,rel (%), all 18 | 55.74 | 55.46 | 46.70 | 22.17 |
|   CaH6 E_delta,rel (%) | 52.00 | 52.13 | 43.12 | 25.07 |
|   LaH10 E_delta,rel (%) | 48.39 | 47.64 | 43.95 | 22.43 |
|   H3S E_delta,rel (%) | 66.82 | 66.62 | 53.02 | 19.01 |

**Exact VJP Force Attribution (`F_coeff / F_dir` rms in meV A^-1):**
- `H3S_140GPa_mode_03`: 1.89 / 0.22 meV A^-1 (8.8x)
- `H3S_175GPa_mode_03`: 3.03 / 0.22 meV A^-1 (13.8x)
- `H3S_210GPa_mode_03`: 5.20 / 0.20 meV A^-1 (25.6x)
- `CaH6_150GPa_mode_03`: 1.14 / 0.17 meV A^-1 (6.6x)
- `CaH6_185GPa_mode_03`: 1.24 / 0.09 meV A^-1 (14.0x)
- `CaH6_215GPa_mode_03`: 0.95 / 0.01 meV A^-1 (69.0x)
- `LaH10_165GPa_mode_03`: 10.10 / 0.23 meV A^-1 (44.4x)
- `LaH10_195GPa_mode_03`: 10.97 / 0.26 meV A^-1 (42.8x)
- `LaH10_225GPa_mode_03`: 11.61 / 0.27 meV A^-1 (43.3x)

## 2. Extended Data Table 2 — MultiSC, Optical Phonons, Zero-SCF Bands & Polar Audit

- **MultiSC zero-leakage splits**: Train=17,934, Val=2,489, Blind test=2,243 (Total=22,666 structures, 726,526 atoms; group overlap=0)
- **Validation MAEs**: Energy=0.93 meV atom^-1, Force=9.41 meV A^-1, Stress=0.286 GPa, E_rho=0.956%, DOS=0.156 states eV^-1 atom^-1
- **Blind-test MAEs**: Energy=4.45 meV atom^-1, Force=10.23 meV A^-1, Stress=0.424 GPa, E_rho=1.137% (dense grid: 1.128%; strictly EdenGNN-unseen n=104: 0.890%), DOS=0.105 states eV^-1 atom^-1

| Phonon cell & model | Frames | Modes | Imaginary | hw MAE / RMSE (meV) | Force MAE | dF MAE | E_screen (meV) | Pressure DFT / Pred (GPa) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| H3S (175 GPa), EquiformerV3 | 49 | 21 | 0 | 4.1459 / 6.3459 | 1.7890 | 3.6525 | 0.0000 | 203.394 / 210.237 |
| H3S (175 GPa), PxD-Echo-0 | 49 | 21 | 0 | 4.5074 / 5.3621 | 1.4584 | 2.9775 | -2.3138 | 203.394 / 201.963 |
| MgB2 (2x2x1), EquiformerV3 | 73 | 33 | 0 | 3.0292 / 4.1716 | 1.6041 | 3.2306 | 0.0000 | 0.013 / 0.361 |
| MgB2 (2x2x1), PxD-Echo-0 | 73 | 33 | 0 | 2.9570 / 4.2323 | 1.8237 | 3.6700 | -9.2671 | 0.013 / 0.189 |

| Deformed crystal | ID | Deform | e_rho (%) | Window (eV) | Valence MAE (meV) | Near-E_F MAE (meV) | Gap DFT / Echo (eV) | NSCF time (s) |
|---|---|---|---:|---|---:|---:|---|---:|
| TaN | `mp-1009831` | Rattle | 0.954 | [-6, 4] | 52.9 | 30.7 | 0.00 / 0.00 | 3.6 |
| ErH3 | `mp-1018063` | -5.9% | 0.783 | [-6, 4] | 18.9 | 8.4 | 0.00 / 0.00 | 4.5 |
| MoB3 | `mp-1080111` | Rattle | 0.852 | [-6, 4] | 20.1 | 24.8 | 0.00 / 0.00 | 12.2 |
| PbSiO3 | `mp-978489` | Rattle | 0.872 | [-5, 5] | 55.3 | 39.7 | 1.23 / 1.47 | 7.8 |
| Sm2O3 | `mp-10733` | -5.2% | 0.872 | [-4.5, 6.5] | 51.6 | 65.9 | 4.18 / 4.21 | 10.4 |
- **5-crystal mean valence MAE**: 39.8 meV | **Near-E_F mean / median**: 33.9 / 30.7 meV
- **PbSiO3 2x2 crossover gap shifts**: grid-only = +320.2 meV, PAW-only = -82.5 meV, sum = +237.7 meV vs joint = +240.5 meV
- **NIMS 103-crystal operator audit**: 103/103 stable, max directional LST residual = 3.723e-12, max modal-Cholesky discrepancy = 3.183e-12
- **NVIDIA L40 GPU scaling (MgO N=128)**: PxD-Echo-0 E+F = 1584.2 ms vs EquiformerV3 = 704.2 ms (2.25x wall time, 28.6 vs 13.8 GB = 2.07x VRAM; fwd-only = 4.58 ms atom^-1)

## 3. Extended Data Table 3 — PxD-Echo-Uni Stage A & Stage B Polar Benchmarks

| Stage A split / variant | Loss | Z* MAE (e) | 0e (e) | 1e (e) | 2e (e) | Raw ASR (e) | eps_inf MAE | n MAE |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Val: Geometry | 0.2777 | 0.1426 | 0.0605 | 0.0259 | 0.1012 | 0.7512 | 0.3543 | 0.1242 |
| Val: On-site | 0.2104 | 0.1248 | 0.0488 | 0.0221 | 0.0949 | 0.3304 | 0.2501 | 0.0854 |
| Val: Bond flux | 0.1431 | 0.0927 | 0.0409 | 0.0185 | 0.0650 | 0.2321 | 0.2524 | 0.0858 |
| Test: Bond flux (all groups) | 0.1855 | 0.1028 | 0.0514 | 0.0195 | 0.0627 | 0.2519 | 0.4098 | 0.1170 |
| Test: Crystal median (n=545) | — | 0.0746 | 0.0289 | 0.0122 | 0.0472 | 0.2091 | 0.0718 | 0.0351 |

- **Stage B supercell force RMSE (300-512 atoms)**:
  - Validation (n=6): Independent ML = 2.59 meV A^-1 (DFT tensors: 2.59) vs Retained metallic (chi_ret=1) = 60.01 meV A^-1 (23x)
  - Blind test (n=4): Independent ML = 4.72 meV A^-1 (DFT tensors: 4.75) vs Retained metallic (chi_ret=1) = 158.01 meV A^-1 (33x)

| Stage B supercell | Split | TO_max DFT / A+B (meV) | eps_ion DFT / A / A+B | eps_0 DFT / A / A+B | A+B Error (%) |
|---|---|---|---:|---:|---:|
| `nims:rocksalt-RbF` | Val | 17.48 / 19.96 | 4.68 / 4.67 / 3.59 | 6.74 / 6.77 / 5.68 | -15.75% |
| `nims:wurtzite-AlP` | Val | 52.80 / 54.67 | 2.31 / 2.39 / 2.21 | 10.51 / 10.45 / 10.27 | -2.33% |
| `nims:wurtzite-AlSb` | Val | 38.53 / 32.93 | 1.31 / 1.20 / 1.58 | 13.07 / 12.39 / 12.77 | -2.33% |
| `nims:wurtzite-GaAs` | Val | 31.42 / 29.28 | 2.07 / 2.22 / 2.54 | 17.35 / 14.82 / 15.14 | -12.70% |
| `nims:wurtzite-InP` | Val | 38.95 / 38.08 | 3.05 / 3.10 / 2.67 | 14.34 / 12.32 / 11.89 | -17.10% |
| `nims:zincblende-GaN` | Val | 63.74 / 54.80 | 4.86 / 4.95 / 6.69 | 10.94 / 11.32 / 13.06 | +19.42% |
| `nims:wurtzite-GaSb` | Test | 26.37 / 21.53 | 1.39 / 1.47 / 2.21 | 23.44 / 19.11 / 19.84 | -15.35% |
| `nims:zincblende-BAs` | Test | 83.95 / 74.29 | 0.09 / 0.06 / 0.08 | 9.90 / 8.70 / 8.72 | -11.88% |
| `nims:zincblende-BeO` | Test | 88.40 / 108.71 | 3.91 / 3.78 / 2.50 | 7.01 / 6.62 / 5.34 | -23.79% |
| `nims:zincblende-InN` | Test | 53.73 / 57.13 | 5.93 / 5.25 / 4.64 | 20.00 / 13.48 / 12.88 | -35.60% |

**[ALL TABLE & CHECKPOINT ASSERTIONS PASSED]**
