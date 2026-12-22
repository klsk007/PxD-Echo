# Legal VASP Calculation Inputs & PAW `POTCAR` Specification

In compliance with the **VASP Software GmbH** commercial license, proprietary `POTCAR` files are **never** redistributed in this repository. Instead, we provide 100% of the exact crystal geometries (`POSCAR`), electronic and grid parameters (`INCAR`), Brillouin-zone meshes and high-symmetry paths (`KPOINTS`), and exact PAW PBE dataset identifiers (`TITEL`, `VRHFIN`, `ZVAL`, `ENMAX`, and concatenated `SHA-256` checksums in [`POTCAR_SPEC.json`](POTCAR_SPEC.json)) so any licensed VASP user can reproduce every first-principles benchmark out of the box.

---

## 1. Included VASP Benchmark Suites

1. **Five Unseen Deformed Zero-SCF Band Crystals (`zeroscf_band5/` — `Fig. 5b–g`, `Extended Data Table 2B`)**
   - `mp-1009831_TaN_rattle/` (`Ta_pv`, `N`; $40\times 40\times 40$ fine grid, `NBANDS = 12`)
   - `mp-1018063_ErH3_strain/` (`Er_3`, `H`; $-5.9\%$ strain, $56\times 56\times 56$ fine grid, `NBANDS = 16`)
   - `mp-1080111_MoB3_rattle/` (`B`, `Mo_pv`; $64\times 64\times 64$ fine grid, `NBANDS = 24`)
   - `mp-978489_PbSiO3_rattle/` (`Si`, `Pb_d`, `O`; $56\times 56\times 56$ fine grid, `NBANDS = 32`, including the $2\times 2$ smooth-grid vs. PAW crossover)
   - `mp-10733_Sm2O3_strain/` (`Sm_3`, `O`; $-5.2\%$ strain, $56\times 56\times 96$ fine grid, `NBANDS = 32`)
   - Each directory includes `POSCAR`, `INCAR.scf` (`ICHARG = 2`), `INCAR.nscf` (`ICHARG = 11`, `ENCUT = 520`, `LASPH = .TRUE.`, `LMAXMIX = 6`), `KPOINTS.scf`, `KPOINTS.band` (100 $\mathbf{k}$-points), and `potcar_spec.json`.

2. **Finite-Displacement Optical Phonon Supercells (`phonons_finite_disp/` — `Fig. 4a`, `Extended Data Table 2B`)**
   - `H3S_175GPa_conv8/` (8-atom $Im\bar{3}m$ cell at $a = 2.98\text{ \AA}$, $\delta = 0.015\text{ \AA}$, $6\times 6\times 6$ $\mathbf{k}$-mesh, 49 frames; hard PAW `S_h`, `H_h`)
   - `MgB2_2x2x1_sc12/` (12-atom $2\times 2\times 1$ $P6/mmm$ supercell, $\delta = 0.015\text{ \AA}$, $4\times 4\times 6$ $\mathbf{k}$-mesh, 73 frames; PAW `B`, `Mg_pv`)

3. **117-Configuration Megabar Hydride Ablation Suite (`Fig. 3`, `Extended Data Table 1`)**
   - Generated deterministically via `scripts/generate_hydride_vasp_suite.py` (`H_h`, `S_h`, `Ca_sv`, `La`, `ENCUT = 650` eV, `ISMEAR = 1`, `SIGMA = 0.20` eV, `EDIFF = 1E-7` eV).

---

## 2. One-Command VASP Run Directory Generation

```bash
# 1. Inspect / generate all 15 band directories + 122 phonon displacement frames (no POTCAR needed):
python paper_reproduction/vasp_inputs/prepare_vasp_runs.py --out-dir runs/vasp_repro

# 2. On a licensed VASP machine, automatically assemble & TITEL-verify POTCARs from potpaw_PBE:
python paper_reproduction/vasp_inputs/prepare_vasp_runs.py \
  --out-dir runs/vasp_repro \
  --potcar-dir /path/to/vasp/potpaw_PBE

# 3. Generate the 117 megabar hydride VASP directories with local POTCARs:
python scripts/generate_hydride_vasp_suite.py \
  --out-dir runs/hydride_117_vasp \
  --potcar-dir /path/to/vasp/potpaw_PBE

# 4. Construct swapped 2x2 PbSiO3 crossover CHGCARs (Fig. 5g):
python paper_reproduction/vasp_inputs/prepare_vasp_runs.py \
  --out-dir runs/vasp_repro \
  --swap-chgcar dft_scf/CHGCAR echo_0scf/CHGCAR crossover_dftGrid_echoPAW/CHGCAR
```
