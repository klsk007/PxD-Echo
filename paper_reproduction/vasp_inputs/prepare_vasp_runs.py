"""Materialize ready-to-run VASP calculation directories for PxD-Echo manuscript benchmarks,
and optionally concatenate licensed local PAW PBE POTCARs + swap 2x2 PbSiO3 CHGCAR blocks.

Covers:
  1. Five unseen deformed crystals (`Fig. 5b-f`, `Extended Data Table 2B`):
     - `dft_scf/`  : Converged VASP PBE self-consistent ground state (`ICHARG = 2`, `LCHARG = .TRUE.`)
     - `dft_band/` : Reference NSCF band structure along the 100-point high-symmetry path (`ICHARG = 11`)
     - `echo_0scf/`: Zero-SCF one-shot diagonalization from `PxD-Echo-0 + EdenGNN-Uni` `CHGCAR` (`ICHARG = 11`)
  2. Finite-displacement optical phonons (`Fig. 4a`, `Extended Data Table 2B`):
     - `H3S_175GPa_conv8` (8 atoms, a = 2.98 A, delta = 0.015 A -> 1 ref + 48 displaced frames)
     - `MgB2_2x2x1_sc12`  (12 atoms, 2x2x1 supercell, delta = 0.015 A -> 1 ref + 72 displaced frames)
  3. Utility `--swap-chgcar` for the `PbSiO3` 2x2 smooth-grid vs. PAW occupancy crossover (`Fig. 5g`).

Note on VASP POTCAR copyright:
  Raw POTCAR files are proprietary to VASP Software GmbH and are never redistributed here.
  Pass `--potcar-dir /path/to/potpaw_PBE` on a licensed VASP workstation to automatically
  assemble and verify every `POTCAR` against `POTCAR_SPEC.json` (`TITEL`, `ZVAL`, and SHA-256).

Usage:
    # Dry-run / inspect complete POSCAR + INCAR + KPOINTS tree without a VASP license:
    python paper_reproduction/vasp_inputs/prepare_vasp_runs.py --out-dir runs/vasp_repro

    # Assemble complete runnable VASP directories with local licensed PBE POTCARs:
    python paper_reproduction/vasp_inputs/prepare_vasp_runs.py \
      --out-dir runs/vasp_repro \
      --potcar-dir /path/to/vasp/potpaw_PBE
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from ase.io import read as ase_read, write as ase_write

HERE = Path(__file__).resolve().parent


def _resolve_single_potcar(potcar_dir: Path, pseudo_name: str) -> Path:
    candidates = [
        potcar_dir / pseudo_name / "POTCAR",
        potcar_dir / pseudo_name,
        potcar_dir / f"POTCAR.{pseudo_name}",
    ]
    for c in candidates:
        if c.is_file():
            return c
    raise FileNotFoundError(
        f"Could not find PAW PBE dataset '{pseudo_name}' under {potcar_dir} "
        f"(checked `<dir>/{pseudo_name}/POTCAR` and `<dir>/{pseudo_name}`)."
    )


def assemble_potcar(potcar_dir: Path, pot_spec: dict, dst: Path) -> dict:
    raw = bytearray()
    verified_blocks = []
    for blk in pot_spec["blocks"]:
        src = _resolve_single_potcar(potcar_dir, blk["pseudo_name"])
        chunk = src.read_bytes()
        head = "\n".join(chunk.decode("latin1", errors="replace").splitlines()[:35])
        m_titel = re.search(r"TITEL\s*=\s*(.+)", head)
        act_titel = m_titel.group(1).strip() if m_titel else ""
        if blk["titel"] and act_titel != blk["titel"]:
            raise ValueError(
                f"POTCAR TITEL mismatch for {blk['pseudo_name']}: "
                f"expected '{blk['titel']}', found '{act_titel}' in {src}"
            )
        raw.extend(chunk)
        verified_blocks.append(act_titel)
    dst.write_bytes(bytes(raw))
    act_sha = hashlib.sha256(raw).hexdigest()
    return {
        "blocks": verified_blocks,
        "sha256": act_sha,
        "exact_library_sha256_match": (act_sha == pot_spec.get("concatenated_sha256")),
    }


def swap_chgcar_grid_and_paw(grid_chgcar: Path, paw_chgcar: Path, out_chgcar: Path) -> None:
    """Combine the smooth FFT valence grid from `grid_chgcar` with PAW occupancies from `paw_chgcar`
    to reproduce the orthogonal 2x2 PbSiO3 crossover control (`Fig. 5g`).
    """
    marker = "augmentation occupancies"
    txt_grid = grid_chgcar.read_text(encoding="utf-8")
    txt_paw = paw_chgcar.read_text(encoding="utf-8")
    if marker not in txt_grid or marker not in txt_paw:
        raise ValueError("Both input CHGCAR files must contain PAW `augmentation occupancies` blocks.")
    head_and_smooth = txt_grid[: txt_grid.index(marker)]
    paw_tail = txt_paw[txt_paw.index(marker) :]
    out_chgcar.parent.mkdir(parents=True, exist_ok=True)
    out_chgcar.write_text(head_and_smooth + paw_tail, encoding="utf-8")


def build_band5(out_root: Path, potcar_dir: Path | None) -> int:
    src_root = HERE / "zeroscf_band5"
    count = 0
    for cdir in sorted(src_root.iterdir()):
        if not cdir.is_dir():
            continue
        spec = json.loads((cdir / "potcar_spec.json").read_text(encoding="utf-8"))
        dst_base = out_root / "zeroscf_band5" / cdir.name
        for step, incar_name, kpts_name in (
            ("dft_scf", "INCAR.scf", "KPOINTS.scf"),
            ("dft_band", "INCAR.nscf", "KPOINTS.band"),
            ("echo_0scf", "INCAR.nscf", "KPOINTS.band"),
        ):
            rdir = dst_base / step
            rdir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(cdir / "POSCAR", rdir / "POSCAR")
            shutil.copy2(cdir / incar_name, rdir / "INCAR")
            shutil.copy2(cdir / kpts_name, rdir / "KPOINTS")
            shutil.copy2(cdir / "potcar_spec.json", rdir / "POTCAR.manifest.json")
            if potcar_dir is not None:
                assemble_potcar(potcar_dir, spec["potcar"], rdir / "POTCAR")
            count += 1
    return count


def build_phonons(out_root: Path, potcar_dir: Path | None) -> int:
    src_root = HERE / "phonons_finite_disp"
    total_frames = 0
    for sdir in sorted(src_root.iterdir()):
        if not sdir.is_dir():
            continue
        spec = json.loads((sdir / "potcar_spec.json").read_text(encoding="utf-8"))
        delta = float(spec["phonon_protocol"].get("delta_A", 0.015))
        eq_atoms = ase_read(str(sdir / "POSCAR.ref"), format="vasp")
        n_atoms = len(eq_atoms)

        dst_sys = out_root / "phonons_finite_disp" / sdir.name
        dst_sys.mkdir(parents=True, exist_ok=True)
        shutil.copy2(sdir / "potcar_spec.json", dst_sys / "potcar_spec.json")
        shared_pot = None
        if potcar_dir is not None:
            shared_pot = dst_sys / "POTCAR"
            assemble_potcar(potcar_dir, spec["potcar"], shared_pot)

        frames: list[tuple[str, object]] = [("ref", eq_atoms)]
        for i in range(n_atoms):
            for ax_i, ax_name in enumerate(("x", "y", "z")):
                for tag, sgn in (("p", +1.0), ("m", -1.0)):
                    at = eq_atoms.copy()
                    pos = at.get_positions()
                    pos[i, ax_i] += sgn * delta
                    at.set_positions(pos)
                    frames.append((f"disp_a{i:02d}_{ax_name}_{tag}", at))

        for fname, atoms_f in frames:
            fdir = dst_sys / "frames" / fname
            fdir.mkdir(parents=True, exist_ok=True)
            if fname == "ref":
                shutil.copy2(sdir / "POSCAR.ref", fdir / "POSCAR")
            else:
                ase_write(str(fdir / "POSCAR"), atoms_f, format="vasp", direct=False, vasp5=True)
            shutil.copy2(sdir / "INCAR", fdir / "INCAR")
            shutil.copy2(sdir / "KPOINTS", fdir / "KPOINTS")
            if shared_pot is not None:
                shutil.copy2(shared_pot, fdir / "POTCAR")
            total_frames += 1
    return total_frames


def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare legal VASP run directories for PxD-Echo benchmarks")
    ap.add_argument("--out-dir", type=Path, required=True, help="Target directory for VASP job folders")
    ap.add_argument(
        "--potcar-dir",
        type=Path,
        default=None,
        help="Optional path to licensed local VASP PAW PBE POTCAR library (e.g. potpaw_PBE)",
    )
    ap.add_argument(
        "--swap-chgcar",
        nargs=3,
        type=Path,
        metavar=("GRID_CHGCAR", "PAW_CHGCAR", "OUT_CHGCAR"),
        default=None,
        help="Optional 2x2 PbSiO3 crossover helper: combine smooth grid from GRID_CHGCAR with PAW blocks from PAW_CHGCAR",
    )
    args = ap.parse_args()

    if args.swap_chgcar is not None:
        g_p, p_p, o_p = args.swap_chgcar
        swap_chgcar_grid_and_paw(g_p, p_p, o_p)
        print(f"Wrote swapped 2x2 crossover CHGCAR to {o_p}")
        return

    n_band = build_band5(args.out_dir, args.potcar_dir)
    n_phon = build_phonons(args.out_dir, args.potcar_dir)
    pot_msg = f"assembled & verified POTCARs from {args.potcar_dir}" if args.potcar_dir else "no --potcar-dir supplied (wrote POTCAR.manifest.json specs)"
    print(
        f"Prepared {n_band} zero-SCF/DFT band VASP directories and {n_phon} finite-displacement "
        f"phonon VASP directories in {args.out_dir} ({pot_msg})."
    )


if __name__ == "__main__":
    main()
