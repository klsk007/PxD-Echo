"""Verify NIMS wurtzite reference forces. Use --apply to replace synthetic zeros."""

from __future__ import annotations

import argparse
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

from ase.io import read
import numpy as np

from fetch_public_epc_databases import _parse_phono3py_supercell_and_displacements


def _repair_bytes(path: Path, original: bytes) -> bytes:
    """Check the raw reference and return a copy with only frame-0 force columns changed."""
    archive = path.parent.parent / "raw" / f"{path.stem}_phono3py_params.yaml.xz"
    ref, displaced = _parse_phono3py_supercell_and_displacements(
        archive, max_displaced=1
    )
    if "forces" not in ref.arrays:
        raise ValueError(f"No measured equilibrium forces in {archive}")
    measured = ref.arrays["forces"]
    lines = original.splitlines(keepends=True)
    # Only the schema written by build_nims_phonondb_pbe_dataset is safe to patch.
    if b"Properties=species:S:1:pos:R:3:forces:R:3" not in lines[1].split():
        raise ValueError(f"Unexpected extxyz columns in {path}")
    frames = read(StringIO(original.decode()), format="extxyz", index=":2")
    eq = frames[0]
    if (
        eq.info.get("config_type") != "phono3py_pbe_eq"
        or not np.array_equal(eq.numbers, ref.numbers)
        or not np.array_equal(eq.pbc, ref.pbc)
        or not np.allclose(eq.cell, ref.cell, rtol=0, atol=1e-8)
        or not np.allclose(eq.positions, ref.positions, rtol=0, atol=1e-8)
    ):
        raise ValueError(
            f"Reference cell, geometry or site ordering mismatch in {path}"
        )
    current = eq.get_forces()
    if np.array_equal(current, measured):
        return original
    if np.any(current != 0):
        raise ValueError(f"Refusing to overwrite nonzero reference forces in {path}")
    # Check that the first displacement still has raw (not residual-corrected) labels.
    if len(frames) > 1:
        tag, atoms, forces = displaced[0]
        first = frames[1]
        if (
            first.info.get("config_type") != tag
            or not np.array_equal(first.numbers, atoms.numbers)
            or not np.allclose(first.positions, atoms.positions, rtol=0, atol=1e-8)
            or not np.allclose(first.get_forces(), forces, rtol=0, atol=1e-8)
        ):
            raise ValueError(
                f"First displaced frame does not match raw DFT data in {path}"
            )

    for i, force in enumerate(measured, start=2):
        row = lines[i].rstrip(b"\r\n")
        prefix = row.rsplit(None, 3)[0]
        new_values = "".join(f" {float(x)!r:>16}" for x in force).encode()
        lines[i] = prefix + new_values + lines[i][len(row) :]
    header = b"".join(lines[: len(ref) + 2])
    repaired = read(StringIO(header.decode()), format="extxyz", index=0)
    if not np.array_equal(repaired.get_forces(), measured):
        raise ValueError(f"Equilibrium force round trip failed for {path}")
    return b"".join(lines)


def _atomic_replace(path: Path, original: bytes, updated: bytes) -> None:
    tmp = NamedTemporaryFile(dir=path.parent, delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            tmp.write(updated)
        if path.is_symlink() or path.read_bytes() != original:
            raise ValueError(
                f"File changed during verification, refusing to update {path}"
            )
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db-root",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "public_epc_databases",
        help="Public database root containing 03_nims_phonondb_vasp",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--dry-run", action="store_true", help="Verify and report only (default)"
    )
    mode.add_argument(
        "--apply", action="store_true", help="Atomically replace each verified file"
    )
    args = parser.parse_args(argv)
    xyz_dir = args.db_root / "03_nims_phonondb_vasp" / "extxyz"
    paths = sorted(xyz_dir.glob("wurtzite-*.extxyz"))
    if not paths:
        parser.error(f"No wurtzite extxyz files found in {xyz_dir}")

    # Check every input before applying any changes.
    pending = []
    for path in paths:
        if path.is_symlink():
            parser.error(f"Refusing to modify a symlink at {path}")
        original = path.read_bytes()
        updated = _repair_bytes(path, original)
        if updated != original:
            pending.append((path, original, updated))
            print(f"{path.name} needs measured F(0)")
    if args.apply:
        for path, original, updated in pending:
            _atomic_replace(path, original, updated)
    action = "updated" if args.apply else "would update (dry run)"
    print(f"Verified {len(paths)} files, {action} {len(pending)}")


if __name__ == "__main__":
    main()
