"""Download, Filter, Harmonize, and Precheck Open Public Pure-PBE Databases for PxD-Echo.

Executes three modular pure-PBE database ingestion stages:
  1. `--stage mp_chgcar`: Materials Project AWS OpenData (`2023-11-01`) pure-PBE valence CHGCAR + static DOS `N(E_F)`.
  2. `--stage phonondb`: NIMS MDR `phono3py_103compounds_fd_PBE` finite-displacement supercell datasets.
  3. `--stage alexandria_lowdim`: Alexandria 1D (`pbe_1d`) and 2D (`pbe_2d`) pure-PBE structures and forces.
"""

from __future__ import annotations

import argparse
import bz2
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import itertools
import json
import lzma
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.request
import xml.etree.ElementTree as ET

from ase import Atoms
from ase.data import atomic_numbers, chemical_symbols
from ase.io import write as ase_write
import numpy as np
from scipy.interpolate import CubicSpline

from pxd_epc.graph import minimum_image_displacement
from pxd_epc.trainer import load_samples_from_manifest, validate_samples_dataset
from pxd_epc.vasp_io import atomic_superposition, write_chgcar

# Materials Project MPRelaxSet / Alexandria PBE Hubbard +U rule:
# +U is enabled iff (O or F is present) AND any element in _MP_HUBBARD_METALS is present.
_MP_HUBBARD_ANIONS = frozenset({"O", "F"})
_MP_HUBBARD_METALS = frozenset({"V", "Cr", "Mn", "Fe", "Co", "Ni", "Mo", "W"})
_FORBIDDEN_ELEMENTS = frozenset(
    {
        "He",
        "Ne",
        "Ar",
        "Kr",
        "Xe",
        "Rn",
        "Tc",
        "Pm",
        "Po",
        "At",
        "Fr",
        "Ra",
        "Ac",
        "Pa",
        "U",
        "Np",
        "Pu",
    }
)

# Canonical strong-EPC / phonon-mediated superconductors, CDW/Kohn-anomaly metals,
# cage/clathrate/borocarbide superconductors, and A15/B1 compounds.
CANONICAL_SUPERCON_FORMULAS = frozenset(
    {
        "MgB2",
        "AlB2",
        "NbB2",
        "ZrB2",
        "TiB2",
        "TaB2",
        "HfB2",
        "ScB2",
        "YB2",
        "MoB2",
        "WB2",
        "LaB6",
        "YB6",
        "CaB6",
        "SrB6",
        "Nb3Sn",
        "V3Si",
        "Nb3Ge",
        "V3Ga",
        "Nb3Al",
        "Nb3Ga",
        "V3Sn",
        "Cr3Si",
        "Mo3Si",
        "Mo3Ge",
        "NbN",
        "VN",
        "TiN",
        "ZrN",
        "HfN",
        "TaN",
        "MoN",
        "NbC",
        "TaC",
        "TiC",
        "ZrC",
        "HfC",
        "MoC",
        "WC",
        "VC",
        "CaC6",
        "SrC6",
        "BaC6",
        "YbC6",
        "LiC6",
        "Y2C3",
        "La2C3",
        "SrB3C3",
        "LaB3C3",
        "CaB3C3",
        "BaB3C3",
        "YB3C3",
        "BaSi6",
        "Ba8Si46",
        "BaBiO3",
        "BaPbO3",
        "LuNi2B2C",
        "YNi2B2C",
        "ScNi2B2C",
        "MgCNi3",
        "ZrV2",
        "HfV2",
        "LaRu2",
        "CsV3Sb5",
        "KV3Sb5",
        "RbV3Sb5",
        "NbSe2",
        "TaS2",
        "TaSe2",
        "NbS2",
        "NbTe2",
        "TaTe2",
        "TiSe2",
        "TiS2",
        "ZrTe2",
        "PdTe2",
        "PtTe2",
        "IrTe2",
        "SnTe",
        "PbTe",
        "La3In",
        "Nb",
        "V",
        "Ta",
        "Pb",
        "Sn",
        "In",
        "Al",
        "Zn",
        "Ga",
        "La",
        "Re",
    }
)

LOWDIM_AND_HYDRIDE_FORMULAS = frozenset(
    {
        "BN",
        "C",
        "SiC",
        "AlN",
        "GaN",
        "InN",
        "BC3",
        "B4C",
        "MoS2",
        "WS2",
        "MoSe2",
        "WSe2",
        "MoTe2",
        "WTe2",
        "ZrS2",
        "ZrSe2",
        "HfS2",
        "HfSe2",
        "SnS2",
        "SnSe2",
        "Ca2N",
        "Sr2N",
        "Ba2N",
        "Y2C",
        "Sc2C",
        "Ca2C",
        "LiH",
        "NaH",
        "KH",
        "RbH",
        "CsH",
        "MgH2",
        "CaH2",
        "SrH2",
        "BaH2",
        "ScH2",
        "YH2",
        "YH3",
        "LaH2",
        "LaH3",
        "TiH2",
        "ZrH2",
        "HfH2",
        "VH2",
        "NbH",
        "NbH2",
        "PdH",
        "AlH3",
        "GaH3",
        "SiH4",
    }
)

NEGATIVE_CONTROL_FORMULAS = frozenset(
    {
        "Si",
        "Ge",
        "BP",
        "BAs",
        "BSb",
        "AlP",
        "AlAs",
        "AlSb",
        "GaP",
        "GaAs",
        "InP",
        "InAs",
        "MgO",
        "CaO",
        "SrO",
        "BaO",
        "Al2O3",
        "SiO2",
        "TiO2",
        "ZrO2",
        "HfO2",
        "NaCl",
        "KCl",
        "LiF",
        "NaF",
        "KF",
        "CaF2",
        "MgF2",
        "BaF2",
        "Cu",
        "Ag",
        "Au",
        "Pt",
        "Pd",
        "Rh",
        "Ir",
        "Ru",
        "Os",
        "Be",
        "Mg",
        "Ca",
        "Sr",
        "Ba",
        "Sc",
        "Y",
    }
)

LOWDIM_PRIORITY_ELEMENTS = frozenset(
    {
        "H",
        "Li",
        "Be",
        "B",
        "C",
        "N",
        "Mg",
        "Al",
        "Si",
        "P",
        "S",
        "Ca",
        "Sc",
        "Ti",
        "V",
        "Ga",
        "Ge",
        "As",
        "Se",
        "Sr",
        "Y",
        "Zr",
        "Nb",
        "Mo",
        "Pd",
        "In",
        "Sn",
        "Sb",
        "Te",
        "Cs",
        "Ba",
        "La",
        "Hf",
        "Ta",
        "W",
        "Pt",
        "Pb",
        "Bi",
    }
)


def uses_mp_hubbard_u(elements: list[str] | set[str]) -> bool:
    el_set = set(elements)
    return bool(el_set & _MP_HUBBARD_ANIONS) and bool(el_set & _MP_HUBBARD_METALS)


def reduced_formula_from_counts(counts: dict[str, float]) -> str:
    int_counts = {el: int(round(float(v))) for el, v in counts.items() if float(v) > 0}
    g = 0
    for c in int_counts.values():
        g = math.gcd(g, c)
    g = max(g, 1)
    parts = []
    for el in sorted(int_counts):
        c = int_counts[el] // g
        parts.append(f"{el}{c if c > 1 else ''}")
    return "".join(parts)


def reduced_formula_from_string(formula: str) -> str:
    tokens = re.findall(r"([A-Z][a-z]?)([0-9]*)", formula.strip())
    counts: dict[str, float] = defaultdict(float)
    for el, num in tokens:
        if el:
            counts[el] += float(int(num) if num else 1)
    if not counts:
        return formula.strip()
    return reduced_formula_from_counts(counts)


def deterministic_group_split(group_key: str) -> str:
    """Deterministic ~80/10/10 train/val/test split locked by group/chemsys key."""
    # Keep canonical MgB2 / BN / NbSe2 anchor chemistries in train so core physics is learned
    if group_key in {"B-Mg", "B-N", "Nb-Se", "C", "B-C-Sr", "B-C-La", "Nb-Sn", "Si-V"}:
        return "train"
    bucket = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) % 20
    if bucket in (0, 1):
        return "test"
    if bucket in (2, 3):
        return "val"
    return "train"


def _http_download(url: str, dest: Path, retries: int = 4, timeout: int = 45) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "PxD-EPC-Database-Builder/0.1"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
                while True:
                    chunk = resp.read(1 << 18)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dest)
            return dest
        except Exception as exc:
            last_err = exc
            time.sleep(1.2 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_err}")


def _http_get_bytes(url: str, retries: int = 4, timeout: int = 35) -> bytes:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(
                url, headers={"User-Agent": "PxD-EPC-Database-Builder/0.1"}
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to GET {url} after {retries} attempts: {last_err}")


def _min_mic_distance(atoms: Atoms) -> float:
    n = len(atoms)
    if n == 0:
        return 0.0
    pos = np.asarray(atoms.positions, dtype=np.float64)
    cell = np.asarray(atoms.cell.array, dtype=np.float64)
    lat_norms = [float(np.linalg.norm(v)) for v in cell if np.linalg.norm(v) > 1e-6]
    min_d = min(lat_norms) if lat_norms else 99.0
    if n <= 1:
        return min_d
    ii, jj = np.triu_indices(n, k=1)
    disp = minimum_image_displacement(pos[ii], pos[jj], cell)
    pair_min = float(np.min(np.linalg.norm(disp, axis=1)))
    return min(min_d, pair_min)


def _rel_or_abs(target: Path, base_dir: Path) -> str:
    try:
        return os.path.relpath(target.resolve(), base_dir.resolve()).replace("\\", "/")
    except ValueError:
        return str(target.resolve()).replace("\\", "/")


# ---------------------------------------------------------------------------
# Stage 1B: Materials Project Pure-PBE CHGCAR + Static DOS N(E_F) Dataset
# ---------------------------------------------------------------------------
def _list_mp_summary_keys() -> list[str]:
    ns = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
    keys: list[str] = []
    for ne in (1, 2, 3):
        url = (
            "https://materialsproject-build.s3.amazonaws.com/"
            f"?list-type=2&prefix=collections/2023-11-01/summary/nelements={ne}/"
        )
        tree = ET.fromstring(_http_get_bytes(url, timeout=30))
        for c in tree.findall("s3:Contents", ns):
            k = c.find("s3:Key", ns).text
            if k and k.endswith(".jsonl.gz"):
                keys.append(k)
    # Include quaternary tetragonal I4/mmm (spg 139) for LuNi2B2C / YNi2B2C borocarbide superconductors
    keys.append("collections/2023-11-01/summary/nelements=4/symmetry_number=139.jsonl.gz")
    return sorted(set(keys))


def _scan_one_mp_summary_shard(key: str, chg_set: set[str]) -> list[dict[str, Any]]:
    url = f"https://materialsproject-build.s3.amazonaws.com/{key}"
    raw = gzip.decompress(_http_get_bytes(url, retries=4, timeout=45)).decode("utf-8")
    kept: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if d.get("deprecated"):
            continue
        nsites = int(d.get("nsites") or 999)
        if nsites < 1 or nsites > 24:
            continue
        elems = [str(e) for e in (d.get("elements") or [])]
        if not elems or (set(elems) & _FORBIDDEN_ELEMENTS) or uses_mp_hubbard_u(elems):
            continue
        if bool(d.get("is_magnetic", True)):
            continue
        tot_mag = abs(float(d.get("total_magnetization") or 0.0))
        if tot_mag >= 0.02:
            continue
        ordering = str(d.get("ordering") or "NM")
        if ordering not in ("NM", "Unknown", "None", ""):
            continue

        task_ids = [str(t) for t in (d.get("task_ids") or [])]
        chg_hits = [t for t in task_ids if t in chg_set]
        if not chg_hits:
            continue
        chg_hit_set = set(chg_hits)

        dos_task_id = None
        dos_obj = d.get("dos") or {}
        if isinstance(dos_obj, dict):
            tot_dos = (dos_obj.get("total") or {}).get("1") or {}
            if isinstance(tot_dos, dict) and tot_dos.get("task_id"):
                dos_task_id = str(tot_dos["task_id"])

        chosen_task_id = None
        if dos_task_id and dos_task_id in chg_hit_set:
            chosen_task_id = dos_task_id
        if chosen_task_id is None:
            origin_map = {
                str(o.get("name")): str(o.get("task_id"))
                for o in (d.get("origins") or [])
                if isinstance(o, dict) and o.get("task_id")
            }
            for pref in ("electronic_structure", "structure", "energy"):
                cand_t = origin_map.get(pref)
                if cand_t in chg_hit_set:
                    chosen_task_id = cand_t
                    break
        if chosen_task_id is None:
            chosen_task_id = chg_hits[0]

        formula_pretty = str(d.get("formula_pretty") or "")
        kept.append(
            dict(
                material_id=str(d.get("material_id")),
                formula_pretty=formula_pretty,
                reduced_formula=reduced_formula_from_string(formula_pretty),
                chemsys=str(d.get("chemsys") or "-".join(sorted(elems))),
                elements=sorted(elems),
                nsites=nsites,
                energy_above_hull=float(
                    d.get("energy_above_hull") if d.get("energy_above_hull") is not None else 9.9
                ),
                band_gap=float(d.get("band_gap") or 0.0),
                is_metal=bool(d.get("is_metal", False)),
                spg_number=int((d.get("symmetry") or {}).get("number") or 0),
                chosen_task_id=chosen_task_id,
                dos_task_id=dos_task_id,
            )
        )
    return kept


def _build_sad_lookup(
    sad_table_path: Path, pp_json_path: Path
) -> tuple[dict[str, str], dict[str, list[tuple[str, float, CubicSpline]]]]:
    sad_raw = json.loads(sad_table_path.read_text(encoding="utf-8"))["entries"]
    pp_raw = json.loads(pp_json_path.read_text(encoding="utf-8"))

    default_pot: dict[str, str] = {}
    for el, info in pp_raw.items():
        p_str = str(info.get("path_pp", ""))
        parts = [p for p in p_str.replace("\\", "/").split("/") if p]
        if len(parts) >= 2:
            default_pot[el] = parts[-2]

    variants_by_el: dict[str, list[tuple[str, float, CubicSpline]]] = defaultdict(list)
    for pot_name, rec in sad_raw.items():
        base_el = pot_name.split("_")[0]
        m = re.match(r"^([A-Za-z]{1,2})", base_el)
        if not m:
            continue
        el = m.group(1)
        if el not in atomic_numbers:
            continue
        zval = float(rec["zval"])
        gmax = float(rec["gmax"])
        vals = np.asarray(rec["rho_g"], dtype=np.float64)
        if vals.size != 1000:
            continue
        sp = CubicSpline(
            np.arange(1001) * gmax / 1000.0,
            np.r_[vals, 0.0],
            bc_type=((1, 0.0), (1, 0.0)),
            extrapolate=False,
        )
        variants_by_el[el].append((pot_name, zval, sp))

    # Order each element's variants so pp.json default comes first, then plain symbol, then _pv/_sv/_d
    for el, vlist in variants_by_el.items():
        pref = default_pot.get(el, el)
        vlist.sort(key=lambda item: (0 if item[0] == pref else (1 if item[0] == el else 2), item[0]))
    return default_pot, variants_by_el


def _match_paw_splines_for_nelect(
    atoms: Atoms,
    target_nelect: float,
    variants_by_el: dict[str, list[tuple[str, float, CubicSpline]]],
    tol: float = 0.05,
) -> tuple[dict[int, CubicSpline], float, dict[str, str]] | None:
    counts = Counter(atoms.get_chemical_symbols())
    elems = sorted(counts)
    options_per_el = []
    for el in elems:
        vlist = variants_by_el.get(el)
        if not vlist:
            return None
        options_per_el.append(vlist)

    best_combo = None
    best_err = 1e9
    for combo in itertools.product(*options_per_el):
        ne = sum(item[1] * counts[el] for el, item in zip(elems, combo))
        err = abs(ne - target_nelect)
        if err < best_err:
            best_err = err
            best_combo = combo
            if err < 1e-3:
                break
    if best_combo is None or best_err > tol:
        return None

    splines: dict[int, CubicSpline] = {}
    chosen_pots: dict[str, str] = {}
    exact_nelect = 0.0
    for el, (pot_name, zval, sp) in zip(elems, best_combo):
        z = atomic_numbers[el]
        splines[z] = sp
        chosen_pots[el] = pot_name
        exact_nelect += zval * counts[el]
    return splines, float(exact_nelect), chosen_pots


def _atoms_from_pymatgen_dict(struct_dict: dict[str, Any]) -> Atoms:
    lat = np.asarray(struct_dict["lattice"]["matrix"], dtype=np.float64)
    rows = []
    for site in struct_dict["sites"]:
        el = str(site["species"][0]["element"])
        z = int(atomic_numbers[el])
        abc = [float(x) for x in site["abc"]]
        rows.append((z, abc))
    # Group contiguous species blocks so VASP5 CHGCAR headers stay compact and canonical
    rows.sort(key=lambda r: r[0])
    numbers = [r[0] for r in rows]
    scaled = np.asarray([r[1] for r in rows], dtype=np.float64)
    return Atoms(numbers=numbers, scaled_positions=scaled, cell=lat, pbc=True)


def _try_fetch_mp_dos_ef(task_id: str, expected_nelect: float, band_gap: float) -> float | None:
    url = f"https://materialsproject-parsed.s3.amazonaws.com/dos/{task_id}.json.gz"
    try:
        raw = _http_get_bytes(url, retries=2, timeout=25)
    except Exception:
        return None
    obj = json.loads(gzip.decompress(raw).decode("utf-8"))
    d = obj.get("data", obj)
    dens = d.get("densities") or {}
    if "1" not in dens or "-1" in dens:
        # Reject spin-polarized DOS to avoid any spin-channel ambiguity
        return None
    e = np.asarray(d.get("energies") or [], dtype=np.float64)
    dos_tot = np.asarray(dens["1"], dtype=np.float64)
    if e.ndim != 1 or e.size < 50 or dos_tot.shape != e.shape:
        return None
    ef = float(d["efermi"])
    if ef < float(e[0]) - 1e-3 or ef > float(e[-1]) + 1e-3:
        return None
    mask = e <= ef
    if int(np.sum(mask)) < 5:
        return None
    ne_int = float(np.trapezoid(dos_tot[mask], e[mask]))
    if abs(ne_int - expected_nelect) > max(1.75, 0.16 * expected_nelect):
        return None
    nef = float(np.interp(ef, e, dos_tot))
    if not math.isfinite(nef) or nef < 0.0:
        return None
    if band_gap > 0.30 and nef < 2e-2:
        nef = 0.0
    return round(nef, 6)


def _process_one_mp_candidate(
    cand: dict[str, Any],
    samples_dir: Path,
    variants_by_el: dict[str, list[tuple[str, float, CubicSpline]]],
) -> dict[str, Any]:
    mat_id = cand["material_id"]
    task_id = cand["chosen_task_id"]
    formula = cand["formula_pretty"]
    safe_tag = re.sub(r"[^A-Za-z0-9_-]+", "", f"{mat_id}_{formula}")
    s_dir = samples_dir / safe_tag
    chg_out = s_dir / "CHGCAR.gz"
    npz_out = s_dir / "deform.npz"
    meta_out = s_dir / "meta.json"

    if chg_out.is_file() and npz_out.is_file() and meta_out.is_file():
        return json.loads(meta_out.read_text(encoding="utf-8"))

    url = f"https://materialsproject-parsed.s3.amazonaws.com/chgcars/{task_id}.json.gz"
    raw_bytes = _http_get_bytes(url, retries=3, timeout=50)
    obj = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    data_root = obj["data"]
    struct_dict = data_root["poscar"]["structure"]
    atoms = _atoms_from_pymatgen_dict(struct_dict)
    if _min_mic_distance(atoms) < 0.72:
        return dict(status="skip_short_bond", material_id=mat_id)

    vol = abs(float(np.linalg.det(atoms.cell.array)))
    v_rho = np.asarray(data_root["data"]["total"]["data"], dtype=np.float64)
    if v_rho.ndim != 3 or v_rho.size == 0 or v_rho.size > 180**3 or not np.isfinite(v_rho).all():
        return dict(status="skip_bad_grid", material_id=mat_id)

    total_rho = (v_rho / vol).astype(np.float32)
    chg_nelect = vol * float(np.mean(total_rho, dtype=np.float64))
    matched = _match_paw_splines_for_nelect(atoms, chg_nelect, variants_by_el, tol=0.05)
    if matched is None:
        return dict(
            status="skip_zval_mismatch",
            material_id=mat_id,
            formula=formula,
            chg_nelect=round(chg_nelect, 4),
        )
    splines, exact_nelect, chosen_pots = matched
    sad_rho = atomic_superposition(
        atoms.cell.array,
        atoms.get_scaled_positions(wrap=True),
        np.asarray(atoms.numbers, dtype=int),
        total_rho.shape,
        splines,
    )
    deform_rho = (total_rho - sad_rho).astype(np.float32)

    dos_ef = None
    if cand.get("dos_task_id") == task_id:
        dos_ef = _try_fetch_mp_dos_ef(task_id, exact_nelect, float(cand.get("band_gap", 0.0)))

    s_dir.mkdir(parents=True, exist_ok=True)
    write_chgcar(
        chg_out,
        atoms,
        total_rho,
        comment=f"MP pure-PBE {mat_id} ({formula}) task={task_id}",
    )
    np.savez_compressed(
        npz_out,
        deformation_density=deform_rho,
        nelect=np.float64(exact_nelect),
    )

    meta = dict(
        status="ok",
        material_id=mat_id,
        task_id=task_id,
        formula=formula,
        reduced_formula=cand["reduced_formula"],
        chemsys=cand["chemsys"],
        category=cand["category"],
        nsites=len(atoms),
        grid_shape=list(total_rho.shape),
        nelect=exact_nelect,
        chg_nelect=round(chg_nelect, 6),
        dos_ef=dos_ef,
        chosen_pots=chosen_pots,
        chgcar_path=str(chg_out),
        deform_npz_path=str(npz_out),
    )
    meta_out.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def build_mp_chgcar_dataset(
    db_root: Path,
    pp_json_path: Path,
    high_epc_formulas: set[str],
    target_total: int = 220,
) -> dict[str, Any]:
    mp_dir = db_root / "02_mp_vasp_chgcars"
    samples_dir = mp_dir / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    chg_index_path = mp_dir / "mp_chgcars_index.txt"
    sad_table_path = mp_dir / "paw_pbe_sad_table.json"
    if not chg_index_path.is_file() or not sad_table_path.is_file():
        raise FileNotFoundError(
            f"Expected {chg_index_path} and {sad_table_path} to exist in {mp_dir}"
        )

    chg_set = set(chg_index_path.read_text(encoding="utf-8").split())
    _, variants_by_el = _build_sad_lookup(sad_table_path, pp_json_path)
    supported_els = set(variants_by_el)

    cand_cache = mp_dir / "mp_pure_pbe_candidates.jsonl"
    if not cand_cache.is_file() or cand_cache.stat().st_size == 0:
        keys = _list_mp_summary_keys()
        print(
            f"[Stage 1B] Streaming {len(keys)} MP 2023-11-01 summary shards to filter pure-PBE CHGCAR candidates...",
            flush=True,
        )
        all_cands: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=16) as pool:
            futs = {pool.submit(_scan_one_mp_summary_shard, k, chg_set): k for k in keys}
            done = 0
            for fut in as_completed(futs):
                all_cands.extend(fut.result())
                done += 1
                if done % 100 == 0 or done == len(keys):
                    print(
                        f"  scanned {done}/{len(keys)} shards -> {len(all_cands)} pure-PBE candidates",
                        flush=True,
                    )
        all_cands.sort(key=lambda c: (c["energy_above_hull"], c["nsites"], c["material_id"]))
        with cand_cache.open("w", encoding="utf-8") as fp:
            for c in all_cands:
                fp.write(json.dumps(c) + "\n")
    else:
        print(f"[Stage 1B] Loading cached MP pure-PBE candidates from {cand_cache}...", flush=True)
        all_cands = [
            json.loads(line)
            for line in cand_cache.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    # Filter to elements covered by paw_pbe_sad_table.json and energy_above_hull <= 0.16 eV/atom
    usable = [
        c
        for c in all_cands
        if set(c["elements"]).issubset(supported_els) and c["energy_above_hull"] <= 0.16
    ]
    # Prefer entries whose DOS task_id == chosen_task_id, then lowest energy_above_hull
    usable.sort(
        key=lambda c: (
            0 if c.get("dos_task_id") == c.get("chosen_task_id") else 1,
            round(c["energy_above_hull"], 3),
            c["nsites"],
            c["material_id"],
        )
    )

    selected: list[dict[str, Any]] = []
    seen_mat: set[str] = set()
    formula_quota: Counter[str] = Counter()

    def _add_bucket(
        category: str,
        pred,
        limit: int,
        max_per_formula: int = 3,
    ):
        added = 0
        for cap in range(1, max_per_formula + 1):
            for c in usable:
                if added >= limit:
                    return
                mid = c["material_id"]
                rf = c["reduced_formula"]
                if mid in seen_mat or formula_quota[rf] >= cap:
                    continue
                if not pred(c):
                    continue
                c_copy = dict(c, category=category)
                selected.append(c_copy)
                seen_mat.add(mid)
                formula_quota[rf] += 1
                added += 1

    canon_red = {reduced_formula_from_string(f) for f in CANONICAL_SUPERCON_FORMULAS}
    lowdim_red = {reduced_formula_from_string(f) for f in LOWDIM_AND_HYDRIDE_FORMULAS}
    neg_red = {reduced_formula_from_string(f) for f in NEGATIVE_CONTROL_FORMULAS}

    _add_bucket(
        "sc_canonical",
        lambda c: c["reduced_formula"] in canon_red or c["formula_pretty"] in CANONICAL_SUPERCON_FORMULAS,
        limit=int(round(target_total * 0.22)),
        max_per_formula=3,
    )
    _add_bucket(
        "sc_alexandria_epc",
        lambda c: c["reduced_formula"] in high_epc_formulas and c["is_metal"],
        limit=int(round(target_total * 0.28)),
        max_per_formula=3,
    )
    _add_bucket(
        "lowdim_hosts_hydrides",
        lambda c: (
            c["reduced_formula"] in lowdim_red
            or c["formula_pretty"] in LOWDIM_AND_HYDRIDE_FORMULAS
            or ("H" in c["elements"] and set(c["elements"]).issubset(LOWDIM_PRIORITY_ELEMENTS))
        ),
        limit=int(round(target_total * 0.18)),
        max_per_formula=3,
    )
    _add_bucket(
        "neg_control",
        lambda c: (
            c["reduced_formula"] in neg_red
            or c["formula_pretty"] in NEGATIVE_CONTROL_FORMULAS
            or (not c["is_metal"] and c["band_gap"] >= 0.4)
        ),
        limit=int(round(target_total * 0.16)),
        max_per_formula=2,
    )
    _add_bucket(
        "sc_metallic_epc_pool",
        lambda c: (
            c["is_metal"]
            and set(c["elements"]).issubset(LOWDIM_PRIORITY_ELEMENTS)
            and bool(
                set(c["elements"])
                & {"B", "C", "N", "H", "Si", "P", "S", "Se", "Te", "Nb", "V", "Ta", "Mo", "W", "Ti", "Zr", "La", "Y", "Ca", "Sr", "Ba", "Mg", "Pd", "Pt", "Sn", "Sb", "Bi"}
            )
        ),
        limit=max(50, target_total - len(selected)),
        max_per_formula=3,
    )

    print(
        f"[Stage 1B] Selected {len(selected)} MP pure-PBE crystals across buckets "
        f"{dict(Counter(c['category'] for c in selected))}. Downloading CHGCAR + DOS & computing PAW SAD...",
        flush=True,
    )

    results: list[dict[str, Any]] = []
    skip_reasons: Counter[str] = Counter()
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = {
            pool.submit(_process_one_mp_candidate, cand, samples_dir, variants_by_el): cand
            for cand in selected
        }
        done = 0
        for fut in as_completed(futs):
            done += 1
            try:
                res = fut.result()
            except Exception as exc:
                skip_reasons[f"error:{type(exc).__name__}"] += 1
                continue
            if res.get("status") == "ok":
                results.append(res)
            else:
                skip_reasons[str(res.get("status", "skip_unknown"))] += 1
            if done % 25 == 0 or done == len(selected):
                print(
                    f"  processed {done}/{len(selected)} MP CHGCARs (ok={len(results)}, skipped={sum(skip_reasons.values())})",
                    flush=True,
                )

    results.sort(key=lambda r: (r["category"], r["chemsys"], r["material_id"]))
    manifest_path = mp_dir / "manifest_mp_chgcar.json"
    manifest_entries: list[dict[str, Any]] = []
    for r in results:
        split = deterministic_group_split(r["chemsys"])
        entry: dict[str, Any] = dict(
            id=f"mpchg_{r['material_id']}_{r['reduced_formula']}",
            domain="mp_vasp_chgcar",
            sub_domain=r["category"],
            chemsys=r["chemsys"],
            chgcar=_rel_or_abs(Path(r["chgcar_path"]), mp_dir),
            deform_npz=_rel_or_abs(Path(r["deform_npz_path"]), mp_dir),
            nelect=float(r["nelect"]),
            include_energy=False,
            include_stress=False,
            split=split,
        )
        if r.get("dos_ef") is not None:
            entry["dos_ef"] = float(r["dos_ef"])
        manifest_entries.append(entry)

    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    loaded = load_samples_from_manifest(manifest_path)
    validate_samples_dataset(loaded)

    summary = dict(
        manifest_path=str(manifest_path),
        total_candidates_cached=len(all_cands),
        selected_attempted=len(selected),
        verified_ok=len(loaded),
        with_exact_dos_ef=sum(1 for s in loaded if s.dos_ef is not None),
        by_split=dict(Counter(e["split"] for e in manifest_entries)),
        by_category=dict(Counter(e["sub_domain"] for e in manifest_entries)),
        skip_reasons=dict(skip_reasons),
    )
    (mp_dir / "summary_mp_chgcar.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[Stage 1B] Verified {len(loaded)} MP CHGCAR samples -> {manifest_path}", flush=True)
    return summary


# ---------------------------------------------------------------------------
# Stage 2: NIMS phono3py_103compounds_fd_PBE Supercell Paired Delta_F Dataset
# ---------------------------------------------------------------------------
PREFERRED_PHONONDB_COMPOUNDS = [
    "wurtzite-BN",
    "zincblende-BN",
    "wurtzite-AlN",
    "wurtzite-GaN",
    "wurtzite-InN",
    "diamond-C",
    "diamond-Si",
    "diamond-Ge",
    "wurtzite-SiC",
    "zincblende-SiC",
    "zincblende-BP",
    "zincblende-BAs",
    "wurtzite-BP",
    "wurtzite-BAs",
    "zincblende-AlP",
    "zincblende-AlAs",
    "zincblende-GaP",
    "zincblende-GaAs",
    "zincblende-InP",
    "rocksalt-MgO",
    "rocksalt-CaO",
    "rocksalt-SrO",
    "rocksalt-BaO",
    "wurtzite-BeO",
    "wurtzite-ZnO",
    "wurtzite-ZnS",
    "zincblende-ZnSe",
    "wurtzite-CdS",
    "rocksalt-NaCl",
    "rocksalt-KCl",
    "rocksalt-LiF",
    "rocksalt-NaF",
]


def _parse_nims_pbe_readme(readme_text: str) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    for line in readme_text.splitlines():
        if not line.strip().startswith("|") or "---" in line or "Compound name" in line:
            continue
        cols = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cols) < 3:
            continue
        comp = cols[0]
        m = re.search(r"\((https://mdr\.nims\.go\.jp/filesets/[^)]+/download)\)", cols[2])
        if comp and m:
            items.append((comp, m.group(1)))
    return items


def _extract_vec3(line: str) -> list[float]:
    lb = line.index("[")
    rb = line.index("]", lb)
    return [float(x) for x in line[lb + 1 : rb].split(",")]


def _parse_phono3py_supercell_and_displacements(
    xz_path: Path, max_displaced: int = 10
) -> tuple[Atoms, list[tuple[str, Atoms, np.ndarray]]]:
    """Return the supercell (with a forces array if F(0) was measured) and displacements."""
    with lzma.open(xz_path, "rt", encoding="utf-8") as fp:
        lines = fp.read().splitlines()

    n_lines = len(lines)
    i = 0
    # Locate top-level `supercell:`
    while i < n_lines and lines[i] != "supercell:":
        i += 1
    if i >= n_lines:
        raise ValueError(f"Missing top-level 'supercell:' in {xz_path}")
    i += 1

    lattice: list[list[float]] = []
    symbols: list[str] = []
    frac_coords: list[list[float]] = []

    while i < n_lines:
        line = lines[i]
        if line and not line.startswith(" ") and not line.startswith("-"):
            break
        s = line.strip()
        if s == "lattice:":
            lattice = [_extract_vec3(lines[i + 1]), _extract_vec3(lines[i + 2]), _extract_vec3(lines[i + 3])]
            i += 4
            continue
        if s.startswith("- symbol:"):
            sym = s.split(":", 1)[1].split("#")[0].strip()
            coord_line = lines[i + 1].strip()
            if not coord_line.startswith("coordinates:"):
                raise ValueError(f"Expected coordinates after symbol in {xz_path} at line {i + 1}")
            symbols.append(sym)
            frac_coords.append(_extract_vec3(coord_line))
            i += 2
            continue
        i += 1

    if len(lattice) != 3 or not symbols:
        raise ValueError(f"Incomplete supercell block in {xz_path}")

    ref_atoms = Atoms(
        symbols=symbols,
        scaled_positions=np.asarray(frac_coords, dtype=np.float64),
        cell=np.asarray(lattice, dtype=np.float64),
        pbc=True,
    )
    natoms = len(ref_atoms)

    # Locate top-level `displacement_pairs:` (or fallback `phonon_displacements:` if equal atom count)
    disp_start = None
    for idx_l, l_val in enumerate(lines):
        if l_val == "displacement_pairs:":
            disp_start = idx_l + 1
            break
    if disp_start is None:
        raise ValueError(f"Missing 'displacement_pairs:' in {xz_path}")

    one_atom_frames: list[tuple[str, Atoms, np.ndarray]] = []
    two_atom_frames: list[tuple[str, Atoms, np.ndarray] | None] = []
    equilibrium_forces = None

    i = disp_start
    cur_a1: int | None = None
    cur_d1: np.ndarray | None = None

    while i < n_lines:
        line = lines[i]
        if line and not line.startswith(" ") and not line.startswith("-"):
            break
        # Top-level 1-atom displacement entry: `- atom:    1` (indent 0)
        if line.startswith("- atom:"):
            cur_a1 = int(line.split(":", 1)[1].strip()) - 1
            i += 1
            if "[" in lines[i]:
                cur_d1 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            else:
                i += 1
                cur_d1 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            i += 1
            disp_id = int(lines[i].split(":", 1)[1].strip())
            i += 1  # `  forces:`
            if lines[i].strip() != "forces:":
                raise ValueError(f"Expected 'forces:' at line {i} in {xz_path}, got {lines[i]!r}")
            i += 1
            f_rows = [_extract_vec3(lines[i + k]) for k in range(natoms)]
            i += natoms
            f_arr = np.asarray(f_rows, dtype=np.float32)
            if f_arr.shape == (natoms, 3) and np.isfinite(f_arr).all():
                if float(np.linalg.norm(f_arr.sum(axis=0))) < 0.08:
                    disp_atoms = ref_atoms.copy()
                    pos = np.asarray(disp_atoms.positions, dtype=np.float64)
                    pos[cur_a1] = pos[cur_a1] + cur_d1
                    disp_atoms.set_positions(pos)
                    one_atom_frames.append((f"d1_id{disp_id:03d}", disp_atoms, f_arr))
            continue

        # Nested 2-atom paired entry: `  - atom:    ...` (indent 2)
        if line.startswith("  - atom:") and cur_a1 is not None and cur_d1 is not None:
            a2 = int(line.split(":", 1)[1].strip()) - 1
            i += 1
            while i < n_lines and not lines[i].strip().startswith("displacement:"):
                i += 1
            if "[" in lines[i]:
                d2 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            else:
                i += 1
                d2 = np.asarray(_extract_vec3(lines[i]), dtype=np.float64)
            i += 1
            disp_id = int(lines[i].split(":", 1)[1].strip())
            i += 1
            cancels = a2 == cur_a1 and np.array_equal(d2, -cur_d1)
            if cancels and lines[i].strip() != "forces:":
                raise ValueError(f"Missing forces for cancellation {disp_id} in {xz_path}")
            if lines[i].strip() == "forces:":
                i += 1
                # Search the entire archive for F(0), independent of the displacement budget.
                if cancels:
                    f0 = np.asarray([_extract_vec3(lines[i + k]) for k in range(natoms)])
                    if f0.shape != (natoms, 3) or not np.isfinite(f0).all():
                        raise ValueError(f"Invalid equilibrium forces in {xz_path}")
                    if equilibrium_forces is not None and not np.array_equal(equilibrium_forces, f0):
                        raise ValueError(f"Conflicting equilibrium forces in {xz_path}")
                    equilibrium_forces = f0
                    # Preserve the existing sampling stride without emitting a zero-displacement pair.
                    if len(two_atom_frames) < max_displaced * 4:
                        two_atom_frames.append(None)
                elif len(two_atom_frames) < max_displaced * 4:
                    f_rows = [_extract_vec3(lines[i + k]) for k in range(natoms)]
                    f_arr = np.asarray(f_rows, dtype=np.float32)
                    if f_arr.shape == (natoms, 3) and np.isfinite(f_arr).all():
                        if float(np.linalg.norm(f_arr.sum(axis=0))) < 0.08:
                            disp_atoms = ref_atoms.copy()
                            pos = np.asarray(disp_atoms.positions, dtype=np.float64)
                            pos[cur_a1] = pos[cur_a1] + cur_d1
                            pos[a2] = pos[a2] + d2
                            disp_atoms.set_positions(pos)
                            two_atom_frames.append(
                                (f"d2_id{disp_id:04d}", disp_atoms, f_arr)
                            )
                i += natoms
                continue
        i += 1

    if equilibrium_forces is not None:
        ref_atoms.arrays["forces"] = equilibrium_forces
    chosen: list[tuple[str, Atoms, np.ndarray]] = list(one_atom_frames[: max(4, max_displaced // 2)])
    need = max_displaced - len(chosen)
    if need > 0 and two_atom_frames:
        stride = max(1, len(two_atom_frames) // need)
        chosen.extend([frame for frame in two_atom_frames[::stride] if frame is not None][:need])
    return ref_atoms, chosen[:max_displaced]


def build_nims_phonondb_pbe_dataset(
    db_root: Path, max_compounds: int = 30, displaced_per_compound: int = 10
) -> dict[str, Any]:
    ph_dir = db_root / "03_nims_phonondb_vasp"
    raw_dir = ph_dir / "raw"
    xyz_dir = ph_dir / "extxyz"
    raw_dir.mkdir(parents=True, exist_ok=True)
    xyz_dir.mkdir(parents=True, exist_ok=True)

    readme_url = (
        "https://raw.githubusercontent.com/atztogo/phonondb/main/"
        "mdr/phono3py_103compounds_fd_PBE/README.md"
    )
    readme_path = ph_dir / "phono3py_103compounds_fd_PBE_README.md"
    _http_download(readme_url, readme_path)
    all_compounds = _parse_nims_pbe_readme(readme_path.read_text(encoding="utf-8"))
    by_name = dict(all_compounds)

    chosen_list: list[tuple[str, str]] = []
    for name in PREFERRED_PHONONDB_COMPOUNDS:
        if name in by_name and len(chosen_list) < max_compounds:
            chosen_list.append((name, by_name[name]))
    for name, url in all_compounds:
        if len(chosen_list) >= max_compounds:
            break
        if name not in {n for n, _ in chosen_list}:
            # Exclude any compound that could trigger +U if any existed
            formula_part = name.split("-", 1)[-1]
            elems = re.findall(r"[A-Z][a-z]?", formula_part)
            if not uses_mp_hubbard_u(elems):
                chosen_list.append((name, url))

    print(
        f"[Stage 2] Downloading & extracting {len(chosen_list)} NIMS pure-PBE supercell phonon datasets...",
        flush=True,
    )
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [
            pool.submit(_http_download, url, raw_dir / f"{comp}_phono3py_params.yaml.xz", 4, 90)
            for comp, url in chosen_list
        ]
        for fut in as_completed(futs):
            fut.result()

    manifest_entries: list[dict[str, Any]] = []
    compound_stats: list[dict[str, Any]] = []
    for comp, _ in chosen_list:
        xz_path = raw_dir / f"{comp}_phono3py_params.yaml.xz"
        ref_atoms, disp_frames = _parse_phono3py_supercell_and_displacements(
            xz_path, max_displaced=displaced_per_compound
        )
        if _min_mic_distance(ref_atoms) < 0.75 or not disp_frames:
            continue
        chemsys = "-".join(sorted(set(ref_atoms.get_chemical_symbols())))
        split = deterministic_group_split(f"ph3_{comp}")

        frames_to_write: list[Atoms] = []
        eq_frame = ref_atoms.copy()
        if "forces" not in eq_frame.arrays:
            eq_frame.arrays["forces"] = np.zeros((len(eq_frame), 3), dtype=np.float64)
        eq_frame.info["config_type"] = "phono3py_pbe_eq"
        frames_to_write.append(eq_frame)

        for tag, d_atoms, f_arr in disp_frames:
            fr = d_atoms.copy()
            fr.arrays["forces"] = np.asarray(f_arr, dtype=np.float64)
            fr.info["config_type"] = tag
            frames_to_write.append(fr)

        xyz_path = xyz_dir / f"{comp}.extxyz"
        ase_write(str(xyz_path), frames_to_write, format="extxyz")
        rel_xyz = _rel_or_abs(xyz_path, ph_dir)

        ref_id = f"nims_pbe_{comp}_eq"
        manifest_entries.append(
            dict(
                id=ref_id,
                domain="nims_phonondb_pbe",
                sub_domain=comp,
                chemsys=chemsys,
                outcar=rel_xyz,
                frame="0",
                include_energy=False,
                include_stress=False,
                split=split,
            )
        )
        for f_idx, (tag, _, _) in enumerate(disp_frames, start=1):
            manifest_entries.append(
                dict(
                    id=f"nims_pbe_{comp}_{tag}",
                    domain="nims_phonondb_pbe",
                    sub_domain=comp,
                    chemsys=chemsys,
                    outcar=rel_xyz,
                    frame=str(f_idx),
                    ref_id=ref_id,
                    include_energy=False,
                    include_stress=False,
                    split=split,
                )
            )
        compound_stats.append(
            dict(
                compound=comp,
                chemsys=chemsys,
                split=split,
                natoms_supercell=len(ref_atoms),
                equilibrium_force_source="cancellation" if "forces" in ref_atoms.arrays else "zero_fallback",
                frames=1 + len(disp_frames),
            )
        )

    manifest_path = ph_dir / "manifest_phonondb_pbe.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    loaded = load_samples_from_manifest(manifest_path)
    validate_samples_dataset(loaded)

    summary = dict(
        manifest_path=str(manifest_path),
        compounds_ingested=len(compound_stats),
        verified_samples=len(loaded),
        paired_delta_f_samples=sum(1 for s in loaded if s.ref_id is not None),
        total_atoms=sum(len(s.atoms) for s in loaded),
        by_split=dict(Counter(e["split"] for e in manifest_entries)),
        compounds=compound_stats,
    )
    (ph_dir / "summary_phonondb_pbe.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[Stage 2] Verified {len(loaded)} NIMS pure-PBE supercell phonon frames "
        f"({summary['paired_delta_f_samples']} paired Delta_F frames) -> {manifest_path}",
        flush=True,
    )
    return summary


# ---------------------------------------------------------------------------
# Stage 3: Alexandria 1D & 2D Pure VASP PBE Low-Dimensional Force Dataset
# ---------------------------------------------------------------------------
def _extract_alexandria_entry(
    ent: dict[str, Any], dim_tag: str
) -> dict[str, Any] | None:
    d = ent.get("data") or {}
    nsites = int(d.get("nsites") or 0)
    if nsites < 1 or nsites > 48:
        return None
    elems = [str(e) for e in (d.get("elements") or [])]
    if not elems or (set(elems) & _FORBIDDEN_ELEMENTS) or uses_mp_hubbard_u(elems):
        return None
    if abs(float(d.get("total_mag") or 0.0)) >= 1e-3:
        return None
    ehull = float(d.get("e_above_hull") if d.get("e_above_hull") is not None else 9.9)
    if ehull > 0.30:
        return None

    struct = ent.get("structure") or {}
    sites = struct.get("sites") or []
    if len(sites) != nsites:
        return None

    lat = np.asarray(struct["lattice"]["matrix"], dtype=np.float64)
    numbers: list[int] = []
    scaled: list[list[float]] = []
    forces: list[list[float]] = []

    for s in sites:
        el = str(s["species"][0]["element"])
        if el not in atomic_numbers:
            return None
        props = s.get("properties") or {}
        if abs(float(props.get("magmom") or 0.0)) >= 1e-2:
            return None
        f_vec = props.get("forces")
        if not isinstance(f_vec, list) or len(f_vec) != 3:
            return None
        fv = [float(x) for x in f_vec]
        if not all(math.isfinite(x) for x in fv):
            return None
        numbers.append(int(atomic_numbers[el]))
        scaled.append([float(x) for x in s["abc"]])
        forces.append(fv)

    f_arr = np.asarray(forces, dtype=np.float64)
    max_f = float(np.max(np.linalg.norm(f_arr, axis=1)))
    if max_f > 20.0:
        return None
    # Check acoustic sum rule / absence of corrupted forces
    if float(np.linalg.norm(f_arr.sum(axis=0))) > max(0.15, 0.02 * nsites):
        return None

    atoms = Atoms(
        numbers=numbers,
        scaled_positions=np.asarray(scaled, dtype=np.float64),
        cell=lat,
        pbc=True,
    )
    if _min_mic_distance(atoms) < 0.72:
        return None

    atoms.arrays["forces"] = f_arr
    mat_id = str(d.get("mat_id") or ent.get("entry_id"))
    formula = str(d.get("formula") or atoms.get_chemical_formula())
    chemsys = "-".join(sorted(set(elems)))
    el_set = set(elems)

    # Categorize low-dimensional physics relevance
    if el_set.issubset({"B", "C", "N", "H", "Si"}):
        bucket = f"{dim_tag}_bcn_h_tube_sheet"
    elif bool(el_set & {"S", "Se", "Te"}) and bool(
        el_set & {"Mo", "W", "Nb", "Ta", "Ti", "Zr", "Hf", "V", "Pd", "Pt", "Sn"}
    ):
        bucket = f"{dim_tag}_tmd_chalcogenide"
    elif "H" in el_set or "B" in el_set or (
        float(d.get("dos_ef") or 0.0) > 0.25 and el_set.issubset(LOWDIM_PRIORITY_ELEMENTS)
    ):
        bucket = f"{dim_tag}_supercon_hydride_metal"
    else:
        bucket = f"{dim_tag}_neg_control"

    atoms.info["mat_id"] = mat_id
    atoms.info["bucket"] = bucket
    return dict(
        mat_id=mat_id,
        dim=dim_tag,
        formula=formula,
        reduced_formula=reduced_formula_from_string(formula),
        chemsys=chemsys,
        bucket=bucket,
        ehull=ehull,
        max_f=max_f,
        nsites=nsites,
        atoms=atoms,
    )


def build_alexandria_lowdim_pbe_dataset(
    db_root: Path, target_1d: int = 2500, target_2d: int = 9500
) -> dict[str, Any]:
    import shutil

    ax_dir = db_root / "04_alexandria_1d_2d_pbe"
    raw_dir = ax_dir / "raw"
    xyz_dir = ax_dir / "extxyz"
    raw_dir.mkdir(parents=True, exist_ok=True)
    xyz_dir.mkdir(parents=True, exist_ok=True)

    a1d_bz2 = raw_dir / "alexandria_1d_000.json.bz2"
    a2d_0_bz2 = raw_dir / "alexandria_2d_000.json.bz2"
    a2d_1_bz2 = raw_dir / "alexandria_2d_001.json.bz2"
    print("[Stage 3] Ensuring Alexandria 1D & 2D pure-PBE shards are downloaded...", flush=True)
    _http_download(
        "https://alexandria.icams.rub.de/data/pbe_1d/alexandria_1d_000.json.bz2",
        a1d_bz2,
        retries=4,
        timeout=90,
    )
    _http_download(
        "https://alexandria.icams.rub.de/data/pbe_2d/alexandria_2d_000.json.bz2",
        a2d_0_bz2,
        retries=4,
        timeout=120,
    )
    _http_download(
        "https://alexandria.icams.rub.de/data/pbe_2d/alexandria_2d_001.json.bz2",
        a2d_1_bz2,
        retries=4,
        timeout=120,
    )

    def _select_from_shards(
        bz2_paths: list[Path], dim_tag: str, target_n: int
    ) -> list[dict[str, Any]]:
        cands: list[dict[str, Any]] = []
        for bp in bz2_paths:
            with bz2.open(bp, "rt", encoding="utf-8") as fp:
                entries = json.load(fp).get("entries", [])
            for ent in entries:
                rec = _extract_alexandria_entry(ent, dim_tag=dim_tag)
                if rec is not None:
                    cands.append(rec)
        # Prefer entries with non-zero residual Hellmann-Feynman forces & low hull energy
        cands.sort(
            key=lambda r: (
                0 if 0.005 <= r["max_f"] <= 12.0 else 1,
                round(r["ehull"], 3),
                r["nsites"],
                r["mat_id"],
            )
        )
        quotas = {
            f"{dim_tag}_bcn_h_tube_sheet": int(round(target_n * 0.25)),
            f"{dim_tag}_tmd_chalcogenide": int(round(target_n * 0.28)),
            f"{dim_tag}_supercon_hydride_metal": int(round(target_n * 0.32)),
            f"{dim_tag}_neg_control": int(round(target_n * 0.15)),
        }
        picked: list[dict[str, Any]] = []
        seen_id: set[str] = set()
        chemsys_cnt: Counter[str] = Counter()
        for b_name, q in quotas.items():
            cnt = 0
            for max_per_cs in (3, 10, 35, 200):
                for r in cands:
                    if cnt >= q:
                        break
                    if r["bucket"] != b_name or r["mat_id"] in seen_id:
                        continue
                    if chemsys_cnt[r["chemsys"]] >= max_per_cs:
                        continue
                    picked.append(r)
                    seen_id.add(r["mat_id"])
                    chemsys_cnt[r["chemsys"]] += 1
                    cnt += 1
                if cnt >= q:
                    break
        # Top up from remaining pure-PBE candidates if any narrow bucket had fewer items
        for r in cands:
            if len(picked) >= target_n:
                break
            if r["mat_id"] not in seen_id:
                picked.append(r)
                seen_id.add(r["mat_id"])
        return picked

    picked_1d = _select_from_shards([a1d_bz2], "1d", target_1d)
    picked_2d = _select_from_shards([a2d_0_bz2, a2d_1_bz2], "2d", target_2d)
    all_picked = picked_1d + picked_2d

    # Clean old single-file directories if present and pack into 6 HPC-friendly `.extxyz` shards
    for legacy_sub in ("1d", "2d"):
        leg_p = xyz_dir / legacy_sub
        if leg_p.is_dir():
            shutil.rmtree(leg_p)

    grouped_frames: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in all_picked:
        split = deterministic_group_split(f"alex_{r['chemsys']}")
        r["split"] = split
        grouped_frames[(r["dim"], split)].append(r)

    manifest_entries: list[dict[str, Any]] = []
    for (dim_tag, split), recs in sorted(grouped_frames.items()):
        shard_file = xyz_dir / f"packed_{dim_tag}_{split}.extxyz"
        ase_write(str(shard_file), [rec["atoms"] for rec in recs], format="extxyz")
        rel_p = _rel_or_abs(shard_file, ax_dir)
        for f_idx, rec in enumerate(recs):
            manifest_entries.append(
                dict(
                    id=f"alex_{rec['dim']}_{rec['mat_id']}",
                    domain="alexandria_lowdim_pbe",
                    sub_domain=rec["bucket"],
                    chemsys=rec["chemsys"],
                    outcar=rel_p,
                    frame=str(f_idx),
                    include_energy=False,
                    include_stress=False,
                    split=split,
                )
            )

    manifest_path = ax_dir / "manifest_alexandria_lowdim.json"
    manifest_path.write_text(json.dumps(manifest_entries, indent=2), encoding="utf-8")
    loaded = load_samples_from_manifest(manifest_path)
    validate_samples_dataset(loaded)

    summary = dict(
        manifest_path=str(manifest_path),
        selected_1d=len(picked_1d),
        selected_2d=len(picked_2d),
        verified_samples=len(loaded),
        total_atoms=sum(len(s.atoms) for s in loaded),
        by_split=dict(Counter(e["split"] for e in manifest_entries)),
        by_bucket=dict(Counter(e["sub_domain"] for e in manifest_entries)),
    )
    (ax_dir / "summary_alexandria_lowdim.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(
        f"[Stage 3] Verified {len(loaded)} Alexandria 1D+2D pure-PBE samples -> {manifest_path}",
        flush=True,
    )
    return summary



def main(argv: list[str] | None = None):
    ap = argparse.ArgumentParser(
        description="Fetch, filter, convert, and precheck public pure-PBE computational databases for PxD-Echo"
    )
    ap.add_argument("--db-root", default="public_epc_databases", help="Target database directory")
    ap.add_argument("--pp-json", required=False, default="pp.json", help="Path to MP PAW PBE pp.json")
    ap.add_argument(
        "--stage",
        choices=["mp_chgcar", "phonondb", "alexandria_lowdim", "all"],
        required=True,
        help="Which public database stage to execute",
    )
    ap.add_argument("--mp-target", type=int, default=1600)
    ap.add_argument("--phonondb-compounds", type=int, default=103)
    ap.add_argument("--phonondb-displaced", type=int, default=84)
    ap.add_argument("--alex-1d-target", type=int, default=2500)
    ap.add_argument("--alex-2d-target", type=int, default=9500)
    args = ap.parse_args(argv)

    db_root = Path(args.db_root)
    db_root.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {}

    if args.stage in ("mp_chgcar", "all"):
        report["mp_vasp_chgcar"] = build_mp_chgcar_dataset(
            db_root=db_root,
            pp_json_path=Path(args.pp_json),
            high_epc_formulas=set(),
            target_total=args.mp_target,
        )

    if args.stage in ("phonondb", "all"):
        report["nims_phonondb_pbe"] = build_nims_phonondb_pbe_dataset(
            db_root=db_root,
            max_compounds=args.phonondb_compounds,
            displaced_per_compound=args.phonondb_displaced,
        )

    if args.stage in ("alexandria_lowdim", "all"):
        report["alexandria_lowdim_pbe"] = build_alexandria_lowdim_pbe_dataset(
            db_root=db_root,
            target_1d=args.alex_1d_target,
            target_2d=args.alex_2d_target,
        )

    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
