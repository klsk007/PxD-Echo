"""Recompute and verify all Extended Data Tables (1-3), GPU scaling metrics, and zero-leakage audits.

Reads the archived benchmark outputs in `benchmarks/` and `paper_reproduction/data/`, prints all
manuscript tables to stdout, writes a clean Markdown report to `paper_reproduction/reproduced_tables.md`,
and asserts numerical agreement with the published values.

Usage:
    python paper_reproduction/reproduce_all_tables.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import numpy as np

REPRO_ROOT = Path(__file__).resolve().parent
REPO_ROOT = REPRO_ROOT.parent
DATA = REPRO_ROOT / "data"
BENCH = REPO_ROOT / "benchmarks"
CKPTS = REPO_ROOT / "checkpoints" / "release_ep18"

EV_A3_TO_GPA = 160.21766

EXPECTED_CKPT_SHA256 = {
    "PxD-Echo-0.pt": "2a00f7deae69142afb58e8e8d4fe756abef5c8df8c228f7c9771b515db9131bf",
    "PxD-Echo-Uni-StageA.pt": "e4576f31b7b46bf52873f84dafb0443fe59aac711bcd31f945535728b9377601",
    "PxD-Echo-Uni-StageB.pt": "851f7a0d51d8bfae0c36db15a2351248c41c6768c989a5818b75f3fa19a853cb",
}


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def assert_close(actual: float, expected: float, tol: float, label: str) -> None:
    if abs(actual - expected) > tol:
        raise AssertionError(f"{label}: actual={actual} vs expected={expected} (tol={tol})")


def main() -> None:
    lines: list[str] = []

    def out(text: str = "") -> None:
        print(text)
        lines.append(text)

    out("# PxD-Echo Manuscript Table & Benchmark Verification Report")
    out()

    # --- 0. Checkpoint SHA-256 verification ---
    out("## 0. Released Checkpoint SHA-256 Integrity")
    out()
    out("| Checkpoint | Size (MB) | SHA-256 | Status |")
    out("|---|---:|---|---|")
    for name, exp_sha in EXPECTED_CKPT_SHA256.items():
        p = CKPTS / name
        if not p.is_file():
            raise FileNotFoundError(f"Missing checkpoint: {p}")
        act_sha = sha256_file(p)
        if act_sha != exp_sha:
            raise AssertionError(f"SHA-256 mismatch on {name}: {act_sha} != {exp_sha}")
        mb = p.stat().st_size / (1024 * 1024)
        out(f"| `{name}` | {mb:.2f} | `{act_sha}` | PASS |")
    out()

    # --- 1. Extended Data Table 1: Megabar Hydride 4-Arm Ablation & VJP ---
    arm0 = load_json(BENCH / "hydride_117_ablation" / "res_arm0_zero_shot.json")
    arm1 = load_json(BENCH / "hydride_117_ablation" / "res_arm1.json")
    arm2 = load_json(BENCH / "hydride_117_ablation" / "res_arm2.json")
    arm3 = load_json(BENCH / "hydride_117_ablation" / "res_arm3.json")
    traj = load_json(DATA / "hydride_epoch_trajectories.json")

    a1_ep8_f = traj["arm1_open_loop"]["epochs"][-1]["force_mae_meV_A"]
    a1_ep8_r = traj["arm1_open_loop"]["epochs"][-1]["E_rho_pct"]
    a2_ep8_f = traj["arm2_force_only"]["epochs"][-1]["force_mae_meV_A"]
    a2_ep8_r = traj["arm2_force_only"]["epochs"][-1]["E_rho_pct"]

    assert_close(arm0["force_mae_meV_A"], 35.32, 0.01, "Zero-shot force MAE")
    assert_close(a2_ep8_f, 19.24, 0.01, "Arm2 ep8 force MAE")
    assert_close(a2_ep8_r, 3.883, 0.002, "Arm2 ep8 E_rho")
    assert_close(arm3["force_mae_meV_A"], 19.82, 0.01, "PxD-Echo force MAE")
    assert_close(arm3["E_rho_pct"], 0.952, 0.002, "PxD-Echo E_rho")
    assert_close(arm3["stress_mae_GPa"], 0.408, 0.002, "PxD-Echo stress MAE")
    assert_close(arm3["E_delta_rel_pct"], 22.17, 0.02, "PxD-Echo E_delta_rel")

    out("## 1. Extended Data Table 1 — 117 Compressed Hydride Ablation & Force Attribution")
    out()
    out("| Validation observable | Zero-shot | Open-loop (F only, ep.2 [ep.8]) | Closed-loop (F only, ep.1 [ep.8]) | PxD-Echo (F + rho, ep.8) |")
    out("|---|---:|---:|---:|---:|")
    out(f"| Force (meV A^-1) | {arm0['force_mae_meV_A']:.2f} | {arm1['force_mae_meV_A']:.2f} ({a1_ep8_f:.2f}) | {arm2['force_mae_meV_A']:.2f} ({a2_ep8_f:.2f}) | {arm3['force_mae_meV_A']:.2f} |")
    out(f"| Force difference dF (meV A^-1) | {arm0['delta_force_mae_meV_A']:.2f} | {arm1['delta_force_mae_meV_A']:.2f} | {arm2['delta_force_mae_meV_A']:.2f} | {arm3['delta_force_mae_meV_A']:.2f} |")
    out(f"| Virial stress (GPa) | {arm0['stress_mae_GPa']:.3f} | {arm1['stress_mae_GPa']:.3f} | {arm2['stress_mae_GPa']:.3f} | {arm3['stress_mae_GPa']:.3f} |")
    out(f"| Energy (meV atom^-1) | {arm0['energy_mae_meV_atom']:.2f} | {arm1['energy_mae_meV_atom']:.2f} | {arm2['energy_mae_meV_atom']:.2f} | {arm3['energy_mae_meV_atom']:.2f} |")
    out(f"| N(E_F) (states eV^-1 atom^-1) | {arm0['dos_ef_mae_per_atom']:.4f} | {arm1['dos_ef_mae_per_atom']:.4f} | {arm2['dos_ef_mae_per_atom']:.4f} | {arm3['dos_ef_mae_per_atom']:.4f} |")
    out(f"| E_rho (%), all 18 | {arm0['E_rho_pct']:.3f} | {arm1['E_rho_pct']:.3f} ({a1_ep8_r:.3f}) | {arm2['E_rho_pct']:.3f} ({a2_ep8_r:.3f}) | {arm3['E_rho_pct']:.3f} |")
    for comp in ("CaH6", "LaH10", "H3S"):
        out(f"|   {comp} E_rho (%) | {arm0['by_system'][comp]['E_rho_pct']:.3f} | {arm1['by_system'][comp]['E_rho_pct']:.3f} | {arm2['by_system'][comp]['E_rho_pct']:.3f} | {arm3['by_system'][comp]['E_rho_pct']:.3f} |")
    out(f"| E_delta,Ne (%), all 18 | {arm0['E_delta_Ne_pct']:.3f} | {arm1['E_delta_Ne_pct']:.3f} | {arm2['E_delta_Ne_pct']:.3f} | {arm3['E_delta_Ne_pct']:.3f} |")
    out(f"| E_delta,rel (%), all 18 | {arm0['E_delta_rel_pct']:.2f} | {arm1['E_delta_rel_pct']:.2f} | {arm2['E_delta_rel_pct']:.2f} | {arm3['E_delta_rel_pct']:.2f} |")
    for comp in ("CaH6", "LaH10", "H3S"):
        out(f"|   {comp} E_delta,rel (%) | {arm0['by_system'][comp]['E_delta_rel_pct']:.2f} | {arm1['by_system'][comp]['E_delta_rel_pct']:.2f} | {arm2['by_system'][comp]['E_delta_rel_pct']:.2f} | {arm3['by_system'][comp]['E_delta_rel_pct']:.2f} |")
    out()
    out("**Exact VJP Force Attribution (`F_coeff / F_dir` rms in meV A^-1):**")
    for row in arm3["optical_mode_decomposition"]:
        fc = 1000.0 * row["density_feedback_f_rms_eV_A"]
        fd = 1000.0 * row["epc_direct_f_rms_eV_A"]
        out(f"- `{row['id']}`: {fc:.2f} / {fd:.2f} meV A^-1 ({fc / fd:.1f}x)")
    out()

    # --- 2. Extended Data Table 2: MultiSC, Optical Phonons, Zero-SCF Bands, & Dielectric Audit ---
    st1 = load_json(DATA / "stage1_epc_results.json")
    up = load_json(DATA / "upstream_split_audit.json")
    ph = load_json(DATA / "ep18_phonons.json")
    bands = load_json(DATA / "ep18_band5_results.json")
    cross = load_json(DATA / "pbsio3_crossover.json")
    diel_aud = load_json(DATA / "dielectric_and_nims_audit.json")
    scaling = load_json(DATA / "compute_scaling.json")

    vm = st1["final_val_metrics"]
    tm = st1["final_blind_test_metrics"]
    assert_close(tm["test_force_mae"] * 1000.0, 10.23, 0.01, "MultiSC blind-test force MAE")
    assert_close(tm["test_energy_mae_per_atom"] * 1000.0, 4.45, 0.01, "MultiSC blind-test energy MAE")
    assert_close(tm["test_stress_mae"] * EV_A3_TO_GPA, 0.424, 0.002, "MultiSC blind-test stress MAE")
    assert_close(tm["test_density_pct"], 1.137, 0.002, "MultiSC blind-test E_rho")

    out("## 2. Extended Data Table 2 — MultiSC, Optical Phonons, Zero-SCF Bands & Polar Audit")
    out()
    ms_splits = up["multisc_internal_split_integrity"]["manuscript_full_corpus_22666_splits"]
    out(f"- **MultiSC zero-leakage splits**: Train={ms_splits['train']:,}, Val={ms_splits['val']:,}, "
        f"Blind test={ms_splits['test']:,} (Total={st1['total_samples']:,} structures, "
        f"{ms_splits['total_atoms']:,} atoms; group overlap={up['multisc_internal_split_integrity']['train_val_vs_test_structure_group_overlap']})")
    out(f"- **Validation MAEs**: Energy={vm['val_energy_mae_per_atom']*1000:.2f} meV atom^-1, "
        f"Force={vm['val_force_mae']*1000:.2f} meV A^-1, Stress={vm['val_stress_mae']*EV_A3_TO_GPA:.3f} GPa, "
        f"E_rho={vm['val_density_pct']:.3f}%, DOS={vm['val_dos_mae_per_atom']:.3f} states eV^-1 atom^-1")
    out(f"- **Blind-test MAEs**: Energy={tm['test_energy_mae_per_atom']*1000:.2f} meV atom^-1, "
        f"Force={tm['test_force_mae']*1000:.2f} meV A^-1, Stress={tm['test_stress_mae']*EV_A3_TO_GPA:.3f} GPa, "
        f"E_rho={tm['test_density_pct']:.3f}% (dense grid: "
        f"{up['multisc_blind_test_density_stratification']['all_blind_test_density_188']['full_grid_mean_pct']:.3f}%; "
        f"strictly EdenGNN-unseen n=104: "
        f"{up['multisc_blind_test_density_stratification']['strictly_edengnn_unseen_all_104']['full_grid_mean_pct']:.3f}%), "
        f"DOS={tm['test_dos_mae_per_atom']:.3f} states eV^-1 atom^-1")
    out()

    out("| Phonon cell & model | Frames | Modes | Imaginary | hw MAE / RMSE (meV) | Force MAE | dF MAE | E_screen (meV) | Pressure DFT / Pred (GPa) |")
    out("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for key, label in (("H3S_175GPa_conv8", "H3S (175 GPa)"), ("MgB2_2x2x1_sc12", "MgB2 (2x2x1)")):
        r = ph[key]
        out(f"| {label}, EquiformerV3 | {r['n_frames']} | {r['n_optical_modes']} | {r['n_imaginary_base']} | "
            f"{r['omega_base_mae_meV']:.4f} / {r['omega_base_rmse_meV']:.4f} | {r['force_base_mae_meV_A']:.4f} | "
            f"{r['two_frame_df_base_mae_meV_A']:.4f} | 0.0000 | {r['pressure_dft_GPa']:.3f} / {r['pressure_base_GPa']:.3f} |")
        out(f"| {label}, PxD-Echo-0 | {r['n_frames']} | {r['n_optical_modes']} | {r['n_imaginary_ml']} | "
            f"{r['omega_mae_meV']:.4f} / {r['omega_rmse_meV']:.4f} | {r['force_mae_meV_A']:.4f} | "
            f"{r['two_frame_df_mae_meV_A']:.4f} | {r['e_screen_meV']:.4f} | {r['pressure_dft_GPa']:.3f} / {r['pressure_ml_GPa']:.3f} |")
    out()

    val_windows = {
        "mp-1009831": ("TaN", "Rattle", (-6.0, 4.0)),
        "mp-1018063": ("ErH3", "-5.9%", (-6.0, 4.0)),
        "mp-1080111": ("MoB3", "Rattle", (-6.0, 4.0)),
        "mp-978489": ("PbSiO3", "Rattle", (-5.0, 5.0)),
        "mp-10733": ("Sm2O3", "-5.2%", (-4.5, 6.5)),
    }
    out("| Deformed crystal | ID | Deform | e_rho (%) | Window (eV) | Valence MAE (meV) | Near-E_F MAE (meV) | Gap DFT / Echo (eV) | NSCF time (s) |")
    out("|---|---|---|---:|---|---:|---:|---|---:|")
    val_maes, ef_maes = [], []
    by_id = {b["material_id"]: b for b in bands}
    for mid, (name, deform, (wlo, whi)) in val_windows.items():
        b = by_id[mid]
        dft = np.asarray(b["e_dft_rel"], dtype=float)
        raw = np.asarray(b["e_echo_raw_rel"], dtype=float)
        m_val = (wlo <= dft) & (dft <= whi)
        v_mae = float(1000.0 * np.abs((raw - dft)[m_val] - (raw - dft)[m_val].mean()).mean())
        m_ef = (-2.0 <= dft) & (dft <= 2.0)
        e_mae = float(1000.0 * np.abs((raw - dft)[m_ef] - (raw - dft)[m_ef].mean()).mean())
        val_maes.append(v_mae)
        ef_maes.append(e_mae)
        out(f"| {name} | `{mid}` | {deform} | {b['e_rho_pct']:.3f} | [{wlo:g}, {whi:g}] | "
            f"{v_mae:.1f} | {e_mae:.1f} | {b['gap_dft_eV']:.2f} / {b['gap_echo_eV']:.2f} | {b['nscf_time_s']:.1f} |")
    assert_close(float(np.mean(val_maes)), 39.8, 0.1, "5-crystal mean valence band MAE")
    assert_close(float(np.mean(ef_maes)), 33.9, 0.1, "5-crystal mean near-EF band MAE")
    out(f"- **5-crystal mean valence MAE**: {np.mean(val_maes):.1f} meV | **Near-E_F mean / median**: "
        f"{np.mean(ef_maes):.1f} / {np.median(ef_maes):.1f} meV")
    out(f"- **PbSiO3 2x2 crossover gap shifts**: grid-only = +{cross['pred_grid_dft_paw']['gap_err_meV']:.1f} meV, "
        f"PAW-only = {cross['dft_grid_pred_paw']['gap_err_meV']:.1f} meV, "
        f"sum = +{cross['pred_grid_dft_paw']['gap_err_meV'] + cross['dft_grid_pred_paw']['gap_err_meV']:.1f} meV "
        f"vs joint = +{cross['pred_grid_pred_paw']['gap_err_meV']:.1f} meV")
    out(f"- **NIMS 103-crystal operator audit**: {diel_aud['nims_dynamically_stable']}/{diel_aud['nims_total_checked']} stable, "
        f"max directional LST residual = {diel_aud['nims_max_lst_abs_err']:.3e}, "
        f"max modal-Cholesky discrepancy = {diel_aud['nims_max_modal_vs_cholesky_err']:.3e}")
    mgo_128 = [e for e in scaling["entries"] if e["system"] == "MgO_ambient" and e["n_atoms"] == 128][0]
    assert_close(mgo_128["overhead_ratio_ef"], 2.25, 0.01, "MgO N=128 wall-time overhead ratio")
    assert_close(mgo_128["vram_ratio_ef"], 2.07, 0.01, "MgO N=128 VRAM ratio")
    out(f"- **NVIDIA L40 GPU scaling (MgO N=128)**: PxD-Echo-0 E+F = {mgo_128['echo_ef_ms']:.1f} ms vs "
        f"EquiformerV3 = {mgo_128['eqv3_ef_ms']:.1f} ms ({mgo_128['overhead_ratio_ef']:.2f}x wall time, "
        f"{mgo_128['echo_ef_vram_mb']/1000.0:.1f} vs {mgo_128['eqv3_ef_vram_mb']/1000.0:.1f} GB = "
        f"{mgo_128['vram_ratio_ef']:.2f}x VRAM; fwd-only = {mgo_128['echo_fwd_ms_per_atom']:.2f} ms atom^-1)")
    out()

    # --- 3. Extended Data Table 3: Stage A & Stage B Polar Dielectric Benchmarks ---
    dt = load_json(DATA / "dielectric_trained_results.json")
    out("## 3. Extended Data Table 3 — PxD-Echo-Uni Stage A & Stage B Polar Benchmarks")
    out()
    out("| Stage A split / variant | Loss | Z* MAE (e) | 0e (e) | 1e (e) | 2e (e) | Raw ASR (e) | eps_inf MAE | n MAE |")
    out("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for label, key in (("Val: Geometry", "geometry_val"), ("Val: On-site", "onsite_tp_val"),
                       ("Val: Bond flux", "bond_tp_val"), ("Test: Bond flux (all groups)", "bond_tp_test")):
        s = dt["stageA"][key]["summary"]["all"]
        out(f"| {label} | {s['loss']['value']:.4f} | {s['born_mae']['value']:.4f} | {s['born_0e_mae']['value']:.4f} | "
            f"{s['born_1e_mae']['value']:.4f} | {s['born_2e_mae']['value']:.4f} | {s['asr_raw']['value']:.4f} | "
            f"{s['eps_inf_mae']['value']:.4f} | {s['n_mae']['value']:.4f} |")
    q = dt["stageA"]["bond_tp_test"]["quantiles"]
    assert_close(dt["stageA"]["bond_tp_test"]["summary"]["all"]["born_mae"]["value"], 0.1028, 0.0002, "Stage A test Z* MAE")
    assert_close(q["born_mae"]["median"], 0.0746, 0.0002, "Stage A test Z* median")
    assert_close(q["n_mae"]["median"], 0.0351, 0.0002, "Stage A test refractive index median")
    out(f"| Test: Crystal median (n=545) | — | {q['born_mae']['median']:.4f} | {q['born_0e_mae']['median']:.4f} | "
        f"{q['born_1e_mae']['median']:.4f} | {q['born_2e_mae']['median']:.4f} | {q['asr_raw']['median']:.4f} | "
        f"{q['eps_inf_mae']['median']:.4f} | {q['n_mae']['median']:.4f} |")
    out()

    ind_val = dt["stageB"]["independent_val"]["aggregate"]
    ind_tst = dt["stageB"]["independent_test"]["aggregate"]
    ret_val = dt["stageB"]["retained_val"]["aggregate"]
    ret_tst = dt["stageB"]["retained_test"]["aggregate"]
    assert_close(ind_val["force_rmse_pred_meV_A"], 2.59, 0.01, "Stage B val RMSE")
    assert_close(ind_tst["force_rmse_pred_meV_A"], 4.72, 0.01, "Stage B test RMSE")
    assert_close(ret_tst["force_rmse_pred_meV_A"], 158.01, 0.02, "Stage B retained test RMSE")

    out(f"- **Stage B supercell force RMSE (300-512 atoms)**:")
    out(f"  - Validation (n=6): Independent ML = {ind_val['force_rmse_pred_meV_A']:.2f} meV A^-1 "
        f"(DFT tensors: {ind_val['force_rmse_ref_meV_A']:.2f}) vs Retained metallic (chi_ret=1) = "
        f"{ret_val['force_rmse_pred_meV_A']:.2f} meV A^-1 ({ret_val['force_rmse_pred_meV_A']/ind_val['force_rmse_pred_meV_A']:.0f}x)")
    out(f"  - Blind test (n=4): Independent ML = {ind_tst['force_rmse_pred_meV_A']:.2f} meV A^-1 "
        f"(DFT tensors: {ind_tst['force_rmse_ref_meV_A']:.2f}) vs Retained metallic (chi_ret=1) = "
        f"{ret_tst['force_rmse_pred_meV_A']:.2f} meV A^-1 ({ret_tst['force_rmse_pred_meV_A']/ind_tst['force_rmse_pred_meV_A']:.0f}x)")
    out()
    out("| Stage B supercell | Split | TO_max DFT / A+B (meV) | eps_ion DFT / A / A+B | eps_0 DFT / A / A+B | A+B Error (%) |")
    out("|---|---|---|---:|---:|---:|")
    for split_label, key in (("Val", "independent_val"), ("Test", "independent_test")):
        for c in dt["stageB"][key]["crystals"]:
            to_ref = max(c["to_ref_meV"])
            to_prd = max(c["to_pred_meV"])
            err_pct = 100.0 * (c["eps0_full_pred"] - c["eps0_ref"]) / c["eps0_ref"]
            out(f"| `{c['id']}` | {split_label} | {to_ref:.2f} / {to_prd:.2f} | "
                f"{c['eps_ion_ref']:.2f} / {c['eps_ion_zpred_phiref']:.2f} / {c['eps_ion_full_pred']:.2f} | "
                f"{c['eps0_ref']:.2f} / {c['eps0_zpred_phiref']:.2f} / {c['eps0_full_pred']:.2f} | {err_pct:+.2f}% |")
    out()
    out("**[ALL TABLE & CHECKPOINT ASSERTIONS PASSED]**")

    md_path = REPRO_ROOT / "reproduced_tables.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nWrote verified Markdown report to: {md_path}")


if __name__ == "__main__":
    main()
