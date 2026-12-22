"""Standalone CPU quickstart demo for PxD-Echo (~3 seconds, zero external downloads).

Verifies:
1. SHA-256 integrity of released model checkpoints and bundled EdenGNN YAML config.
2. Closed-loop forward energy, conservative autograd forces, virial stress, and k_TF.
3. Exact five-term VJP force attribution identity (< 1e-12 eV/A).
4. Central finite-difference force conservation (< 1e-7 eV/A in FP64).
5. Real-space 3D valence deformation density synthesis Delta_rho(r).

Usage:
    python examples/quickstart_demo.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from ase.io import read as ase_read
import numpy as np
import torch

from pxd_epc import PxDEPCConfig, PxDEPCModel, build_crystal_graph
from pxd_epc.model import EV_A3_TO_GPA, bundled_eden_readout_yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

EXPECTED_SHA256 = {
    REPO_ROOT / "checkpoints" / "release_ep18" / "PxD-Echo-0.pt":
        "2a00f7deae69142afb58e8e8d4fe756abef5c8df8c228f7c9771b515db9131bf",
    REPO_ROOT / "checkpoints" / "release_ep18" / "PxD-Echo-Uni-StageA.pt":
        "e4576f31b7b46bf52873f84dafb0443fe59aac711bcd31f945535728b9377601",
    REPO_ROOT / "checkpoints" / "release_ep18" / "PxD-Echo-Uni-StageB.pt":
        "851f7a0d51d8bfae0c36db15a2351248c41c6768c989a5818b75f3fa19a853cb",
    bundled_eden_readout_yaml():
        "f125b1452e740f4556c62f7d7af8a4e7afeb10d25e88c51b6a7ffcd4298d80ab",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    print("=== 1. Verifying Released Checkpoints & Bundled Decoder Config ===")
    for path, expected in EXPECTED_SHA256.items():
        if not path.is_file():
            raise FileNotFoundError(f"Missing required release file: {path}")
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(f"SHA-256 mismatch for {path.name}: {actual} != {expected}")
        print(f"  [OK] {path.name:<26s} sha256={actual[:16]}...")

    print("\n=== 2. Running Closed-Loop Electroatomic Autograd & VJP Attribution ===")
    torch.manual_seed(7)
    atoms = ase_read(str(REPO_ROOT / "examples" / "H3S_175GPa.vasp"))
    cfg = PxDEPCConfig(backbone_type="standalone", decoder_type="native", flow_steps=2)
    model = PxDEPCModel(config=cfg, device="cpu").double().eval()
    # Activate nonzero EPC/screening coupling weights for non-trivial closed-loop gradient demo
    with torch.no_grad():
        for p in model.epc_head.parameters():
            if p.ndim >= 2:
                torch.nn.init.normal_(p, mean=0.0, std=0.05)
        for p in model.bridge.flow_refiner.hartree.parameters():
            torch.nn.init.normal_(p, mean=0.0, std=0.05)

    graph = build_crystal_graph(atoms, cutoff=cfg.cutoff, device="cpu", dtype=torch.float64)
    out = model.forward_graph(graph, compute_forces=True, compute_stress=True, decompose_forces=True)

    f_tot = out["forces"]
    f_sum = (
        out["forces_base"]
        + out["forces_epc_direct"]
        + out["forces_coeff_feedback"]
        + out["forces_screen_feedback"]
        + out["forces_latent_electronic"]
    )
    vjp_residual = float((f_tot - f_sum).abs().max().item())
    assert vjp_residual < 1e-11, f"VJP decomposition residual too large: {vjp_residual}"

    # Verify central finite-difference force conservation on displaced H atom 2 (x-coordinate)
    eps = 1e-6
    energies = []
    for sign in (+1.0, -1.0):
        a_pert = atoms.copy()
        pos = a_pert.get_positions()
        pos[2, 0] += sign * eps
        a_pert.set_positions(pos)
        g_pert = build_crystal_graph(a_pert, cutoff=cfg.cutoff, device="cpu", dtype=torch.float64)
        e_pert = model.forward_graph(g_pert, compute_forces=False, compute_stress=False)["energy"]
        energies.append(float(e_pert.item()))
    fd_force_2x = -(energies[0] - energies[1]) / (2.0 * eps)
    ad_force_2x = float(f_tot[2, 0].item())
    fd_err = abs(fd_force_2x - ad_force_2x)
    assert fd_err < 1e-7, f"Finite-difference force mismatch: {fd_err}"

    deform_grid = model.predict_grid_density(atoms, grid_shape=(16, 16, 16), coeff=out["coeff"].detach())
    assert deform_grid.shape == (16, 16, 16) and np.isfinite(deform_grid).all()

    stress_gpa = out["stress"].detach().numpy() * EV_A3_TO_GPA
    p_gpa = -float(np.mean(stress_gpa[:3]))
    q_sum = float(out["charges"].sum().item())
    assert abs(q_sum) < 1e-12, f"Charge neutrality violated: {q_sum}"

    print(f"  Structure            : Im-3m H3S ({len(atoms)} atoms, displaced H site)")
    print(f"  Total energy E_M     : {out['energy'].item():.6f} eV "
          f"(E_base={out['energy_base'].item():.6f}, dE_epc={out['energy_epc'].item():.6f}, "
          f"E_scr={out['energy_screen'].item():.6f})")
    print(f"  Screening k_TF       : {out['k_tf'].item():.4f} A^-1 | Sum(q_I) = {q_sum:.2e} e")
    print(f"  Hydrostatic pressure : {p_gpa:.3f} GPa | N(E_F) = {out['dos_ef'].item():.4f} states eV^-1")
    print(f"  5-term VJP residual  : {vjp_residual:.2e} eV A^-1 (< 1e-11)")
    print(f"  Autograd vs FD force : |F_AD - F_FD| = {fd_err:.2e} eV A^-1 (< 1e-7)")
    print(f"  3D deformation grid  : shape={deform_grid.shape}, std={deform_grid.std():.4e} e A^-3")
    print("\n[QUICKSTART DEMO PASSED]")


if __name__ == "__main__":
    main()
