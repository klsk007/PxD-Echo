"""Local regression checks for MultiSC training, checkpoint safety and NIMS labels."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

from ase import Atoms
import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from pxd_epc import PxDEPCConfig, PxDEPCModel
from pxd_epc.trainer import AsymmetricEPCTrainer, EPCTrainConfig, HydrideSample
from fetch_public_epc_databases import _parse_phono3py_supercell_and_displacements
from train_stage1_multisc_epc import (
    StratifiedMultiDomainEPCTrainer,
    install_frozen_eqv3_jvp_forward_graph,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module", autouse=True)
def _small_matrix_threads():
    previous = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def model():
    # Exercise the real screening, flow, force and native decoder derivatives.
    cfg = PxDEPCConfig(
        width=8,
        cutoff=2.2,
        flow_steps=1,
        flow_solver="euler",
        flow_channels=6,
        epc_hidden_dim=16,
        g_cutoff=2.5,
    )
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(171)
        net = PxDEPCModel(cfg).double()
        flow = net.bridge.flow_refiner
        for layer in (
            flow.hartree.q_proj,
            flow.hartree.p_proj,
            *flow.out_proj.values(),
            net.epc_head.onsite_out,
            net.epc_head.bond_out,
        ):
            layer.weight.normal_(std=0.04)
    return net


@pytest.fixture
def pair():
    rng = np.random.default_rng(27)
    ref = Atoms(
        "SH3",
        cell=[3.05, 3.1, 3.2],
        pbc=True,
        positions=[[0, 0, 0], [1.4, 0.1, 0], [0, 1.5, 0.2], [0.1, 0, 1.6]],
    ).repeat((2, 3, 1))
    ref.positions += rng.normal(0, 0.02, (24, 3))
    disp = ref.copy()
    disp.positions[2] += [0.04, -0.01, 0.03] + ref.cell.array[1]
    return [
        HydrideSample(
            "ref",
            ref,
            forces=rng.normal(0, 0.1, (24, 3)),
            deform_density=rng.normal(0, 0.05, (4, 4, 4)),
        ),
        HydrideSample(
            "disp",
            disp,
            forces=rng.normal(0, 0.1, (24, 3)),
            ref_id="ref",
            deform_density=rng.normal(0, 0.05, (4, 4, 4)),
        ),
    ]


class _FrozenBackbone(torch.nn.Module):
    """Differentiable EqV3 stand-in with batched linear layers and six streams."""

    def __init__(self):
        super().__init__()
        self.model = torch.nn.Linear(3, 128).requires_grad_(False)
        self.potcar_ref = torch.nn.Embedding(100, 1)
        self.replays = 0

    def forward(self, z, pos, cell, *unused):
        if torch.autograd.forward_ad.unpack_dual(pos).tangent is not None:
            self.replays += 1
        freq = torch.linspace(0.1, 1.0, 25, dtype=pos.dtype)
        phase = (pos[:, None, :] + 0.05 * cell.sum(0)) * freq[:, None]
        x = self.model(phase.sin()).transpose(1, 2)
        even = tuple(0.1 * (k * x).sin() for k in (1, 2, 3))
        odd = tuple(0.1 * (k * x[:, :, 1:]).cos() for k in (1, 2, 3))
        energy = 0.01 * pos.square().sum() + self.potcar_ref(z).sum()
        return energy, even, odd


@pytest.mark.parametrize("jvp", [False, True])
def test_two_pass_paired_gradient_parity(model, pair, jvp):
    cfg = EPCTrainConfig(probes_per_step=12, grad_clip=0.0)
    if jvp:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(82)
            model.backbone = _FrozenBackbone().double()
        model.config.backbone_type = "eqv3"
        pair[1].energy = -12.5
        pair[1].stress = np.linspace(-0.02, 0.02, 6)
    one = AsymmetricEPCTrainer(deepcopy(model), pair, cfg, dtype=torch.float64)
    if jvp:
        install_frozen_eqv3_jvp_forward_graph(model)
    two = StratifiedMultiDomainEPCTrainer(model, pair, cfg, dtype=torch.float64)
    expected = one.step_sample("disp")
    assert expected["delta_density_pct"] > 0 and expected["delta_force_mae"] > 0

    calls = []
    references = []
    forward = model.forward_graph

    def record(graph, **kwargs):
        calls.append((model.training, torch.is_grad_enabled()))
        out = forward(graph, **kwargs)
        if len(calls) in (1, 3):
            keys = (
                "h_1",
                "coeff",
                "dipoles_cart",
                "field_cart",
                "forces",
                "probe_density",
            )
            references.append({k: out[k].detach().clone() for k in keys})
        return out

    with patch.object(model, "forward_graph", side_effect=record):
        actual = two.step_sample("disp")
    assert calls == [(False, False), (True, True), (True, True)]
    torch.testing.assert_close(
        references[0], references[1], rtol=0, atol=1e-13 if jvp else 0
    )
    if jvp:
        # Force + stress on primary, force on reference.
        assert model.backbone.replays == 2
        assert model.backbone.potcar_ref.weight.grad.norm() > 0
    assert one.scheduler.last_epoch == two.scheduler.last_epoch == 1
    assert all(state["step"] == 1 for state in two.optimizer.state.values())
    assert actual == pytest.approx(expected, abs=1e-13, rel=0)
    errors = {}
    for name, param in one.model.named_parameters():
        grad = two.model.get_parameter(name).grad
        assert (param.grad is None) == (grad is None), name
        if grad is not None:
            assert grad.dtype == param.grad.dtype == torch.float64
            errors[name] = (param.grad - grad).abs().max().item()
    worst = max(errors, key=errors.get)
    assert errors[worst] < 1e-13, (worst, errors[worst])


def _training_state(trainer):
    return dict(
        model=trainer.model.state_dict(),
        grads=[p.grad for p in trainer.model.parameters()],
        modes=[m.training for m in trainer.model.modules()],
        optimizer=trainer.optimizer.state_dict(),
        scheduler=trainer.scheduler.state_dict(),
        cpu=torch.get_rng_state(),
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def test_precheck_includes_dilute_cell_and_distinct_single(model, pair):
    # The pair wins ties for edge and atom counts if singles aren't filtered.
    dilute = Atoms("H2", positions=[[0, 0, 0], [1, 0, 0]], cell=[16] * 3, pbc=True)
    samples = [
        pair[1],
        pair[0],
        HydrideSample("dilute", dilute, forces=np.zeros((2, 3))),
    ]
    trainer = StratifiedMultiDomainEPCTrainer(model, samples, dtype=torch.float64)
    sizes = trainer._precheck_candidates()
    assert set(sizes) == {"ref", "disp", "dilute"}
    assert sizes["dilute"] > sizes["disp"] == sizes["ref"]


@pytest.mark.parametrize("interrupt", [False, True])
def test_precheck_state_isolation(model, pair, interrupt):
    cfg = EPCTrainConfig(probes_per_step=12)
    trainer = StratifiedMultiDomainEPCTrainer(model, pair, cfg, dtype=torch.float64)
    # Exercise nonempty Adam state and gradients.
    trainer.step_sample("ref")
    model.decoder.eval()
    before = deepcopy(_training_state(trainer))
    probe_rng = trainer.probe_rng
    probe, shuffle = (
        probe_rng.bit_generator.state,
        trainer.shuffle_rng.bit_generator.state,
    )
    step = trainer.step_sample
    visited = []

    def precheck_step(sid):
        visited.append(sid)
        metrics = step(sid)
        trainer.shuffle_rng.random()
        torch.rand(1)
        for index in range(len(before["cuda"])):
            torch.rand(1, device=f"cuda:{index}")
        if interrupt:
            raise RuntimeError("injected precheck failure")
        return metrics

    with patch.object(trainer, "step_sample", side_effect=precheck_step):
        if interrupt:
            with pytest.raises(RuntimeError, match="injected precheck failure"):
                trainer.run_worst_case_vram_precheck()
        else:
            trainer.run_worst_case_vram_precheck()
            assert sorted(visited) == ["disp", "ref"]
    assert trainer.rng is trainer.probe_rng is probe_rng
    assert probe_rng.bit_generator.state == probe
    assert trainer.shuffle_rng.bit_generator.state == shuffle
    torch.testing.assert_close(_training_state(trainer), before, rtol=0, atol=0)


@pytest.mark.parametrize("with_decoder", [False, True])
def test_warm_start_anchors_only_loaded_parameters(model, pair, tmp_path, with_decoder):
    bridge = {
        name: value
        for name, value in model.bridge.state_dict().items()
        if not name.startswith(
            (
                "flow_refiner.hartree.",
                "flow_refiner.phi_to_ctx.",
                "flow_refiner.field_to_1o.",
            )
        )
    }
    checkpoint = {"bridge": bridge}
    if with_decoder:
        checkpoint["student"] = model.decoder.state_dict()
    path = tmp_path / "bridge.pt"
    torch.save(checkpoint, path)
    # Use the native decoder to exercise the strict student load without EdenGNN.
    with patch("pxd_epc.model.EdenMultipoleDecoderWrapper", type(model.decoder)):
        info = model.load_pxd_bridge_checkpoint(path)
    assert info["loaded_decoder"] is with_decoder
    trainer = AsymmetricEPCTrainer(model, pair, dtype=torch.float64)
    expected = {
        p
        for name, p in model.bridge.named_parameters()
        if name in bridge and p.requires_grad
    }
    if with_decoder:
        expected.update(p for p in model.decoder.parameters() if p.requires_grad)
    assert {p for p, _ in trainer.anchors} == expected


@pytest.mark.parametrize("marker", ["scf_version", "scf_layer"])
def test_ordinary_checkpoint_loader_rejects_scf(tmp_path, marker):
    path = tmp_path / "scf.pt"
    torch.save({"config": {}, marker: {}}, path)
    with pytest.raises(ValueError, match=r"PxDSCFModel\.from_checkpoint"):
        PxDEPCModel.from_checkpoint(path)


def test_jvp_guards():
    backbone = torch.nn.Module()
    backbone.model = torch.nn.Linear(2, 2)
    backbone.potcar_ref = torch.nn.Embedding(100, 1)
    model = SimpleNamespace(
        config=PxDEPCConfig(backbone_type="eqv3"),
        backbone=backbone,
        forward_graph=lambda: None,
    )
    original = model.forward_graph
    with pytest.raises(ValueError):
        install_frozen_eqv3_jvp_forward_graph(model)
    assert model.forward_graph is original
    backbone.model.requires_grad_(False)
    model.scf_layer = torch.nn.Identity()
    with pytest.raises(ValueError):
        install_frozen_eqv3_jvp_forward_graph(model)
    assert model.forward_graph is original
    model.scf_layer = None  # The elemental shift alone may remain trainable.
    install_frozen_eqv3_jvp_forward_graph(model)
    assert model.forward_graph is not original


def test_nims_wurtzite_zno_measured_equilibrium():
    path = (
        ROOT.parent
        / "public_epc_databases"
        / "03_nims_phonondb_vasp"
        / "raw"
        / "wurtzite-ZnO_phono3py_params.yaml.xz"
    )
    if not path.is_file():
        pytest.skip("NIMS ZnO archive not available locally")
    ref, _ = _parse_phono3py_supercell_and_displacements(path, max_displaced=0)
    assert ref.arrays["forces"][0, 2] == pytest.approx(0.00052826, abs=1e-12)


def test_nims_repair_only_changes_zero_reference(tmp_path):
    import lzma

    from ase.io import read, write
    from repair_nims_wurtzite_f0 import main

    root = tmp_path / "03_nims_phonondb_vasp"
    (root / "raw").mkdir(parents=True)
    (root / "extxyz").mkdir()
    raw = root / "raw" / "wurtzite-test_phono3py_params.yaml.xz"
    xyz = root / "extxyz" / "wurtzite-test.extxyz"
    data = """supercell:
  lattice:
  - [4, 0, 0]
  - [0, 4, 0]
  - [0, 0, 4]
  points:
  - symbol: Zn
    coordinates: [0, 0, 0]
  - symbol: O
    coordinates: [0.5, 0.5, 0.5]
displacement_pairs:
- atom: 1
  displacement: [0.03, 0, 0]
  displacement_id: 1
  forces:
  - [0, 0, 0.1]
  - [0, 0, -0.1]
  paired_with:
  - atom: 2
    displacement: [-0.03, 0, 0]
    displacement_id: 2
    forces:
    - [0, 0, 0.4]
    - [0, 0, -0.4]
"""
    raw.write_bytes(lzma.compress(data.encode()))
    ref, frames = _parse_phono3py_supercell_and_displacements(raw, max_displaced=1)
    assert "forces" not in ref.arrays  # Opposite displacements on different sites.
    data += """  - atom: 1
    displacement: [-0.03, 0, 0]
    displacement_id: 3
    forces:
    - [0, 0, 0.0003]
    - [0, 0, -0.0003]
"""
    raw.write_bytes(lzma.compress(data.encode()))
    ref.info["config_type"] = "phono3py_pbe_eq"
    ref.arrays["forces"] = np.zeros((2, 3))
    tag, displaced, forces = frames[0]
    displaced.info["config_type"] = tag
    displaced.arrays["forces"] = forces
    write(xyz, [ref, displaced], format="extxyz")
    args = ["--db-root", str(tmp_path)]
    before = xyz.read_bytes()
    main(args)
    assert xyz.read_bytes() == before
    main(args + ["--apply"])
    after = xyz.read_bytes()
    assert read(xyz, index=0).get_forces()[0, 2] == 0.0003
    assert after.splitlines(keepends=True)[4:] == before.splitlines(keepends=True)[4:]
    main(args + ["--apply"])
    assert xyz.read_bytes() == after
    ref.arrays["forces"][0, 2] = 0.01
    write(xyz, [ref, displaced], format="extxyz")
    with pytest.raises(ValueError, match="nonzero"):
        main(args + ["--apply"])


def test_multisc_resume_manifest_and_selection(model, pair, tmp_path):
    import hashlib
    import json

    from ase.io import write
    from train_stage1_multisc_epc import main

    initial = tmp_path / "PxD-EPC-MultiSC.pt"
    model.save_checkpoint(initial)
    rows = []
    for s in pair:
        write(tmp_path / f"{s.sample_id}.vasp", s.atoms, format="vasp")
        np.savez(tmp_path / f"{s.sample_id}.npz", deformation_density=s.deform_density, nelect=24)
        rows.append(dict(
            id=s.sample_id, structure=f"{s.sample_id}.vasp", deform_npz=f"{s.sample_id}.npz",
            forces=s.forces.tolist(), ref_id=s.ref_id, domain="bulk",
        ))
    # A validation pair points to a train reference. The second domain has
    # one frame, and a different force error from either bulk frame.
    rows.extend([
        dict(rows[1], id="val_disp", split="val"),
        dict(rows[0], id="val_ref", split="val"),
        dict(rows[0], id="other", split="val", domain="tube", forces=np.ones((24, 3)).tolist()),
    ])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(rows), encoding="utf-8")
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    out, results = tmp_path / "best.pt", tmp_path / "metrics.json"
    args = [
        "--resume-ckpt", str(initial), "--manifest", str(manifest), "--out-ckpt", str(out),
        "--results-out", str(results), "--device", "cpu", "--epochs", "1", "--probes", "12",
        "--seed", "19",
        "--expected-manifest-sha256",
    ]
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        main(args + ["0" * 64])
    assert not out.exists()
    main(args + [digest])
    payload = json.loads(results.read_text(encoding="utf-8"))
    metrics = payload["final_val_metrics"]
    bulk = metrics["val_domain/bulk/force_mae"]
    tube = metrics["val_domain/tube/force_mae"]
    assert bulk != tube
    assert metrics["val_force_mae"] == pytest.approx((2 * bulk + tube) / 3)
    assert metrics["val_balanced_force_mae"] == pytest.approx((bulk + tube) / 2)
    assert metrics["val_delta_force_mae"] == metrics["val_domain/bulk/delta_force_mae"] > 0
    assert metrics["val_domain/tube/density_pct"] > 0
    assert payload["warm_start"]["sha256"] == hashlib.sha256(initial.read_bytes()).hexdigest()
    assert payload["train_config"]["seed"] == 19
    assert payload["manifest_sha256"] == digest
    for path, selection in ((out, "joint"), (tmp_path / "best_balanced.pt", "balanced")):
        state = torch.load(path, weights_only=True, map_location="cpu")
        assert state["selection"] == selection
        assert state["metrics"] == payload["history"][0]
        for key in ("manifest_sha256", "train_config", "inventory", "warm_start"):
            assert state[key] == payload[key]


def test_missing_decoder_requires_opt_in(model, tmp_path):
    from train_stage1_multisc_epc import _load_model

    args = SimpleNamespace(
        eqv3=None, eden_yaml=None, device="cpu", resume_ckpt=None,
        pxd_weights=str(tmp_path / "bridge.pt"), allow_missing_decoder=False,
    )
    with patch("train_stage1_multisc_epc.PxDEPCModel", return_value=model), patch.object(
        model, "load_pxd_bridge_checkpoint", return_value={"loaded_decoder": False}
    ):
        with pytest.raises(ValueError, match="--allow-missing-decoder"):
            _load_model(args)
        args.allow_missing_decoder = True
        assert _load_model(args)[1]["loaded_decoder"] is False


def test_balanced_and_joint_checkpoints_can_select_different_epochs(model, pair, tmp_path):
    trainer = StratifiedMultiDomainEPCTrainer(
        model, pair, EPCTrainConfig(epochs=2), dtype=torch.float64
    )
    # Absolute forces improve in epoch two while paired response worsens.
    validation = [
        dict(val_force_mae=f, val_balanced_force_mae=f, val_balanced_delta_force_mae=df)
        for f, df in ((0.03, 0.01), (0.02, 0.04))
    ]
    with (
        patch.object(trainer, "run_worst_case_vram_precheck"),
        patch.object(trainer, "step_sample", return_value={"loss": 1.0}),
        patch.object(trainer, "evaluate_validation", side_effect=validation),
    ):
        trainer.fit(tmp_path / "best.pt")
    joint = torch.load(tmp_path / "best.pt", weights_only=True)
    balanced = torch.load(tmp_path / "best_balanced.pt", weights_only=True)
    assert joint["epoch"] == 2 and balanced["epoch"] == 1
