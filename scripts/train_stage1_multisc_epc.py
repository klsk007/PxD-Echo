#!/usr/bin/env python3
"""Stage-1 MultiSC training with stratified domain sampling and paired perturbation replay."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.autograd.forward_ad as fwAD
import torch.nn.functional as F
from torch.overrides import TorchFunctionMode
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from pxd_epc import PxDEPCConfig, PxDEPCModel
from pxd_epc.graph import DifferentiableCrystalGraph
from pxd_epc.model import _sha256_file, sym_tensor_to_voigt
from pxd_epc.trainer import (
    AsymmetricEPCTrainer,
    EPCTrainConfig,
    load_samples_from_manifest,
)


def enable_dual_parity_safe_eqv3_checkpointing(model: PxDEPCModel) -> int:
    """Wrap EquiformerV3 blocks with Wigner-D-preserving non-reentrant activation checkpointing."""
    eq = getattr(model.backbone, "model", None)
    if eq is None or not hasattr(eq, "blocks") or not hasattr(eq, "so3_rotation"):
        return 0
    so3_rot = eq.so3_rotation
    wrapped = 0
    for blk in eq.blocks:
        if getattr(blk, "_pxd_wigner_ckpt", False):
            continue
        orig_f = blk.forward

        def _make_wrapped(fn):
            def _inner(x, src_z, tgt_z, edge_dist, edge_idx, edge_env, batch_idx, wigner, wigner_inv):
                so3_rot.wigner = wigner
                so3_rot.wigner_inv = wigner_inv
                return fn(x, src_z, tgt_z, edge_dist, edge_idx, edge_env, batch_idx)

            def _wrapped_forward(x, src_z, tgt_z, edge_dist, edge_idx, edge_env, batch_idx):
                if not torch.is_grad_enabled():
                    return fn(x, src_z, tgt_z, edge_dist, edge_idx, edge_env, batch_idx)
                return _torch_checkpoint(
                    _inner,
                    x,
                    src_z,
                    tgt_z,
                    edge_dist,
                    edge_idx,
                    edge_env,
                    batch_idx,
                    so3_rot.wigner,
                    so3_rot.wigner_inv,
                    use_reentrant=False,
                )

            return _wrapped_forward

        blk.forward = _make_wrapped(orig_f)
        blk._pxd_wigner_ckpt = True
        wrapped += 1
    return wrapped


class _Linear2dForwardAD(TorchFunctionMode):
    """Flatten batched linear inputs locally during EqV3 forward-AD replay."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is F.linear and args and args[0].ndim > 2:
            x, *rest = args
            y = func(x.reshape(-1, x.shape[-1]), *rest, **(kwargs or {}))
            return y.reshape(*x.shape[:-1], y.shape[-1])
        return func(*args, **(kwargs or {}))


def install_frozen_eqv3_jvp_forward_graph(model: PxDEPCModel) -> None:
    """Replace higher derivatives through frozen EqV3 with a VJP and its adjoint JVP."""
    if getattr(model, "scf_layer", None) is not None:
        raise ValueError("Frozen EqV3 JVP cannot replace an SCF model's forward_graph.")
    for name, param in model.backbone.named_parameters():
        if param.requires_grad and not name.startswith("potcar_ref."):
            raise ValueError(f"Frozen EqV3 JVP cannot use trainable backbone parameter {name!r}.")
    if model.config.backbone_type != "eqv3" or model.config.eqv3_train_mode != "frozen":
        raise ValueError("JVP requires a frozen EqV3 backbone.")
    orig_forward_graph = model.forward_graph

    def _forward_graph_jvp(
        graph: DifferentiableCrystalGraph,
        compute_forces: bool = True,
        compute_stress: bool = False,
        decompose_forces: bool = False,
        flow_steps: int | None = None,
        probe_tuple: tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None = None,
        *,
        disable_screening: bool = False,
    ) -> dict[str, torch.Tensor]:
        if (
            decompose_forces
            or bool(graph.pos.requires_grad)
            or (not model.training)
            or (not (compute_forces or compute_stress))
            or model.config.backbone_type != "eqv3"
            or model.config.eqv3_train_mode != "frozen"
        ):
            return orig_forward_graph(
                graph,
                compute_forces=compute_forces,
                compute_stress=compute_stress,
                decompose_forces=decompose_forces,
                flow_steps=flow_steps,
                probe_tuple=probe_tuple,
                disable_screening=disable_screening,
            )

        pos_bb = graph.pos.clone().detach().requires_grad_(True)
        strain_bb = (
            torch.zeros((3, 3), dtype=pos_bb.dtype, device=pos_bb.device, requires_grad=True)
            if compute_stress
            else None
        )
        pos_def_bb, cell_def_bb, _, _ = graph.deformed_geometry(
            pos=pos_bb, cell=graph.cell, strain_raw=strain_bb
        )
        e_base_bb, even_bb, odd_bb = model.backbone(graph.z, pos_def_bb, cell_def_bb)
        x_all_bb = (*even_bb, *odd_bb)

        # Keep live parameter gradient wrt learnable per-element `potcar_ref` shift
        e_shift_live = model.backbone.potcar_ref(graph.z).sum().to(pos_bb.dtype)
        e_base_live = (e_base_bb.detach() - e_shift_live.detach()) + e_shift_live

        x_all_det = tuple(t.detach().requires_grad_(True) for t in x_all_bb)
        x2, x4, x7, x2_odd, x4_odd, x7_odd = x_all_det

        pos_epc = graph.pos.clone().detach().requires_grad_(True)
        strain_epc = (
            torch.zeros((3, 3), dtype=pos_bb.dtype, device=pos_bb.device, requires_grad=True)
            if compute_stress
            else None
        )
        pos_def, cell_def, _, cyclic_vec = graph.deformed_geometry(
            pos=pos_epc, cell=graph.cell, strain_raw=strain_epc
        )

        h_1, flow_info = model.bridge(
            x2,
            x4,
            x7,
            x2_odd,
            x4_odd,
            x7_odd,
            graph.z,
            pos_def,
            cell_def,
            graph.edge_index,
            cyclic_vec,
            flow_steps=flow_steps,
            disable_screening=disable_screening,
        )
        coeff = model.decoder.coefficients(
            h_1, graph.z, pos_def, graph.edge_index, cyclic_vec
        )
        e_epc, e_epc_atoms = model.epc_head(
            coeff=coeff,
            h_1=h_1,
            h_0=flow_info["h_0"],
            s_1=flow_info["s_1"],
            scale=flow_info["scale"],
            z=graph.z,
            edge=graph.edge_index,
            vec_cyclic=cyclic_vec,
        )
        screen_info = flow_info["screening"]
        e_screen = screen_info["energy"]
        e_epc_tot = e_epc + e_screen
        e_tot = e_base_live + e_epc_tot

        out: dict[str, torch.Tensor] = dict(
            energy=e_tot,
            energy_base=e_base_live,
            energy_epc=e_epc,
            energy_epc_atoms=e_epc_atoms,
            energy_screen=e_screen,
            coeff=coeff,
            h_1=h_1,
            flow_info=flow_info,
            charges=screen_info["charges"],
            dipoles_cart=screen_info["dipoles_cart"],
            phi=screen_info["phi"],
            field_cart=screen_info["field_cart"],
            k_tf=screen_info["k_tf"],
        )
        if model.dos_head is not None:
            out["dos_ef"] = model.dos_head(
                flow_info["s_1"], coeff, screen_info["k_tf"], graph.z
            )
        if probe_tuple is not None:
            pts, sites, p_vecs, count = probe_tuple
            out["probe_density"] = model.decoder.field(
                coeff, graph.z, pts, sites, p_vecs, count
            )

        epc_targets = list(x_all_det) + [pos_epc] + ([strain_epc] if strain_epc is not None else [])
        epc_grads = torch.autograd.grad(
            e_epc_tot, epc_targets, create_graph=True, retain_graph=True
        )
        g_x = epc_grads[:6]
        g_pos_direct = epc_grads[6]
        g_strain_direct = epc_grads[7] if strain_epc is not None else None

        # The first-order VJP releases the backbone graph before the EPC backward.
        surrogate = e_base_bb
        for xb, gx in zip(x_all_bb, g_x):
            surrogate = surrogate + (xb * gx.detach()).sum()
        bb_targets = [pos_bb] + ([strain_bb] if strain_bb is not None else [])
        bb_grads = torch.autograd.grad(
            surrogate, bb_targets, create_graph=False, retain_graph=False
        )
        grad_pos_bb_val = bb_grads[0].detach()
        grad_strain_bb_val = bb_grads[1].detach() if strain_bb is not None else None
        del e_base_bb, even_bb, odd_bb, x_all_bb, surrogate, bb_grads

        z_saved = graph.z
        pos_saved = graph.pos.detach()
        cell_saved = graph.cell.detach()

        class _FrozenBBLinearVJP(torch.autograd.Function):
            @staticmethod
            def forward(ctx, *gx_tensors):
                ctx.has_strain = grad_strain_bb_val is not None
                if ctx.has_strain:
                    return grad_pos_bb_val.clone(), grad_strain_bb_val.clone()
                return grad_pos_bb_val.clone()

            @staticmethod
            def backward(ctx, *grad_outs):
                u_pos = grad_outs[0]
                u_strain = grad_outs[1] if ctx.has_strain else None
                if u_strain is not None:
                    eps_dot = 0.5 * (u_strain + u_strain.transpose(0, 1))
                    pos_dot = u_pos + pos_saved @ eps_dot
                    cell_dot = cell_saved @ eps_dot
                else:
                    pos_dot = u_pos
                    cell_dot = torch.zeros_like(cell_saved)
                with torch.no_grad(), _Linear2dForwardAD(), fwAD.dual_level():
                    d_pos = fwAD.make_dual(pos_saved, pos_dot)
                    d_cell = fwAD.make_dual(cell_saved, cell_dot)
                    _, ev_d, od_d = model.backbone(z_saved, d_pos, d_cell)
                    tangents = tuple(fwAD.unpack_dual(t).tangent for t in (*ev_d, *od_d))
                    if any(t is None for t in tangents):
                        raise RuntimeError("Missing EqV3 feature tangent during frozen-backbone JVP")
                return tangents

        bb_out = _FrozenBBLinearVJP.apply(*g_x)
        if compute_stress and strain_epc is not None:
            g_pos_bb, g_strain_bb = bb_out
            tot_g_pos = g_pos_bb + g_pos_direct
            tot_g_strain = g_strain_bb + g_strain_direct
        else:
            tot_g_pos = bb_out + g_pos_direct
            tot_g_strain = None

        if compute_forces:
            out["forces"] = -tot_g_pos
        if compute_stress and tot_g_strain is not None:
            omega = torch.abs(torch.linalg.det(cell_def))
            stress_3x3 = tot_g_strain / omega
            out["stress_tensor"] = 0.5 * (stress_3x3 + stress_3x3.transpose(0, 1))
            out["stress"] = sym_tensor_to_voigt(out["stress_tensor"])
        return out

    model.forward_graph = _forward_graph_jvp


def _detached_pair(out: dict[str, Any]) -> dict[str, torch.Tensor]:
    """Keep only the endpoint values needed for paired losses, never a graph."""
    keys = ("h_1", "coeff", "dipoles_cart", "field_cart", "forces", "probe_density")
    return {k: out[k].detach() for k in keys if k in out}


def _cpu_snapshot(value):
    """Copy mutable optimizer state and parameter tensors without a second GPU allocation."""
    if isinstance(value, torch.Tensor):
        return value.detach().to(device="cpu", copy=True)
    if isinstance(value, dict):
        return {k: _cpu_snapshot(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_cpu_snapshot(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_cpu_snapshot(v) for v in value)
    return copy.deepcopy(value)


def _balanced_path(path: str | Path) -> Path:
    path = Path(path)
    return path.with_name(f"{path.stem}_balanced.pt")


class StratifiedMultiDomainEPCTrainer(AsymmetricEPCTrainer):
    """Domain-balanced dual-stream scheduler + exact 2-pass paired adjoint accumulation."""

    def __init__(self, *args, bulk_per_epoch: int = 4000, core_oversample: int = 3, **kwargs):
        super().__init__(*args, **kwargs)
        self.core_oversample = max(1, int(core_oversample))
        self.run_metadata: dict[str, Any] = {}
        self.core_ids: list[str] = []
        self.density_and_mix_ids: list[str] = []
        self.bulk_force_ids: list[str] = []

        for sid in self.train_ids:
            if sid.startswith(("hyd3d_", "thincnt_", "bnh4_", "nbse2_")):
                self.core_ids.extend([sid] * self.core_oversample)
            elif sid.startswith(("nims_pbe_", "alex_")):
                self.bulk_force_ids.append(sid)
            else:
                self.density_and_mix_ids.append(sid)

        self.bulk_per_epoch = min(int(bulk_per_epoch), len(self.bulk_force_ids))
        steps_per_epoch = len(self.core_ids) + len(self.density_and_mix_ids) + self.bulk_per_epoch
        if self.bulk_per_epoch < 0 or steps_per_epoch < 1:
            raise ValueError("Select a nonnegative bulk_per_epoch with at least one training step.")
        total_steps = max(1, self.cfg.epochs * steps_per_epoch)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=total_steps, eta_min=1e-6
        )
        print(
            f"[StratifiedSchedule] steps/epoch={steps_per_epoch} "
            f"(core_{self.core_oversample}x={len(self.core_ids)}, chgcar_and_mix={len(self.density_and_mix_ids)}, "
            f"bulk_slice={self.bulk_per_epoch}/{len(self.bulk_force_ids)}) | total_steps={total_steps}",
            flush=True,
        )

    def step_sample(self, sid: str) -> dict[str, float]:
        prep = self.prepared[sid]
        if prep.raw.ref_id is None or (len(prep.raw.atoms) < 24 and prep.graph.edge_index.shape[1] < 1000):
            return super().step_sample(sid)

        ctx = self._prepare_loss(sid)
        self.optimizer.zero_grad(set_to_none=True)
        # A. The model enables local geometry gradients in eval to obtain forces.
        # No reference graph may survive into the live primary forward.
        ref_eval = None
        if ctx.ref_prep is not None:
            self.model.eval()
            with torch.no_grad():
                ref_eval = _detached_pair(self._forward_reference(ctx))
        self.model.train()
        out = self._forward_primary(ctx)
        loss_a, metrics = self._sample_loss(ctx, out, ref_eval)
        loss_val = float(loss_a.detach())
        if not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite loss ({loss_val}) on {sid!r}")
        primary = _detached_pair(out)
        loss_a.backward()
        del out, loss_a, ref_eval

        # B. Replay only the reference-side derivatives of Δρ and ΔF
        # with identical probes and force labels.
        if ctx.ref_prep is not None:
            ref_live = self._forward_reference(ctx)
            loss_b, _ = self._sample_loss(ctx, primary, ref_live, reference_only=True)
            if not torch.isfinite(loss_b.detach()):
                raise RuntimeError(f"Non-finite reference loss on {sid!r}")
            if loss_b.requires_grad:
                loss_b.backward()
            del ref_live, loss_b
        return self._finalize_optimizer_step(sid, loss_val, metrics)

    def _est_eqv3_edges(self, sid: str) -> float:
        atoms = self.prepared[sid].raw.atoms
        n = len(atoms)
        vol = max(abs(float(np.linalg.det(atoms.cell.array))), 1.0)
        per_atom = min(300.0, (n / vol) * 904.78)
        return n * per_atom

    def _precheck_candidates(self) -> dict[str, int]:
        """Select extreme edges, site count, and actual G-by-site size in each pool."""
        hartree = getattr(getattr(self.model.bridge, "flow_refiner", None), "hartree", None)
        counts: dict[bytes, int] = {}

        def screening_size(sid: str) -> int:
            if hartree is None:
                return 0
            prep = self.prepared[sid]
            cell = prep.graph.cell
            key = cell.numpy().tobytes()
            if key not in counts:
                # Use the solver's cutoff and enumeration, including for skewed cells.
                counts[key] = len(hartree._reciprocal_vectors(cell)[0])
            return counts[key] * len(prep.raw.atoms)

        candidates = {}
        for paired in (True, False):
            pool = [s for s in self.train_ids if (self.prepared[s].raw.ref_id is not None) == paired]
            if pool:
                for criterion in (self._est_eqv3_edges, lambda s: len(self.prepared[s].raw.atoms), screening_size):
                    sid = max(pool, key=criterion)
                    candidates[sid] = screening_size(sid)
        return candidates

    def run_worst_case_vram_precheck(self) -> None:
        """Exercise real updates, rolling back optimizer, gradients, modes, history and RNGs."""
        saved_model = self.model.state_dict()
        # Retain state_dict's module version metadata for load_state_dict.
        for key, value in saved_model.items():
            saved_model[key] = _cpu_snapshot(value)
        saved_grads = {p: _cpu_snapshot(p.grad) for p in self.model.parameters() if p.grad is not None}
        saved_opt = _cpu_snapshot(self.optimizer.state_dict())
        saved_sched = copy.deepcopy(self.scheduler.state_dict())
        modes = {m: m.training for m in self.model.modules()}
        generators = (self.probe_rng, self.shuffle_rng)
        states = [copy.deepcopy(rng.bit_generator.state) for rng in generators]

        cuda = torch.device(self.dev).type == "cuda"
        # fork_rng saves the CPU generator and all CUDA device generators.
        with torch.random.fork_rng(devices=range(torch.cuda.device_count())):
            try:
                for sid, gn in self._precheck_candidates().items():
                    if cuda:
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats(self.dev)
                    metrics = self.step_sample(sid)
                    peak = ""
                    if cuda:
                        allocated = torch.cuda.max_memory_allocated(self.dev) / 1024**3
                        reserved = torch.cuda.max_memory_reserved(self.dev) / 1024**3
                        peak = f" | peak allocated={allocated:.2f} GiB reserved={reserved:.2f} GiB"
                    prep = self.prepared[sid]
                    print(
                        f"[VRAM Precheck] PASSED {sid} (natoms={len(prep.raw.atoms)}, "
                        f"edges4A={prep.graph.edge_index.shape[1]}, G*atoms={gn}, "
                        f"paired={prep.raw.ref_id is not None}) | loss={metrics['loss']:.4f}{peak}",
                        flush=True,
                    )
            finally:
                self.optimizer.zero_grad(set_to_none=True)
                self.model.load_state_dict(saved_model)
                for p, grad in saved_grads.items():
                    p.grad = grad.to(p.device)
                self.optimizer.load_state_dict(saved_opt)
                self.scheduler.load_state_dict(saved_sched)
                for module, training in modes.items():
                    module.training = training
                for rng, state in zip(generators, states):
                    rng.bit_generator.state = state
                if cuda:
                    torch.cuda.empty_cache()

    @torch.no_grad()
    def evaluate_split(self, eval_ids: list[str], prefix: str = "val") -> dict[str, float]:
        """Aggregate once per frame. Each domain with a label gets one vote for that metric."""
        aggregate = defaultdict(list)
        by_domain = defaultdict(lambda: defaultdict(list))
        errors = {}
        paired = {}
        for sid, metrics, force_error in self._evaluate_frames(eval_ids):
            raw = self.prepared[sid].raw
            domain = raw.domain or "unspecified"
            for name, value in metrics.items():
                aggregate[name].append(value)
                if name in ("force_mae", "density_pct"):
                    by_domain[name][domain].append(value)
            if force_error is not None:
                errors[sid] = force_error
                if raw.ref_id is not None and self.prepared[raw.ref_id].raw.forces is not None:
                    paired[sid] = (raw.ref_id, domain)

        # A held-out displacement can point at a train reference. Evaluate that
        # reference once, without counting it as an extra validation frame.
        for sid, (ref_id, domain) in paired.items():
            if ref_id not in errors:
                ref = self.prepared[ref_id]
                ref_out = self.model.forward_graph(ref.graph_on(self.dev, self.dtype), compute_forces=True)
                errors[ref_id] = ref_out["forces"].detach() - self._force_target(ref.raw)
                del ref_out
            delta_error = float((errors[sid] - errors[ref_id]).abs().mean())
            aggregate["delta_force_mae"].append(delta_error)
            by_domain["delta_force_mae"][domain].append(delta_error)

        result = {f"{prefix}_{k}": float(np.mean(v)) for k, v in aggregate.items()}
        for name, groups in by_domain.items():
            means = []
            for domain, values in groups.items():
                mean = float(np.mean(values))
                result[f"{prefix}_domain/{domain}/{name}"] = mean
                means.append(mean)
            result[f"{prefix}_balanced_{name}"] = float(np.mean(means))
        return result

    def provenance(self) -> dict[str, Any]:
        config = asdict(self.cfg)
        return dict(
            **self.run_metadata,
            train_config=config,
            anchor_count=len(self.anchors),
            sampling=dict(
                core_oversample=self.core_oversample,
                core_steps=len(self.core_ids),
                density_and_mix_steps=len(self.density_and_mix_ids),
                bulk_per_epoch=self.bulk_per_epoch,
                bulk_pool=len(self.bulk_force_ids),
                total_steps=self.scheduler.T_max,
            ),
        )

    def fit(self, save_path: str | Path | None = None) -> list[dict[str, float]]:
        self.run_worst_case_vram_precheck()
        history: list[dict[str, float]] = []
        best_joint = best_balanced = float("inf")
        provenance = self.provenance()

        bulk_perm: list[str] = []
        bulk_cursor = 0

        for ep in range(1, self.cfg.epochs + 1):
            t_ep = time.time()
            self.refresh_reference_cache()

            chosen_bulk: list[str] = []
            while len(chosen_bulk) < self.bulk_per_epoch and self.bulk_force_ids:
                if bulk_cursor >= len(bulk_perm):
                    bulk_perm = [
                        self.bulk_force_ids[i]
                        for i in self.shuffle_rng.permutation(len(self.bulk_force_ids)).tolist()
                    ]
                    bulk_cursor = 0
                take = min(self.bulk_per_epoch - len(chosen_bulk), len(bulk_perm) - bulk_cursor)
                chosen_bulk.extend(bulk_perm[bulk_cursor : bulk_cursor + take])
                bulk_cursor += take

            epoch_ids = list(self.core_ids) + list(self.density_and_mix_ids) + chosen_bulk
            perm = self.shuffle_rng.permutation(len(epoch_ids)).tolist()

            ep_stats: dict[str, list[float]] = {}
            half = max(1, len(perm) // 2)
            for step_i, idx in enumerate(perm):
                if step_i == half:
                    self.refresh_reference_cache()
                m = self.step_sample(epoch_ids[idx])
                for k, v in m.items():
                    ep_stats.setdefault(k, []).append(v)
                if (step_i + 1) % 500 == 0 or step_i == 0:
                    cur_f = 1000.0 * float(np.mean(ep_stats.get("force_mae", [0.0])))
                    cur_df = 1000.0 * float(np.mean(ep_stats.get("delta_force_mae", [0.0])))
                    cur_r = float(np.mean(ep_stats.get("density_pct", [0.0])))
                    print(
                        f"    [Ep {ep:02d} step {step_i+1}/{len(perm)}] "
                        f"train_F={cur_f:.2f} meV/A | train_dF={cur_df:.2f} meV/A | train_rho={cur_r:.3f}% "
                        f"({time.time()-t_ep:.0f}s)",
                        flush=True,
                    )

            summary = {k: float(np.mean(v)) for k, v in ep_stats.items()}
            summary["epoch"] = float(ep)
            summary["training_wall_sec"] = round(time.time() - t_ep, 2)
            val_metrics = self.evaluate_validation()
            for m_key, m_val in (*summary.items(), *val_metrics.items()):
                if not math.isfinite(float(m_val)):
                    raise RuntimeError(f"Non-finite metric {m_key!r}={m_val} at epoch {ep}")
            summary.update(val_metrics)

            # Keep the historical joint score. Macro-average each available
            # metric separately so missing labels never count as zeros.
            joint = 1000 * val_metrics.get("val_force_mae", 0.0) + 4 * val_metrics.get("val_density_pct", 0.0)
            balanced = (
                1000 * val_metrics.get("val_balanced_force_mae", 0.0)
                + 1000 * val_metrics.get("val_balanced_delta_force_mae", 0.0)
                + 4 * val_metrics.get("val_balanced_density_pct", 0.0)
            )
            if "val_force_mae" not in val_metrics and "val_density_pct" not in val_metrics:
                joint = balanced = summary["loss"]
            if not math.isfinite(joint) or not math.isfinite(balanced):
                raise RuntimeError(f"Non-finite checkpoint selection score at epoch {ep}")
            summary.update(val_joint_score=joint, val_balanced_score=balanced)
            summary["epoch_wall_sec"] = round(time.time() - t_ep, 2)
            history.append(summary)
            extra = dict(**provenance, epoch=ep, metrics=summary)
            if joint <= best_joint:
                best_joint = joint
                if save_path is not None:
                    self.model.save_checkpoint(save_path, extra=dict(**extra, selection="joint"))
            if balanced <= best_balanced:
                best_balanced = balanced
                if save_path is not None:
                    self.model.save_checkpoint(_balanced_path(save_path), extra=dict(**extra, selection="balanced"))
            print(
                f"  [Epoch {ep:02d}/{self.cfg.epochs:02d}] loss={summary['loss']:.4f} | "
                f"joint={joint:.4f} balanced={balanced:.4f} ({summary['epoch_wall_sec']:.1f}s) "
                f"| {json.dumps(val_metrics, sort_keys=True)}",
                flush=True,
            )
        return history


def _load_model(args: argparse.Namespace) -> tuple[PxDEPCModel, dict[str, Any]]:
    inputs = dict(eqv3_checkpoint=args.eqv3, eden_yaml_path=args.eden_yaml, device=args.device)
    if args.resume_ckpt:
        # Full EPC checkpoints strictly restore the decoder. The optimizer and
        # learning-rate schedule are deliberately fresh for fine-tuning.
        model = PxDEPCModel.from_checkpoint(args.resume_ckpt, **inputs)
        warm_info = dict(loaded_decoder=True, source="epc", path=args.resume_ckpt)
    else:
        config = PxDEPCConfig(backbone_type="eqv3", eqv3_train_mode="frozen", decoder_type="edengnn")
        model = PxDEPCModel(config=config, **inputs)
        warm_info = model.load_pxd_bridge_checkpoint(args.pxd_weights)
        warm_info.update(source="bridge", path=args.pxd_weights)
    if not warm_info.get("loaded_decoder", False) and not args.allow_missing_decoder:
        raise ValueError("Decoder weights missing from warm start. Use --allow-missing-decoder to opt in.")
    warm_info["sha256"] = _sha256_file(warm_info["path"])
    if model.config.backbone_type == "eqv3":
        install_frozen_eqv3_jvp_forward_graph(model)
        blocks = enable_dual_parity_safe_eqv3_checkpointing(model)
        print(f"Enabled frozen EqV3 JVP and Wigner-safe checkpointing on {blocks} blocks.", flush=True)
    return model, warm_info


def _sample_inventory(samples) -> dict[str, Any]:
    by_id = {s.sample_id: s for s in samples}
    labels = Counter()
    for s in samples:
        ref = by_id.get(s.ref_id)
        for name in ("energy", "forces", "stress", "deform_density", "dos_ef"):
            labels[name] += int(getattr(s, name) is not None)
        labels["joint_force_density"] += int(s.forces is not None and s.deform_density is not None)
        labels["paired"] += int(ref is not None)
        labels["paired_forces"] += int(ref is not None and s.forces is not None and ref.forces is not None)
        labels["paired_density"] += int(
            ref is not None and s.deform_density is not None and ref.deform_density is not None
        )
    return dict(
        total_samples=len(samples),
        splits=dict(Counter(s.split for s in samples)),
        domains=dict(Counter(s.domain or "unspecified" for s in samples)),
        labels=dict(labels),
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--expected-manifest-sha256")
    ap.add_argument("--out-ckpt", required=True)
    ap.add_argument("--results-out", required=True)
    ap.add_argument("--eqv3")
    ap.add_argument("--eden-yaml")
    start = ap.add_mutually_exclusive_group(required=True)
    start.add_argument("--pxd-weights", help="Upstream PxD-Bridge / Flow weights")
    start.add_argument("--resume-ckpt", help="Warm-start a full EPC model with a fresh optimizer and schedule")
    ap.add_argument("--allow-missing-decoder", action="store_true")
    ap.add_argument("--epochs", type=int, default=18)
    ap.add_argument("--bulk-per-epoch", type=int, default=4000)
    ap.add_argument("--probes", type=int, default=1024)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)
    if args.epochs < 1 or args.bulk_per_epoch < 0 or args.probes < 1:
        ap.error("epochs and probes must be positive and bulk-per-epoch must be nonnegative")

    t0 = time.perf_counter()
    digest = _sha256_file(args.manifest)
    if digest is None:
        raise FileNotFoundError(args.manifest)
    if args.expected_manifest_sha256 is not None and args.expected_manifest_sha256.lower() != digest:
        raise ValueError(f"Manifest SHA-256 mismatch: expected {args.expected_manifest_sha256}, found {digest}")
    if args.pxd_weights and not (args.eqv3 and args.eden_yaml):
        ap.error("--pxd-weights requires --eqv3 and --eden-yaml")

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    model, warm_info = _load_model(args)
    samples = load_samples_from_manifest(args.manifest, trust_deform_npz=True)
    inventory = _sample_inventory(samples)
    print(f"Manifest {args.manifest} SHA-256={digest} | {json.dumps(inventory)}", flush=True)
    config = EPCTrainConfig(
        epochs=args.epochs,
        probes_per_step=args.probes,
        seed=args.seed,
        select_metric="joint",
    )
    trainer = StratifiedMultiDomainEPCTrainer(
        model, samples, config, dtype=next(model.bridge.parameters()).dtype,
        bulk_per_epoch=args.bulk_per_epoch,
    )
    trainer.run_metadata = dict(
        arguments=vars(args),
        manifest=str(Path(args.manifest).resolve()),
        manifest_sha256=digest,
        trust_deform_npz=True,
        inventory=inventory,
        warm_start=warm_info,
        model_config=asdict(model.config),
        model_provenance=dict(model._init_provenance),
        dtype=str(trainer.dtype),
        script_sha256=_sha256_file(__file__),
    )
    print(f"Warm start {warm_info}", flush=True)
    history = trainer.fit(save_path=args.out_ckpt)

    # Reload in place to avoid keeping two complete backbones on the device.
    trainer.optimizer.zero_grad(set_to_none=True)
    model.load_epc_checkpoint(args.out_ckpt)
    final_val = trainer.evaluate_validation()
    final_test = trainer.evaluate_test()
    balanced = _balanced_path(args.out_ckpt)
    payload = dict(
        **trainer.provenance(),
        checkpoint=args.out_ckpt,
        checkpoint_sha256=_sha256_file(args.out_ckpt),
        balanced_checkpoint=str(balanced),
        balanced_checkpoint_sha256=_sha256_file(balanced),
        total_samples=len(samples),
        total_wall_sec=round(time.perf_counter() - t0, 2),
        final_val_metrics=final_val,
        final_blind_test_metrics=final_test,
        history=history,
    )
    results = Path(args.results_out)
    results.parent.mkdir(parents=True, exist_ok=True)
    results.write_text(json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8")
    print(f"STAGE 1 COMPLETE -> {args.out_ckpt}, {balanced} | test_metrics={json.dumps(final_test)}", flush=True)


if __name__ == "__main__":
    main()
