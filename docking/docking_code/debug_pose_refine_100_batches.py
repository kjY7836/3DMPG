from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from typing import Dict, Iterable

import numpy as np
import torch
from torch import amp
from torch.utils.data import DataLoader
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from docking.docking_code.geometry import per_graph_rmsd
from docking.docking_code.losses import pose_refine_loss
from docking.docking_code.modeling import DockingBackbone, PoseRefineModel
from docking.docking_code.pose_dataset import (
    PoseGroupBatchSampler,
    PoseLmdbDataset,
    collate_pose_samples,
)


def _default_unified_init() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "unified_init.pt")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Debug pose refine for a fixed number of batches (default 500: enough to see lr=1e-4 + "
            "grad_accum trends; do not judge stability from 100 batches alone)."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--data_root", type=str, default="docking/data/protein_ligand_binding_pose_prediction")
    p.add_argument("--train_lmdb", type=str, default="")
    p.add_argument("--output_csv", type=str, default="checkpoints/pose_refine_500batch_debug.csv")
    p.add_argument("--max_batches", type=int, default=500)
    p.add_argument("--gpu", type=int, default=1, help="默认 1；单卡环境可传 --gpu 0")
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight_decay", type=float, default=5e-3)
    p.add_argument(
        "--lr_warmup_ratio",
        type=float,
        default=0.02,
        help="warmup 步数 = floor(ratio * 总 optimizer 步数)，再截断到 total；默认 2%%",
    )
    p.add_argument("--lr_decay", type=str, default="cosine", choices=["none", "cosine", "linear"])
    p.add_argument("--lr_min_ratio", type=float, default=0.2)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--unified_init", type=str, default=_default_unified_init())
    p.add_argument("--no_unified_init", action="store_true")

    p.add_argument("--max_step", type=float, default=1.5)
    p.add_argument("--refine_steps", type=int, default=4)
    p.add_argument(
        "--refine_update",
        type=str,
        default="ligand_rigid_flex_equiv",
        choices=["ligand_rigid_equiv", "ligand_rigid_flex_equiv", "atom_mlp"],
    )
    p.add_argument("--use_rigid_head", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--coarse_fallback", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--flex_residual_scale", type=float, default=0.3)
    p.add_argument("--max_flex_step", type=float, default=0.5)
    p.add_argument("--num_cross_layers", type=int, default=3)

    p.add_argument("--candidate_source", type=str, default="stored")
    p.add_argument("--native_pose_train", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--shuffle_within_complex", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--random_sample_decoys_per_epoch", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--decoy_bucket_sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stored* 抽样时按 RMSD 分桶优先抽 near/hard，再少量 far；用于避免 debug batch 几乎全是 far。",
    )
    p.add_argument("--bucket_near_max", type=float, default=6.0)
    p.add_argument("--bucket_hard_max", type=float, default=15.0)
    p.add_argument("--near_decoys_per_complex", type=int, default=2)
    p.add_argument("--hard_decoys_per_complex", type=int, default=6)
    p.add_argument("--far_decoys_per_complex", type=int, default=2)
    p.add_argument(
        "--min_stored_direct_decoys_per_complex",
        type=int,
        default=2,
        help="若 >0，则只保留至少有这么多个 stored decoy 的 complex，stored decoy RMSD 需 <= stored_direct_rmsd_cutoff。",
    )
    p.add_argument("--stored_direct_rmsd_cutoff", type=float, default=15.0)
    p.add_argument("--min_decoys_per_complex", type=int, default=1)
    p.add_argument("--max_decoys_per_complex", type=int, default=10)
    p.add_argument(
        "--normalize_by_pocket_center",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="同时平移 ligand/pocket/holo 坐标，使 apo pocket center 位于原点；不改变 RMSD 或相对距离。",
    )
    p.add_argument("--complexes_per_batch", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)

    p.add_argument("--dist_dmax", type=float, default=8.0)
    p.add_argument("--cross_dist_threshold", type=float, default=8.0)
    p.add_argument("--refine_candidate_loss_mode", type=str, default="softmin", choices=["mean", "min", "softmin"])
    p.add_argument("--refine_softmin_tau", type=float, default=30.0)
    p.add_argument("--near_rmsd_cutoff", type=float, default=15.0)
    p.add_argument("--lambda_far_refine", type=float, default=0.0)
    p.add_argument("--far_loss_cap", type=float, default=20.0)
    p.add_argument("--lambda_cross_matrix", type=float, default=1.0)
    p.add_argument("--lambda_holo_matrix", type=float, default=0.3)
    p.add_argument("--lambda_coord", type=float, default=1.0)
    p.add_argument("--lambda_native_keep", type=float, default=0.0)
    p.add_argument("--lambda_aux_cross_dist", type=float, default=0.5)
    p.add_argument("--lambda_aux_holo_dist", type=float, default=0.5)
    p.add_argument("--aux_cross_dist_norm", type=float, default=8.0)
    p.add_argument("--aux_holo_dist_norm", type=float, default=20.0)
    p.add_argument("--aux_holo_dist_cap", type=float, default=20.0)
    p.add_argument("--aux_cross_dist_threshold", type=float, default=8.0)
    p.add_argument("--aux_max_cross_pairs_per_graph", type=int, default=1024)
    p.add_argument("--aux_max_holo_pairs_per_graph", type=int, default=1024)
    p.add_argument("--coord_loss_beta", type=float, default=1.0)
    return p.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _device(gpu: int | None) -> torch.device:
    if gpu is not None and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _train_lmdb_path(args: argparse.Namespace) -> str:
    if args.train_lmdb:
        return _resolve_path(args.train_lmdb)
    return _resolve_path(os.path.join(args.data_root, "train.lmdb"))


def _resolve_path(path: str) -> str:
    p = str(path).strip()
    if not p or os.path.isabs(p) or os.path.exists(p):
        return p
    rooted = os.path.join(_ROOT, p)
    rooted_parent = os.path.dirname(rooted) or _ROOT
    if os.path.exists(rooted) or os.path.isdir(rooted_parent) or not os.path.dirname(p):
        return rooted
    return p


def _make_train_loader(args: argparse.Namespace, device: torch.device) -> tuple[PoseLmdbDataset, DataLoader]:
    print(
        "debug data: "
        f"candidate_source={args.candidate_source} "
        f"native_pose_train={bool(args.native_pose_train)} "
        f"max_decoys_per_complex={int(args.max_decoys_per_complex)} "
        f"bucket_sampling={bool(args.decoy_bucket_sampling)} "
        f"bucket_targets=near:{int(args.near_decoys_per_complex)} hard:{int(args.hard_decoys_per_complex)} far:{int(args.far_decoys_per_complex)} "
        f"stored_direct_filter={int(args.min_stored_direct_decoys_per_complex)}@{float(args.stored_direct_rmsd_cutoff):.1f}A "
        f"normalize_by_pocket_center={bool(args.normalize_by_pocket_center)}"
    )
    ds = PoseLmdbDataset(
        _train_lmdb_path(args),
        candidates_per_complex=6,
        seed=args.seed,
        native_pose_candidate=bool(args.native_pose_train),
        pose_label_mode="rmsd",
        candidate_source=str(args.candidate_source),
        shuffle_within_complex=bool(args.shuffle_within_complex),
        min_decoys_per_complex=int(args.min_decoys_per_complex),
        max_decoys_per_complex=int(args.max_decoys_per_complex),
        random_sample_decoys_per_epoch=bool(args.random_sample_decoys_per_epoch),
        decoy_bucket_sampling=bool(args.decoy_bucket_sampling),
        bucket_near_max=float(args.bucket_near_max),
        bucket_hard_max=float(args.bucket_hard_max),
        near_decoys_per_complex=int(args.near_decoys_per_complex),
        hard_decoys_per_complex=int(args.hard_decoys_per_complex),
        far_decoys_per_complex=int(args.far_decoys_per_complex),
        min_stored_direct_decoys_per_complex=int(args.min_stored_direct_decoys_per_complex),
        stored_direct_rmsd_cutoff=float(args.stored_direct_rmsd_cutoff),
        normalize_by_pocket_center=bool(args.normalize_by_pocket_center),
    )
    ds.set_epoch(0)
    groups = ds.group_flat_indices()
    loader = DataLoader(
        ds,
        batch_sampler=PoseGroupBatchSampler(
            groups,
            complexes_per_batch=int(args.complexes_per_batch),
            shuffle=True,
            seed=int(args.seed),
        ),
        num_workers=max(0, int(args.num_workers)),
        pin_memory=device.type == "cuda",
        collate_fn=collate_pose_samples,
    )
    return ds, loader


def _grad_norm(parameters: Iterable[torch.nn.Parameter]) -> float:
    sq = 0.0
    for p in parameters:
        if p.grad is None:
            continue
        g = p.grad.detach().float()
        sq += float(g.pow(2).sum().item())
    return float(sq ** 0.5)


def _mask_mean(values: torch.Tensor, mask: torch.Tensor) -> float:
    if values.numel() == 0 or mask.numel() != values.numel() or not mask.any():
        return 0.0
    return float(values[mask].float().mean().item())


def _lr_scale(step_idx: int, total_steps: int, warmup_steps: int, decay: str, min_ratio: float) -> float:
    min_ratio = float(max(0.0, min(1.0, min_ratio)))
    warmup_steps = max(0, int(warmup_steps))
    total_steps = max(1, int(total_steps))
    step = max(0, min(int(step_idx), total_steps))
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    if decay == "none":
        return 1.0
    decay_steps = max(1, total_steps - warmup_steps)
    t = float(max(0, step - warmup_steps)) / float(decay_steps)
    t = min(max(t, 0.0), 1.0)
    if decay == "linear":
        return min_ratio + (1.0 - min_ratio) * (1.0 - t)
    # cosine
    return min_ratio + 0.5 * (1.0 - min_ratio) * (1.0 + math.cos(math.pi * t))


def _set_lr(opt: torch.optim.Optimizer, lr: float) -> None:
    for group in opt.param_groups:
        group["lr"] = float(lr)


def _csv_fields() -> list[str]:
    return [
        "batch",
        "optimizer_step",
        "loss",
        "cross_matrix_loss",
        "holo_matrix_loss",
        "coord_loss",
        "native_keep_loss",
        "aux_cross_dist_loss",
        "aux_holo_dist_loss",
        "n_aux_cross_dist",
        "n_aux_holo_dist",
        "near_refine_loss",
        "far_refine_loss",
        "far_refine_capped_loss",
        "n_near_refine",
        "n_far_refine",
        "n_direct_refine",
        "num_pose_graphs",
        "num_lig_atoms",
        "num_pocket_atoms",
        "num_cross_pairs",
        "input_rmsd_mean",
        "input_rmsd_median",
        "refined_rmsd_mean",
        "refined_rmsd_median",
        "native_refined_rmsd_mean",
        "near_refined_rmsd_mean",
        "far_refined_rmsd_mean",
        "grad_norm",
        "lr",
        "cuda_allocated_gb",
        "cuda_reserved_gb",
        "cuda_max_allocated_gb",
    ]


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    seed_all(int(args.seed))
    device = _device(args.gpu)
    print(f"device: {device}")

    _, loader = _make_train_loader(args, device)
    model = PoseRefineModel(
        DockingBackbone(
            interface_cutoff=float(args.dist_dmax),
            num_cross_layers=int(args.num_cross_layers),
            use_gradient_checkpointing=bool(args.gradient_checkpointing),
        ),
        max_step=float(args.max_step),
        refine_steps=int(args.refine_steps),
        refine_update=str(args.refine_update),
        use_rigid_head=bool(args.use_rigid_head),
        coarse_fallback=bool(args.coarse_fallback),
        flex_residual_scale=float(args.flex_residual_scale),
        max_flex_step=float(args.max_flex_step),
        aux_cross_dist_threshold=float(args.aux_cross_dist_threshold),
        aux_max_cross_pairs_per_graph=int(args.aux_max_cross_pairs_per_graph),
        aux_max_holo_pairs_per_graph=int(args.aux_max_holo_pairs_per_graph),
        aux_pair_dist_norm=float(max(args.aux_cross_dist_norm, args.aux_holo_dist_norm)),
    ).to(device)
    if not args.no_unified_init and args.unified_init and os.path.isfile(args.unified_init):
        model.backbone.load_towers_from_unified_checkpoint(args.unified_init, strict=False)
        print(f"loaded unified init: {args.unified_init}")
    model.backbone.set_refine_stage("C")
    model.train()

    opt = torch.optim.AdamW(model.parameters(), lr=float(args.lr), weight_decay=float(args.weight_decay))
    scaler = amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"))
    accum_steps = max(1, int(args.grad_accum_steps))
    total_optimizer_steps = max(1, math.ceil(max(1, int(args.max_batches)) / float(accum_steps)))
    ratio = float(max(0.0, min(1.0, args.lr_warmup_ratio)))
    warmup_steps = min(total_optimizer_steps, max(0, int(total_optimizer_steps * ratio)))
    print(
        f"lr schedule: base_lr={float(args.lr):.3g} warmup_ratio={ratio:.4g} warmup_steps={warmup_steps} "
        f"decay={args.lr_decay} min_ratio={float(args.lr_min_ratio):.3g} total_opt_steps={total_optimizer_steps}"
    )

    out_csv = _resolve_path(str(args.output_csv))
    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    fields = _csv_fields()
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()
    print(f"debug CSV: {out_csv}")

    opt.zero_grad(set_to_none=True)
    optimizer_step = 0
    max_batches = max(1, int(args.max_batches))
    init_scale = _lr_scale(
        optimizer_step,
        total_optimizer_steps,
        warmup_steps,
        str(args.lr_decay),
        float(args.lr_min_ratio),
    )
    _set_lr(opt, float(args.lr) * init_scale)
    pbar = tqdm(loader, total=max_batches, desc="debug-refine")
    for batch_i, batch in enumerate(pbar, start=1):
        if batch_i > max_batches:
            break
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        lig = batch["lig"].to(device, non_blocking=True)
        pkt = batch["pocket"].to(device, non_blocking=True)
        holo = batch["holo_pos"].to(device, non_blocking=True)
        holo_pocket = batch["holo_pocket_pos"].to(device, non_blocking=True)
        input_rmsd = batch["rmsd"].to(device, non_blocking=True)
        is_native = batch["is_native"].to(device, non_blocking=True).bool()
        complex_index = batch["complex_index"].to(device, non_blocking=True)
        bsz = int(lig.batch.max().item()) + 1 if lig.batch.numel() > 0 else 1

        with amp.autocast(device.type, enabled=scaler.is_enabled()):
            out = model(lig, pkt, holo, holo_pocket)
            loss, md = pose_refine_loss(
                out,
                holo,
                holo_pocket,
                lig.batch,
                pkt.batch,
                bsz,
                complex_index=complex_index,
                is_native=is_native,
                input_rmsd=input_rmsd,
                near_rmsd_cutoff=float(args.near_rmsd_cutoff),
                lambda_far_refine=float(args.lambda_far_refine),
                far_loss_cap=float(args.far_loss_cap),
                lambda_cross_matrix=float(args.lambda_cross_matrix),
                lambda_holo_matrix=float(args.lambda_holo_matrix),
                lambda_coord=float(args.lambda_coord),
                lambda_native_keep=float(args.lambda_native_keep),
                lambda_aux_cross_dist=float(args.lambda_aux_cross_dist),
                lambda_aux_holo_dist=float(args.lambda_aux_holo_dist),
                aux_cross_dist_norm=float(args.aux_cross_dist_norm),
                aux_holo_dist_norm=float(args.aux_holo_dist_norm),
                aux_holo_dist_cap=float(args.aux_holo_dist_cap),
                cross_dist_threshold=float(args.cross_dist_threshold),
                candidate_loss_mode=str(args.refine_candidate_loss_mode),
                softmin_tau=float(args.refine_softmin_tau),
                coord_loss_beta=float(args.coord_loss_beta),
            )

        if not torch.isfinite(loss):
            raise RuntimeError(f"non-finite loss at batch {batch_i}: {float(loss.detach().cpu())}")
        loss_to_backward = loss / float(accum_steps)
        if scaler.is_enabled():
            scaler.scale(loss_to_backward).backward()
        else:
            loss_to_backward.backward()

        do_step = batch_i % accum_steps == 0 or batch_i == max_batches
        if do_step:
            lr_scale = _lr_scale(
                optimizer_step,
                total_optimizer_steps,
                warmup_steps,
                str(args.lr_decay),
                float(args.lr_min_ratio),
            )
            _set_lr(opt, float(args.lr) * lr_scale)
            if scaler.is_enabled():
                scaler.unscale_(opt)
            grad_norm = _grad_norm(model.parameters())
            if not math.isfinite(float(grad_norm)):
                print(f"warning: skip optimizer step with non-finite grad_norm={grad_norm} at batch {batch_i}")
                opt.zero_grad(set_to_none=True)
                if scaler.is_enabled():
                    scaler.update()
                optimizer_step += 1
            elif float(args.max_grad_norm) > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.max_grad_norm))
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                optimizer_step += 1
            else:
                if scaler.is_enabled():
                    scaler.step(opt)
                    scaler.update()
                else:
                    opt.step()
                opt.zero_grad(set_to_none=True)
                optimizer_step += 1
        else:
            grad_norm = _grad_norm(model.parameters())

        with torch.no_grad():
            refined_rmsd = per_graph_rmsd(out["lig_pos_refined"], holo, lig.batch, bsz).detach()
            decoy = ~is_native
            near = decoy & (input_rmsd <= float(args.near_rmsd_cutoff))
            far = decoy & (input_rmsd > float(args.near_rmsd_cutoff))
            cuda_alloc = cuda_reserved = cuda_peak = 0.0
            if device.type == "cuda":
                cuda_alloc = torch.cuda.memory_allocated(device) / (1024 ** 3)
                cuda_reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
                cuda_peak = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            row: Dict[str, float | int] = {
                "batch": batch_i,
                "optimizer_step": optimizer_step,
                "loss": float(loss.detach().float().cpu().item()),
                "cross_matrix_loss": float(md.get("loss_cross_matrix", 0.0)),
                "holo_matrix_loss": float(md.get("loss_holo_matrix", 0.0)),
                "coord_loss": float(md.get("loss_coord", 0.0)),
                "native_keep_loss": float(md.get("loss_native_keep", 0.0)),
                "aux_cross_dist_loss": float(md.get("loss_aux_cross_dist", 0.0)),
                "aux_holo_dist_loss": float(md.get("loss_aux_holo_dist", 0.0)),
                "n_aux_cross_dist": float(md.get("n_aux_cross_dist", 0.0)),
                "n_aux_holo_dist": float(md.get("n_aux_holo_dist", 0.0)),
                "near_refine_loss": float(md.get("loss_near_refine", 0.0)),
                "far_refine_loss": float(md.get("loss_far_refine", 0.0)),
                "far_refine_capped_loss": float(md.get("loss_far_refine_capped", 0.0)),
                "n_near_refine": float(md.get("n_near_refine", 0.0)),
                "n_far_refine": float(md.get("n_far_refine", 0.0)),
                "n_direct_refine": float(md.get("n_direct_refine", 0.0)),
                "num_pose_graphs": int(bsz),
                "num_lig_atoms": int(lig.pos.size(0)),
                "num_pocket_atoms": int(pkt.pos.size(0)),
                "num_cross_pairs": int(out.get("pair_feat").size(0)) if out.get("pair_feat") is not None else 0,
                "input_rmsd_mean": float(input_rmsd.float().mean().item()),
                "input_rmsd_median": float(input_rmsd.float().median().item()),
                "refined_rmsd_mean": float(refined_rmsd.float().mean().item()),
                "refined_rmsd_median": float(refined_rmsd.float().median().item()),
                "native_refined_rmsd_mean": _mask_mean(refined_rmsd, is_native),
                "near_refined_rmsd_mean": _mask_mean(refined_rmsd, near),
                "far_refined_rmsd_mean": _mask_mean(refined_rmsd, far),
                "grad_norm": float(grad_norm),
                "lr": float(opt.param_groups[0].get("lr", 0.0)),
                "cuda_allocated_gb": float(cuda_alloc),
                "cuda_reserved_gb": float(cuda_reserved),
                "cuda_max_allocated_gb": float(cuda_peak),
            }
        with open(out_csv, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)
        pbar.set_postfix(
            loss=f"{row['loss']:.4g}",
            in_rmsd=f"{row['input_rmsd_mean']:.3g}",
            out_rmsd=f"{row['refined_rmsd_mean']:.3g}",
            near=int(row["n_near_refine"]),
            far=int(row["n_far_refine"]),
            mem=f"{row['cuda_max_allocated_gb']:.1f}G",
        )

    print(f"done: wrote {min(max_batches, batch_i)} rows to {out_csv}")


if __name__ == "__main__":
    main()
