from __future__ import annotations

import argparse
import csv
import math
import os
import random
import sys
from typing import Dict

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
    ComplexBatchSampler,
    PoseGroupBatchSampler,
    PoseLmdbDataset,
    collate_pose_samples,
    debug_lmdb_record_shapes,
    debug_pose_dataset_rmsd_preview,
)


def _default_unified_init() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "unified_init.pt")


def _per_epoch_checkpoint_path(save_path: str, epoch_1based: int) -> str:
    root, ext = os.path.splitext(str(save_path))
    if not ext:
        ext = ".pt"
    return f"{root}_epoch{int(epoch_1based):03d}{ext}"


def _dataloader_worker_init(_worker_id: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Train docking pose-refine")
    p.add_argument("--data_root", type=str, default="docking/data/protein_ligand_binding_pose_prediction")
    p.add_argument("--train_lmdb", type=str, default="")
    p.add_argument("--valid_lmdb", type=str, default="")
    p.add_argument("--save_path", type=str, default="checkpoints/pose_refine.pt")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument(
        "--num_workers",
        type=int,
        default=0,
        help="DataLoader 子进程数。默认 0 更稳，>0 时会限制 worker 内 BLAS 线程",
    )
    p.add_argument("--lr", type=float, default=3e-5)
    p.add_argument("--weight_decay", type=float, default=5e-3)
    p.add_argument(
        "--lr_warmup_ratio",
        type=float,
        default=0.05,
        help="warmup 步数 = floor(ratio * 总 optimizer 步数)，再截断到 total；默认 5%%",
    )
    p.add_argument("--lr_decay", type=str, default="cosine", choices=["none", "cosine", "linear"])
    p.add_argument("--lr_min_ratio", type=float, default=0.2)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--candidates_per_complex", type=int, default=6)
    p.add_argument("--max_step", type=float, default=1.0)
    p.add_argument("--refine_steps", type=int, default=4)
    p.add_argument("--num_cross_layers", type=int, default=3)
    p.add_argument("--unified_init", type=str, default=_default_unified_init())
    p.add_argument("--no_unified_init", action="store_true")
    p.add_argument("--dist_dmax", type=float, default=8.0)
    p.add_argument("--cross_dist_threshold", type=float, default=8.0)
    p.add_argument("--refine_candidate_loss_mode", type=str, default="softmin", choices=["mean", "min", "softmin"])
    p.add_argument("--refine_softmin_tau", type=float, default=100.0)
    p.add_argument("--stage_a_epochs", type=int, default=2)
    p.add_argument("--stage_b_epochs", type=int, default=3)
    p.add_argument("--max_grad_norm", type=float, default=1.0)
    p.add_argument("--grad_accum_steps", type=int, default=4)
    p.add_argument("--train_log_csv", type=str, default="checkpoints/pose_refine_train_log.csv")
    p.add_argument("--train_log_every", type=int, default=100)
    p.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="双塔 EMolGNet 每层启用 activation checkpoint，显著减显存、训练变慢",
    )
    p.add_argument(
        "--native_pose_train",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="legacy 模式下训练集 candidate0 使用 holo；stored_plus_native 模式由 candidate_source 控制",
    )
    p.add_argument("--native_pose_valid", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument(
        "--candidate_source",
        type=str,
        default="stored_plus_native",
        choices=["legacy", "stored", "stored_plus_native", "random_perturb", "mixed"],
    )
    p.add_argument("--val_candidate_source", type=str, default="")
    p.add_argument("--shuffle_within_complex", action="store_true")
    p.add_argument("--min_decoys_per_complex", type=int, default=1)
    p.add_argument("--max_decoys_per_complex", type=int, default=6)
    p.add_argument(
        "--random_sample_decoys_per_epoch",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stored* 模式下每个 epoch 从全部 stored decoys 中随机抽 max_decoys_per_complex 个；验证集固定不抽样",
    )
    p.add_argument(
        "--decoy_bucket_sampling",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="stored* 随机抽样时按 RMSD 分桶优先抽 near/hard，再少量 far，避免训练 batch 被 far decoy 主导。",
    )
    p.add_argument("--bucket_near_max", type=float, default=6.0, help="RMSD <= bucket_near_max 视为 near decoy")
    p.add_argument("--bucket_hard_max", type=float, default=15.0, help="bucket_near_max < RMSD <= bucket_hard_max 视为 hard decoy")
    p.add_argument("--near_decoys_per_complex", type=int, default=2)
    p.add_argument("--hard_decoys_per_complex", type=int, default=3)
    p.add_argument("--far_decoys_per_complex", type=int, default=1)
    p.add_argument(
        "--min_stored_direct_decoys_per_complex",
        type=int,
        default=2,
        help="若 >0，则训练集只保留至少有这么多个 stored direct decoy 的 complex。",
    )
    p.add_argument("--stored_direct_rmsd_cutoff", type=float, default=15.0)
    p.add_argument(
        "--normalize_by_pocket_center",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="同时平移 ligand/pocket/holo 坐标，使 apo pocket center 位于原点；不改变 RMSD 或相对距离。",
    )
    p.add_argument("--complex_batching", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--complexes_per_batch", type=int, default=1)
    p.add_argument("--pose_preview_n", type=int, default=0)
    p.add_argument("--lambda_cross_matrix_start", type=float, default=0.05)
    p.add_argument("--lambda_cross_matrix_end", type=float, default=0.05)
    p.add_argument("--lambda_holo_matrix_start", type=float, default=0.3)
    p.add_argument("--lambda_holo_matrix_end", type=float, default=0.3)
    p.add_argument("--lambda_coord_start", type=float, default=1.0)
    p.add_argument("--lambda_coord_end", type=float, default=1.0)
    p.add_argument("--lambda_native_keep_start", type=float, default=0.0)
    p.add_argument("--lambda_native_keep_end", type=float, default=0.0)
    p.add_argument("--lambda_aux_cross_dist_start", type=float, default=0.5)
    p.add_argument("--lambda_aux_cross_dist_end", type=float, default=0.5)
    p.add_argument("--lambda_aux_holo_dist_start", type=float, default=0.5)
    p.add_argument("--lambda_aux_holo_dist_end", type=float, default=0.5)
    p.add_argument("--aux_cross_dist_norm", type=float, default=8.0)
    p.add_argument("--aux_holo_dist_norm", type=float, default=20.0)
    p.add_argument("--aux_holo_dist_cap", type=float, default=20.0)
    p.add_argument("--aux_cross_dist_threshold", type=float, default=8.0)
    p.add_argument("--aux_max_cross_pairs_per_graph", type=int, default=1024)
    p.add_argument("--aux_max_holo_pairs_per_graph", type=int, default=1024)
    p.add_argument("--coord_loss_beta", type=float, default=1.0)
    p.add_argument("--near_rmsd_cutoff", type=float, default=15.0)
    p.add_argument("--lambda_far_refine", type=float, default=0.0)
    p.add_argument("--far_loss_cap", type=float, default=50.0)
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
    return p.parse_args()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve(path: str, data_root: str, name: str) -> str:
    return path if path else os.path.join(data_root, name)


def _stage_for_epoch(ep: int, args: argparse.Namespace) -> str:
    a = max(0, int(args.stage_a_epochs))
    b = max(0, int(args.stage_b_epochs))
    if ep < a:
        return "A"
    if ep < a + b:
        return "B"
    return "C"


def _linear_epoch_schedule(ep: int, epochs: int, start: float, end: float) -> float:
    if epochs <= 1:
        return float(end)
    t = float(ep) / float(max(1, epochs - 1))
    return float(start) + (float(end) - float(start)) * t


def _epoch_lambdas(ep: int, args: argparse.Namespace) -> Dict[str, float]:
    return {
        "lambda_cross_matrix": _linear_epoch_schedule(
            ep, args.epochs, args.lambda_cross_matrix_start, args.lambda_cross_matrix_end
        ),
        "lambda_holo_matrix": _linear_epoch_schedule(
            ep, args.epochs, args.lambda_holo_matrix_start, args.lambda_holo_matrix_end
        ),
        "lambda_coord": _linear_epoch_schedule(ep, args.epochs, args.lambda_coord_start, args.lambda_coord_end),
        "lambda_native_keep": _linear_epoch_schedule(
            ep, args.epochs, args.lambda_native_keep_start, args.lambda_native_keep_end
        ),
        "lambda_aux_cross_dist": _linear_epoch_schedule(
            ep, args.epochs, args.lambda_aux_cross_dist_start, args.lambda_aux_cross_dist_end
        ),
        "lambda_aux_holo_dist": _linear_epoch_schedule(
            ep, args.epochs, args.lambda_aux_holo_dist_start, args.lambda_aux_holo_dist_end
        ),
    }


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


def _clip_or_check_grad_norm(model: torch.nn.Module, max_norm: float) -> float:
    params = [p for p in model.parameters() if p.grad is not None]
    if not params:
        return 0.0
    limit = float(max_norm) if float(max_norm) > 0.0 else float("inf")
    total = torch.nn.utils.clip_grad_norm_(params, limit)
    return float(total.detach().float().cpu().item())


@torch.no_grad()
def evaluate(model: PoseRefineModel, loader: DataLoader, device: torch.device, use_amp: bool) -> Dict[str, float]:
    model.eval()
    vals = []
    for batch in loader:
        lig = batch["lig"].to(device, non_blocking=True)
        pkt = batch["pocket"].to(device, non_blocking=True)
        holo = batch["holo_pos"].to(device, non_blocking=True)
        with amp.autocast(device.type, enabled=use_amp):
            out = model(lig, pkt)
        bsz = int(lig.batch.max().item()) + 1 if lig.batch.numel() > 0 else 1
        vals.append(per_graph_rmsd(out["lig_pos_refined"], holo, lig.batch, bsz).float().cpu())
    rmsd = torch.cat(vals, dim=0) if vals else torch.empty(0)
    if rmsd.numel() == 0:
        return {"rmsd_mean": 0.0, "rmsd_median": 0.0, "success_2A": 0.0, "success_1A": 0.0}
    return {
        "rmsd_mean": float(rmsd.mean().item()),
        "rmsd_median": float(rmsd.median().item()),
        "success_2A": float((rmsd <= 2.0).float().mean().item()),
        "success_1A": float((rmsd <= 1.0).float().mean().item()),
    }


def _make_loaders(args: argparse.Namespace, device: torch.device) -> tuple[PoseLmdbDataset, PoseLmdbDataset, DataLoader, DataLoader]:
    tr_path = _resolve(args.train_lmdb, args.data_root, "train.lmdb")
    va_path = _resolve(args.valid_lmdb, args.data_root, "valid.lmdb")
    ds_kw = dict(
        candidates_per_complex=args.candidates_per_complex,
        seed=args.seed,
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
    tr = PoseLmdbDataset(
        tr_path,
        native_pose_candidate=bool(args.native_pose_train),
        pose_label_mode="rmsd",
        **ds_kw,
    )
    val_src = str(args.val_candidate_source).strip() or str(args.candidate_source)
    va = PoseLmdbDataset(
        va_path,
        candidates_per_complex=args.candidates_per_complex,
        seed=args.seed + 1,
        native_pose_candidate=bool(args.native_pose_valid),
        pose_label_mode="rmsd",
        candidate_source=val_src,
        shuffle_within_complex=False,
        min_decoys_per_complex=int(args.min_decoys_per_complex),
        max_decoys_per_complex=int(args.max_decoys_per_complex),
        random_sample_decoys_per_epoch=False,
        decoy_bucket_sampling=False,
        min_stored_direct_decoys_per_complex=0,
        stored_direct_rmsd_cutoff=float(args.stored_direct_rmsd_cutoff),
        normalize_by_pocket_center=bool(args.normalize_by_pocket_center),
    )
    pn = int(args.pose_preview_n)
    if pn > 0:
        debug_lmdb_record_shapes(tr, 0, "train_lmdb_raw")
        debug_pose_dataset_rmsd_preview(tr, pn, "train_refine")
        debug_lmdb_record_shapes(va, 0, "valid_lmdb_raw")
        debug_pose_dataset_rmsd_preview(va, pn, "valid_refine")
    nw = max(0, int(args.num_workers))
    dl_common: Dict[str, object] = {
        "num_workers": nw,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_pose_samples,
    }
    if nw > 0:
        dl_common["persistent_workers"] = True
        dl_common["prefetch_factor"] = 2
        dl_common["worker_init_fn"] = _dataloader_worker_init
        print(f"DataLoader num_workers={nw} (若仍段错误，请改用 --num_workers 0)")
    else:
        print("DataLoader num_workers=0（主进程加载+collate，避免 worker 段错误）")
    if args.complex_batching:
        if tr.pool_mode:
            tr_groups = tr.group_flat_indices()
            va_groups = va.group_flat_indices()
            tl = DataLoader(
                tr,
                batch_sampler=PoseGroupBatchSampler(
                    tr_groups,
                    complexes_per_batch=args.complexes_per_batch,
                    shuffle=True,
                    seed=args.seed,
                ),
                **dl_common,
            )
            vl = DataLoader(
                va,
                batch_sampler=PoseGroupBatchSampler(
                    va_groups,
                    complexes_per_batch=args.complexes_per_batch,
                    shuffle=False,
                    seed=args.seed + 123,
                ),
                **dl_common,
            )
            print(
                f"complex batching (variable pool): candidate_source={args.candidate_source}, "
                f"n_train_groups={len(tr_groups)} n_val_groups={len(va_groups)}, "
                f"complexes_per_batch={args.complexes_per_batch}, "
                f"normalize_by_pocket_center={bool(args.normalize_by_pocket_center)}"
            )
        else:
            tl = DataLoader(
                tr,
                batch_sampler=ComplexBatchSampler(
                    len(tr._db),
                    args.candidates_per_complex,
                    args.complexes_per_batch,
                    shuffle=True,
                    seed=args.seed,
                ),
                **dl_common,
            )
            vl = DataLoader(
                va,
                batch_sampler=ComplexBatchSampler(
                    len(va._db),
                    args.candidates_per_complex,
                    args.complexes_per_batch,
                    shuffle=False,
                    seed=args.seed + 123,
                ),
                **dl_common,
            )
            print(
                f"complex batching enabled: complexes_per_batch={args.complexes_per_batch}, "
                f"candidates_per_complex={args.candidates_per_complex}"
            )
    else:
        tl = DataLoader(tr, batch_size=args.batch_size, shuffle=True, **dl_common)
        vl = DataLoader(va, batch_size=args.batch_size, shuffle=False, **dl_common)
    return tr, va, tl, vl


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    seed_all(args.seed)
    if args.gpu is not None and torch.cuda.is_available():
        device = torch.device(f"cuda:{args.gpu}")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}")

    tr, va, tl, vl = _make_loaders(args, device)
    model = PoseRefineModel(
        DockingBackbone(
            interface_cutoff=args.dist_dmax,
            num_cross_layers=args.num_cross_layers,
            use_gradient_checkpointing=bool(args.gradient_checkpointing),
        ),
        max_step=args.max_step,
        refine_steps=args.refine_steps,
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
    if args.gradient_checkpointing:
        print("gradient_checkpointing: enabled on ligand/pocket EMolGNet towers")
    if not args.no_unified_init and args.unified_init and os.path.isfile(args.unified_init):
        model.backbone.load_towers_from_unified_checkpoint(args.unified_init, strict=False)
        print(f"loaded unified init: {args.unified_init}")
    print(
        "refine stages: A=train refine heads only; "
        "B=freeze ligand/pocket encoders, train cross/interface backbone + refine heads; "
        "C=end-to-end"
    )
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = amp.GradScaler("cuda", enabled=bool(args.amp and device.type == "cuda"))
    best = 1e9
    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)

    train_log_path = str(args.train_log_csv).strip()
    train_log_fields = [
        "global_step",
        "optimizer_step",
        "epoch",
        "step_in_epoch",
        "stage",
        "loss",
        "cross_matrix_loss",
        "holo_matrix_loss",
        "aux_cross_dist_loss",
        "aux_holo_dist_loss",
        "lambda_cross_matrix",
        "lambda_holo_matrix",
        "lambda_coord",
        "lambda_native_keep",
        "lambda_aux_cross_dist",
        "lambda_aux_holo_dist",
        "n_aux_cross_dist",
        "n_aux_holo_dist",
        "n_near_refine",
        "n_far_refine",
        "n_direct_refine",
        "lr",
        "batch_size",
        "grad_accum_steps",
        "mean_input_rmsd_batch",
    ]
    if train_log_path:
        os.makedirs(os.path.dirname(train_log_path) or ".", exist_ok=True)
        with open(train_log_path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, fieldnames=train_log_fields).writeheader()
        print(f"train CSV log: {train_log_path} every {max(1, int(args.train_log_every))} step(s)")

    grad_accum_steps = max(1, int(args.grad_accum_steps))
    global_step = 0
    optimizer_step = 0
    try:
        steps_per_epoch = len(tl)
    except TypeError:
        steps_per_epoch = None
    total_optimizer_steps = None
    warmup_steps = 0
    if steps_per_epoch is not None:
        total_optimizer_steps = max(1, math.ceil(float(steps_per_epoch) / float(grad_accum_steps)) * int(args.epochs))
        ratio = float(max(0.0, min(1.0, args.lr_warmup_ratio)))
        warmup_steps = min(total_optimizer_steps, max(0, int(total_optimizer_steps * ratio)))
        init_scale = _lr_scale(
            optimizer_step,
            total_optimizer_steps,
            warmup_steps,
            str(args.lr_decay),
            float(args.lr_min_ratio),
        )
        _set_lr(opt, float(args.lr) * init_scale)
        print(
            f"lr schedule: base_lr={float(args.lr):.3g} warmup_ratio={ratio:.4g} warmup_steps={warmup_steps} "
            f"decay={args.lr_decay} min_ratio={float(args.lr_min_ratio):.3g} total_opt_steps={total_optimizer_steps}"
        )
    else:
        print("lr schedule disabled: cannot infer total optimizer steps from dataloader length")

    for ep in range(args.epochs):
        tr.set_epoch(ep)
        if va.pool_mode:
            va.set_epoch(0)
        if args.complex_batching and isinstance(tl.batch_sampler, (ComplexBatchSampler, PoseGroupBatchSampler)):
            tl.batch_sampler.set_epoch(ep)
        if args.complex_batching and isinstance(vl.batch_sampler, (ComplexBatchSampler, PoseGroupBatchSampler)):
            vl.batch_sampler.set_epoch(ep)
        stage = _stage_for_epoch(ep, args)
        lam = _epoch_lambdas(ep, args)
        model.backbone.set_refine_stage(stage)
        model.train()
        pbar = tqdm(tl, desc=f"ep{ep+1}-{stage}")
        tr_loss = 0.0
        nst = 0
        try:
            steps_in_epoch = len(tl)
        except TypeError:
            steps_in_epoch = None
        accum_count = 0
        accum_target = grad_accum_steps
        opt.zero_grad(set_to_none=True)
        for batch_i, batch in enumerate(pbar):
            if accum_count == 0:
                if steps_in_epoch is None:
                    accum_target = grad_accum_steps
                else:
                    accum_target = max(1, min(grad_accum_steps, int(steps_in_epoch) - int(batch_i)))
            lig = batch["lig"].to(device, non_blocking=True)
            pkt = batch["pocket"].to(device, non_blocking=True)
            holo = batch["holo_pos"].to(device, non_blocking=True)
            holo_pocket = batch["holo_pocket_pos"].to(device, non_blocking=True)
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
                    complex_index=batch["complex_index"].to(device, non_blocking=True),
                    is_native=batch["is_native"].to(device, non_blocking=True),
                    input_rmsd=batch["rmsd"].to(device, non_blocking=True),
                    near_rmsd_cutoff=float(args.near_rmsd_cutoff),
                    lambda_far_refine=float(args.lambda_far_refine),
                    far_loss_cap=float(args.far_loss_cap),
                    coord_loss_beta=float(args.coord_loss_beta),
                    aux_cross_dist_norm=float(args.aux_cross_dist_norm),
                    aux_holo_dist_norm=float(args.aux_holo_dist_norm),
                    aux_holo_dist_cap=float(args.aux_holo_dist_cap),
                    cross_dist_threshold=args.cross_dist_threshold,
                    candidate_loss_mode=args.refine_candidate_loss_mode,
                    softmin_tau=args.refine_softmin_tau,
                    **lam,
                )
            if not torch.isfinite(loss):
                print(f"warning: skip non-finite loss={float(loss.detach().float().cpu().item())}")
                opt.zero_grad(set_to_none=True)
                accum_count = 0
                continue
            loss_to_backward = loss / float(accum_target)
            if scaler.is_enabled():
                scaler.scale(loss_to_backward).backward()
            else:
                loss_to_backward.backward()
            accum_count += 1
            end_of_epoch = steps_in_epoch is not None and (batch_i + 1) >= int(steps_in_epoch)
            do_step = accum_count >= accum_target or end_of_epoch
            if do_step:
                if total_optimizer_steps is not None:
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
                    grad_norm = _clip_or_check_grad_norm(model, float(args.max_grad_norm))
                    if math.isfinite(grad_norm):
                        scaler.step(opt)
                    else:
                        print(f"warning: skip optimizer step with non-finite grad_norm={grad_norm}")
                    scaler.update()
                else:
                    grad_norm = _clip_or_check_grad_norm(model, float(args.max_grad_norm))
                    if math.isfinite(grad_norm):
                        opt.step()
                    else:
                        print(f"warning: skip optimizer step with non-finite grad_norm={grad_norm}")
                opt.zero_grad(set_to_none=True)
                optimizer_step += 1
                accum_count = 0
            tr_loss += float(loss.item())
            nst += 1
            global_step += 1
            log_every = max(1, int(args.train_log_every))
            if train_log_path and (global_step == 1 or global_step % log_every == 0):
                row = {
                    "global_step": global_step,
                    "optimizer_step": optimizer_step,
                    "epoch": ep + 1,
                    "step_in_epoch": nst,
                    "stage": stage,
                    "loss": float(loss.item()),
                    "cross_matrix_loss": float(md["loss_cross_matrix"]),
                    "holo_matrix_loss": float(md["loss_holo_matrix"]),
                    "aux_cross_dist_loss": float(md["loss_aux_cross_dist"]),
                    "aux_holo_dist_loss": float(md["loss_aux_holo_dist"]),
                    "lambda_cross_matrix": float(lam["lambda_cross_matrix"]),
                    "lambda_holo_matrix": float(lam["lambda_holo_matrix"]),
                    "lambda_coord": float(lam["lambda_coord"]),
                    "lambda_native_keep": float(lam["lambda_native_keep"]),
                    "lambda_aux_cross_dist": float(lam["lambda_aux_cross_dist"]),
                    "lambda_aux_holo_dist": float(lam["lambda_aux_holo_dist"]),
                    "n_aux_cross_dist": float(md["n_aux_cross_dist"]),
                    "n_aux_holo_dist": float(md["n_aux_holo_dist"]),
                    "n_near_refine": float(md.get("n_near_refine", 0.0)),
                    "n_far_refine": float(md.get("n_far_refine", 0.0)),
                    "n_direct_refine": float(md.get("n_direct_refine", 0.0)),
                    "lr": float(opt.param_groups[0].get("lr", 0.0)),
                    "batch_size": int(bsz),
                    "grad_accum_steps": int(grad_accum_steps),
                    "mean_input_rmsd_batch": float(batch["rmsd"].float().mean().item()) if batch["rmsd"].numel() > 0 else 0.0,
                }
                with open(train_log_path, "a", newline="", encoding="utf-8") as f:
                    csv.DictWriter(f, fieldnames=train_log_fields).writerow(row)
            pbar.set_postfix(
                loss=float(loss.item()),
                cross_matrix=f"{md['loss_cross_matrix']:.4g}",
                holo_matrix=f"{md['loss_holo_matrix']:.4g}",
                aux_cross=f"{md['loss_aux_cross_dist']:.3g}",
                direct=int(md.get("n_direct_refine", 0.0)),
                far=int(md.get("n_far_refine", 0.0)),
                opt_step=optimizer_step,
                accum=f"{accum_count}/{accum_target}",
            )

        vm = evaluate(model, vl, device, scaler.is_enabled())
        tr_m = tr_loss / max(1, nst)
        print(
            f"epoch {ep+1} stage={stage} train={tr_m:.4f} "
            f"val_rmsd_mean={vm['rmsd_mean']:.4f} val_rmsd_median={vm['rmsd_median']:.4f} "
            f"success_2A={vm['success_2A']:.4f} success_1A={vm['success_1A']:.4f} "
            f"lam_cross_matrix={lam['lambda_cross_matrix']:.3f} "
            f"lam_holo_matrix={lam['lambda_holo_matrix']:.3f} "
            f"lam_coord={lam['lambda_coord']:.3f} "
            f"lam_native_keep={lam['lambda_native_keep']:.3f} "
            f"lam_aux_cross={lam['lambda_aux_cross_dist']:.3f} "
            f"lam_aux_holo={lam['lambda_aux_holo_dist']:.3f}"
        )
        epoch_ckpt = _per_epoch_checkpoint_path(args.save_path, ep + 1)
        torch.save(
            {
                "model": model.state_dict(),
                "args": vars(args),
                "val": vm,
                "epoch": int(ep + 1),
                "is_best_so_far": bool(vm["rmsd_mean"] < best),
            },
            epoch_ckpt,
        )
        print(f"  -> saved epoch ckpt {epoch_ckpt}")
        if vm["rmsd_mean"] < best:
            best = vm["rmsd_mean"]
            torch.save({"model": model.state_dict(), "args": vars(args), "val": vm}, args.save_path)
            print(f"  -> saved best {args.save_path}")
    print(f"best val rmsd={best:.4f}")


if __name__ == "__main__":
    main()
