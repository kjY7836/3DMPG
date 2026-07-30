from __future__ import annotations

import argparse
import csv
import os
import random
import sys
from typing import Any, Dict, Iterable, List, Optional, Tuple

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT = os.path.dirname(_PKG_DIR)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
from tqdm.auto import tqdm

from affinityV2.data import (
    AFFINITY_TYPE_TO_ID,
    build_native_datasets,
    collate_native_affinity_batch,
    KIKD_AFFINITY_TYPE_IDS,
    NativePdbbindAffinityDataset,
    read_casf_core_ids,
    suppress_rdkit_logs,
    target_mean_std,
)
from affinityV2.metrics import affinity_regression_metrics, pose_ranking_metrics
from affinityV2.model import (
    AffinityScorerModel,
    SemanticEncoder,
    conditional_pose_contrastive_loss,
    cross_modal_infonce_loss,
    normalized_affinity_loss,
    set_requires_grad,
)
from affinityV2.pose_data import AffinityPoseGroupDataset, collate_affinity_pose_groups


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def default_path(*parts: str) -> str:
    return os.path.join(_ROOT, *parts)


def package_path(*parts: str) -> str:
    return os.path.join(_PKG_DIR, *parts)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train AffinityScorerModel V2 with a training-only semantic encoder.")
    p.add_argument("--pl_root", type=str, default=default_path("docking", "data", "r2020"))
    p.add_argument(
        "--pl_index",
        type=str,
        default=default_path("docking", "data", "r2020", "index", "INDEX_general_PL.2020"),
    )
    p.add_argument("--casf_root", type=str, default=default_path("docking", "data", "CASF-2016"))
    p.add_argument(
        "--affinity_label_types",
        type=str,
        default="",
        help="Comma-separated affinity label types to keep, e.g. Ki,Kd. Empty keeps Ki/Kd/IC50.",
    )
    p.add_argument(
        "--kikd",
        action="store_true",
        help="Use the Ki/Kd-only production preset, including its pose LMDB and output paths.",
    )
    p.add_argument("--unified_init", type=str, default=default_path("unified_encoder_init_prefixed.pt"))
    p.add_argument("--no_unified_init", action="store_true")
    p.add_argument(
        "--save_path",
        type=str,
        default=package_path("checkpoint", "affinity_v2_r2020_semantic.pt"),
        help="Best affinity checkpoint path (default: affinityV2/checkpoint/).",
    )
    p.add_argument("--stage2_pair_save_path", type=str, default="")
    p.add_argument("--epoch_csv", type=str, default="")
    p.add_argument(
        "--epoch_checkpoint_dir",
        type=str,
        default="",
        help="Directory for per-epoch Stage-3+ checkpoints and metrics. Empty uses dirname(--save_path).",
    )

    p.add_argument("--epochs", type=int, default=75)
    p.add_argument("--stage1_epochs", type=int, default=15)
    p.add_argument("--stage2a_epochs", "--stage2_epochs", dest="stage2a_epochs", type=int, default=8)
    p.add_argument("--stage2b_epochs", type=int, default=22)
    p.add_argument("--calibration_epochs", type=int, default=15)
    p.add_argument(
        "--early_stop_patience",
        type=int,
        default=0,
        help=(
            "Stop during the final calibration stage after this many consecutive epochs "
            "without improving --best_metric; 0 disables early stopping."
        ),
    )
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument(
        "--grad_accum_steps",
        type=int,
        default=1,
        help="Accumulate gradients for this many mini-batches before optimizer.step().",
    )
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--max_steps_per_epoch", type=int, default=0, help="Debug cap; 0 runs the full epoch.")
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--internal_test_fraction", type=float, default=0.0)
    p.add_argument(
        "--pose_train_lmdb",
        "--stage3_pose_train_lmdb",
        dest="pose_train_lmdb",
        type=str,
        default=default_path("docking", "data", "pdbbind_vina_pose_decoys_r2020", "train.lmdb"),
    )
    p.add_argument(
        "--pose_valid_lmdb",
        "--stage3_pose_valid_lmdb",
        dest="pose_valid_lmdb",
        type=str,
        default=default_path("docking", "data", "pdbbind_vina_pose_decoys_r2020", "valid.lmdb"),
    )
    p.add_argument("--pose_complex_batch_size", "--stage3_complex_batch_size", dest="pose_complex_batch_size", type=int, default=2)
    p.add_argument(
        "--pose_rankable_fraction",
        "--stage3_rankable_fraction",
        dest="pose_rankable_fraction",
        type=float,
        default=0.5,
        help="Target rankable fraction in Stage 2B; negative preserves the native training distribution.",
    )
    p.add_argument("--pose_hard_decoys", "--stage3_hard_decoys", dest="pose_hard_decoys", type=int, default=1)
    p.add_argument("--pose_mid_decoys", "--stage3_mid_decoys", dest="pose_mid_decoys", type=int, default=1)
    p.add_argument("--hard_rmsd_min", type=float, default=2.0)
    p.add_argument("--hard_rmsd_max", type=float, default=4.0)
    p.add_argument("--mid_rmsd_min", type=float, default=4.0)
    p.add_argument("--mid_rmsd_max", type=float, default=8.0)
    p.add_argument("--contrastive_margin", type=float, default=0.2)
    p.add_argument("--pose_rank_margin", type=float, default=0.2, help="Required native-decoy pK score gap for validation.")
    p.add_argument("--lambda_stage2_infonce", type=float, default=0.02)
    p.add_argument("--lambda_stage2b_conditional", type=float, default=0.10)
    p.add_argument("--infonce_temperature", type=float, default=0.1)
    p.add_argument("--conditional_temperature", type=float, default=0.1)
    p.add_argument("--stage2a_contrastive_warmup_epochs", "--stage2_contrastive_warmup_epochs", dest="stage2a_contrastive_warmup_epochs", type=int, default=3)
    p.add_argument("--stage2b_contrastive_warmup_epochs", type=int, default=5)
    p.add_argument(
        "--pose_grad_accum_steps",
        "--stage3_grad_accum_steps",
        dest="pose_grad_accum_steps",
        type=int,
        default=0,
        help="Stage-2B gradient accumulation; 0 auto-matches the native effective batch used by native stages.",
    )
    p.add_argument("--reload_best_before_stage3", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--stage2b_rmse_tolerance", "--stage3_rmse_tolerance", dest="stage2b_rmse_tolerance", type=float, default=0.05)
    p.add_argument("--stage2b_pearson_tolerance", "--stage3_pearson_tolerance", dest="stage2b_pearson_tolerance", type=float, default=0.01)
    p.add_argument("--pose_max_lmdb_samples", type=int, default=None)
    p.add_argument(
        "--allow_pose_split_overlap",
        action="store_true",
        help="Debug only: allow pose LMDB codes outside their matching affinity split.",
    )

    p.add_argument("--hidden_dim", type=int, default=512)
    p.add_argument("--num_layers", type=int, default=6)
    p.add_argument("--heads", type=int, default=8)
    p.add_argument("--ligand_r_cut", type=float, default=6.0)
    p.add_argument("--pocket_r_cut", type=float, default=4.5)
    p.add_argument("--interface_cutoff", type=float, default=8.0)
    p.add_argument("--max_neighbors_per_lig", type=int, default=32)
    p.add_argument("--max_pairs_per_graph", type=int, default=4096)
    p.add_argument("--pair_dim", type=int, default=256)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--semantic_hidden_dim", type=int, default=256)
    p.add_argument("--semantic_layers", type=int, default=3)
    p.add_argument("--semantic_residue_cutoff", type=float, default=10.0)
    p.add_argument("--semantic_residue_max_neighbors", type=int, default=32)

    p.add_argument("--lr_main", type=float, default=1e-4)
    p.add_argument("--lr_semantic", type=float, default=1e-4)
    p.add_argument("--lr_encoder_last", type=float, default=1e-5)
    p.add_argument("--lr_encoder_base", type=float, default=3e-6)
    p.add_argument("--lr_stage3_main", type=float, default=3e-5)
    p.add_argument("--lr_stage3_encoder_last", type=float, default=3e-6)
    p.add_argument("--lr_calibration_main", type=float, default=3e-5)
    p.add_argument("--lr_calibration_encoder_last", type=float, default=3e-6)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup_epochs", type=int, default=3)
    p.add_argument("--warmup_start_factor", type=float, default=0.05)
    p.add_argument("--decay", type=str, default="cosine", choices=("cosine", "none"))
    p.add_argument("--grad_clip", type=float, default=2.0)
    p.add_argument(
        "--affinity_loss",
        type=str,
        default="smooth_l1",
        choices=("smooth_l1", "mse", "smooth_l1_mse"),
        help="Native affinity regression loss on normalized pK.",
    )
    p.add_argument(
        "--affinity_mse_weight",
        type=float,
        default=0.0,
        help="Extra normalized-pK MSE weight for smooth_l1 or smooth_l1_mse affinity loss.",
    )
    p.add_argument(
        "--affinity_tail_weight_alpha",
        type=float,
        default=0.0,
        help="Increase affinity loss weight for samples with |normalized pK| above the tail threshold.",
    )
    p.add_argument(
        "--affinity_tail_weight_threshold",
        type=float,
        default=0.75,
        help="Normalized-pK magnitude where tail loss weighting starts.",
    )
    p.add_argument(
        "--ic50_loss_weight",
        type=float,
        default=1.0,
        help="Per-sample affinity loss weight for IC50 labels when training on mixed Ki/Kd/IC50 data.",
    )
    p.add_argument(
        "--calibration_label_types",
        type=str,
        default="",
        help="Comma-separated label types used in calibration stage. Empty keeps all training labels.",
    )
    p.add_argument(
        "--best_metric",
        type=str,
        default="rmse",
        choices=("rmse", "kikd_rmse"),
        help="Validation metric used to save the best affinity checkpoint.",
    )
    p.add_argument(
        "--tail_sample_weight",
        type=float,
        default=1.0,
        help="WeightedRandomSampler multiplier for train/calibration samples with pK below/above tail thresholds.",
    )
    p.add_argument("--tail_sample_low_pk", type=float, default=4.0)
    p.add_argument("--tail_sample_high_pk", type=float, default=8.0)
    p.add_argument("--full_unfreeze_stage3", action="store_true")
    p.add_argument(
        "--random_init_full_unfreeze",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="When training without unified initialization, unfreeze the full encoder from Stage 2 onward.",
    )
    p.add_argument("--amp", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument(
        "--precision",
        type=str,
        default="bf16",
        choices=("bf16", "fp16", "fp32"),
        help="Autocast precision when --amp is enabled; V2 defaults to bf16.",
    )
    p.add_argument("--device", type=str, default="cuda")

    p.set_defaults(
        unified_init=default_path("epoch_3_encoder.pt"),
        epochs=90,
        stage1_epochs=15,
        stage2a_epochs=8,
        stage2b_epochs=22,
        calibration_epochs=30,
        batch_size=16,
        grad_accum_steps=4,
        num_workers=8,
        pose_complex_batch_size=4,
        pose_grad_accum_steps=16,
        pose_hard_decoys=1,
        pose_mid_decoys=1,
        hard_rmsd_min=2.0,
        hard_rmsd_max=4.0,
        mid_rmsd_min=4.0,
        mid_rmsd_max=8.0,
        contrastive_margin=0.2,
        pose_rank_margin=0.2,
        lambda_stage2_infonce=0.02,
        lambda_stage2b_conditional=0.10,
        infonce_temperature=0.1,
        conditional_temperature=0.1,
        stage2a_contrastive_warmup_epochs=3,
        stage2b_contrastive_warmup_epochs=5,
        reload_best_before_stage3=True,
        stage2b_rmse_tolerance=0.05,
        stage2b_pearson_tolerance=0.01,
        hidden_dim=512,
        num_layers=6,
        heads=8,
        ligand_r_cut=6.0,
        pocket_r_cut=4.5,
        interface_cutoff=8.0,
        max_neighbors_per_lig=32,
        max_pairs_per_graph=4096,
        pair_dim=256,
        dropout=0.1,
        semantic_hidden_dim=256,
        semantic_layers=3,
        semantic_residue_cutoff=10.0,
        semantic_residue_max_neighbors=32,
        lr_main=1e-4,
        lr_semantic=1e-4,
        lr_encoder_last=1e-5,
        lr_encoder_base=3e-6,
        lr_stage3_main=3e-5,
        lr_stage3_encoder_last=3e-6,
        lr_calibration_main=3e-5,
        lr_calibration_encoder_last=3e-6,
        weight_decay=1e-3,
        warmup_epochs=3,
        warmup_start_factor=0.05,
        decay="cosine",
        grad_clip=5.0,
        affinity_loss="mse",
        affinity_mse_weight=0.0,
        affinity_tail_weight_threshold=0.75,
        amp=True,
        precision="bf16",
        device="cuda:1",
    )

    mode_argv = sys.argv[1:] if argv is None else list(argv)
    if "--kikd" in mode_argv:
        p.set_defaults(
            affinity_label_types="Ki,Kd",
            pose_train_lmdb=default_path(
                "docking", "data", "pdbbind_vina_pose_decoys_r2020_kikd", "train.lmdb"
            ),
            pose_valid_lmdb=default_path(
                "docking", "data", "pdbbind_vina_pose_decoys_r2020_kikd", "valid.lmdb"
            ),
            pose_rankable_fraction=0.5,
            save_path=package_path("checkpoint", "affinity_v2_r2020_kikd_epoch3encoder_mse_calib.pt"),
            stage2_pair_save_path=package_path(
                "checkpoint", "affinity_v2_r2020_kikd_epoch3encoder_mse_calib_stage2_pair.pt"
            ),
            epoch_csv=package_path("checkpoint", "affinity_v2_r2020_kikd_epoch3encoder_mse_calib_epochs.csv"),
            epoch_checkpoint_dir=package_path("checkpoint", "r2020_kikd_epoch3encoder_epochs"),
            affinity_tail_weight_alpha=0.0,
            ic50_loss_weight=1.0,
            calibration_label_types="",
            best_metric="rmse",
            tail_sample_weight=1.0,
            tail_sample_low_pk=4.0,
            tail_sample_high_pk=8.0,
        )
    else:
        p.set_defaults(
            affinity_label_types="",
            pose_train_lmdb=default_path("docking", "data", "pdbbind_vina_pose_decoys_r2020", "train.lmdb"),
            pose_valid_lmdb=default_path("docking", "data", "pdbbind_vina_pose_decoys_r2020", "valid.lmdb"),
            pose_rankable_fraction=-1.0,
            save_path=package_path("checkpoint", "affinity_v2_r2020_semantic_epoch3encoder_e90_rerun.pt"),
            stage2_pair_save_path=package_path(
                "checkpoint", "affinity_v2_r2020_semantic_epoch3encoder_e90_rerun_stage2_pair.pt"
            ),
            epoch_csv=package_path("checkpoint", "affinity_v2_r2020_semantic_epoch3encoder_e90_rerun_epochs.csv"),
            epoch_checkpoint_dir=package_path("checkpoint", "r2020_epoch3encoder_e90_rerun_epochs"),
            affinity_tail_weight_alpha=0.5,
            ic50_loss_weight=0.5,
            calibration_label_types="Ki,Kd",
            best_metric="kikd_rmse",
            tail_sample_weight=1.0,
            tail_sample_low_pk=4.0,
            tail_sample_high_pk=8.0,
        )
    return p.parse_args(mode_argv)


def validate_args(args: argparse.Namespace) -> None:
    if args.epochs < 1:
        raise ValueError("--epochs must be at least 1")
    if args.stage1_epochs < 0 or args.stage2a_epochs < 0 or args.stage2b_epochs < 0 or args.calibration_epochs < 0:
        raise ValueError("Stage epoch counts must be non-negative")
    if args.early_stop_patience < 0:
        raise ValueError("--early_stop_patience must be non-negative")
    if args.pose_rankable_fraction > 1.0:
        raise ValueError("--pose_rankable_fraction must be <= 1; negative preserves the natural distribution")
    if args.pose_hard_decoys < 0 or args.pose_mid_decoys < 0:
        raise ValueError("Pose decoy counts must be non-negative")
    if args.pose_grad_accum_steps < 0:
        raise ValueError("--pose_grad_accum_steps must be non-negative")
    if args.hard_rmsd_min >= args.hard_rmsd_max or args.mid_rmsd_min >= args.mid_rmsd_max:
        raise ValueError("Each Stage-3 RMSD interval must have min < max")

    stage3_epochs = args.epochs - args.stage1_epochs - args.stage2a_epochs - args.stage2b_epochs - args.calibration_epochs
    if stage3_epochs < 0:
        raise ValueError("Stage epoch counts exceed --epochs")
    if args.contrastive_margin < 0.0:
        raise ValueError("--contrastive_margin must be non-negative")
    if args.pose_rank_margin < 0.0:
        raise ValueError("--pose_rank_margin must be non-negative")
    if args.stage2a_contrastive_warmup_epochs < 0 or args.stage2b_contrastive_warmup_epochs < 0:
        raise ValueError("Contrastive warmup epochs must be non-negative")
    if args.lambda_stage2_infonce < 0.0:
        raise ValueError("--lambda_stage2_infonce must be non-negative")
    if args.lambda_stage2b_conditional < 0.0:
        raise ValueError("--lambda_stage2b_conditional must be non-negative")
    if args.infonce_temperature <= 0.0 or args.conditional_temperature <= 0.0:
        raise ValueError("Contrastive temperatures must be positive")
    if args.affinity_mse_weight < 0.0:
        raise ValueError("--affinity_mse_weight must be non-negative")
    if args.affinity_tail_weight_alpha < 0.0:
        raise ValueError("--affinity_tail_weight_alpha must be non-negative")
    if args.affinity_tail_weight_threshold < 0.0:
        raise ValueError("--affinity_tail_weight_threshold must be non-negative")
    if args.ic50_loss_weight < 0.0:
        raise ValueError("--ic50_loss_weight must be non-negative")
    if args.tail_sample_weight < 1.0:
        raise ValueError("--tail_sample_weight must be >= 1.0")
    if args.tail_sample_low_pk >= args.tail_sample_high_pk:
        raise ValueError("--tail_sample_low_pk must be smaller than --tail_sample_high_pk")
    if args.stage2a_epochs > 0 and args.lambda_stage2_infonce <= 0.0:
        raise ValueError("Stage 2A requires native cross-modal InfoNCE")
    if args.stage2b_epochs > 0 and args.lambda_stage2b_conditional <= 0.0:
        raise ValueError("Stage 2B requires same-complex conditional contrastive learning")
    if args.stage2b_epochs > 0 and args.pose_hard_decoys + args.pose_mid_decoys < 1:
        raise ValueError("Stage 2B requires at least one hard or mid redocked pose per rankable complex")


def trainable_named_parameters(model: nn.Module) -> List[Tuple[str, nn.Parameter]]:
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def _module_params(modules: Iterable[nn.Module]) -> List[nn.Parameter]:
    params: List[nn.Parameter] = []
    for module in modules:
        params.extend([p for p in module.parameters() if p.requires_grad])
    return params


def make_optimizer(
    model: AffinityScorerModel,
    semantic_encoder: SemanticEncoder,
    args: argparse.Namespace,
    stage: str,
) -> torch.optim.Optimizer:
    if stage == "stage1":
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=args.lr_main, weight_decay=args.weight_decay)

    main_modules = [
        model.pocket_residue_embedding,
        model.pocket_init_norm,
        model.cross_blocks,
        model.pair_score_head,
        model.pool_lig,
        model.pool_pocket,
        model.node_mlp,
        model.pair_attn,
        model.pair_mlp,
        model.complex_mlp,
        model.affinity_head,
        model.contrastive_head,
    ]
    if stage == "stage3":
        main_lr = args.lr_stage3_main
        encoder_last_lr = args.lr_stage3_encoder_last
    elif stage == "calibration":
        main_lr = args.lr_calibration_main
        encoder_last_lr = args.lr_calibration_encoder_last
    else:
        main_lr = args.lr_main
        encoder_last_lr = args.lr_encoder_last
    groups: List[Dict[str, Any]] = [{"params": _module_params(main_modules), "lr": main_lr, "name": "affinity_new"}]

    encoder_last = []
    for enc in (model.encoder_lig, model.encoder_pocket):
        encoder_last.extend(list(enc.layers[-2:].parameters()))
        encoder_last.extend(list(enc.output_proj.parameters()))
    encoder_last = [p for p in encoder_last if p.requires_grad]
    if encoder_last:
        groups.append({"params": encoder_last, "lr": encoder_last_lr, "name": "encoder_last2"})

    full_encoder_trainable = bool(
        (args.no_unified_init and args.random_init_full_unfreeze and stage in {"stage2a", "stage2b", "stage3", "calibration"})
        or (stage == "stage3" and args.full_unfreeze_stage3)
    )
    if full_encoder_trainable:
        used = {id(p) for g in groups for p in g["params"]}
        base = [
            p
            for enc in (model.encoder_lig, model.encoder_pocket)
            for p in enc.parameters()
            if p.requires_grad and id(p) not in used
        ]
        if base:
            groups.append({"params": base, "lr": args.lr_encoder_base, "name": "encoder_base"})
    semantic_params = [p for p in semantic_encoder.parameters() if p.requires_grad]
    if semantic_params:
        groups.append({"params": semantic_params, "lr": args.lr_semantic, "name": "semantic_encoder"})

    return torch.optim.AdamW(groups, weight_decay=args.weight_decay)


def stage_for_epoch(epoch: int, args: argparse.Namespace) -> str:
    if epoch <= args.stage1_epochs:
        return "stage1"
    if epoch <= args.stage1_epochs + args.stage2a_epochs:
        return "stage2a"
    if epoch <= args.stage1_epochs + args.stage2a_epochs + args.stage2b_epochs:
        return "stage2b"
    if epoch > args.epochs - args.calibration_epochs:
        return "calibration"
    return "stage3"


def apply_stage(
    model: AffinityScorerModel,
    semantic_encoder: SemanticEncoder,
    stage: str,
    args: argparse.Namespace,
) -> None:
    random_init_full_unfreeze = bool(args.no_unified_init and args.random_init_full_unfreeze)
    if stage == "stage1":
        model.set_training_stage("stage1")
    elif stage in {"stage2a", "stage2b"}:
        model.set_training_stage(stage, unfreeze_all=random_init_full_unfreeze)
    elif stage == "stage3":
        model.set_training_stage("stage3", unfreeze_all=args.full_unfreeze_stage3 or random_init_full_unfreeze)
    else:
        model.set_training_stage("calibration", unfreeze_all=random_init_full_unfreeze)
    set_requires_grad(semantic_encoder, stage in {"stage2a", "stage2b"})


def set_warmup_lr(
    optimizer: torch.optim.Optimizer,
    base_lrs: List[float],
    epoch_in_stage: int,
    warmup_epochs: int,
    warmup_start_factor: float,
) -> None:
    if warmup_epochs <= 0:
        return
    start = float(warmup_start_factor)
    if warmup_epochs <= 1:
        factor = 1.0
    else:
        progress = min(1.0, max(0, epoch_in_stage - 1) / float(warmup_epochs - 1))
        factor = start + (1.0 - start) * progress
    for group, base_lr in zip(optimizer.param_groups, base_lrs):
        group["lr"] = base_lr * factor


def make_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    *,
    total_epochs: int,
    warmup_epochs: int,
) -> torch.optim.lr_scheduler.CosineAnnealingLR:
    t_max = max(1, int(total_epochs) - max(0, int(warmup_epochs)))
    return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=t_max, eta_min=0.0)


def autocast_dtype(args: argparse.Namespace, device: torch.device) -> Optional[torch.dtype]:
    if not args.amp or device.type != "cuda" or args.precision == "fp32":
        return None
    if args.precision == "bf16":
        return torch.bfloat16
    return torch.float16


def epoch_csv_path(args: argparse.Namespace) -> Optional[str]:
    raw = args.epoch_csv.strip()
    if raw.lower() in {"none", "off", "null"}:
        return None
    if raw:
        return raw
    base, _ = os.path.splitext(args.save_path)
    return base + "_epochs.csv"


def stage2_pair_checkpoint_path(args: argparse.Namespace) -> str:
    raw = args.stage2_pair_save_path.strip()
    if raw:
        return raw
    base, ext = os.path.splitext(args.save_path)
    return base + "_stage2_pair" + (ext or ".pt")


def epoch_checkpoint_dir(args: argparse.Namespace) -> str:
    raw = args.epoch_checkpoint_dir.strip()
    if raw:
        return raw
    dirname = os.path.dirname(args.save_path)
    return dirname if dirname else package_path("checkpoint")


def should_save_epoch_checkpoint(stage: str) -> bool:
    """Save a per-epoch eval checkpoint from Stage 3 onward (incl. calibration)."""
    return stage in {"stage3", "calibration"}


def epoch_eval_checkpoint_path(args: argparse.Namespace, epoch: int, stage: str) -> str:
    return os.path.join(epoch_checkpoint_dir(args), f"epoch_{epoch:03d}_{stage}.pt")


def parse_affinity_type_filter(raw: str) -> set[str]:
    return {part.strip().upper() for part in raw.split(",") if part.strip()}


def affinity_type_ids_for_filter(label_types: Iterable[str]) -> set[int]:
    return {
        AFFINITY_TYPE_TO_ID[label_type]
        for label_type in label_types
        if label_type in AFFINITY_TYPE_TO_ID
    }


def split_indices_by_affinity_type(
    dataset: NativePdbbindAffinityDataset,
    indices: Iterable[int],
    label_types: Iterable[str],
) -> List[int]:
    allowed = set(label_types)
    if not allowed:
        return [int(i) for i in indices]
    return [
        int(i)
        for i in indices
        if dataset.rows[int(i)].affinity_type.upper() in allowed
    ]


def affinity_sample_weights(type_ids: torch.Tensor, ic50_loss_weight: float) -> torch.Tensor:
    weights = torch.ones_like(type_ids, dtype=torch.float32)
    if float(ic50_loss_weight) != 1.0:
        weights = torch.where(
            type_ids.long() == AFFINITY_TYPE_TO_ID["IC50"],
            torch.full_like(weights, float(ic50_loss_weight)),
            weights,
        )
    return weights


def is_tail_pk(value: float, low_pk: float, high_pk: float) -> bool:
    return float(value) < float(low_pk) or float(value) >= float(high_pk)


def tail_sample_count(
    dataset: NativePdbbindAffinityDataset,
    indices: Iterable[int],
    low_pk: float,
    high_pk: float,
) -> int:
    return sum(1 for i in indices if is_tail_pk(dataset.rows[int(i)].affinity_pk, low_pk, high_pk))


def make_tail_weighted_sampler(
    dataset: NativePdbbindAffinityDataset,
    indices: Iterable[int],
    tail_sample_weight: float,
    low_pk: float,
    high_pk: float,
) -> Optional[WeightedRandomSampler]:
    index_list = [int(i) for i in indices]
    if float(tail_sample_weight) <= 1.0:
        return None
    weights = [
        float(tail_sample_weight) if is_tail_pk(dataset.rows[i].affinity_pk, low_pk, high_pk) else 1.0
        for i in index_list
    ]
    if not weights:
        return None
    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


def selected_affinity_metric(metrics: Dict[str, float], metric_name: str) -> float:
    if metric_name == "kikd_rmse":
        return float(metrics.get("kikd_rmse", float("nan")))
    return float(metrics.get("rmse", float("nan")))


def append_epoch_csv(path: str, row: Dict[str, Any]) -> None:
    fields = [
        "epoch",
        "stage",
        "train_loss",
        "train_affinity_loss",
        "train_alignment_loss",
        "train_infonce_loss",
        "train_decoy_loss",
        "contrastive_warmup_factor",
        "lr",
        "val_rmse",
        "val_mae",
        "val_pearson",
        "val_spearman",
        "val_true_std",
        "val_pred_std",
        "val_pred_true_std_ratio",
        "val_all_rmse",
        "val_kikd_rmse",
        "val_ic50_rmse",
        "val_kikd_pred_std_ratio",
        "val_bin_lt4_rmse",
        "val_bin_4_6_rmse",
        "val_bin_6_8_rmse",
        "val_bin_gt8_rmse",
        "best_selection_metric",
        "stage2_val_infonce",
        "conditional_val_margin_accuracy",
        "conditional_val_native_top1_rate",
        "conditional_val_mean_score_gap",
        "pose_val_rank_accuracy",
        "pose_val_rank_violation_rate",
        "pose_val_margin_accuracy",
        "pose_val_native_top1_rate",
        "pose_val_mean_score_gap",
        "pose_val_score_neg_rmsd_spearman",
        "pose_val_rankable_complexes",
        "stage2b_native_eligible",
        "best_val_rmse",
        "best_stage2_pair_rmse",
        "best_stage2b_margin_accuracy",
        "best_stage2b_mean_score_gap",
        "early_stop_bad_epochs",
        "checkpoint_saved",
        "stage2_pair_checkpoint_saved",
        "epoch_checkpoint_saved",
        "epoch_checkpoint_path",
    ]
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    new_file = not os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new_file:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fields})


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
) -> Dict[str, float]:
    model.eval()
    y_true: List[torch.Tensor] = []
    y_pred: List[torch.Tensor] = []
    type_ids: List[torch.Tensor] = []
    for lig, pocket, y, affinity_type_id in loader:
        lig = lig.to(device, non_blocking=True)
        pocket = pocket.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
            out = model(lig, pocket)
        y_true.append(y.detach().cpu())
        y_pred.append(out["affinity_pred"].detach().float().cpu())
        type_ids.append(affinity_type_id.detach().long().cpu())
    if not y_true:
        return {"rmse": float("nan"), "mae": float("nan"), "pearson": float("nan"), "spearman": float("nan")}
    yt = torch.cat(y_true)
    yp = torch.cat(y_pred)
    tids = torch.cat(type_ids)
    metrics = affinity_regression_metrics(yt, yp)
    metrics["all_rmse"] = metrics["rmse"]

    def add_group(prefix: str, mask: torch.Tensor) -> None:
        group_metrics = affinity_regression_metrics(yt[mask], yp[mask]) if bool(mask.any()) else {}
        for key in ("rmse", "mae", "pearson", "spearman", "true_std", "pred_std", "pred_true_std_ratio"):
            metrics[f"{prefix}_{key}"] = float(group_metrics.get(key, float("nan")))
        metrics[f"{prefix}_n"] = float(int(mask.sum().item()))

    kikd_mask = torch.zeros_like(tids, dtype=torch.bool)
    for type_id in KIKD_AFFINITY_TYPE_IDS:
        kikd_mask |= tids == int(type_id)
    add_group("kikd", kikd_mask)
    add_group("ic50", tids == AFFINITY_TYPE_TO_ID["IC50"])

    bin_specs = [
        ("bin_lt4", yt < 4.0),
        ("bin_4_6", (yt >= 4.0) & (yt < 6.0)),
        ("bin_6_8", (yt >= 6.0) & (yt < 8.0)),
        ("bin_gt8", yt >= 8.0),
    ]
    for name, mask in bin_specs:
        bin_metrics = affinity_regression_metrics(yt[mask], yp[mask]) if bool(mask.any()) else {}
        metrics[f"{name}_rmse"] = float(bin_metrics.get("rmse", float("nan")))
        metrics[f"{name}_n"] = float(int(mask.sum().item()))
    return metrics


@torch.no_grad()
def evaluate_cross_modal(
    model: AffinityScorerModel,
    semantic_encoder: SemanticEncoder,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
    temperature: float,
) -> float:
    model.eval()
    semantic_encoder.eval()
    losses: List[float] = []
    for lig, pocket, _, _ in loader:
        lig = lig.to(device, non_blocking=True)
        pocket = pocket.to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
            out = model(lig, pocket)
            semantic_out = semantic_encoder(lig, pocket)
            valid_graph = torch.zeros(
                out["affinity_pred_norm"].size(0),
                dtype=torch.bool,
                device=out["affinity_pred_norm"].device,
            )
            if out["valid_pair"].any():
                valid_graph[torch.unique(out["pair_batch"][out["valid_pair"]]).long()] = True
            if int(valid_graph.sum().item()) > 1:
                loss = cross_modal_infonce_loss(
                    out["contrastive_z"][valid_graph],
                    semantic_out["semantic_z"][valid_graph],
                    temperature=temperature,
                )
                losses.append(float(loss.detach().cpu().item()))
    return float(np.mean(losses)) if losses else float("nan")


@torch.no_grad()
def evaluate_pose_groups(
    model: AffinityScorerModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
    rank_margin: float,
) -> Dict[str, float]:
    model.eval()
    scores_all: List[torch.Tensor] = []
    rmsd_all: List[torch.Tensor] = []
    native_all: List[torch.Tensor] = []
    group_all: List[torch.Tensor] = []
    valid_pose_all: List[torch.Tensor] = []
    group_offset = 0
    for batch in loader:
        lig = batch["lig"].to(device, non_blocking=True)
        pocket = batch["pocket"].to(device, non_blocking=True)
        with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
            out = model(lig, pocket)
        group_device = batch["complex_index"].long().to(device)
        scores = out["affinity_pred"].float()
        valid_pose = torch.zeros(scores.numel(), dtype=torch.bool, device=scores.device)
        if out["valid_pair"].any():
            valid_pose[torch.unique(out["pair_batch"][out["valid_pair"]]).long()] = True
        scores_all.append(scores.detach().float().cpu())
        rmsd_all.append(batch["rmsd"].float().cpu())
        native_all.append(batch["is_native"].bool().cpu())
        group_all.append(batch["complex_index"].long().cpu() + group_offset)
        valid_pose_all.append(valid_pose.detach().cpu())
        group_offset += int(group_device.max().item()) + 1 if group_device.numel() else 0
    if not scores_all:
        return pose_ranking_metrics(
            torch.empty(0), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool), torch.empty(0), rank_margin
        )
    return pose_ranking_metrics(
        torch.cat(scores_all),
        torch.cat(group_all),
        torch.cat(native_all),
        torch.cat(rmsd_all),
        rank_margin,
        torch.cat(valid_pose_all),
    )


@torch.no_grad()
def evaluate_conditional_pose_groups(
    model: AffinityScorerModel,
    semantic_encoder: SemanticEncoder,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
    margin: float,
) -> Dict[str, float]:
    model.eval()
    semantic_encoder.eval()
    scores_all: List[torch.Tensor] = []
    rmsd_all: List[torch.Tensor] = []
    native_all: List[torch.Tensor] = []
    group_all: List[torch.Tensor] = []
    valid_pose_all: List[torch.Tensor] = []
    group_offset = 0
    for batch in loader:
        lig = batch["lig"].to(device, non_blocking=True)
        pocket = batch["pocket"].to(device, non_blocking=True)
        semantic_lig = batch["semantic_lig"].to(device, non_blocking=True)
        semantic_pocket = batch["semantic_pocket"].to(device, non_blocking=True)
        group_device = batch["complex_index"].long().to(device)
        with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
            out = model(lig, pocket)
            semantic_out = semantic_encoder(semantic_lig, semantic_pocket)
            scores = torch.sum(
                out["contrastive_z"].float() * semantic_out["semantic_z"][group_device].float(),
                dim=-1,
            )
        # Far decoys without an interface-cutoff pair remain valid negatives;
        # the 3D model already provides their nearest-pair fallback representation.
        valid_pose = torch.ones(scores.numel(), dtype=torch.bool, device=scores.device)
        scores_all.append(scores.detach().float().cpu())
        rmsd_all.append(batch["rmsd"].float().cpu())
        native_all.append(batch["is_native"].bool().cpu())
        group_all.append(batch["complex_index"].long().cpu() + group_offset)
        valid_pose_all.append(valid_pose.detach().cpu())
        group_offset += int(group_device.max().item()) + 1 if group_device.numel() else 0
    if not scores_all:
        return pose_ranking_metrics(
            torch.empty(0), torch.empty(0, dtype=torch.long), torch.empty(0, dtype=torch.bool), torch.empty(0), margin
        )
    return pose_ranking_metrics(
        torch.cat(scores_all),
        torch.cat(group_all),
        torch.cat(native_all),
        torch.cat(rmsd_all),
        margin,
        torch.cat(valid_pose_all),
    )


def build_pose_loaders(
    args: argparse.Namespace,
    dataset: Any,
    splits: Dict[str, List[int]],
    device: torch.device,
) -> Tuple[AffinityPoseGroupDataset, AffinityPoseGroupDataset, DataLoader, DataLoader]:
    for path, label in (
        (args.pose_train_lmdb, "Stage-2B train pose LMDB"),
        (args.pose_valid_lmdb, "Stage-2B valid pose LMDB"),
    ):
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} not found: {path}")
    common = {
        "hard_decoys_per_complex": args.pose_hard_decoys,
        "mid_decoys_per_complex": args.pose_mid_decoys,
        "hard_rmsd_min": args.hard_rmsd_min,
        "hard_rmsd_max": args.hard_rmsd_max,
        "mid_rmsd_min": args.mid_rmsd_min,
        "mid_rmsd_max": args.mid_rmsd_max,
        "seed": args.seed,
        "max_lmdb_samples": args.pose_max_lmdb_samples,
    }
    pose_train = AffinityPoseGroupDataset(
        dataset,
        splits["train"],
        args.pose_train_lmdb,
        random_sample=True,
        **common,
    )
    pose_valid = AffinityPoseGroupDataset(
        dataset,
        splits["val"],
        args.pose_valid_lmdb,
        random_sample=False,
        **common,
    )
    split_codes = {
        name: {dataset.rows[i].complex_id.lower() for i in indices}
        for name, indices in splits.items()
    }
    forbidden_train = set().union(*(codes for name, codes in split_codes.items() if name != "train"))
    forbidden_valid = set().union(*(codes for name, codes in split_codes.items() if name != "val"))
    train_leaks = pose_train.lmdb_codes & forbidden_train
    valid_leaks = pose_valid.lmdb_codes & forbidden_valid
    lmdb_overlap = pose_train.lmdb_codes & pose_valid.lmdb_codes
    if not args.allow_pose_split_overlap and (train_leaks or valid_leaks or lmdb_overlap):
        details = []
        if train_leaks:
            details.append(f"train LMDB has {len(train_leaks)} non-train codes")
        if valid_leaks:
            details.append(f"valid LMDB has {len(valid_leaks)} non-val codes")
        if lmdb_overlap:
            details.append(f"train/valid LMDBs share {len(lmdb_overlap)} codes")
        raise ValueError(
            "Stage-2B pose split leakage detected: "
            + "; ".join(details)
            + ". Regenerate LMDBs from affinityV2.export_pose_split_codes. "
            + "Use --allow_pose_split_overlap only for synthetic/debug smoke tests."
        )
    if pose_train.n_rankable < 1:
        raise ValueError("Stage-2B train pose LMDB has no rankable complexes overlapping the affinity train split")
    if pose_valid.n_rankable < 1:
        raise ValueError("Stage-2B valid pose LMDB has no rankable complexes overlapping the affinity val split")
    audit_status = "BYPASSED FOR DEBUG" if args.allow_pose_split_overlap else "passed"
    print(
        f"Pose split audit {audit_status}: train_lmdb_codes={len(pose_train.lmdb_codes)} "
        f"valid_lmdb_codes={len(pose_valid.lmdb_codes)} overlap={len(lmdb_overlap)}",
        flush=True,
    )
    loader_kwargs = {
        "batch_size": max(1, int(args.pose_complex_batch_size)),
        "num_workers": args.num_workers,
        "collate_fn": collate_affinity_pose_groups,
        "pin_memory": device.type == "cuda",
    }
    n_rankable = pose_train.n_rankable
    n_native_only = len(pose_train) - n_rankable
    target = float(args.pose_rankable_fraction)
    if target < 0.0:
        return (
            pose_train,
            pose_valid,
            DataLoader(pose_train, shuffle=True, **loader_kwargs),
            DataLoader(pose_valid, shuffle=False, **loader_kwargs),
        )
    target = min(1.0, max(0.0, target))
    if n_native_only <= 0:
        weights = [1.0 / n_rankable] * len(pose_train)
    elif target <= 0.0:
        weights = [0.0 if pose_train.is_rankable(i) else 1.0 / n_native_only for i in range(len(pose_train))]
    else:
        weights = [
            target / n_rankable if pose_train.is_rankable(i) else (1.0 - target) / n_native_only
            for i in range(len(pose_train))
        ]
    train_sampler = WeightedRandomSampler(weights, num_samples=len(pose_train), replacement=True)
    return (
        pose_train,
        pose_valid,
        DataLoader(pose_train, sampler=train_sampler, **loader_kwargs),
        DataLoader(pose_valid, shuffle=False, **loader_kwargs),
    )


def main() -> None:
    suppress_rdkit_logs()
    args = parse_args()
    validate_args(args)
    seed_all(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    use_amp = bool(args.amp and device.type == "cuda")
    amp_dtype = autocast_dtype(args, device)
    use_scaler = bool(use_amp and amp_dtype == torch.float16)

    dataset, subsets, splits = build_native_datasets(
        args.pl_root,
        args.pl_index,
        args.casf_root,
        seed=args.seed,
        val_fraction=args.val_fraction,
        internal_test_fraction=args.internal_test_fraction,
        allowed_affinity_types=args.affinity_label_types.split(",") if args.affinity_label_types.strip() else None,
        max_samples=args.max_samples,
        skip_invalid=True,
    )
    if "train" not in subsets or "val" not in subsets:
        raise SystemExit("Train/val split is empty; check CASF ids, max_samples, or data paths.")
    y_mean, y_std = target_mean_std(dataset, splits["train"])
    calibration_label_types = parse_affinity_type_filter(args.calibration_label_types)
    calibration_indices = split_indices_by_affinity_type(dataset, splits["train"], calibration_label_types)
    if calibration_label_types and not calibration_indices:
        raise SystemExit(f"Calibration split is empty for label types: {args.calibration_label_types}")
    train_tail_count = tail_sample_count(dataset, splits["train"], args.tail_sample_low_pk, args.tail_sample_high_pk)
    calibration_tail_count = tail_sample_count(dataset, calibration_indices, args.tail_sample_low_pk, args.tail_sample_high_pk)
    train_sampler = make_tail_weighted_sampler(
        dataset,
        splits["train"],
        args.tail_sample_weight,
        args.tail_sample_low_pk,
        args.tail_sample_high_pk,
    )
    calibration_sampler = make_tail_weighted_sampler(
        dataset,
        calibration_indices,
        args.tail_sample_weight,
        args.tail_sample_low_pk,
        args.tail_sample_high_pk,
    )

    train_loader = DataLoader(
        subsets["train"],
        batch_size=args.batch_size,
        shuffle=train_sampler is None,
        sampler=train_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_native_affinity_batch,
        pin_memory=device.type == "cuda",
    )
    calibration_loader = DataLoader(
        Subset(dataset, calibration_indices),
        batch_size=args.batch_size,
        shuffle=calibration_sampler is None,
        sampler=calibration_sampler,
        num_workers=args.num_workers,
        collate_fn=collate_native_affinity_batch,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        subsets["val"],
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_native_affinity_batch,
        pin_memory=device.type == "cuda",
    )
    official_casf_codes = read_casf_core_ids(args.casf_root)
    native_train_val_codes = {
        dataset.rows[i].complex_id.lower()
        for split_name in ("train", "val")
        for i in splits[split_name]
    }
    native_casf_overlap = official_casf_codes & native_train_val_codes
    if native_casf_overlap:
        examples = ", ".join(sorted(native_casf_overlap)[:5])
        raise ValueError(
            f"CASF leakage: native train/val contains {len(native_casf_overlap)} official CASF codes, "
            f"e.g. {examples}"
        )
    pose_train_dataset: Optional[AffinityPoseGroupDataset] = None
    pose_valid_dataset: Optional[AffinityPoseGroupDataset] = None
    pose_train_loader: Optional[DataLoader] = None
    pose_valid_loader: Optional[DataLoader] = None
    if args.stage2b_epochs > 0 and args.lambda_stage2b_conditional > 0.0:
        pose_train_dataset, pose_valid_dataset, pose_train_loader, pose_valid_loader = build_pose_loaders(
            args,
            dataset,
            splits,
            device,
        )
        pose_casf_overlap = official_casf_codes & (
            pose_train_dataset.lmdb_codes | pose_valid_dataset.lmdb_codes
        )
        if pose_casf_overlap:
            examples = ", ".join(sorted(pose_casf_overlap)[:5])
            raise ValueError(
                f"CASF leakage: pose train/valid LMDBs contain {len(pose_casf_overlap)} official CASF codes, "
                f"e.g. {examples}"
            )

    model = AffinityScorerModel(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        ligand_r_cut=args.ligand_r_cut,
        pocket_r_cut=args.pocket_r_cut,
        interface_cutoff=args.interface_cutoff,
        max_neighbors_per_lig=args.max_neighbors_per_lig,
        max_pairs_per_graph=args.max_pairs_per_graph,
        pair_dim=args.pair_dim,
        dropout=args.dropout,
        y_mean=y_mean,
        y_std=y_std,
    ).to(device)
    semantic_encoder = SemanticEncoder(
        hidden_dim=args.semantic_hidden_dim,
        num_layers=args.semantic_layers,
        residue_cutoff=args.semantic_residue_cutoff,
        residue_max_neighbors=args.semantic_residue_max_neighbors,
        dropout=args.dropout,
    ).to(device)

    if not args.no_unified_init and args.unified_init and args.unified_init.lower() != "none":
        if os.path.isfile(args.unified_init):
            info = model.load_towers_from_unified_checkpoint(args.unified_init, strict=False)
            print(f"Loaded unified encoder init: {info}")
        else:
            print(f"Unified checkpoint not found, using random init: {args.unified_init}")

    scaler = GradScaler(enabled=use_scaler)
    best_val = float("inf")
    best_selection_metric = float("inf")
    best_stage2_pair_val = float("inf")
    best_stage2b_margin = float("-inf")
    best_stage2b_gap = float("-inf")
    best_native_metrics: Dict[str, float] = {}
    pre_stage2b_metrics: Dict[str, float] = {}
    last_val_metrics: Dict[str, float] = {}
    optimizer: Optional[torch.optim.Optimizer] = None
    scheduler: Optional[torch.optim.lr_scheduler.CosineAnnealingLR] = None
    base_lrs: List[float] = []
    current_stage = ""
    epoch_in_stage = 0
    early_stop_bad_epochs = 0
    csv_path = epoch_csv_path(args)
    stage2_pair_save_path = stage2_pair_checkpoint_path(args)
    if csv_path is not None and os.path.isfile(csv_path):
        os.remove(csv_path)

    print(
        f"Dataset: total={len(dataset)} train={len(subsets['train'])} val={len(subsets['val'])} "
        f"excluded_casf_ids={len(subsets['test']) if 'test' in subsets else 0} "
        f"y_mean={y_mean:.4f} y_std={y_std:.4f}",
        flush=True,
    )
    print(
        f"Affinity weighting: ic50_loss_weight={args.ic50_loss_weight:.3f} "
        f"tail_alpha={args.affinity_tail_weight_alpha:.3f} tail_threshold={args.affinity_tail_weight_threshold:.3f} "
        f"tail_sample_weight={args.tail_sample_weight:.3f} "
        f"tail_sample_bins=<{args.tail_sample_low_pk:.1f},>={args.tail_sample_high_pk:.1f} "
        f"train_tail={train_tail_count}/{len(splits['train'])} "
        f"calibration_tail={calibration_tail_count}/{len(calibration_indices)} "
        f"best_metric={args.best_metric} calibration_labels={args.calibration_label_types or 'all'} "
        f"calibration_train={len(calibration_indices)}",
        flush=True,
    )
    print(
        f"Batch: per_step={args.batch_size} grad_accum_steps={args.grad_accum_steps} "
        f"effective_batch={args.batch_size * max(1, args.grad_accum_steps)}",
        flush=True,
    )
    print(
        f"Semantic encoder: hidden={args.semantic_hidden_dim} layers={args.semantic_layers} "
        f"residue_cutoff={args.semantic_residue_cutoff:.1f}A training_only=True",
        flush=True,
    )
    if pose_train_dataset is not None and pose_valid_dataset is not None:
        print(
            f"Stage2B pose groups: train={len(pose_train_dataset)} rankable_train={pose_train_dataset.n_rankable} "
            f"valid={len(pose_valid_dataset)} rankable_valid={pose_valid_dataset.n_rankable} "
            f"poses/complex=1+{args.pose_hard_decoys}+{args.pose_mid_decoys}",
            flush=True,
        )

    for epoch in range(1, args.epochs + 1):
        stage = stage_for_epoch(epoch, args)
        if stage != current_stage:
            current_stage = stage
            epoch_in_stage = 0
            if stage == "stage2b":
                if pose_train_loader is None or pose_valid_loader is None:
                    raise RuntimeError("Stage 2B requires pose-aware train and validation loaders")
                pre_stage2b_metrics = dict(best_native_metrics)
            elif stage == "stage3":
                stage3_start_metrics = dict(last_val_metrics)
                if args.reload_best_before_stage3:
                    if os.path.isfile(stage2_pair_save_path):
                        saved = torch.load(stage2_pair_save_path, map_location=device, weights_only=False)
                        semantic_encoder.load_state_dict(saved["semantic_encoder_state_dict"], strict=True)
                        model.load_state_dict(saved["model_state_dict"], strict=True)
                        stage3_start_metrics = dict(saved.get("val_metrics", stage3_start_metrics))
                        print(
                            f"Reloaded conditional pre-Stage3 checkpoint from epoch={saved.get('epoch')} "
                            f"val_rmse={saved.get('best_val_rmse')}",
                            flush=True,
                        )
                    else:
                        print(
                            "No eligible Stage-2B pair checkpoint was saved; "
                            "continuing Stage 3 from the final Stage-2B state.",
                            flush=True,
                        )
                start_rmse = float(stage3_start_metrics.get("rmse", float("nan")))
                start_selection_metric = selected_affinity_metric(stage3_start_metrics, args.best_metric)
                if np.isfinite(start_rmse):
                    best_val = start_rmse
                    best_selection_metric = start_selection_metric if np.isfinite(start_selection_metric) else start_rmse
                    best_native_metrics = dict(stage3_start_metrics)
                    os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "args": vars(args),
                            "y_mean": y_mean,
                            "y_std": y_std,
                            "splits": splits,
                            "best_val_rmse": best_val,
                            "best_selection_metric": best_selection_metric,
                            "best_metric": args.best_metric,
                            "val_metrics": stage3_start_metrics,
                            "checkpoint_kind": "postcontrast_stage3_start",
                            "epoch": epoch - 1,
                        },
                        args.save_path,
                    )
            elif stage == "calibration":
                early_stop_bad_epochs = 0
                calibration_start = args.save_path
                if os.path.isfile(calibration_start):
                    saved = torch.load(calibration_start, map_location=device, weights_only=False)
                    model.load_state_dict(saved["model_state_dict"], strict=True)
                    print(
                        f"Reloaded calibration start checkpoint kind={saved.get('checkpoint_kind')} "
                        f"epoch={saved.get('epoch')} val_rmse={saved.get('val_metrics', {}).get('rmse')}",
                        flush=True,
                    )
            apply_stage(model, semantic_encoder, stage, args)
            optimizer = make_optimizer(model, semantic_encoder, args, stage)
            if stage == "stage1":
                stage_epochs = args.stage1_epochs
            elif stage == "stage2a":
                stage_epochs = args.stage2a_epochs
            elif stage == "stage2b":
                stage_epochs = args.stage2b_epochs
            elif stage == "stage3":
                stage_epochs = (
                    args.epochs
                    - args.stage1_epochs
                    - args.stage2a_epochs
                    - args.stage2b_epochs
                    - args.calibration_epochs
                )
            else:
                stage_epochs = args.calibration_epochs
            scheduler = (
                make_cosine_scheduler(
                    optimizer,
                    total_epochs=stage_epochs,
                    warmup_epochs=args.warmup_epochs,
                )
                if args.decay == "cosine"
                else None
            )
            base_lrs = [float(g["lr"]) for g in optimizer.param_groups]
            print(
                f"Entering {stage}: model_trainable={sum(p.numel() for _, p in trainable_named_parameters(model))} "
                f"semantic_trainable={sum(p.numel() for _, p in trainable_named_parameters(semantic_encoder))}",
                flush=True,
            )
        epoch_in_stage += 1
        assert optimizer is not None
        set_warmup_lr(
            optimizer,
            base_lrs,
            epoch_in_stage,
            args.warmup_epochs,
            args.warmup_start_factor,
        )

        model.train()
        semantic_encoder.train(stage in {"stage2a", "stage2b"})
        losses: List[float] = []
        affinity_losses: List[float] = []
        alignment_losses: List[float] = []
        infonce_losses: List[float] = []
        decoy_losses: List[float] = []
        if stage == "stage2b":
            native_effective_batch = max(1, int(args.batch_size) * max(1, int(args.grad_accum_steps)))
            auto_stage3_accum = (
                native_effective_batch + max(1, int(args.pose_complex_batch_size)) - 1
            ) // max(1, int(args.pose_complex_batch_size))
            accum_steps = max(
                1,
                int(args.pose_grad_accum_steps) if args.pose_grad_accum_steps > 0 else auto_stage3_accum,
            )
        else:
            accum_steps = max(1, int(args.grad_accum_steps))
        contrastive_warmup_factor = 0.0
        if stage == "stage2a":
            contrastive_progress = min(
                1.0,
                epoch_in_stage / float(max(1, args.stage2a_contrastive_warmup_epochs)),
            )
            contrastive_warmup_factor = float(contrastive_progress)
        elif stage == "stage2b":
            contrastive_progress = min(
                1.0,
                epoch_in_stage / float(max(1, args.stage2b_contrastive_warmup_epochs)),
            )
            contrastive_warmup_factor = float(contrastive_progress)
            assert pose_train_dataset is not None
            pose_train_dataset.set_epoch(epoch)
        if stage == "stage2b":
            active_loader = pose_train_loader
        elif stage == "calibration":
            active_loader = calibration_loader
        else:
            active_loader = train_loader
        assert active_loader is not None
        optimizer.zero_grad(set_to_none=True)
        progress = tqdm(
            enumerate(active_loader, start=1),
            total=len(active_loader),
            desc=f"epoch {epoch:03d} {stage}",
            dynamic_ncols=True,
            leave=True,
        )
        optimizer_steps = 0
        for step, batch in progress:
            if stage == "stage2b":
                lig = batch["lig"].to(device, non_blocking=True)
                pocket = batch["pocket"].to(device, non_blocking=True)
                semantic_lig = batch["semantic_lig"].to(device, non_blocking=True)
                semantic_pocket = batch["semantic_pocket"].to(device, non_blocking=True)
                y = batch["y_pk"].to(device, non_blocking=True)
                affinity_type_id = batch["affinity_type_id"].to(device, non_blocking=True)
                is_native = batch["is_native"].to(device, non_blocking=True)
                complex_index = batch["complex_index"].to(device, non_blocking=True)
            else:
                lig, pocket, y, affinity_type_id = batch
                lig = lig.to(device, non_blocking=True)
                pocket = pocket.to(device, non_blocking=True)
                y = y.to(device, non_blocking=True)
                affinity_type_id = affinity_type_id.to(device, non_blocking=True)
            with autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                out = model(lig, pocket)
                if stage == "stage2b":
                    native_out = {"affinity_pred_norm": out["affinity_pred_norm"][is_native]}
                    native_weights = affinity_sample_weights(affinity_type_id[is_native], args.ic50_loss_weight)
                    affinity_loss = normalized_affinity_loss(
                        native_out,
                        y[is_native],
                        model.y_mean,
                        model.y_std,
                        loss_mode=args.affinity_loss,
                        mse_weight=args.affinity_mse_weight,
                        tail_weight_alpha=args.affinity_tail_weight_alpha,
                        tail_weight_threshold=args.affinity_tail_weight_threshold,
                        sample_weight=native_weights,
                    )
                    semantic_out = semantic_encoder(semantic_lig, semantic_pocket)
                    semantic_z = semantic_out["semantic_z"]
                    valid_pose = torch.ones_like(is_native)
                    alignment_loss = affinity_loss.detach() * 0.0
                    infonce_loss = affinity_loss.detach() * 0.0
                    decoy_loss = conditional_pose_contrastive_loss(
                        out["contrastive_z"],
                        semantic_z,
                        complex_index,
                        is_native,
                        margin=args.contrastive_margin,
                        temperature=args.conditional_temperature,
                        valid_pose=valid_pose,
                    )
                    loss = (
                        affinity_loss
                        + contrastive_warmup_factor * float(args.lambda_stage2b_conditional) * decoy_loss
                    )
                else:
                    sample_weights = affinity_sample_weights(affinity_type_id, args.ic50_loss_weight)
                    affinity_loss = normalized_affinity_loss(
                        out,
                        y,
                        model.y_mean,
                        model.y_std,
                        loss_mode=args.affinity_loss,
                        mse_weight=args.affinity_mse_weight,
                        tail_weight_alpha=args.affinity_tail_weight_alpha,
                        tail_weight_threshold=args.affinity_tail_weight_threshold,
                        sample_weight=sample_weights,
                    )
                    alignment_loss = affinity_loss.detach() * 0.0
                    infonce_loss = affinity_loss.detach() * 0.0
                    decoy_loss = affinity_loss.detach() * 0.0
                    if stage == "stage2a":
                        semantic_out = semantic_encoder(lig, pocket)
                        valid_graph = torch.zeros(
                            out["affinity_pred_norm"].size(0),
                            dtype=torch.bool,
                            device=out["affinity_pred_norm"].device,
                        )
                        if out["valid_pair"].any():
                            valid_graph[torch.unique(out["pair_batch"][out["valid_pair"]]).long()] = True
                        if valid_graph.any():
                            infonce_loss = cross_modal_infonce_loss(
                                out["contrastive_z"][valid_graph],
                                semantic_out["semantic_z"][valid_graph],
                                temperature=args.infonce_temperature,
                            )
                        loss = affinity_loss + contrastive_warmup_factor * float(args.lambda_stage2_infonce) * infonce_loss
                    else:
                        loss = affinity_loss
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                progress.set_postfix(loss="nonfinite", lr=f"{optimizer.param_groups[0]['lr']:.2e}")
                continue
            losses.append(float(loss.detach().cpu().item()))
            affinity_losses.append(float(affinity_loss.detach().cpu().item()))
            alignment_losses.append(float(alignment_loss.detach().cpu().item()))
            infonce_losses.append(float(infonce_loss.detach().cpu().item()))
            decoy_losses.append(float(decoy_loss.detach().cpu().item()))
            scaled_loss = loss / float(accum_steps)
            scaler.scale(scaled_loss).backward()
            reached_debug_cap = args.max_steps_per_epoch > 0 and step >= args.max_steps_per_epoch
            should_step = (step % accum_steps == 0) or (step == len(active_loader)) or reached_debug_cap
            if should_step:
                scaler.unscale_(optimizer)
                if args.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                    torch.nn.utils.clip_grad_norm_(semantic_encoder.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                optimizer_steps += 1
            running_loss = float(np.mean(losses[-min(len(losses), 50):]))
            progress.set_postfix(
                loss=f"{float(loss.detach().cpu().item()):.4f}",
                avg50=f"{running_loss:.4f}",
                aff=f"{float(affinity_loss.detach().cpu().item()):.4f}",
                align=f"{float(alignment_loss.detach().cpu().item()):.4f}",
                nce=f"{float(infonce_loss.detach().cpu().item()):.4f}",
                decoy=f"{float(decoy_loss.detach().cpu().item()):.4f}",
                lr=f"{optimizer.param_groups[0]['lr']:.2e}",
                accum=f"{step % accum_steps}/{accum_steps}",
                opt=optimizer_steps,
            )
            if args.max_steps_per_epoch > 0 and step >= args.max_steps_per_epoch:
                break

        train_loss = float(np.mean(losses)) if losses else float("nan")
        train_affinity_loss = float(np.mean(affinity_losses)) if affinity_losses else float("nan")
        train_alignment_loss = float(np.mean(alignment_losses)) if alignment_losses else float("nan")
        train_infonce_loss = float(np.mean(infonce_losses)) if infonce_losses else float("nan")
        train_decoy_loss = float(np.mean(decoy_losses)) if decoy_losses else float("nan")
        if scheduler is not None and epoch_in_stage > args.warmup_epochs:
            scheduler.step()

        val_metrics = evaluate(model, val_loader, device, use_amp, amp_dtype)
        last_val_metrics = dict(val_metrics)
        stage2_val_infonce = (
            evaluate_cross_modal(
                model,
                semantic_encoder,
                val_loader,
                device,
                use_amp,
                amp_dtype,
                args.infonce_temperature,
            )
            if stage == "stage2a"
            else float("nan")
        )
        conditional_val_metrics = (
            evaluate_conditional_pose_groups(
                model,
                semantic_encoder,
                pose_valid_loader,
                device,
                use_amp,
                amp_dtype,
                args.contrastive_margin,
            )
            if stage == "stage2b" and pose_valid_loader is not None
            else {}
        )
        pose_val_metrics = (
            evaluate_pose_groups(
                model,
                pose_valid_loader,
                device,
                use_amp,
                amp_dtype,
                args.pose_rank_margin,
            )
            if stage in {"stage2b", "stage3"} and pose_valid_loader is not None
            else {}
        )
        stage2b_native_eligible = False
        affinity_saved = False
        stage2_pair_saved = False
        epoch_checkpoint_saved = False
        epoch_checkpoint_path = ""
        selection_metric = selected_affinity_metric(val_metrics, args.best_metric)
        affinity_should_save = bool(np.isfinite(selection_metric) and selection_metric < best_selection_metric)
        if stage == "calibration" and args.early_stop_patience > 0:
            early_stop_bad_epochs = 0 if affinity_should_save else early_stop_bad_epochs + 1
        stage2_pair_should_save = False
        if stage == "stage2b":
            baseline_rmse = float(pre_stage2b_metrics.get("rmse", best_val))
            baseline_pearson = float(pre_stage2b_metrics.get("pearson", float("-inf")))
            stage2b_native_eligible = bool(
                np.isfinite(val_metrics["rmse"])
                and val_metrics["rmse"] <= baseline_rmse + float(args.stage2b_rmse_tolerance)
                and (
                    not np.isfinite(baseline_pearson)
                    or val_metrics["pearson"] >= baseline_pearson - float(args.stage2b_pearson_tolerance)
                )
            )
            margin_accuracy = float(conditional_val_metrics.get("margin_accuracy", float("nan")))
            mean_score_gap = float(conditional_val_metrics.get("mean_score_gap", float("nan")))
            improves_margin = margin_accuracy > best_stage2b_margin
            improves_tie_gap = np.isclose(margin_accuracy, best_stage2b_margin) and mean_score_gap > best_stage2b_gap
            stage2_pair_should_save = bool(
                stage2b_native_eligible
                and np.isfinite(margin_accuracy)
                and np.isfinite(mean_score_gap)
                and (improves_margin or improves_tie_gap)
            )
        if affinity_should_save:
            best_selection_metric = selection_metric
            best_val = val_metrics["rmse"]
            best_native_metrics = dict(val_metrics)
            os.makedirs(os.path.dirname(args.save_path) or ".", exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "splits": splits,
                    "best_val_rmse": best_val,
                    "best_selection_metric": best_selection_metric,
                    "best_metric": args.best_metric,
                    "best_stage2b_margin_accuracy": best_stage2b_margin,
                    "best_stage2b_mean_score_gap": best_stage2b_gap,
                    "pose_val_metrics": pose_val_metrics,
                    "val_metrics": val_metrics,
                    "checkpoint_kind": "best_affinity",
                    "epoch": epoch,
                },
                args.save_path,
            )
            affinity_saved = True
        if stage2_pair_should_save:
            best_stage2_pair_val = float(val_metrics["rmse"])
            best_stage2b_margin = float(conditional_val_metrics["margin_accuracy"])
            best_stage2b_gap = float(conditional_val_metrics["mean_score_gap"])
            os.makedirs(os.path.dirname(stage2_pair_save_path) or ".", exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "semantic_encoder_state_dict": semantic_encoder.state_dict(),
                    "args": vars(args),
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "splits": splits,
                    "best_val_rmse": best_stage2_pair_val,
                    "best_metric": args.best_metric,
                    "best_conditional_margin_accuracy": best_stage2b_margin,
                    "best_conditional_mean_score_gap": best_stage2b_gap,
                    "conditional_val_metrics": conditional_val_metrics,
                    "pose_val_metrics": pose_val_metrics,
                    "val_metrics": val_metrics,
                    "checkpoint_kind": "best_stage2b_conditional_pair",
                    "epoch": epoch,
                },
                stage2_pair_save_path,
            )
            stage2_pair_saved = True
        if should_save_epoch_checkpoint(stage):
            epoch_checkpoint_path = epoch_eval_checkpoint_path(args, epoch, stage)
            os.makedirs(os.path.dirname(epoch_checkpoint_path) or ".", exist_ok=True)
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "args": vars(args),
                    "y_mean": y_mean,
                    "y_std": y_std,
                    "splits": splits,
                    "best_val_rmse": best_val,
                    "best_selection_metric": best_selection_metric,
                    "best_metric": args.best_metric,
                    "pose_val_metrics": pose_val_metrics,
                    "val_metrics": val_metrics,
                    "checkpoint_kind": "epoch_eval",
                    "stage": stage,
                    "epoch": epoch,
                },
                epoch_checkpoint_path,
            )
            epoch_checkpoint_saved = True

        lr = float(optimizer.param_groups[0]["lr"])
        print(
            f"epoch={epoch:03d} stage={stage} loss={train_loss:.4f} lr={lr:.2e} "
            f"val_rmse={val_metrics['rmse']:.4f} val_mae={val_metrics['mae']:.4f} "
            f"val_r={val_metrics['pearson']:.3f} val_rho={val_metrics['spearman']:.3f} "
            f"val_pred_std={val_metrics.get('pred_std', float('nan')):.3f} "
            f"val_std_ratio={val_metrics.get('pred_true_std_ratio', float('nan')):.3f} "
            f"val_kikd_rmse={val_metrics.get('kikd_rmse', float('nan')):.4f} "
            f"val_ic50_rmse={val_metrics.get('ic50_rmse', float('nan')):.4f} "
            f"val_kikd_std_ratio={val_metrics.get('kikd_pred_true_std_ratio', float('nan')):.3f} "
            f"bin_rmse=<4:{val_metrics.get('bin_lt4_rmse', float('nan')):.3f},"
            f"4-6:{val_metrics.get('bin_4_6_rmse', float('nan')):.3f},"
            f"6-8:{val_metrics.get('bin_6_8_rmse', float('nan')):.3f},"
            f">8:{val_metrics.get('bin_gt8_rmse', float('nan')):.3f} "
            f"best_metric={args.best_metric}:{selection_metric:.4f} "
            f"stage2_val_nce={stage2_val_infonce:.4f} "
            f"conditional_margin_acc={conditional_val_metrics.get('margin_accuracy', float('nan')):.3f} "
            f"conditional_gap={conditional_val_metrics.get('mean_score_gap', float('nan')):.3f} "
            f"pose_rank_acc={pose_val_metrics.get('rank_accuracy', float('nan')):.3f} "
            f"pose_margin_acc={pose_val_metrics.get('margin_accuracy', float('nan')):.3f} "
            f"pose_native_top1={pose_val_metrics.get('native_top1_rate', float('nan')):.3f}"
            + (
                f" early_stop={early_stop_bad_epochs}/{args.early_stop_patience}"
                if stage == "calibration" and args.early_stop_patience > 0
                else ""
            )
            + (f" epoch_ckpt={os.path.basename(epoch_checkpoint_path)}" if epoch_checkpoint_saved else ""),
            flush=True,
        )
        if csv_path is not None:
            append_epoch_csv(
                csv_path,
                {
                    "epoch": epoch,
                    "stage": stage,
                    "train_loss": train_loss,
                    "train_affinity_loss": train_affinity_loss,
                    "train_alignment_loss": train_alignment_loss,
                    "train_infonce_loss": train_infonce_loss,
                    "train_decoy_loss": train_decoy_loss,
                    "contrastive_warmup_factor": contrastive_warmup_factor,
                    "lr": lr,
                    "val_rmse": val_metrics.get("rmse"),
                    "val_mae": val_metrics.get("mae"),
                    "val_pearson": val_metrics.get("pearson"),
                    "val_spearman": val_metrics.get("spearman"),
                    "val_true_std": val_metrics.get("true_std"),
                    "val_pred_std": val_metrics.get("pred_std"),
                    "val_pred_true_std_ratio": val_metrics.get("pred_true_std_ratio"),
                    "val_all_rmse": val_metrics.get("all_rmse"),
                    "val_kikd_rmse": val_metrics.get("kikd_rmse"),
                    "val_ic50_rmse": val_metrics.get("ic50_rmse"),
                    "val_kikd_pred_std_ratio": val_metrics.get("kikd_pred_true_std_ratio"),
                    "val_bin_lt4_rmse": val_metrics.get("bin_lt4_rmse"),
                    "val_bin_4_6_rmse": val_metrics.get("bin_4_6_rmse"),
                    "val_bin_6_8_rmse": val_metrics.get("bin_6_8_rmse"),
                    "val_bin_gt8_rmse": val_metrics.get("bin_gt8_rmse"),
                    "best_selection_metric": best_selection_metric,
                    "stage2_val_infonce": stage2_val_infonce if np.isfinite(stage2_val_infonce) else "",
                    "conditional_val_margin_accuracy": conditional_val_metrics.get("margin_accuracy", ""),
                    "conditional_val_native_top1_rate": conditional_val_metrics.get("native_top1_rate", ""),
                    "conditional_val_mean_score_gap": conditional_val_metrics.get("mean_score_gap", ""),
                    "pose_val_rank_accuracy": pose_val_metrics.get("rank_accuracy", ""),
                    "pose_val_rank_violation_rate": pose_val_metrics.get("rank_violation_rate", ""),
                    "pose_val_margin_accuracy": pose_val_metrics.get("margin_accuracy", ""),
                    "pose_val_native_top1_rate": pose_val_metrics.get("native_top1_rate", ""),
                    "pose_val_mean_score_gap": pose_val_metrics.get("mean_score_gap", ""),
                    "pose_val_score_neg_rmsd_spearman": pose_val_metrics.get("score_neg_rmsd_spearman", ""),
                    "pose_val_rankable_complexes": pose_val_metrics.get("rankable_complexes", ""),
                    "stage2b_native_eligible": int(stage2b_native_eligible),
                    "best_val_rmse": best_val,
                    "best_stage2_pair_rmse": best_stage2_pair_val if np.isfinite(best_stage2_pair_val) else "",
                    "best_stage2b_margin_accuracy": best_stage2b_margin if np.isfinite(best_stage2b_margin) else "",
                    "best_stage2b_mean_score_gap": best_stage2b_gap if np.isfinite(best_stage2b_gap) else "",
                    "early_stop_bad_epochs": early_stop_bad_epochs,
                    "checkpoint_saved": int(affinity_saved),
                    "stage2_pair_checkpoint_saved": int(stage2_pair_saved),
                    "epoch_checkpoint_saved": int(epoch_checkpoint_saved),
                    "epoch_checkpoint_path": epoch_checkpoint_path,
                },
            )
        if (
            stage == "calibration"
            and args.early_stop_patience > 0
            and early_stop_bad_epochs >= args.early_stop_patience
        ):
            print(
                f"Early stopping at epoch={epoch}: {args.best_metric} did not improve for "
                f"{early_stop_bad_epochs} consecutive calibration epochs. "
                f"Best checkpoint: {args.save_path}",
                flush=True,
            )
            break


if __name__ == "__main__":
    main()
