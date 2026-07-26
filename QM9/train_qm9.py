#!/usr/bin/env python3
"""Fine-tune the repository's unified model on one EGNN QM9 target."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader

from qm9_data import (
    TARGET_BY_NAME,
    TARGET_SPECS,
    QM9MemmapDataset,
    collate_qm9,
    is_processed_dataset_ready,
    load_splits,
    prepare_qm9,
    target_mean_mad,
)
from qm9_model import QM9UnifiedFineTuner, load_pretrained_encoder


QM9_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = QM9_DIR.parent
DEFAULT_RAW_DIR = QM9_DIR / "data"
DEFAULT_PROCESSED_DIR = DEFAULT_RAW_DIR / "egnn_processed"
DEFAULT_PRETRAINED = PROJECT_ROOT / "epoch_3_encoder.pt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "使用本仓库 UnifiedPretrainingModel 按 EGNN 论文协议微调 QM9"
        )
    )
    parser.add_argument(
        "--target",
        choices=[spec.name for spec in TARGET_SPECS],
        required=True,
    )
    parser.add_argument("--raw-data-dir", type=Path, default=DEFAULT_RAW_DIR)
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=DEFAULT_PROCESSED_DIR,
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--pretrained",
        type=Path,
        default=DEFAULT_PRETRAINED,
        help="统一模型预训练权重（默认读取项目根目录 epoch_3_encoder.pt）",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--allow-partial-pretrained", action="store_true")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--eval-only", action="store_true")

    # Practical fine-tuning defaults. The EGNN reference trained for 1000
    # epochs from scratch; the unified model starts from pretrained weights.
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help=(
            "兼容旧命令：同时覆盖 encoder/head LR；新实验应分别使用 "
            "--encoder-lr 和 --head-lr"
        ),
    )
    parser.add_argument(
        "--encoder-lr",
        type=float,
        default=None,
        help="预训练编码器峰值学习率（默认: 2e-5）",
    )
    parser.add_argument(
        "--head-lr",
        type=float,
        default=None,
        help=(
            "随机初始化回归头峰值学习率（默认: gap/homo/lumo=3e-4，"
            "其余=2e-4）"
        ),
    )
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--eval-interval", type=int, default=1)
    parser.add_argument(
        "--early-stopping-patience",
        type=int,
        default=35,
        help="验证集 MAE 连续多少次评测未改善后停止；0 表示禁用",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        type=float,
        default=0.0,
        help="计为改善所需的最小验证集 MAE 降幅（默认: 0）",
    )

    # Requested additions.
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument(
        "--decay",
        choices=("cosine", "linear"),
        default="cosine",
    )
    parser.add_argument("--dropout", type=float, default=0.1)

    # Unified model configuration.
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--r-cut", type=float, default=6.0)
    parser.add_argument("--max-num-neighbors", type=int, default=32)
    parser.add_argument("--rbf-kernels", type=int, default=96)
    parser.add_argument("--rbf-start", type=float, default=0.0)
    parser.add_argument("--rbf-std-width", type=float, default=1.5)
    parser.add_argument(
        "--update-coords",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "是否在 QM9 前向中更新坐标；新实验默认关闭，旧 checkpoint "
            "恢复时自动沿用其训练设置"
        ),
    )
    parser.add_argument("--gradient-checkpointing", action="store_true")

    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument(
        "--amp-dtype",
        choices=("bf16", "fp16"),
        default="bf16",
    )
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument(
        "--collapse-std-threshold",
        type=float,
        default=1e-8,
        help=(
            "验证集归一化预测标准差低于该值时判定为常数预测崩溃并停止；"
            "设为 0 可禁用"
        ),
    )
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--save-last-every", type=int, default=1)
    parser.add_argument(
        "--overwrite-output",
        action="store_true",
        help="开始新实验前覆盖 output-dir 中已有的训练产物",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    # Explicitly debug-only truncation. Full defaults preserve paper splits.
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-valid-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    args = parser.parse_args()

    if args.epochs < 1:
        parser.error("--epochs 必须大于 0")
    if args.batch_size < 1:
        parser.error("--batch-size 必须大于 0")
    if args.eval_interval < 1:
        parser.error("--eval-interval 必须大于 0")
    if args.early_stopping_patience < 0:
        parser.error("--early-stopping-patience 必须大于等于 0")
    if args.early_stopping_min_delta < 0:
        parser.error("--early-stopping-min-delta 必须大于等于 0")
    for name in ("lr", "encoder_lr", "head_lr"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} 必须大于 0")
    if args.weight_decay < 0:
        parser.error("--weight-decay 必须大于等于 0")
    if args.grad_clip < 0:
        parser.error("--grad-clip 必须大于等于 0")
    if args.collapse_std_threshold < 0:
        parser.error("--collapse-std-threshold 必须大于等于 0")
    if not 0.0 <= args.warmup_ratio < 1.0:
        parser.error("--warmup-ratio 必须位于 [0, 1)")
    if not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout 必须位于 [0, 1)")
    if args.eval_only and args.resume is None:
        parser.error("--eval-only 必须配合 --resume")
    return args


def seed_everything(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def resolve_device(requested: str) -> torch.device:
    if requested.startswith("cuda") and not torch.cuda.is_available():
        print("[警告] CUDA 不可用，回退到 CPU")
        return torch.device("cpu")
    return torch.device(requested)


def automatic_head_lr(target: str) -> float:
    """Conservative LR for the randomly initialized 512-wide readout."""
    return 3e-4 if target in {"gap", "homo", "lumo"} else 2e-4


def resolve_learning_rates(
    args: argparse.Namespace,
    checkpoint_args: Optional[Dict[str, Any]] = None,
) -> tuple[float, float]:
    """Resolve discriminative encoder/readout peak learning rates."""
    if args.lr is not None:
        if args.encoder_lr is not None or args.head_lr is not None:
            raise ValueError(
                "--lr 不能与 --encoder-lr/--head-lr 同时使用"
            )
        print(
            "[警告] --lr 会让预训练编码器和随机回归头使用相同学习率；"
            "仅用于复现旧实验。"
        )
        return float(args.lr), float(args.lr)

    saved = checkpoint_args or {}
    encoder_lr = args.encoder_lr
    if encoder_lr is None:
        saved_encoder_lr = saved.get("encoder_lr")
        encoder_lr = (
            float(saved_encoder_lr)
            if saved_encoder_lr is not None
            else 2e-5
        )

    head_lr = args.head_lr
    if head_lr is None:
        saved_head_lr = saved.get("head_lr")
        if saved_head_lr is not None:
            head_lr = float(saved_head_lr)
        else:
            head_lr = automatic_head_lr(args.target)
    return float(encoder_lr), float(head_lr)


def truncate_indices(
    indices: np.ndarray,
    maximum: Optional[int],
) -> np.ndarray:
    if maximum is None:
        return indices
    if maximum < 1:
        raise ValueError("debug 最大样本数必须大于 0")
    return indices[:maximum]


def make_loader(
    processed_dir: Path,
    indices: np.ndarray,
    target: str,
    *,
    batch_size: int,
    shuffle: bool,
    num_workers: int,
    device: torch.device,
    seed: int,
) -> DataLoader:
    dataset = QM9MemmapDataset(processed_dir, indices, target)
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_qm9,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        generator=generator if shuffle else None,
    )


def move_batch(
    batch: Dict[str, torch.Tensor],
    device: torch.device,
) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
    }


def learning_rate_factor(
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay: str,
) -> float:
    if total_steps <= 0:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(1, total_steps - warmup_steps)
    decay_step = min(max(0, step - warmup_steps), decay_steps)
    progress = decay_step / float(decay_steps)
    if decay == "linear":
        return max(0.0, 1.0 - progress)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def set_step_lr(
    optimizer: torch.optim.Optimizer,
    step: int,
    total_steps: int,
    warmup_steps: int,
    decay: str,
) -> Dict[str, float]:
    factor = learning_rate_factor(
        step,
        total_steps,
        warmup_steps,
        decay,
    )
    learning_rates: Dict[str, float] = {}
    for group in optimizer.param_groups:
        base_lr = float(group["base_lr"])
        lr = base_lr * factor
        group["lr"] = lr
        learning_rates[str(group.get("name", "group"))] = lr
    return learning_rates


def amp_dtype(args: argparse.Namespace) -> torch.dtype:
    return torch.bfloat16 if args.amp_dtype == "bf16" else torch.float16


@torch.no_grad()
def evaluate(
    model: QM9UnifiedFineTuner,
    loader: DataLoader,
    device: torch.device,
    *,
    target_mean: float,
    target_mad: float,
    report_scale: float,
    use_amp: bool,
    dtype: torch.dtype,
) -> tuple[float, float]:
    model.eval()
    absolute_error = 0.0
    normalized_sum = 0.0
    normalized_squared_sum = 0.0
    count = 0
    for batch in loader:
        batch = move_batch(batch, device)
        with autocast(
            device_type=device.type,
            enabled=use_amp,
            dtype=dtype,
        ):
            normalized_prediction = model(
                batch["x"],
                batch["pos"],
                batch["batch"],
            )
        normalized_prediction = normalized_prediction.float()
        if not torch.isfinite(normalized_prediction).all():
            raise FloatingPointError("评测时模型输出出现 NaN/Inf")
        prediction = (
            normalized_prediction * target_mad + target_mean
        )
        absolute_error += (
            torch.abs(prediction - batch["y"]).sum().item()
        )
        normalized_sum += normalized_prediction.double().sum().item()
        normalized_squared_sum += (
            normalized_prediction.double().square().sum().item()
        )
        count += batch["y"].numel()
    if count == 0:
        raise RuntimeError("评测集为空")
    normalized_mean = normalized_sum / count
    normalized_variance = max(
        0.0,
        normalized_squared_sum / count - normalized_mean**2,
    )
    return (
        absolute_error / count * report_scale,
        math.sqrt(normalized_variance),
    )


def atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def atomic_json_save(payload: Dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def append_epoch_log(path: Path, row: Dict[str, Any]) -> None:
    fields = (
        "epoch",
        "train_normalized_mae",
        "valid_mae",
        "test_mae",
        "unit",
        "lr",
        "encoder_lr",
        "head_lr",
        "mean_grad_norm",
        "max_grad_norm",
        "valid_prediction_std_normalized",
        "best_valid_mae",
        "best_test_mae",
        "epochs_without_improvement",
        "early_stopped",
        "stop_reason",
        "epoch_seconds",
    )
    new_file = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if new_file:
            writer.writeheader()
        writer.writerow({key: row.get(key, "") for key in fields})


def checkpoint_payload(
    model: QM9UnifiedFineTuner,
    args: argparse.Namespace,
    *,
    epoch: int,
    global_step: int,
    target_mean: float,
    target_mad: float,
    best_valid: float,
    best_test: float,
    best_epoch: int,
    epochs_without_improvement: int,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[GradScaler] = None,
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        **model.export_state(),
        "format_version": 2,
        "epoch": epoch,
        "global_step": global_step,
        "target": args.target,
        "target_mean": target_mean,
        "target_mad": target_mad,
        "unit": TARGET_BY_NAME[args.target].unit,
        "best_valid_mae": best_valid,
        "best_test_mae": best_test,
        "best_epoch": best_epoch,
        "epochs_without_improvement": epochs_without_improvement,
        "args": vars(args),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state_dict"] = scaler.state_dict()
    return payload


def prepare_fresh_output_dir(
    output_dir: Path,
    *,
    overwrite: bool,
) -> None:
    """Protect previous experiments from accidental log/checkpoint mixing."""
    artifacts = tuple(
        output_dir / name
        for name in ("best.pt", "last.pt", "epochs.csv", "result.json")
    )
    existing = [path for path in artifacts if path.exists()]
    if existing and not overwrite:
        names = ", ".join(path.name for path in existing)
        raise FileExistsError(
            f"{output_dir} 已有训练产物 ({names})。请改用新的 "
            "--output-dir、使用 --resume，或明确传入 --overwrite-output。"
        )
    if overwrite:
        for path in existing:
            path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    resume_checkpoint: Optional[Dict[str, Any]] = None
    checkpoint_args: Dict[str, Any] = {}
    if args.resume is not None:
        resume_path = args.resume.expanduser().resolve()
        resume_checkpoint = torch.load(
            resume_path,
            map_location="cpu",
            weights_only=False,
        )
        if resume_checkpoint.get("target") != args.target:
            raise ValueError(
                f"resume target={resume_checkpoint.get('target')}，"
                f"当前 target={args.target}"
            )
        raw_checkpoint_args = resume_checkpoint.get("args", {})
        if isinstance(raw_checkpoint_args, dict):
            checkpoint_args = raw_checkpoint_args

    saved_update_coords = checkpoint_args.get("update_coords")
    if saved_update_coords is None and resume_checkpoint is not None:
        # Checkpoints produced before this option existed always updated
        # coordinates because UnifiedPretrainingModel hard-coded that path.
        saved_update_coords = True
    if args.update_coords is None:
        args.update_coords = (
            bool(saved_update_coords)
            if saved_update_coords is not None
            else False
        )
    elif (
        saved_update_coords is not None
        and bool(args.update_coords) != bool(saved_update_coords)
    ):
        raise ValueError(
            "恢复 checkpoint 时不能改变 --update-coords；"
            f"checkpoint={bool(saved_update_coords)}，"
            f"当前={bool(args.update_coords)}"
        )

    encoder_lr, head_lr = resolve_learning_rates(args, checkpoint_args)
    # Store resolved values, rather than None defaults, in every checkpoint.
    args.encoder_lr = encoder_lr
    args.head_lr = head_lr

    seed_everything(args.seed, args.deterministic)
    device = resolve_device(args.device)
    use_amp = bool(args.amp and device.type == "cuda")
    dtype = amp_dtype(args)

    raw_data_dir = args.raw_data_dir.expanduser().resolve()
    processed_dir = args.processed_dir.expanduser().resolve()
    if not is_processed_dataset_ready(processed_dir):
        prepare_qm9(raw_data_dir, processed_dir)

    all_splits = load_splits(processed_dir)
    full_train_indices = all_splits["train"]
    split_indices = {
        "train": truncate_indices(
            full_train_indices,
            args.max_train_samples,
        ),
        "valid": truncate_indices(
            all_splits["valid"],
            args.max_valid_samples,
        ),
        "test": truncate_indices(
            all_splits["test"],
            args.max_test_samples,
        ),
    }
    target_mean, target_mad = target_mean_mad(
        processed_dir,
        full_train_indices,
        args.target,
    )
    spec = TARGET_BY_NAME[args.target]
    if args.output_dir is not None:
        output_dir = args.output_dir.expanduser().resolve()
    elif args.resume is not None:
        # A resumed run must continue writing beside the checkpoint unless
        # the caller explicitly chooses a different destination.
        output_dir = args.resume.expanduser().resolve().parent
    else:
        output_dir = (QM9_DIR / "outputs" / args.target).resolve()
    if args.resume is None and not args.eval_only:
        prepare_fresh_output_dir(
            output_dir,
            overwrite=args.overwrite_output,
        )
    else:
        output_dir.mkdir(parents=True, exist_ok=True)

    train_loader = make_loader(
        processed_dir,
        split_indices["train"],
        args.target,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        device=device,
        seed=args.seed,
    )
    valid_loader = make_loader(
        processed_dir,
        split_indices["valid"],
        args.target,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
        seed=args.seed,
    )
    test_loader = make_loader(
        processed_dir,
        split_indices["test"],
        args.target,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        device=device,
        seed=args.seed,
    )

    model = QM9UnifiedFineTuner(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        r_cut=args.r_cut,
        max_num_neighbors=args.max_num_neighbors,
        rbf_kernels=args.rbf_kernels,
        rbf_start=args.rbf_start,
        rbf_std_width=args.rbf_std_width,
        dropout=args.dropout,
        update_coords=args.update_coords,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )
    model.to(device)
    encoder_parameters = list(model.encoder_parameters())
    readout_parameters = list(model.readout_parameters())
    trainable_parameters = encoder_parameters + readout_parameters
    encoder_parameter_count = sum(
        parameter.numel() for parameter in encoder_parameters
    )
    readout_parameter_count = sum(
        parameter.numel() for parameter in readout_parameters
    )
    optimizer = torch.optim.Adam(
        [
            {
                "params": encoder_parameters,
                "lr": encoder_lr,
                "base_lr": encoder_lr,
                "name": "encoder",
            },
            {
                "params": readout_parameters,
                "lr": head_lr,
                "base_lr": head_lr,
                "name": "head",
            },
        ],
        weight_decay=args.weight_decay,
    )
    scaler = GradScaler(
        device.type,
        enabled=use_amp and dtype == torch.float16,
    )

    start_epoch = 1
    global_step = 0
    best_valid = float("inf")
    best_test = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    if resume_checkpoint is not None:
        checkpoint = resume_checkpoint
        model.load_exported_state(checkpoint)
        if not args.eval_only:
            saved_optimizer = checkpoint.get("optimizer_state_dict")
            if saved_optimizer is None:
                raise ValueError(
                    "该 checkpoint 不含 optimizer，不能继续训练；"
                    "best.pt 仅用于评测，请使用 last.pt 恢复。"
                )
            if len(saved_optimizer.get("param_groups", [])) != 2:
                raise ValueError(
                    "旧 checkpoint 使用单一学习率参数组，不能安全恢复到"
                    "新的差分学习率训练；请从预训练权重开始一个新实验。"
                )
            optimizer.load_state_dict(saved_optimizer)
            for group in optimizer.param_groups:
                name = str(group.get("name", ""))
                if name == "encoder":
                    group["base_lr"] = encoder_lr
                elif name == "head":
                    group["base_lr"] = head_lr
                else:
                    raise ValueError(
                        f"checkpoint 中存在未知 optimizer 参数组: {name!r}"
                    )
            if "scaler_state_dict" in checkpoint and scaler.is_enabled():
                scaler.load_state_dict(checkpoint["scaler_state_dict"])
        start_epoch = int(checkpoint["epoch"]) + 1
        global_step = int(checkpoint["global_step"])
        best_valid = float(checkpoint["best_valid_mae"])
        best_test = float(checkpoint["best_test_mae"])
        best_epoch = int(checkpoint["best_epoch"])
        epochs_without_improvement = int(
            checkpoint.get("epochs_without_improvement", 0)
        )
        print(
            f"[恢复] {args.resume.expanduser().resolve()}，"
            f"从 epoch {start_epoch} 继续"
        )
    elif not args.no_pretrained:
        pretrained_path = args.pretrained.expanduser().resolve()
        if not pretrained_path.is_file():
            raise FileNotFoundError(f"找不到统一模型权重: {pretrained_path}")
        load_info = load_pretrained_encoder(
            model,
            pretrained_path,
            allow_partial=args.allow_partial_pretrained,
        )
        print(
            f"[预训练] {pretrained_path}: loaded={load_info['loaded']}, "
            f"missing={len(load_info['missing'])}, "
            f"unexpected={len(load_info['unexpected'])}"
        )

    print(
        f"[实验] target={args.target}, unit={spec.unit}, "
        f"split={len(split_indices['train'])}/"
        f"{len(split_indices['valid'])}/{len(split_indices['test'])}"
    )
    print(
        f"[训练] epochs={args.epochs}, batch={args.batch_size}, "
        f"encoder_lr={encoder_lr:g}, head_lr={head_lr:g}, "
        f"warmup_ratio={args.warmup_ratio}, "
        f"decay={args.decay}, dropout={args.dropout}, "
        f"weight_decay={args.weight_decay:g}, "
        f"grad_clip={args.grad_clip:g}, "
        f"update_coords={args.update_coords}, "
        f"early_stopping_patience={args.early_stopping_patience}, "
        f"device={device}"
    )
    print(
        "[参数] encoder/readout/total="
        f"{encoder_parameter_count:,}/"
        f"{readout_parameter_count:,}/"
        f"{encoder_parameter_count + readout_parameter_count:,}"
    )
    print(
        f"[归一化] mean={target_mean:.8g}, MAD={target_mad:.8g} "
        "(仅由完整 100k 训练集计算)"
    )

    if args.eval_only:
        valid_mae, valid_prediction_std = evaluate(
            model,
            valid_loader,
            device,
            target_mean=target_mean,
            target_mad=target_mad,
            report_scale=spec.report_scale,
            use_amp=use_amp,
            dtype=dtype,
        )
        test_mae, test_prediction_std = evaluate(
            model,
            test_loader,
            device,
            target_mean=target_mean,
            target_mad=target_mad,
            report_scale=spec.report_scale,
            use_amp=use_amp,
            dtype=dtype,
        )
        print(
            f"valid MAE={valid_mae:.8g} {spec.unit}, "
            f"test MAE={test_mae:.8g} {spec.unit}, "
            "normalized prediction std "
            f"valid/test={valid_prediction_std:.6g}/"
            f"{test_prediction_std:.6g}"
        )
        return 0

    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = int(round(args.warmup_ratio * total_steps))
    history: List[Dict[str, Any]] = []
    result_path = output_dir / "result.json"
    csv_path = output_dir / "epochs.csv"

    for epoch in range(start_epoch, args.epochs + 1):
        epoch_start = time.time()
        model.train()
        epoch_loss = 0.0
        epoch_count = 0
        gradient_norm_sum = 0.0
        gradient_norm_max = 0.0
        gradient_norm_count = 0
        last_lrs = {
            "encoder": encoder_lr,
            "head": head_lr,
        }

        for batch_index, batch in enumerate(train_loader, start=1):
            batch = move_batch(batch, device)
            last_lrs = set_step_lr(
                optimizer,
                global_step,
                total_steps,
                warmup_steps,
                args.decay,
            )
            optimizer.zero_grad(set_to_none=True)
            with autocast(
                device_type=device.type,
                enabled=use_amp,
                dtype=dtype,
            ):
                prediction = model(
                    batch["x"],
                    batch["pos"],
                    batch["batch"],
                )
                normalized_target = (
                    batch["y"] - target_mean
                ) / target_mad
                loss = F.l1_loss(prediction, normalized_target)
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"epoch={epoch} batch={batch_index} "
                    "训练 loss 出现 NaN/Inf"
                )

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if args.grad_clip > 0:
                    scaler.unscale_(optimizer)
                    gradient_norm = nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        args.grad_clip,
                    )
                    gradient_norm_value = float(gradient_norm.detach())
                    gradient_norm_sum += gradient_norm_value
                    gradient_norm_max = max(
                        gradient_norm_max,
                        gradient_norm_value,
                    )
                    gradient_norm_count += 1
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if args.grad_clip > 0:
                    gradient_norm = nn.utils.clip_grad_norm_(
                        trainable_parameters,
                        args.grad_clip,
                    )
                    gradient_norm_value = float(gradient_norm.detach())
                    gradient_norm_sum += gradient_norm_value
                    gradient_norm_max = max(
                        gradient_norm_max,
                        gradient_norm_value,
                    )
                    gradient_norm_count += 1
                optimizer.step()

            batch_size = batch["y"].numel()
            epoch_loss += loss.detach().item() * batch_size
            epoch_count += batch_size
            global_step += 1
            if (
                args.log_interval > 0
                and batch_index % args.log_interval == 0
            ):
                print(
                    f"epoch {epoch:04d}/{args.epochs} "
                    f"batch {batch_index:04d}/{steps_per_epoch} "
                    f"loss={epoch_loss / epoch_count:.6f} "
                    f"encoder_lr={last_lrs['encoder']:.3e} "
                    f"head_lr={last_lrs['head']:.3e}"
                )

        train_loss = epoch_loss / max(1, epoch_count)
        mean_gradient_norm = (
            gradient_norm_sum / gradient_norm_count
            if gradient_norm_count > 0
            else None
        )
        max_gradient_norm = (
            gradient_norm_max if gradient_norm_count > 0 else None
        )
        should_evaluate = (
            epoch % args.eval_interval == 0 or epoch == args.epochs
        )
        valid_mae = float("nan")
        test_mae = float("nan")
        valid_prediction_std = float("nan")
        should_stop = False
        stop_reason: Optional[str] = None
        if should_evaluate:
            valid_mae, valid_prediction_std = evaluate(
                model,
                valid_loader,
                device,
                target_mean=target_mean,
                target_mad=target_mad,
                report_scale=spec.report_scale,
                use_amp=use_amp,
                dtype=dtype,
            )
            test_mae, _ = evaluate(
                model,
                test_loader,
                device,
                target_mean=target_mean,
                target_mad=target_mad,
                report_scale=spec.report_scale,
                use_amp=use_amp,
                dtype=dtype,
            )
            improved = (
                valid_mae
                < best_valid - args.early_stopping_min_delta
            )
            if improved:
                best_valid = valid_mae
                best_test = test_mae
                best_epoch = epoch
                epochs_without_improvement = 0
                best_payload = checkpoint_payload(
                    model,
                    args,
                    epoch=epoch,
                    global_step=global_step,
                    target_mean=target_mean,
                    target_mad=target_mad,
                    best_valid=best_valid,
                    best_test=best_test,
                    best_epoch=best_epoch,
                    epochs_without_improvement=(
                        epochs_without_improvement
                    ),
                )
                atomic_torch_save(best_payload, output_dir / "best.pt")
            else:
                epochs_without_improvement += 1

            should_stop = (
                args.early_stopping_patience > 0
                and epochs_without_improvement
                >= args.early_stopping_patience
            )
            if should_stop:
                stop_reason = "early_stopping"

            prediction_collapsed = (
                args.collapse_std_threshold > 0
                and epoch > 1
                and valid_prediction_std
                < args.collapse_std_threshold
            )
            if prediction_collapsed:
                should_stop = True
                stop_reason = "constant_prediction_collapse"

        epoch_seconds = time.time() - epoch_start
        row = {
            "epoch": epoch,
            "train_normalized_mae": train_loss,
            "valid_mae": valid_mae,
            "test_mae": test_mae,
            "unit": spec.unit,
            # Keep "lr" as the head LR for old result readers.
            "lr": last_lrs["head"],
            "encoder_lr": last_lrs["encoder"],
            "head_lr": last_lrs["head"],
            "mean_grad_norm": mean_gradient_norm,
            "max_grad_norm": max_gradient_norm,
            "valid_prediction_std_normalized": valid_prediction_std,
            "best_valid_mae": best_valid,
            "best_test_mae": best_test,
            "epochs_without_improvement": epochs_without_improvement,
            "early_stopped": should_stop,
            "stop_reason": stop_reason,
            "epoch_seconds": epoch_seconds,
        }
        history.append(row)
        append_epoch_log(csv_path, row)

        if (
            args.save_last_every > 0
            and (
                epoch % args.save_last_every == 0
                or epoch == args.epochs
                or should_stop
            )
        ):
            last_payload = checkpoint_payload(
                model,
                args,
                epoch=epoch,
                global_step=global_step,
                target_mean=target_mean,
                target_mad=target_mad,
                best_valid=best_valid,
                best_test=best_test,
                best_epoch=best_epoch,
                epochs_without_improvement=epochs_without_improvement,
                optimizer=optimizer,
                scaler=scaler,
            )
            atomic_torch_save(last_payload, output_dir / "last.pt")

        result = {
            "format_version": 2,
            "target": args.target,
            "unit": spec.unit,
            "best_epoch": best_epoch,
            "best_valid_mae": best_valid,
            "best_test_mae": best_test,
            "latest_epoch": epoch,
            "latest": row,
            "normalization": {
                "train_mean": target_mean,
                "train_mad": target_mad,
            },
            "split_counts": {
                key: len(value) for key, value in split_indices.items()
            },
            "training_configuration": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "weight_decay": args.weight_decay,
                "optimizer": "Adam",
                "encoder_lr": encoder_lr,
                "head_lr": head_lr,
                "grad_clip": args.grad_clip,
                "update_coords": args.update_coords,
                "encoder_parameters": encoder_parameter_count,
                "readout_parameters": readout_parameter_count,
                "loss": "L1 on mean/MAD normalized target",
                "egnn_reference_epochs": 1000,
                "early_stopping_patience": (
                    args.early_stopping_patience
                ),
                "early_stopping_min_delta": (
                    args.early_stopping_min_delta
                ),
            },
            "requested_schedule": {
                "warmup_ratio": args.warmup_ratio,
                "warmup_steps": warmup_steps,
                "decay": args.decay,
                "dropout": args.dropout,
            },
            "early_stopping": {
                "epochs_without_improvement": (
                    epochs_without_improvement
                ),
                "stopped_early": should_stop,
                "stop_epoch": epoch if should_stop else None,
                "stop_reason": stop_reason,
            },
            "history_this_invocation": history,
        }
        atomic_json_save(result, result_path)
        print(
            f"epoch {epoch:04d}: train={train_loss:.6f}, "
            f"valid={valid_mae:.6g}, test={test_mae:.6g} "
            f"{spec.unit}, best_test={best_test:.6g} "
            f"(val-selected epoch {best_epoch}), "
            f"pred_std={valid_prediction_std:.4g}, "
            f"encoder/head_lr={last_lrs['encoder']:.2e}/"
            f"{last_lrs['head']:.2e}, "
            f"time={epoch_seconds:.1f}s"
        )
        if should_stop:
            if stop_reason == "constant_prediction_collapse":
                print(
                    "[崩溃保护] 验证集归一化预测标准差 "
                    f"{valid_prediction_std:.3e} < "
                    f"{args.collapse_std_threshold:.3e}；"
                    f"停止于 epoch {epoch}。"
                )
            else:
                print(
                    "[早停] 验证集 MAE 连续 "
                    f"{epochs_without_improvement} 次评测未改善；"
                    f"停止于 epoch {epoch}。"
                )
            print(
                f"[最佳] epoch={best_epoch}，"
                f"valid={best_valid:.6g}，"
                f"对应 test={best_test:.6g} {spec.unit}"
            )
            break

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
