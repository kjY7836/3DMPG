from __future__ import annotations

import argparse
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Optional

import torch
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader, Subset

from IMP.data import IMPGroupedDataset, collate_imp_samples
from IMP.modeling import IMPModelConfig, IMPPoseModel
from IMP.train import IMP_DIR, PROJECT_ROOT, _ensure_imp_output, _split_indices, _write_log, run_loader


@dataclass(frozen=True)
class TrainingStage:
    name: str
    epochs: int
    head_lr: float
    encoder_lr: float
    lambda_rt: float
    lambda_anchor: float
    lambda_refine: float
    teacher_start: float = 0.0
    teacher_end: float = 0.0
    decoy_ratio: float = 0.0
    decoy_max_angle_deg: float = 0.0
    decoy_max_translation: float = 0.0
    detach_rt_for_refiner: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recommended four-stage IMP training protocol")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=IMP_DIR / "checkpoints" / "imp_staged_v1")
    parser.add_argument("--init-weights", type=Path, default=PROJECT_ROOT / "epoch_3_encoder.pt")
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2, help="Physical per-step pair-group batch size")
    parser.add_argument("--effective-batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--keypoint-slots", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.10)
    parser.add_argument("--weight-decay", type=float, default=1.0e-5)
    parser.add_argument("--warmup-ratio", type=float, default=0.08)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--no-progress", action="store_true")
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--refiner-layers", type=int, default=4)
    parser.add_argument("--refiner-recycles", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--rbf-kernels", type=int, default=96)
    parser.add_argument("--r-cut", type=float, default=6.0)
    parser.add_argument("--stage1-epochs", type=int, default=8)
    parser.add_argument("--stage2-epochs", type=int, default=12)
    parser.add_argument("--stage3-epochs", type=int, default=15)
    parser.add_argument("--stage4-epochs", type=int, default=25)
    parser.add_argument("--stage1-lr", type=float, default=1.0e-4)
    parser.add_argument("--stage2-head-lr", type=float, default=5.0e-5)
    parser.add_argument("--stage2-encoder-lr", type=float, default=1.0e-5)
    parser.add_argument("--stage3-head-lr", type=float, default=3.0e-5)
    parser.add_argument("--stage3-encoder-lr", type=float, default=1.0e-5)
    parser.add_argument("--stage4-head-lr", type=float, default=1.5e-5)
    parser.add_argument("--stage4-encoder-lr", type=float, default=5.0e-6)
    parser.add_argument("--stage3-decoy-ratio", type=float, default=0.50)
    parser.add_argument("--stage4-decoy-ratio", type=float, default=0.25)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    return parser.parse_args()


def build_stages(args: argparse.Namespace) -> list[TrainingStage]:
    return [
        TrainingStage(
            name="rt_head_warmup",
            epochs=args.stage1_epochs,
            head_lr=args.stage1_lr,
            encoder_lr=0.0,
            lambda_rt=1.0,
            lambda_anchor=0.20,
            lambda_refine=0.0,
        ),
        TrainingStage(
            name="rt_top2_finetune",
            epochs=args.stage2_epochs,
            head_lr=args.stage2_head_lr,
            encoder_lr=args.stage2_encoder_lr,
            lambda_rt=1.0,
            lambda_anchor=0.25,
            lambda_refine=0.0,
        ),
        TrainingStage(
            name="masked_refiner_decoy",
            epochs=args.stage3_epochs,
            head_lr=args.stage3_head_lr,
            encoder_lr=args.stage3_encoder_lr,
            lambda_rt=0.0,
            lambda_anchor=0.0,
            lambda_refine=1.0,
            teacher_start=0.85,
            teacher_end=0.35,
            decoy_ratio=args.stage3_decoy_ratio,
            decoy_max_angle_deg=180.0,
            decoy_max_translation=4.0,
            detach_rt_for_refiner=True,
        ),
        TrainingStage(
            name="joint_low_lr",
            epochs=args.stage4_epochs,
            head_lr=args.stage4_head_lr,
            encoder_lr=args.stage4_encoder_lr,
            lambda_rt=0.50,
            lambda_anchor=0.15,
            lambda_refine=1.0,
            teacher_start=0.35,
            teacher_end=0.05,
            decoy_ratio=args.stage4_decoy_ratio,
            decoy_max_angle_deg=90.0,
            decoy_max_translation=2.0,
            detach_rt_for_refiner=False,
        ),
    ]


def _enable(module: torch.nn.Module) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(True)


def configure_trainable_parameters(model: IMPPoseModel, stage_index: int) -> None:
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if stage_index == 1:
        _enable(model.pair_encoder.role_embedding)
        _enable(model.pair_encoder.cross_layers)
        _enable(model.keypoint_head)
        return
    if stage_index == 2:
        _enable(model.pair_encoder.role_embedding)
        _enable(model.pair_encoder.cross_layers)
        _enable(model.keypoint_head)
        _enable(model.pair_encoder.encoder.output_proj)
        for layer in model.pair_encoder.encoder.layers[-2:]:
            _enable(layer)
        return
    if stage_index == 3:
        _enable(model.refiner.segment_embedding)
        _enable(model.refiner.mask_embedding)
        _enable(model.refiner.proposal_embedding)
        model.refiner.refine_gate_raw.requires_grad_(True)
        for layer in model.refiner.encoder.layers[-2:]:
            _enable(layer)
        return
    if stage_index == 4:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
        return
    raise ValueError(f"unknown stage index: {stage_index}")


def build_optimizer(model: IMPPoseModel, stage: TrainingStage, weight_decay: float) -> torch.optim.Optimizer:
    encoder: list[torch.nn.Parameter] = []
    heads: list[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if "pair_encoder.encoder." in name or "refiner.encoder." in name:
            encoder.append(parameter)
        else:
            heads.append(parameter)
    groups = []
    if heads:
        groups.append({"params": heads, "lr": stage.head_lr, "name": "heads"})
    if encoder:
        groups.append({"params": encoder, "lr": stage.encoder_lr, "name": "pretrained_encoder"})
    if not groups:
        raise RuntimeError(f"stage {stage.name} has no trainable parameters")
    return torch.optim.AdamW(groups, weight_decay=float(weight_decay), betas=(0.9, 0.98))


def build_warmup_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
) -> LambdaLR:
    total_steps = max(1, int(total_steps))
    warmup_steps = max(1, int(round(total_steps * float(warmup_ratio))))

    def factor(step: int) -> float:
        if step < warmup_steps:
            return max(1.0e-3, float(step + 1) / float(warmup_steps))
        progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        # Retain a 5% LR floor so late joint refinement does not stop completely.
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, factor)


def _teacher_probability(stage: TrainingStage, epoch_in_stage: int) -> float:
    if stage.epochs <= 1:
        return stage.teacher_end
    progress = (epoch_in_stage - 1) / float(stage.epochs - 1)
    return stage.teacher_start + progress * (stage.teacher_end - stage.teacher_start)


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if args.effective_batch_size < args.batch_size:
        raise ValueError("effective batch size must be >= physical batch size")
    accumulation = max(1, math.ceil(args.effective_batch_size / args.batch_size))
    output = _ensure_imp_output(args.output_dir)
    manifest = args.manifest or (args.data_root / "manifest.jsonl")
    dataset = IMPGroupedDataset(args.data_root, manifest=manifest if manifest.exists() else None, strict=True)
    train_indices, val_indices = _split_indices(len(dataset), args.val_fraction, args.seed)
    if args.max_train_samples > 0:
        train_indices = train_indices[: args.max_train_samples]
    if args.max_val_samples > 0:
        val_indices = val_indices[: args.max_val_samples]
    train_set = Subset(dataset, train_indices)
    val_set = Subset(dataset, val_indices)
    loader_kwargs = {
        "batch_size": args.batch_size,
        "num_workers": args.num_workers,
        "collate_fn": collate_imp_samples,
        "pin_memory": str(args.device).startswith("cuda"),
    }
    if args.num_workers > 0:
        loader_kwargs["persistent_workers"] = True
        loader_kwargs["prefetch_factor"] = 2
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_set, shuffle=False, **loader_kwargs)

    cfg = IMPModelConfig(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        refiner_layers=args.refiner_layers,
        refiner_recycles=args.refiner_recycles,
        heads=args.heads,
        cross_heads=args.heads,
        rbf_kernels=args.rbf_kernels,
        r_cut=args.r_cut,
        dropout=args.dropout,
        cross_dropout=args.dropout,
        max_candidates=args.max_candidates,
        keypoint_slots=args.keypoint_slots,
    )
    init_weights = args.init_weights if args.init_weights and args.init_weights.exists() else None
    model = IMPPoseModel(cfg, init_weights=init_weights).to(torch.device(args.device))
    stages = build_stages(args)
    resume_payload: Optional[dict] = None
    resume_stage = 0
    resume_epoch_in_stage = 0
    global_epoch = 0
    resume_best = float("inf")
    if args.resume is not None:
        resume_payload = torch.load(args.resume, map_location="cpu", weights_only=False)
        model.load_state_dict(resume_payload["model_state_dict"], strict=True)
        resume_stage = int(resume_payload["stage_index"])
        resume_epoch_in_stage = int(resume_payload["epoch_in_stage"])
        global_epoch = int(resume_payload["global_epoch"])
        resume_best = float(resume_payload.get("best_metric", resume_best))

    amp_enabled = not args.no_amp and str(args.device).startswith("cuda")
    try:
        scaler = torch.amp.GradScaler(
            "cuda",
            enabled=amp_enabled,
            init_scale=4096.0,
            growth_interval=2000,
        )
    except (AttributeError, TypeError):  # Compatibility with older PyTorch.
        scaler = torch.cuda.amp.GradScaler(
            enabled=amp_enabled,
            init_scale=4096.0,
            growth_interval=2000,
        )
    print(
        f"pairs train={len(train_set)} val={len(val_set)} physical_batch={args.batch_size} "
        f"effective_batch={args.batch_size * accumulation} accumulation={accumulation} "
        f"dropout={args.dropout} AMP={amp_enabled} init={model.init_info}",
        flush=True,
    )

    for stage_index, stage in enumerate(stages, start=1):
        if stage_index < resume_stage or stage.epochs <= 0:
            continue
        configure_trainable_parameters(model, stage_index)
        optimizer = build_optimizer(model, stage, args.weight_decay)
        steps_per_epoch = max(1, math.ceil(len(train_loader) / accumulation))
        scheduler = build_warmup_cosine_scheduler(
            optimizer,
            total_steps=steps_per_epoch * stage.epochs,
            warmup_ratio=args.warmup_ratio,
        )
        first_epoch = 1
        if resume_payload is not None and stage_index == resume_stage:
            optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
            scheduler.load_state_dict(resume_payload["scheduler_state_dict"])
            first_epoch = resume_epoch_in_stage + 1
            stage_best = resume_best
        else:
            stage_best = float("inf")
        trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        print(
            f"stage={stage_index} {stage.name}: epochs={stage.epochs}, trainable={trainable:,}, "
            f"head_lr={stage.head_lr:g}, encoder_lr={stage.encoder_lr:g}, warmup={args.warmup_ratio:.1%}, "
            f"decoy={stage.decoy_ratio:.0%}",
            flush=True,
        )

        for epoch_in_stage in range(first_epoch, stage.epochs + 1):
            global_epoch += 1
            teacher = _teacher_probability(stage, epoch_in_stage)
            train_metrics = run_loader(
                model,
                train_loader,
                torch.device(args.device),
                num_candidates=args.num_candidates,
                optimizer=optimizer,
                teacher_force_probability=teacher,
                lambda_rt=stage.lambda_rt,
                lambda_anchor=stage.lambda_anchor,
                lambda_refine=stage.lambda_refine,
                grad_clip=args.grad_clip,
                grad_accum_steps=accumulation,
                scheduler=scheduler,
                amp_scaler=scaler,
                use_amp=amp_enabled,
                decoy_ratio=stage.decoy_ratio,
                decoy_max_angle_deg=stage.decoy_max_angle_deg,
                decoy_max_translation=stage.decoy_max_translation,
                detach_rt_for_refiner=stage.detach_rt_for_refiner,
                progress_desc=(
                    f"S{stage_index} {stage.name} {epoch_in_stage:02d}/{stage.epochs} train"
                ),
                show_progress=not args.no_progress,
            )
            val_metrics = run_loader(
                model,
                val_loader,
                torch.device(args.device),
                num_candidates=args.num_candidates,
                optimizer=None,
                teacher_force_probability=0.0,
                lambda_rt=stage.lambda_rt,
                lambda_anchor=stage.lambda_anchor,
                lambda_refine=stage.lambda_refine,
                grad_clip=args.grad_clip,
                use_amp=amp_enabled,
                progress_desc=(
                    f"S{stage_index} {stage.name} {epoch_in_stage:02d}/{stage.epochs} val"
                ),
                show_progress=not args.no_progress,
            )
            log_path = output / f"metrics_stage{stage_index}.csv"
            _write_log(log_path, epoch_in_stage, "train", train_metrics)
            _write_log(log_path, epoch_in_stage, "val", val_metrics)
            selection = val_metrics["refined_rmsd"] if stage.lambda_refine > 0 else val_metrics["rt_matched_rmsd"]
            print(
                f"global={global_epoch:03d} stage={stage_index}:{epoch_in_stage:02d}/{stage.epochs} "
                f"lr={train_metrics['learning_rate']:.3g} teacher={teacher:.2f} "
                f"train={train_metrics['loss']:.4f} val={val_metrics['loss']:.4f} "
                f"RT={val_metrics['rt_matched_rmsd']:.3f} refine={val_metrics['refined_rmsd']:.3f} "
                f"COV2={100*val_metrics['coverage_2a']:.1f}%",
                flush=True,
            )
            payload = {
                "global_epoch": global_epoch,
                "stage_index": stage_index,
                "stage_name": stage.name,
                "epoch_in_stage": epoch_in_stage,
                "best_metric": min(stage_best, selection),
                "config": asdict(cfg),
                "stage": asdict(stage),
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "train_metrics": train_metrics,
                "val_metrics": val_metrics,
                "args": vars(args),
            }
            torch.save(payload, output / "last.pt")
            torch.save(payload, output / f"stage{stage_index}_last.pt")
            if selection < stage_best:
                stage_best = selection
                torch.save(payload, output / "best.pt")
                torch.save(payload, output / f"stage{stage_index}_best.pt")
        resume_payload = None


if __name__ == "__main__":
    main()
