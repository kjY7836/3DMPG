"""Training script for conf_gen_model with optional pretrained checkpoint loading.

Default hyper-parameters follow user requirements:
- pretrained checkpoint: optional via --ckpt
- learning rate: 2e-5
- batch size: 128
- epochs: 50
- warmup ratio: 0.06
- recycle times: 4
- coordinate loss: L1 (conf_gen style), weight 1.0
- distance loss: L1 (conf_gen style), weight 1.0
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Tuple

import torch
from rdkit import RDLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch_geometric.loader import DataLoader

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for path in (MODULE_DIR, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from conf_gen_model import ConformerRecycleFineTuner, RecycleFineTuneConfig, train_step
from dataset_train import build_molgnet3d_train_dataset
from model_factory import MODEL_CHOICES, build_conformer_backbone, normalize_train_model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train ConformerRecycleFineTuner")
    parser.add_argument("--train-lmdb", "--train_lmdb", dest="train_lmdb", type=str, default="./conformation_generation/qm9/train.lmdb")
    parser.add_argument("--valid-lmdb", "--valid_lmdb", dest="valid_lmdb", type=str, default="./conformation_generation/qm9/valid.lmdb")

    parser.add_argument(
        "--ckpt",
        type=str,
        default="",
        help="Optional pretrained checkpoint path. Leave empty to train from random initialization.",
    )
    parser.add_argument("--save-dir", "--save_dir", dest="save_dir", type=str, default="./qm9_train")
    parser.add_argument("--save-every-epochs", "--save_every_epochs", dest="save_every_epochs", type=int, default=10)
    parser.add_argument(
        "--train-model",
        "--train_model",
        dest="train_model",
        type=str,
        default="unified",
        choices=MODEL_CHOICES,
        help="Backbone to fine-tune.",
    )

    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=64)
    parser.add_argument("--valid-batch-size", "--valid_batch_size", dest="valid_batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--warmup-ratio", "--warmup_ratio", dest="warmup_ratio", type=float, default=0.06)
    parser.add_argument(
        "--lr-decay-type",
        "--lr_decay_type",
        dest="lr_decay_type",
        type=str,
        default="linear",
        choices=["linear", "cosine"],
        help="Learning-rate decay after warmup.",
    )
    parser.add_argument("--weight-decay", "--weight_decay", dest="weight_decay", type=float, default=1e-6)

    parser.add_argument("--num-recycles", "--num_recycles", dest="num_recycles", type=int, default=4)
    parser.set_defaults(pos_recycle=True)
    parser.add_argument(
        "--pos-recycle",
        "--pos_recycle",
        dest="pos_recycle",
        action="store_true",
        help="Recycle coordinates between rounds.",
    )
    parser.add_argument(
        "--no-pos-recycle",
        "--no_pos_recycle",
        dest="pos_recycle",
        action="store_false",
        help="Disable coordinate recycle; every round starts from initial coordinates.",
    )
    parser.add_argument("--pos-update-scale", "--pos_update_scale", dest="pos_update_scale", type=float, default=1.0)
    parser.add_argument(
        "--recenter-each-round",
        "--recenter_each_round",
        dest="recenter_each_round",
        action="store_true",
        help="Recenter coordinates after each recycle update.",
    )
    parser.add_argument("--coord-loss-type", "--coord_loss_type", dest="coord_loss_type", type=str, default="l1", choices=["mse", "huber", "l1"])
    parser.add_argument("--coord-loss-weight", "--coord_loss_weight", dest="coord_loss_weight", type=float, default=1.0)
    parser.add_argument("--dist-loss-type", "--dist_loss_type", dest="dist_loss_type", type=str, default="l1", choices=["mse", "huber", "l1"])
    parser.add_argument("--dist-loss-weight", "--dist_loss_weight", dest="dist_loss_weight", type=float, default=1.0)
    parser.add_argument(
        "--distance-loss-mode",
        "--distance_loss_mode",
        dest="distance_loss_mode",
        type=str,
        default="full",
        choices=["upper", "full"],
        help="upper: use upper-triangle pair distances; full: use full pair matrix",
    )

    parser.add_argument("--hidden-dim", "--hidden_dim", dest="hidden_dim", type=int, default=512)
    parser.add_argument("--num-layers", "--num_layers", dest="num_layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument(
        "--use-gradient-checkpointing",
        "--use_gradient_checkpointing",
        dest="use_gradient_checkpointing",
        action="store_true",
        help="Enable activation checkpointing in EMolGNet layers.",
    )
    parser.add_argument("--r-cut", "--r_cut", dest="r_cut", type=float, default=6.0)
    parser.add_argument("--max-num-neighbors", "--max_num_neighbors", dest="max_num_neighbors", type=int, default=32)
    parser.add_argument(
        "--rbf-kernels",
        "--rbf_kernels",
        dest="rbf_kernels",
        type=int,
        default=96,
        help="RBF count for EMolGNet (must match pretrain checkpoint, e.g. unified_init.pt uses 96).",
    )
    parser.add_argument("--rbf-start", "--rbf_start", dest="rbf_start", type=float, default=0.0)
    parser.add_argument("--rbf-std-width", "--rbf_std_width", dest="rbf_std_width", type=float, default=1.5)
    parser.add_argument(
        "--pair-init-type-emb-dim",
        "--pair_init_type_emb_dim",
        dest="pair_init_type_emb_dim",
        type=int,
        default=32,
        help="Accepted for old scripts; current UnifiedPretrainingModel uses the encoder default.",
    )

    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", "--num_workers", dest="num_workers", type=int, default=0)
    parser.add_argument("--log-interval", "--log_interval", dest="log_interval", type=int, default=20)
    parser.add_argument("--max-steps-per-epoch", "--max_steps_per_epoch", dest="max_steps_per_epoch", type=int, default=0)
    parser.add_argument("--max-val-steps", "--max_val_steps", dest="max_val_steps", type=int, default=0)
    parser.add_argument("--allow-partial-load", "--allow_partial_load", dest="allow_partial_load", action="store_true")
    parser.add_argument("--device", type=str, default="")

    return parser.parse_args()


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(device_arg: str) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def configure_runtime_logging() -> None:
    # Make stdout/stderr flush immediately when redirected to a file (e.g. nohup).
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(line_buffering=True, write_through=True)
            except TypeError:
                stream.reconfigure(line_buffering=True)

    # Suppress RDKit warning spam such as explicit valence and kekulization messages.
    RDLogger.DisableLog("rdApp.warning")
    RDLogger.DisableLog("rdApp.error")


def extract_state_dict(raw_ckpt: object) -> Dict[str, torch.Tensor]:
    if isinstance(raw_ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in raw_ckpt and isinstance(raw_ckpt[key], dict):
                return raw_ckpt[key]
        if raw_ckpt and all(isinstance(v, torch.Tensor) for v in raw_ckpt.values()):
            return raw_ckpt
    raise ValueError("Unsupported checkpoint format: cannot find model parameters")


def adapt_checkpoint_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    emolgnet_root_keys = {"node_embedding", "edge_embedding", "layers", "output_proj"}
    adapted: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        name = key
        if name.startswith("module."):
            name = name[len("module.") :]
        if name.startswith("encoder."):
            # Legacy pretraining checkpoints often store EMolGNet as encoder.*
            # Unified fine-tuning expects backbone.encoder.*
            name = "backbone.encoder." + name[len("encoder.") :]
        elif name.startswith("backbone."):
            # Old conf_gen checkpoints stored EMolGNet directly under backbone.*
            # New Unified-based model stores it under backbone.encoder.*
            parts = name.split(".")
            if len(parts) > 1 and parts[1] in emolgnet_root_keys:
                name = "backbone.encoder." + name[len("backbone.") :]
        adapted[name] = value
    return adapted


def load_pretrained(model: ConformerRecycleFineTuner, ckpt_path: str) -> Tuple[int, int, int, Tuple[str, ...], Tuple[str, ...]]:
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = extract_state_dict(raw)
    sd = adapt_checkpoint_keys(sd)

    load_result = model.load_state_dict(sd, strict=False)
    critical_missing = [k for k in load_result.missing_keys if k.startswith("backbone.encoder.")]
    non_critical_missing = [k for k in load_result.missing_keys if not k.startswith("backbone.encoder.")]
    if non_critical_missing:
        print(
            "[Info] Non-critical missing keys ignored during preload: "
            f"{len(non_critical_missing)} (first 10: {non_critical_missing[:10]})"
        )

    loaded_count = len(model.state_dict().keys()) - len(load_result.missing_keys)
    missing_count = len(critical_missing)
    unexpected_count = len(load_result.unexpected_keys)

    return (
        loaded_count,
        missing_count,
        unexpected_count,
        tuple(critical_missing),
        tuple(load_result.unexpected_keys),
    )


def _extract_batch_tensors(batch_data):
    x = batch_data.x
    batch = getattr(batch_data, "batch", None)

    pos_init = ConformerRecycleFineTuner._extract_batch_value(batch_data, "pos_init", "pos")
    tgt_coords = ConformerRecycleFineTuner._extract_batch_value(batch_data, "tgt_coords", "tgt_pos")
    if tgt_coords is None:
        tgt_coords = ConformerRecycleFineTuner._extract_batch_value(batch_data, "y")

    if pos_init is None or tgt_coords is None:
        raise ValueError("Batch must provide pos/pos_init and tgt_pos/tgt_coords/y")

    return x, batch, pos_init, tgt_coords


@torch.no_grad()
def validate_epoch(
    model: ConformerRecycleFineTuner,
    loader: DataLoader,
    device: torch.device,
    max_val_steps: int = 0,
) -> Dict[str, float]:
    model.eval()
    meter = defaultdict(float)
    steps = 0

    for batch_data in loader:
        batch_data = batch_data.to(device)
        x, batch, pos_init, tgt_coords = _extract_batch_tensors(batch_data)

        outputs = model(
            x=x,
            pos_init=pos_init,
            batch=batch,
            tgt_coords=tgt_coords,
        )
        losses = model.compute_losses(outputs, tgt_coords=tgt_coords, batch=batch)

        for key, value in losses.items():
            meter[key] += float(value.detach().cpu())
        steps += 1

        if max_val_steps > 0 and steps >= max_val_steps:
            break

    if steps == 0:
        raise RuntimeError("No validation step executed. Check valid dataset and dataloader settings.")

    return {k: v / steps for k, v in meter.items()}


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_ratio: float,
    decay_type: str = "linear",
) -> LambdaLR:
    if decay_type not in {"linear", "cosine"}:
        raise ValueError(f"Unsupported decay_type: {decay_type}. Expected one of ['linear', 'cosine']")

    warmup_steps = int(total_steps * warmup_ratio)

    def lr_lambda(step: int) -> float:
        if total_steps <= 0:
            return 1.0
        if warmup_steps > 0 and step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        if total_steps == warmup_steps:
            return 1.0
        remain = max(total_steps - warmup_steps, 1)
        decay_progress = min(max((step - warmup_steps) / remain, 0.0), 1.0)
        if decay_type == "cosine":
            return 0.5 * (1.0 + math.cos(math.pi * decay_progress))
        return max(0.0, 1.0 - decay_progress)

    return LambdaLR(optimizer, lr_lambda=lr_lambda)


def _build_recycle_cfg(args: argparse.Namespace) -> RecycleFineTuneConfig:
    """Build RecycleFineTuneConfig with compatibility checks.

    This keeps training script robust even if the imported config class
    differs across branches or environments.
    """
    cfg_fields = set(getattr(RecycleFineTuneConfig, "__dataclass_fields__", {}).keys())
    cfg_kwargs = {
        "num_recycles": args.num_recycles,
        "pos_recycle": args.pos_recycle,
        "pos_update_scale": args.pos_update_scale,
        "detach_between_recycles": False,
        "recenter_each_round": args.recenter_each_round,
        "lambda_coord": args.coord_loss_weight,
        "lambda_dist": args.dist_loss_weight,
        "coord_loss_type": args.coord_loss_type,
        "dist_loss_type": args.dist_loss_type,
        "distance_loss_mode": args.distance_loss_mode,
        "deep_supervision": False,
        "deep_supervision_weight": 0.0,
        "max_grad_norm": 1.0,
    }

    if "distance_loss_mode" not in cfg_fields and args.distance_loss_mode != "upper":
        raise ValueError(
            "当前导入的 RecycleFineTuneConfig 不支持 distance_loss_mode，"
            "请改为 --distance-loss-mode upper 或更新 conf_gen_model.py。"
        )

    unknown = [k for k in cfg_kwargs if k not in cfg_fields]
    if unknown:
        print(f"[Warn] Config fields not supported by current RecycleFineTuneConfig: {unknown}")

    filtered_kwargs = {k: v for k, v in cfg_kwargs.items() if k in cfg_fields}
    return RecycleFineTuneConfig(**filtered_kwargs)


def build_model(args: argparse.Namespace, device: torch.device) -> ConformerRecycleFineTuner:
    args.train_model = normalize_train_model(args.train_model)
    backbone = build_conformer_backbone(
        args.train_model,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        r_cut=args.r_cut,
        max_num_neighbors=args.max_num_neighbors,
        dropout=args.dropout,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        rbf_kernels=args.rbf_kernels,
        rbf_start=args.rbf_start,
        rbf_std_width=args.rbf_std_width,
    )

    cfg = _build_recycle_cfg(args)

    model = ConformerRecycleFineTuner(backbone=backbone, cfg=cfg)
    return model.to(device)


def _dataset_stats_line(name: str, dataset) -> str:
    raw_count = int(getattr(dataset, "num_raw_samples", len(dataset)))
    kept_count = len(dataset)
    dropped_count = int(getattr(dataset, "num_invalid_samples", max(raw_count - kept_count, 0)))
    if dropped_count > 0:
        return f"{name}_samples={kept_count} (raw={raw_count}, dropped_invalid={dropped_count})"
    return f"{name}_samples={kept_count}"


def main() -> None:
    configure_runtime_logging()
    args = parse_args()
    set_seed(args.seed)
    device = choose_device(args.device)

    train_dataset = build_molgnet3d_train_dataset(
        lmdb_path=args.train_lmdb,
        seed=args.seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    valid_dataset = build_molgnet3d_train_dataset(
        lmdb_path=args.valid_lmdb,
        seed=args.seed,
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=args.valid_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    model = build_model(args, device)
    ckpt_path = (args.ckpt or "").strip()

    if ckpt_path:
        loaded_count, missing_count, unexpected_count, missing_keys, unexpected_keys = load_pretrained(model, ckpt_path)

        if missing_count > 0 and not args.allow_partial_load:
            missing_preview = ", ".join(missing_keys[:10])
            raise RuntimeError(
                "Checkpoint/model mismatch: missing model parameters found. "
                f"count={missing_count}, first_keys=[{missing_preview}]"
            )
    else:
        loaded_count, missing_count, unexpected_count = 0, 0, 0
        missing_keys, unexpected_keys = tuple(), tuple()
        print("[Info] --ckpt 未提供，模型将使用随机初始化参数。")

    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    steps_per_epoch = len(train_loader)
    if args.max_steps_per_epoch > 0:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total_steps = max(steps_per_epoch * args.epochs, 1)
    scheduler = build_scheduler(
        optimizer,
        total_steps=total_steps,
        warmup_ratio=args.warmup_ratio,
        decay_type=args.lr_decay_type,
    )

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    if args.save_every_epochs <= 0:
        raise ValueError("save_every_epochs must be >= 1")

    print("=" * 72)
    print("Training Config")
    print(f"device={device}")
    print(f"checkpoint={ckpt_path if ckpt_path else '<random_init>'}")
    print(f"train_model={args.train_model}")
    print(f"train_lmdb={args.train_lmdb}")
    print(f"valid_lmdb={args.valid_lmdb}")
    print(_dataset_stats_line("train", train_dataset))
    print(_dataset_stats_line("valid", valid_dataset))
    print(f"loaded/missing/unexpected={loaded_count}/{missing_count}/{unexpected_count}")
    if unexpected_count > 0:
        print(f"unexpected checkpoint keys are ignored (first 10): {list(unexpected_keys[:10])}")
    print(
        f"lr={args.lr}, lr_decay={args.lr_decay_type}, batch_size={args.batch_size}, "
        f"epochs={args.epochs}, warmup_ratio={args.warmup_ratio}"
    )
    print(
        f"recycle: num_recycles={args.num_recycles}, pos_recycle={args.pos_recycle}, "
        f"pos_update_scale={args.pos_update_scale}, recenter_each_round={args.recenter_each_round}"
    )
    print(f"steps_per_epoch={steps_per_epoch}, total_steps={total_steps}")
    print(
        f"radius_graph: r_cut={args.r_cut}, max_num_neighbors={args.max_num_neighbors}; "
        f"rbf_kernels={args.rbf_kernels}, rbf_start={args.rbf_start}, rbf_std_width={args.rbf_std_width}, "
        f"dropout={args.dropout}, gradient_checkpointing={args.use_gradient_checkpointing}"
    )
    print(f"save_dir={args.save_dir}, save_every_epochs={args.save_every_epochs}")
    print(
        "losses="
        f"coord({args.coord_loss_type},{args.coord_loss_weight}) + "
        f"dist({args.dist_loss_type},{args.dist_loss_weight},mode={args.distance_loss_mode})"
    )
    print("=" * 72)

    global_step = 0
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        train_dataset.set_epoch(epoch - 1)
        # Keep validation sampling deterministic across epochs.
        valid_dataset.set_epoch(0)

        train_meter = defaultdict(float)
        steps = 0

        for batch in train_loader:
            batch = batch.to(device)
            metrics = train_step(model, batch, optimizer)
            scheduler.step()

            steps += 1
            global_step += 1
            for k, v in metrics.items():
                train_meter[k] += float(v)

            if args.log_interval > 0 and global_step % args.log_interval == 0:
                curr_lr = scheduler.get_last_lr()[0]
                print(
                    f"[epoch {epoch}/{args.epochs} step {steps}/{steps_per_epoch} global_step {global_step}] "
                    f"loss={metrics['loss']:.6f} "
                    f"coord={metrics['coord_loss']:.6f} dist={metrics['dist_loss']:.6f} lr={curr_lr:.3e}"
                )

            if args.max_steps_per_epoch > 0 and steps >= args.max_steps_per_epoch:
                break

        if steps == 0:
            raise RuntimeError("No training step executed. Check dataset and dataloader settings.")

        train_metrics = {k: v / steps for k, v in train_meter.items()}
        val_metrics = validate_epoch(
            model=model,
            loader=valid_loader,
            device=device,
            max_val_steps=args.max_val_steps,
        )

        curr_lr = scheduler.get_last_lr()[0]
        print(
            f"[epoch {epoch}/{args.epochs}] "
            f"train_loss={train_metrics['loss']:.6f} "
            f"train_coord={train_metrics['coord_loss']:.6f} "
            f"train_dist={train_metrics['dist_loss']:.6f} "
            f"val_loss={val_metrics['loss']:.6f} "
            f"val_coord={val_metrics['coord_loss']:.6f} "
            f"val_dist={val_metrics['dist_loss']:.6f} "
            f"lr={curr_lr:.3e}"
        )

        epoch_ckpt = {
            "epoch": epoch,
            "global_step": global_step,
            "args": vars(args),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "best_val_loss": best_val_loss,
        }
        if epoch % args.save_every_epochs == 0:
            torch.save(epoch_ckpt, save_dir / f"epoch_{epoch:03d}.pt")

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save(epoch_ckpt, save_dir / "best.pt")

    final_ckpt = {
        "epoch": args.epochs,
        "global_step": global_step,
        "args": vars(args),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "best_val_loss": best_val_loss,
    }
    torch.save(final_ckpt, save_dir / "last.pt")

    print(f"Training complete. Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    main()




"""
如果不传--ckpt 参数，模型将从随机初始化开始训练。
改动pos_recycle开关后,需要同步调整conf_gen_model中开关
--lr-decay-type默认是线性
qm9
python train_conf_gen_model.py \
  --device cuda:1 \
  --train-lmdb ./conformation_generation/qm9/train.lmdb \
  --valid-lmdb ./conformation_generation/qm9/valid.lmdb \
  --save-dir qm9_pos_no_recycle_dropout10\
  --epochs 50\
  --ckpt ./weight/

nohup python train_conf_gen_model.py \
  --device cuda:1 \
  --train-lmdb ./conformation_generation/qm9/train.lmdb \
  --valid-lmdb ./conformation_generation/qm9/valid.lmdb \
  --save-dir qm9_pos_recycle_rcut6\
  --epochs 50\
  --ckpt ./weight/unified_init.pt > ./logs/qm9_pos_recycle_rcut6.log 2>&1 &  

drugs
python train_conf_gen_model.py \
  --device cuda:0 \
  --train-lmdb ./conformation_generation/drugs/train.lmdb \
  --valid-lmdb ./conformation_generation/drugs/valid.lmdb \
  --save-dir drugs_pos_recycle_rcut6_3e-5\
  --epochs 70\
  --ckpt ./weight/unified_init.pt\
  --lr-decay-type cosine
"""
