from __future__ import annotations

import argparse
import csv
import math
import random
from dataclasses import asdict
from pathlib import Path
from typing import Iterable, Optional

import torch
from torch.utils.data import DataLoader, Subset

from IMP.data import IMPGroupedDataset, collate_imp_samples
from IMP.losses import joint_contact_anchor_loss, refinement_loss, rt_set_loss
from IMP.modeling import IMPModelConfig, IMPPoseModel

try:
    from tqdm.auto import tqdm
except ImportError:  # tqdm is optional for non-interactive environments.
    tqdm = None


IMP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = IMP_DIR.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multi-candidate RT + masked-coordinate IMP model")
    parser.add_argument("--data-root", type=Path, required=True, help="Prepared directory with individual/, pairs/, manifest.jsonl")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=IMP_DIR / "checkpoints" / "imp_rt_masked")
    parser.add_argument("--init-weights", type=Path, default=PROJECT_ROOT / "epoch_3_encoder.pt")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--weight-decay", type=float, default=1.0e-6)
    parser.add_argument("--grad-clip", type=float, default=2.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--num-candidates", type=int, default=4)
    parser.add_argument("--max-candidates", type=int, default=10)
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--refiner-layers", type=int, default=4)
    parser.add_argument("--refiner-recycles", type=int, default=4)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--rbf-kernels", type=int, default=96)
    parser.add_argument("--r-cut", type=float, default=6.0)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--keypoint-slots", type=int, default=8)
    parser.add_argument("--teacher-force-start", type=float, default=0.8)
    parser.add_argument("--teacher-force-end", type=float, default=0.1)
    parser.add_argument("--lambda-rt", type=float, default=1.0)
    parser.add_argument("--lambda-anchor", type=float, default=0.25)
    parser.add_argument("--lambda-refine", type=float, default=1.0)
    parser.add_argument("--freeze-encoder-epochs", type=int, default=2)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-val-samples", type=int, default=0)
    return parser.parse_args()


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ensure_imp_output(path: Path) -> Path:
    resolved = path.resolve()
    if resolved != IMP_DIR and IMP_DIR.resolve() not in resolved.parents:
        raise ValueError(f"output directory must remain inside {IMP_DIR}, got {resolved}")
    resolved.mkdir(parents=True, exist_ok=True)
    return resolved


def _split_indices(size: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    indices = list(range(size))
    random.Random(seed).shuffle(indices)
    val_size = max(1, min(size - 1, int(round(size * float(val_fraction))))) if size > 1 else 0
    return indices[val_size:], indices[:val_size]


def _to_device(batch: dict, device: torch.device) -> dict:
    result = dict(batch)
    result["a"] = batch["a"].to(device)
    result["b"] = batch["b"].to(device)
    result["targets"] = [value.to(device) for value in batch["targets"]]
    result["oracle_R"] = [value.to(device) for value in batch["oracle_R"]]
    result["oracle_t"] = [value.to(device) for value in batch["oracle_t"]]
    return result


def _teacher_force_positions(joint: dict, target: torch.Tensor, probability: float) -> torch.Tensor:
    if probability <= 0:
        return joint["pos"]
    count = int(joint["proposal_per_graph"].numel())
    use_teacher = torch.rand(count, device=target.device) < float(probability)
    node_teacher = use_teacher[joint["graph_batch"]]
    return torch.where(node_teacher[:, None], target, joint["pos"])


def _random_rotation(max_angle_deg: float, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    axis = torch.randn(3, device=device, dtype=torch.float32)
    axis = axis / axis.norm().clamp_min(1.0e-8)
    angle = torch.rand((), device=device) * math.radians(float(max_angle_deg))
    x, y, z = axis
    zero = axis.new_zeros(())
    skew = torch.stack(
        [
            torch.stack([zero, -z, y]),
            torch.stack([z, zero, -x]),
            torch.stack([-y, x, zero]),
        ]
    )
    eye = torch.eye(3, device=device, dtype=torch.float32)
    rotation = eye + torch.sin(angle) * skew + (1.0 - torch.cos(angle)) * skew.matmul(skew)
    return rotation.to(dtype=dtype)


def _inject_rt_decoys(
    joint: dict[str, torch.Tensor],
    pos: torch.Tensor,
    *,
    ratio: float,
    max_angle_deg: float,
    max_translation: float,
) -> tuple[torch.Tensor, Tensor]:
    """Perturb only molecule B in a fraction of candidate graphs.

    These are recovery decoys for the coordinate refiner, not binary scoring
    negatives.  The target remains the matched equilibrium configuration.
    """
    graph_count = int(joint["proposal_per_graph"].numel())
    selected = torch.rand(graph_count, device=pos.device) < float(ratio)
    if ratio <= 0 or not bool(selected.any()):
        return pos, selected
    output = pos.clone()
    for graph_id in torch.nonzero(selected, as_tuple=False).view(-1).tolist():
        b_mask = (joint["graph_batch"] == graph_id) & (joint["segment"] == 1)
        if not bool(b_mask.any()):
            continue
        b_pos = output[b_mask]
        center = b_pos.mean(dim=0, keepdim=True)
        rotation = _random_rotation(max_angle_deg, pos.device, pos.dtype)
        direction = torch.randn(3, device=pos.device, dtype=pos.dtype)
        direction = direction / direction.norm().clamp_min(1.0e-8)
        distance = torch.rand((), device=pos.device, dtype=pos.dtype) * float(max_translation)
        output[b_mask] = (b_pos - center).matmul(rotation.transpose(0, 1)) + center + direction * distance
    return output, selected


def _set_coverage_metrics(cost_matrices: list[torch.Tensor]) -> dict[str, float]:
    recall_values: list[torch.Tensor] = []
    precision_values: list[torch.Tensor] = []
    for cost in cost_matrices:
        precision_values.append(cost.min(dim=1).values)
        recall_values.append(cost.min(dim=0).values)
    recall = torch.cat(recall_values) if recall_values else torch.empty(0)
    precision = torch.cat(precision_values) if precision_values else torch.empty(0)
    return {
        "mat_recall": float(recall.mean().item()) if recall.numel() else float("nan"),
        "mat_precision": float(precision.mean().item()) if precision.numel() else float("nan"),
        "coverage_2a": float((recall < 2.0).float().mean().item()) if recall.numel() else float("nan"),
        "coverage_5a": float((recall < 5.0).float().mean().item()) if recall.numel() else float("nan"),
    }


def run_loader(
    model: IMPPoseModel,
    loader: DataLoader,
    device: torch.device,
    *,
    num_candidates: int,
    optimizer: Optional[torch.optim.Optimizer],
    teacher_force_probability: float,
    lambda_rt: float,
    lambda_anchor: float,
    lambda_refine: float,
    grad_clip: float,
    grad_accum_steps: int = 1,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    amp_scaler: Optional[torch.cuda.amp.GradScaler] = None,
    use_amp: bool = False,
    decoy_ratio: float = 0.0,
    decoy_max_angle_deg: float = 180.0,
    decoy_max_translation: float = 4.0,
    detach_rt_for_refiner: bool = False,
    progress_desc: Optional[str] = None,
    show_progress: bool = True,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    sums: dict[str, float] = {}
    samples = 0
    all_costs: list[torch.Tensor] = []
    accumulation = max(1, int(grad_accum_steps))
    decoy_graphs = 0
    total_candidate_graphs = 0
    optimizer_step_attempts = 0
    skipped_optimizer_steps = 0
    if training:
        optimizer.zero_grad(set_to_none=True)
    progress = None
    iterator = loader
    if show_progress and progress_desc and tqdm is not None:
        progress = tqdm(
            loader,
            desc=progress_desc,
            total=len(loader),
            dynamic_ncols=True,
            leave=False,
            mininterval=0.5,
        )
        iterator = progress
    for batch_index, batch in enumerate(iterator, start=1):
        batch = _to_device(batch, device)
        amp_enabled = bool(use_amp and device.type == "cuda")
        with torch.set_grad_enabled(training), torch.autocast(
            device_type=device.type,
            dtype=torch.float16,
            enabled=amp_enabled,
        ):
            rt_output = model.forward_rt(batch["a"], batch["b"], num_candidates=num_candidates)
            rt_loss, rt_metrics, match = rt_set_loss(rt_output, batch["a"], batch["b"], batch["targets"])
            if float(lambda_anchor) > 0:
                anchor = joint_contact_anchor_loss(rt_output, match, batch["a"], batch["b"], batch["targets"])
            else:
                anchor = rt_loss.new_zeros(())

            if float(lambda_refine) > 0:
                joint = model.build_joint_candidates(batch["a"], batch["b"], rt_output)
                joint_for_refine = dict(joint)
                initial_pos = _teacher_force_positions(
                    joint,
                    match.expanded_target_pos,
                    teacher_force_probability if training else 0.0,
                )
                if detach_rt_for_refiner:
                    initial_pos = initial_pos.detach()
                if training and float(decoy_ratio) > 0:
                    initial_pos, decoy_selected = _inject_rt_decoys(
                        joint,
                        initial_pos,
                        ratio=decoy_ratio,
                        max_angle_deg=decoy_max_angle_deg,
                        max_translation=decoy_max_translation,
                    )
                    decoy_graphs += int(decoy_selected.sum().item())
                    total_candidate_graphs += int(decoy_selected.numel())
                joint_for_refine["pos"] = initial_pos
                refined = model.refine_joint_candidates(joint_for_refine, add_noise=training)
                refine_loss, refine_metrics = refinement_loss(refined, joint_for_refine, match.expanded_target_pos)
            else:
                refine_loss = rt_loss.new_zeros(())
                refine_metrics = {
                    "loss_refine_coord": refine_loss,
                    "loss_refine_intra_dist": refine_loss,
                    "loss_refine_inter_dist": refine_loss,
                    "loss_refine_clash": refine_loss,
                    "refined_rmsd": rt_metrics["rt_matched_rmsd"],
                }
            loss = float(lambda_rt) * rt_loss + float(lambda_anchor) * anchor + float(lambda_refine) * refine_loss
        finite_terms = {
            "loss": loss,
            "rt_loss": rt_loss,
            "anchor_loss": anchor,
            "refine_loss": refine_loss,
        }
        bad_terms = [name for name, value in finite_terms.items() if not bool(torch.isfinite(value).all())]
        if bad_terms:
            values = {name: float(value.detach().float().cpu().item()) for name, value in finite_terms.items()}
            raise FloatingPointError(
                f"non-finite terms {bad_terms} for pair_id={batch['pair_id']}; values={values}"
            )
        if training:
            remainder = len(loader) % accumulation
            divisor = remainder if remainder and batch_index > len(loader) - remainder else accumulation
            scaled_loss = loss / float(divisor)
            if amp_scaler is not None and amp_enabled:
                amp_scaler.scale(scaled_loss).backward()
            else:
                scaled_loss.backward()
            should_step = batch_index % accumulation == 0 or batch_index == len(loader)
            if should_step:
                optimizer_step_attempts += 1
                if amp_scaler is not None and amp_enabled:
                    amp_scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(grad_clip))
                optimizer_was_run = True
                if amp_scaler is not None and amp_enabled:
                    scale_before = float(amp_scaler.get_scale())
                    amp_scaler.step(optimizer)
                    amp_scaler.update()
                    # A scale decrease means GradScaler found inf/NaN gradients
                    # and deliberately skipped optimizer.step().  Advancing the
                    # scheduler in that case triggers PyTorch's step-order
                    # warning and shortens warmup without updating parameters.
                    optimizer_was_run = float(amp_scaler.get_scale()) >= scale_before
                else:
                    optimizer.step()
                if scheduler is not None and optimizer_was_run:
                    scheduler.step()
                if not optimizer_was_run:
                    skipped_optimizer_steps += 1
                optimizer.zero_grad(set_to_none=True)

        batch_size = len(batch["pair_id"])
        samples += batch_size
        metrics = {
            "loss": loss.detach(),
            "loss_anchor_ot": anchor.detach(),
            **{key: value.detach() for key, value in rt_metrics.items()},
            **{key: value.detach() for key, value in refine_metrics.items()},
        }
        for key, value in metrics.items():
            sums[key] = sums.get(key, 0.0) + float(value.cpu().item()) * batch_size
        all_costs.extend([value.detach().cpu() for value in match.cost_matrices])
        if progress is not None and (batch_index == 1 or batch_index % 10 == 0 or batch_index == len(loader)):
            current_lr = float(optimizer.param_groups[0]["lr"]) if training else 0.0
            skipped_fraction = skipped_optimizer_steps / max(1, optimizer_step_attempts)
            progress.set_postfix(
                loss=f"{float(loss.detach().cpu().item()):.3f}",
                rt=f"{float(rt_metrics['rt_matched_rmsd'].detach().cpu().item()):.2f}",
                refine=f"{float(refine_metrics['refined_rmsd'].detach().cpu().item()):.2f}",
                lr=f"{current_lr:.2e}" if training else "eval",
                amp_skip=f"{100.0 * skipped_fraction:.1f}%" if training else "-",
                refresh=False,
            )
    if progress is not None:
        progress.close()
    result = {key: value / max(1, samples) for key, value in sums.items()}
    result.update(_set_coverage_metrics(all_costs))
    result["decoy_fraction"] = decoy_graphs / max(1, total_candidate_graphs)
    result["learning_rate"] = float(optimizer.param_groups[0]["lr"]) if training else 0.0
    result["amp_skipped_step_fraction"] = (
        skipped_optimizer_steps / max(1, optimizer_step_attempts) if training else 0.0
    )
    return result


def _write_log(path: Path, epoch: int, split: str, metrics: dict[str, float]) -> None:
    exists = path.exists()
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["epoch", "split", *sorted(metrics)])
        if not exists:
            writer.writeheader()
        writer.writerow({"epoch": epoch, "split": split, **{key: metrics[key] for key in sorted(metrics)}})


def main() -> None:
    args = parse_args()
    _seed_everything(args.seed)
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
        max_candidates=args.max_candidates,
        keypoint_slots=args.keypoint_slots,
    )
    init_weights = args.init_weights if args.init_weights and args.init_weights.exists() else None
    model = IMPPoseModel(cfg, init_weights=init_weights).to(torch.device(args.device))
    print(f"train pairs={len(train_set)}, val pairs={len(val_set)}, init={model.init_info}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    log_path = output / "metrics.csv"
    best = float("inf")

    for epoch in range(1, args.epochs + 1):
        freeze = epoch <= int(args.freeze_encoder_epochs)
        for parameter in model.pair_encoder.encoder.parameters():
            parameter.requires_grad_(not freeze)
        for parameter in model.refiner.encoder.parameters():
            parameter.requires_grad_(not freeze)
        progress = (epoch - 1) / max(1, args.epochs - 1)
        teacher_force = args.teacher_force_start + progress * (args.teacher_force_end - args.teacher_force_start)
        train_metrics = run_loader(
            model,
            train_loader,
            torch.device(args.device),
            num_candidates=args.num_candidates,
            optimizer=optimizer,
            teacher_force_probability=teacher_force,
            lambda_rt=args.lambda_rt,
            lambda_anchor=args.lambda_anchor,
            lambda_refine=args.lambda_refine,
            grad_clip=args.grad_clip,
            progress_desc=f"epoch {epoch:03d} train",
        )
        val_metrics = run_loader(
            model,
            val_loader,
            torch.device(args.device),
            num_candidates=args.num_candidates,
            optimizer=None,
            teacher_force_probability=0.0,
            lambda_rt=args.lambda_rt,
            lambda_anchor=args.lambda_anchor,
            lambda_refine=args.lambda_refine,
            grad_clip=args.grad_clip,
            progress_desc=f"epoch {epoch:03d} val",
        )
        _write_log(log_path, epoch, "train", train_metrics)
        _write_log(log_path, epoch, "val", val_metrics)
        print(
            f"epoch={epoch:03d} train_loss={train_metrics['loss']:.4f} "
            f"val_loss={val_metrics['loss']:.4f} val_RT={val_metrics['rt_matched_rmsd']:.3f} "
            f"val_refine={val_metrics['refined_rmsd']:.3f} COV2={100*val_metrics['coverage_2a']:.1f}%",
            flush=True,
        )
        payload = {
            "epoch": epoch,
            "config": asdict(cfg),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_metrics": train_metrics,
            "val_metrics": val_metrics,
            "args": vars(args),
        }
        torch.save(payload, output / "last.pt")
        if val_metrics["refined_rmsd"] < best:
            best = val_metrics["refined_rmsd"]
            torch.save(payload, output / "best.pt")


if __name__ == "__main__":
    main()
