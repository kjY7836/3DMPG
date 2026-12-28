#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.optim import Adam
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import WeightedRandomSampler
from torch_geometric.loader import DataLoader
from tqdm.auto import tqdm

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for search_path in (PROJECT_ROOT, MODULE_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from dataset import (  # noqa: E402
    ADMET3DDataset,
    TASKS,
    assert_disjoint_scaffolds,
    load_manifest_records,
    scaffold_train_val_test_split,
)
from metrics import classification_metrics, optimal_f1_threshold, regression_metrics  # noqa: E402
from model import ADMETFineTuner, load_pretrained_encoder  # noqa: E402


from presets import COMMON, TASK_TRAINING_DEFAULTS  # noqa: E402


def _selected_task(argv: list[str] | None) -> str:
    selector = argparse.ArgumentParser(add_help=False)
    selector.add_argument("--task", "--dataset", default="ames", choices=list(TASKS))
    selected, _ = selector.parse_known_args(argv)
    return selected.task


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    task = _selected_task(argv)
    parser = argparse.ArgumentParser(description="Fine-tune 3D-MPG on one 3D ADMET property")
    parser.add_argument("--task", "--dataset", default="ames", choices=list(TASKS))
    parser.add_argument("--data-3d-root", type=Path, default=MODULE_DIR / "3Ddata")
    parser.add_argument("--pretrained", type=Path, default=PROJECT_ROOT / "epoch_3_encoder.pt")
    parser.add_argument("--output-dir", type=Path, default=MODULE_DIR / "outputs")
    parser.add_argument("--allow-partial-load", action="store_true")

    parser.add_argument(
        "--epochs", type=int, default=100,
        help="Number of fine-tuning epochs (default: selected property preset)",
    )
    parser.add_argument(
        "--batch-size", "--batch_size", type=int, default=0,
        help="Training batch size (default: selected property preset)",
    )
    parser.add_argument("--eval-batch-size", "--eval_batch_size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument(
        "--lr-decay", "--lr_decay", type=float, default=0.995,
        help="Exponential learning-rate decay factor per epoch (default: 0.995)",
    )
    parser.add_argument(
        "--warmup-ratio", "--warmup_ratio", type=float, default=0.05,
        help="Fraction of all optimization steps used for linear warmup (default: 0.05)",
    )
    parser.add_argument("--weight-decay", "--weight_decay", "--decay", type=float, default=0.0)
    parser.add_argument("--lr-schedule", choices=("exponential", "cosine"), default="exponential")
    parser.add_argument("--ranking-weight", type=float, default=0.0)
    parser.add_argument("--ema-decay", type=float, default=0.0, help="0 disables parameter averaging")
    parser.add_argument("--regression-head", choices=("linear", "sigmoid"), default="linear")
    parser.add_argument("--classification-average", choices=("probability", "logit"), default="probability")
    parser.add_argument("--adam-beta1", "--adam_beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", "--adam_beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", "--adam_eps", type=float, default=1e-8)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument(
        "--regression-loss", "--regression_loss",
        choices=("mse", "huber"), default="mse",
        help="Regression objective on standardized targets",
    )
    parser.add_argument(
        "--regression-sampling", "--regression_sampling",
        choices=("none", "balanced_bins"), default="none",
        help="Uniform sampling or inverse-frequency sampling over fixed-width target bins",
    )
    parser.add_argument(
        "--regression-sampling-bins", "--regression_sampling_bins",
        type=int, default=5,
        help="Number of fixed-width target bins used by balanced regression sampling",
    )
    parser.add_argument(
        "--regression-sampling-power", "--regression_sampling_power",
        type=float, default=0.5,
        help="Inverse bin-frequency exponent used by balanced_bins; 1 fully balances bins",
    )
    parser.add_argument(
        "--huber-delta", "--huber_delta", type=float, default=1.0,
        help="Huber delta in standardized target units",
    )
    parser.add_argument(
        "--classification-weighting", "--classification_weighting",
        choices=("balanced", "none"), default="balanced",
        help="Use automatic binary class weighting or unweighted BCE",
    )
    parser.add_argument(
        "--classification-threshold-mode", "--classification_threshold_mode",
        choices=("fixed", "val_f1"), default="fixed",
        help="Use a fixed probability threshold or choose it by validation F1 after AUC checkpointing",
    )
    parser.add_argument(
        "--classification-threshold", "--classification_threshold", type=float, default=0.5,
        help="Fixed classification probability threshold (default: 0.5)",
    )
    parser.add_argument(
        "--fixed-test-threshold", action=argparse.BooleanOptionalAction, default=False,
        help="Keep --classification-threshold for test F1 while recording the validation optimum (BBB)",
    )
    parser.add_argument(
        "--prediction-min", "--prediction_min", type=float, default=None,
        help="Optional lower bound applied to regression predictions during validation/test",
    )
    parser.add_argument(
        "--prediction-max", "--prediction_max", type=float, default=None,
        help="Optional upper bound applied to regression predictions during validation/test",
    )
    parser.add_argument(
        "--patience", type=int, default=40,
        help="Stop after this many epochs without validation improvement (default: 40; 0 disables)",
    )
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument(
        "--val-conformer-mode", choices=("first", "mean"), default="first",
        help="Validation with the first conformer or molecule-wise mean over all conformers",
    )
    parser.add_argument(
        "--test-conformer-mode", "--test_conformer_mode",
        choices=("first", "mean"), default="first",
        help="Test with the first conformer or the mean prediction over all available conformers",
    )
    parser.add_argument(
        "--skip-test", action="store_true",
        help="Save the best checkpoint and validation results without evaluating the test split",
    )

    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--num-layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--rbf-kernels", type=int, default=96)
    parser.add_argument("--cutoff", type=float, default=6.0)
    parser.add_argument("--max-num-neighbors", type=int, default=32)
    parser.add_argument("--set2set-steps", type=int, default=3)
    parser.add_argument(
        "--pooling",
        choices=(
            "set2set", "set2set_count", "mean", "mean_max",
            "mean_max_count", "mean_sum_max", "mean_sum_max_count", "attention",
        ),
        default="set2set",
        help="Graph-level pooling (default: selected property preset)",
    )
    parser.add_argument(
        "--selection-metric", "--selection_metric",
        choices=("auto", "roc_auc", "f1", "rmse", "mae", "loss"), default="auto",
        help="Validation metric used for checkpointing; auto uses ROC-AUC for classification and RMSE for regression",
    )
    parser.add_argument(
        "--trainable-encoder-layers", "--trainable_encoder_layers", type=int, default=-1,
        help="-1 fine-tunes all encoder layers; 0 freezes the encoder; N trains only the last N layers",
    )
    parser.add_argument(
        "--frozen-encoder-eval", action=argparse.BooleanOptionalAction, default=False,
        help="Disable dropout in frozen encoder blocks during training (enabled in the PPB preset)",
    )
    parser.add_argument(
        "--coord-update-layers", "--coord_update_layers", type=int, default=-1,
        help="-1 updates coordinates in all encoder layers; 0 disables updates; N updates only the first N layers",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        help="Enable or disable encoder gradient checkpointing",
    )

    parser.add_argument("--seed", "--train-seed", dest="seed", type=int, default=42)
    parser.add_argument(
        "--split-seed", "--split_seed", type=int, default=None,
        help="Scaffold train/validation split seed (default: 42)",
    )
    parser.add_argument("--cv-fold", type=int, choices=range(5), help="Five-fold scaffold validation index (overrides val fraction)")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--log-interval", type=int, default=50)
    parser.add_argument("--no-tqdm", action="store_true", help="Disable dynamic progress bars")
    parser.set_defaults(
        split_seed=42,
        test_conformer_mode="mean",
        **COMMON,
        **TASK_TRAINING_DEFAULTS[task],
    )
    return parser.parse_args(argv)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


def configure_encoder_trainability(model: ADMETFineTuner, last_n: int) -> tuple[int, int]:
    """Freeze the encoder base for small datasets while always training pooling/head modules."""
    if last_n < -1 or last_n > len(model.encoder.layers):
        raise ValueError(
            f"trainable_encoder_layers must be -1..{len(model.encoder.layers)}, got {last_n}"
        )
    for parameter in model.encoder.parameters():
        parameter.requires_grad = last_n == -1
    if last_n > 0:
        for layer in model.encoder.layers[-last_n:]:
            for parameter in layer.parameters():
                parameter.requires_grad = True
        for parameter in model.encoder.output_proj.parameters():
            parameter.requires_grad = True
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    total = sum(parameter.numel() for parameter in model.parameters())
    return trainable, total


def set_training_mode(model: ADMETFineTuner, *, frozen_encoder_eval: bool = False) -> None:
    """Keep frozen feature extraction deterministic while training the suffix/head."""
    model.train()
    if not frozen_encoder_eval:
        return
    if not any(parameter.requires_grad for parameter in model.encoder.parameters()):
        model.encoder.eval()
        return
    # Check whole blocks: parameterless Dropout children inside trainable blocks
    # must remain in training mode. layer.eval() also disables attention's
    # functional dropout, which cannot be switched off via nn.Dropout alone.
    blocks = (
        model.encoder.node_embedding,
        getattr(model.encoder, "edge_embedding", None),
        *model.encoder.layers,
        model.encoder.output_proj,
    )
    for block in blocks:
        if block is not None and not any(parameter.requires_grad for parameter in block.parameters()):
            block.eval()


def make_scheduler(optimizer: Adam, total_steps: int, warmup_ratio: float, steps_per_epoch: int, decay: float, schedule: str = "exponential") -> LambdaLR:
    warmup_steps = int(round(total_steps * warmup_ratio))

    def scale(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return max(1e-8, (step + 1) / warmup_steps)
        if schedule == "cosine":
            progress = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
            return 0.5 * (1 + math.cos(math.pi * progress))
        decay_epochs = max(0.0, (step - warmup_steps) / max(1, steps_per_epoch))
        return decay**decay_epochs

    return LambdaLR(optimizer, scale)


def make_loader(dataset: ADMET3DDataset, batch_size: int, shuffle: bool, args: argparse.Namespace) -> DataLoader:
    generator = torch.Generator().manual_seed(args.seed)
    sampler = None
    sampling_mode = getattr(args, "regression_sampling", "none")
    if shuffle and sampling_mode == "balanced_bins":
        values = np.asarray([record.value for record in dataset.records], dtype=np.float64)
        bins = int(getattr(args, "regression_sampling_bins", 5))
        power = float(getattr(args, "regression_sampling_power", 0.5))
        if bins < 2 or not 0.0 < power <= 1.0:
            raise ValueError(
                "balanced_bins requires regression_sampling_bins >= 2 and "
                "regression_sampling_power in (0, 1]"
            )
        low, high = float(values.min()), float(values.max())
        if not high > low:
            raise ValueError("balanced_bins requires non-constant regression targets")
        edges = np.linspace(low, high, bins + 1, dtype=np.float64)
        bin_ids = np.clip(np.digitize(values, edges[1:-1], right=False), 0, bins - 1)
        counts = np.bincount(bin_ids, minlength=bins)
        record_weights = np.power(np.maximum(counts[bin_ids], 1), -power)
        sample_weights = np.asarray(
            [record_weights[record_idx] for record_idx, _ in dataset.samples],
            dtype=np.float64,
        )
        sampler = WeightedRandomSampler(
            torch.as_tensor(sample_weights, dtype=torch.double),
            num_samples=len(dataset),
            replacement=True,
            generator=generator,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        sampler=sampler,
        num_workers=args.num_workers,
        pin_memory=str(args.device).startswith("cuda"),
        persistent_workers=False,
        worker_init_fn=seed_worker,
        generator=generator,
    )


def pairwise_ranking_loss(logits, labels):
    positive = logits[labels == 1]
    negative = logits[labels == 0]
    if not positive.numel() or not negative.numel():
        return logits.sum() * 0
    return nn.functional.softplus(negative[None, :] - positive[:, None]).mean()


def train_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: Adam,
    scheduler: LambdaLR,
    criterion: nn.Module,
    device: torch.device,
    *,
    target_mean: float,
    target_std: float,
    grad_clip: float,
    log_interval: int,
    description: str,
    show_progress: bool,
    frozen_encoder_eval: bool = False,
    ranking_weight: float = 0.0,
    ema: torch.optim.swa_utils.AveragedModel | None = None,
) -> float:
    set_training_mode(model, frozen_encoder_eval=frozen_encoder_eval)
    total_loss = 0.0
    total_items = 0
    progress = tqdm(
        loader,
        desc=description,
        dynamic_ncols=True,
        leave=True,
        disable=not show_progress,
    )
    for step, batch in enumerate(progress, 1):
        batch = batch.to(device, non_blocking=True)
        target = batch.y.view(-1)
        if target_std != 1.0 or target_mean != 0.0:
            target = (target - target_mean) / target_std
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch)
        loss = criterion(prediction, target)
        if ranking_weight:
            loss = loss + ranking_weight * pairwise_ranking_loss(prediction, target)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Non-finite training loss at step {step}: {loss.item()}")
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        if ema is not None:
            ema.update_parameters(model)
        scheduler.step()
        count = target.numel()
        total_loss += float(loss.detach()) * count
        total_items += count
        if show_progress:
            progress.set_postfix(
                loss=f"{total_loss / total_items:.5f}",
                lr=f"{optimizer.param_groups[0]['lr']:.3e}",
                refresh=False,
            )
        elif log_interval > 0 and step % log_interval == 0:
            print(f"  step={step:05d}/{len(loader):05d} loss={total_loss / total_items:.6f}", flush=True)
    return total_loss / max(1, total_items)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    task_type: str,
    *,
    target_mean: float,
    target_std: float,
    description: str = "evaluation",
    show_progress: bool = True,
    aggregate_conformers: bool = False,
    classification_average: str = "probability",
    classification_threshold: float = 0.5,
    prediction_min: float | None = None,
    prediction_max: float | None = None,
) -> tuple[dict[str, float], np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    batch_losses: list[float] = []
    targets: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    mol_ids: list[np.ndarray] = []
    progress = tqdm(
        loader,
        desc=description,
        dynamic_ncols=True,
        leave=True,
        disable=not show_progress,
    )
    for batch in progress:
        batch = batch.to(device, non_blocking=True)
        raw_target = batch.y.view(-1)
        loss_target = (raw_target - target_mean) / target_std if task_type == "regression" else raw_target
        output = model(batch)
        batch_losses.append(float(criterion(output, loss_target)))
        if task_type == "regression":
            output = output * target_std + target_mean
        targets.append(raw_target.cpu().numpy())
        predictions.append(output.cpu().numpy())
        mol_ids.append(batch.mol_idx.view(-1).cpu().numpy())
        progress.set_postfix(loss=f"{float(np.mean(batch_losses)):.5f}", refresh=False)
    y_true = np.concatenate(targets)
    y_pred = np.concatenate(predictions)
    ids = np.concatenate(mol_ids)
    if aggregate_conformers:
        grouped_target: list[float] = []
        grouped_prediction: list[float] = []
        grouped_ids: list[int] = []
        for mol_id in dict.fromkeys(ids.tolist()):
            mask = ids == mol_id
            molecule_targets = y_true[mask]
            if not np.allclose(molecule_targets, molecule_targets[0]):
                raise ValueError(f"Inconsistent targets across conformers for mol_idx={mol_id}")
            molecule_predictions = y_pred[mask]
            if task_type == "classification" and classification_average == "probability":
                probabilities = 1.0 / (1.0 + np.exp(-np.clip(molecule_predictions, -50.0, 50.0)))
                mean_probability = float(np.clip(probabilities.mean(), 1e-7, 1.0 - 1e-7))
                mean_prediction = math.log(mean_probability / (1.0 - mean_probability))
            else:
                mean_prediction = float(molecule_predictions.mean())
            grouped_ids.append(int(mol_id))
            grouped_target.append(float(molecule_targets[0]))
            grouped_prediction.append(mean_prediction)
        ids = np.asarray(grouped_ids, dtype=np.int64)
        y_true = np.asarray(grouped_target, dtype=np.float64)
        y_pred = np.asarray(grouped_prediction, dtype=np.float64)

    if task_type == "regression" and (prediction_min is not None or prediction_max is not None):
        y_pred = np.clip(
            y_pred,
            -np.inf if prediction_min is None else prediction_min,
            np.inf if prediction_max is None else prediction_max,
        )

    loss_prediction = torch.as_tensor(y_pred, dtype=torch.float32, device=device)
    loss_target = torch.as_tensor(y_true, dtype=torch.float32, device=device)
    if task_type == "regression":
        loss_prediction = (loss_prediction - target_mean) / target_std
        loss_target = (loss_target - target_mean) / target_std
    evaluation_loss = float(criterion(loss_prediction, loss_target))
    metrics = (
        classification_metrics(y_true, y_pred, threshold=classification_threshold)
        if task_type == "classification"
        else regression_metrics(y_true, y_pred)
    )
    metrics["loss"] = evaluation_loss
    return metrics, y_true, y_pred, ids


def metric_value(
    metrics: dict[str, float], task_type: str, selection_metric: str = "auto"
) -> tuple[float, bool, str]:
    """Return selection value and whether larger is better."""
    metric = selection_metric
    if metric == "auto":
        metric = "roc_auc" if task_type == "classification" else "rmse"
    if metric in {"roc_auc", "f1"} and task_type != "classification":
        raise ValueError(f"selection_metric={metric} is only valid for classification")
    if metric in {"rmse", "mae"} and task_type != "regression":
        raise ValueError(f"selection_metric={metric} is only valid for regression")
    value = float(metrics.get(metric, math.nan))
    if not math.isfinite(value):
        value, metric = float(metrics["loss"]), "loss"
    return value, metric in {"roc_auc", "f1"}, metric


def save_predictions(
    path: Path,
    mol_ids: np.ndarray,
    target: np.ndarray,
    prediction: np.ndarray,
    task_type: str,
    classification_threshold: float = 0.5,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        header = ["mol_idx", "target", "logit" if task_type == "classification" else "prediction"]
        if task_type == "classification":
            header.extend(["probability", "predicted_label"])
        writer.writerow(header)
        for mol_id, y, pred in zip(mol_ids, target, prediction):
            row: list[Any] = [int(mol_id), float(y), float(pred)]
            if task_type == "classification":
                probability = float(1.0 / (1.0 + math.exp(-max(-50.0, min(50.0, float(pred))))))
                row.extend([probability, int(probability >= classification_threshold)])
            writer.writerow(row)


def atomic_torch_save(payload: Any, path: Path) -> None:
    """Write a checkpoint through a sibling temporary file before replacement."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    torch.save(payload, temporary)
    temporary.replace(path)


def run_task(task: str, args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(args.seed)
    split_seed = args.seed if args.split_seed is None else args.split_seed
    task_type = TASKS[task][1]
    records = load_manifest_records(task, args.data_3d_root)
    train_records, val_records, test_records = scaffold_train_val_test_split(
        records, val_fraction=args.val_fraction, seed=split_seed, cv_fold=args.cv_fold
    )
    assert_disjoint_scaffolds(train_records, val_records, test_records)
    print(
        f"[{task}] type={task_type} scaffold split: "
        f"train={len(train_records)} val={len(val_records)} test={len(test_records)}",
        flush=True,
    )

    train_set = ADMET3DDataset(train_records, random_conformer=True, seed=args.seed)
    val_conformer_mode = getattr(args, "val_conformer_mode", "first")
    val_set = ADMET3DDataset(
        val_records, random_conformer=False,
        all_conformers=val_conformer_mode == "mean", seed=args.seed,
    ) if val_records else None
    batch_size = args.batch_size or (16 if task_type == "classification" else 32)
    print(
        f"[{task}] train config: pretrained={args.pretrained} epochs={args.epochs} "
        f"batch_size={batch_size} eval_batch_size={args.eval_batch_size} lr={args.lr:g} "
        f"warmup_ratio={args.warmup_ratio:g} lr_decay={args.lr_decay:g} "
        f"weight_decay={args.weight_decay:g} dropout={args.dropout:g} "
        f"loss={args.regression_loss if task_type == 'regression' else 'bce'} "
        f"regression_sampling={args.regression_sampling} "
        f"classification_weighting={args.classification_weighting} "
        f"trainable_encoder_layers={args.trainable_encoder_layers} pooling={args.pooling} "
        f"coord_update_layers={args.coord_update_layers} selection_metric={args.selection_metric} "
        f"frozen_encoder_eval={args.frozen_encoder_eval} "
        f"val_conformer_mode={val_conformer_mode} test_conformer_mode={args.test_conformer_mode}",
        flush=True,
    )
    train_loader = make_loader(train_set, batch_size, True, args)
    val_loader = make_loader(val_set, args.eval_batch_size, False, args) if val_set else None

    device = torch.device(args.device)
    model = ADMETFineTuner(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        rbf_kernels=args.rbf_kernels,
        cutoff=args.cutoff,
        max_num_neighbors=args.max_num_neighbors,
        dropout=args.dropout,
        set2set_steps=args.set2set_steps,
        pooling=args.pooling,
        coord_update_layers=args.coord_update_layers,
        use_gradient_checkpointing=args.gradient_checkpointing,
    )
    load_info = load_pretrained_encoder(model.encoder, args.pretrained, allow_partial=args.allow_partial_load)
    print(f"[{task}] pretrained encoder: {load_info}", flush=True)
    trainable_params, total_params = configure_encoder_trainability(model, args.trainable_encoder_layers)
    print(
        f"[{task}] trainable parameters: {trainable_params:,}/{total_params:,} "
        f"(encoder_layers={args.trainable_encoder_layers})",
        flush=True,
    )
    model.to(device)

    if task_type == "classification":
        positives = sum(record.value >= 0.5 for record in train_records)
        negatives = len(train_records) - positives
        if positives == 0 or negatives == 0:
            raise ValueError(f"Classification training split has class counts negative={negatives}, positive={positives}")
        if args.classification_weighting == "balanced":
            pos_weight = torch.tensor([negatives / positives], dtype=torch.float32, device=device)
            criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()
        target_mean, target_std = 0.0, 1.0
    else:
        values = np.asarray([record.value for record in train_records], dtype=np.float64)
        target_mean = float(values.mean())
        target_std = max(float(values.std()), 1e-8)
        if args.regression_head == "sigmoid":
            if not np.all((values >= 0) & (values <= 1)):
                raise ValueError("Sigmoid regression requires labels in [0, 1]")
            model.sigmoid_output = True
            target_mean, target_std = 0.0, 1.0
        criterion = nn.MSELoss() if args.regression_loss == "mse" else nn.HuberLoss(delta=args.huber_delta)

    optimizer = Adam(
        (parameter for parameter in model.parameters() if parameter.requires_grad),
        lr=args.lr,
        betas=(args.adam_beta1, args.adam_beta2),
        eps=args.adam_eps,
        weight_decay=args.weight_decay,
    )
    total_steps = max(1, args.epochs * len(train_loader))
    scheduler = make_scheduler(optimizer, total_steps, args.warmup_ratio, len(train_loader), args.lr_decay, args.lr_schedule)
    ema = None
    if args.ema_decay:
        from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
        ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(args.ema_decay))
    validation_model = ema.module if ema is not None else model

    task_dir = args.output_dir / task
    task_dir.mkdir(parents=True, exist_ok=True)
    history_path = task_dir / "history.csv"
    checkpoint_path = task_dir / "best.pt"
    best_value: float | None = None
    best_epoch = 0
    best_validation_metrics: dict[str, float] | None = None
    stale_epochs = 0

    with history_path.open("w", newline="", encoding="utf-8") as history_file:
        writer: csv.DictWriter | None = None
        for epoch in range(1, args.epochs + 1):
            # This is the explicit per-epoch conformer resampling required for training.
            train_set.set_epoch(epoch)
            train_loss = train_epoch(
                model,
                train_loader,
                optimizer,
                scheduler,
                criterion,
                device,
                target_mean=target_mean,
                target_std=target_std,
                grad_clip=args.grad_clip,
                log_interval=args.log_interval,
                description=f"{task} train {epoch}/{args.epochs}",
                show_progress=not args.no_tqdm,
                ranking_weight=args.ranking_weight,
                ema=ema,
                frozen_encoder_eval=args.frozen_encoder_eval,
            )
            if val_loader is not None:
                selection_metrics, val_target, val_prediction, val_ids = evaluate(
                    validation_model,
                    val_loader,
                    criterion,
                    device,
                    task_type,
                    target_mean=target_mean,
                    target_std=target_std,
                    description=f"{task} val {epoch}/{args.epochs}",
                    show_progress=not args.no_tqdm,
                    classification_average=args.classification_average,
                    aggregate_conformers=val_conformer_mode == "mean",
                    prediction_min=args.prediction_min,
                    prediction_max=args.prediction_max,
                )
                prefix = "val"
            else:
                selection_metrics = {"loss": train_loss}
                prefix = "train"
            row: dict[str, float | int] = {
                "epoch": epoch,
                "lr": optimizer.param_groups[0]["lr"],
                "train_loss": train_loss,
            }
            row.update({f"{prefix}_{key}": value for key, value in selection_metrics.items()})
            if writer is None:
                writer = csv.DictWriter(history_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            history_file.flush()
            print(f"[{task}] epoch={epoch:03d} " + " ".join(f"{k}={v:.6g}" for k, v in row.items() if k != "epoch"), flush=True)

            value, maximize, effective_selection_metric = metric_value(
                selection_metrics, task_type, args.selection_metric
            )
            improved = best_value is None or (value > best_value if maximize else value < best_value)
            if improved:
                best_value, best_epoch, stale_epochs = value, epoch, 0
                best_validation_metrics = selection_metrics if val_loader is not None else None
                atomic_torch_save(
                    {
                        "model_state_dict": validation_model.state_dict(),
                        "task": task,
                        "task_type": task_type,
                        "epoch": epoch,
                        "target_mean": target_mean,
                        "target_std": target_std,
                        "effective_batch_size": batch_size,
                        "args": vars(args),
                        "load_info": load_info,
                        "selection_metric": effective_selection_metric,
                        "selection_value": value,
                        "validation_metrics": best_validation_metrics,
                    },
                    checkpoint_path,
                )
                if val_loader is not None:
                    save_predictions(
                        task_dir / "validation_predictions.csv",
                        val_ids, val_target, val_prediction, task_type,
                        classification_threshold=args.classification_threshold,
                    )
            else:
                stale_epochs += 1
                if args.patience > 0 and stale_epochs >= args.patience:
                    print(f"[{task}] early stop at epoch {epoch}; best epoch={best_epoch}", flush=True)
                    break

    del ema, validation_model
    classification_threshold = args.classification_threshold
    validation_threshold: float | None = None
    validation_threshold_f1: float | None = None
    tune_threshold = task_type == "classification" and args.classification_threshold_mode == "val_f1"
    if tune_threshold or not args.skip_test:
        payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(payload["model_state_dict"], strict=True)
    if tune_threshold:
        if val_loader is None:
            raise ValueError("classification_threshold_mode=val_f1 requires a validation split")
        threshold_set = ADMET3DDataset(
            val_records, random_conformer=False, all_conformers=True, seed=args.seed
        )
        threshold_loader = make_loader(threshold_set, args.eval_batch_size, False, args)
        _, threshold_target, threshold_logits, _ = evaluate(
            model,
            threshold_loader,
            criterion,
            device,
            task_type,
            target_mean=target_mean,
            target_std=target_std,
            description=f"{task} validation threshold",
            show_progress=not args.no_tqdm,
            classification_average=args.classification_average,
            aggregate_conformers=True,
        )
        validation_threshold, validation_threshold_f1 = optimal_f1_threshold(
            threshold_target, threshold_logits
        )
        # SCIS reports BBB at 0.5 and Ames at its validation optimum.
        if not args.fixed_test_threshold:
            classification_threshold = validation_threshold
        payload["validation_threshold"] = validation_threshold
        payload["classification_threshold"] = classification_threshold
        payload["validation_threshold_f1"] = validation_threshold_f1
        atomic_torch_save(payload, checkpoint_path)
        print(
            f"[{task}] validation F1 threshold={validation_threshold:.6g} test threshold={classification_threshold:.6g} "
            f"validation_f1={validation_threshold_f1:.6g}",
            flush=True,
        )
    test_metrics = None
    if not args.skip_test:
        test_set = ADMET3DDataset(
            test_records,
            random_conformer=False,
            all_conformers=args.test_conformer_mode == "mean",
            seed=args.seed,
        )
        test_loader = make_loader(test_set, args.eval_batch_size, False, args)
        test_metrics, y_true, y_pred, mol_ids = evaluate(
            model,
            test_loader,
            criterion,
            device,
            task_type,
            target_mean=target_mean,
            target_std=target_std,
            description=f"{task} test",
            show_progress=not args.no_tqdm,
            classification_average=args.classification_average,
            aggregate_conformers=args.test_conformer_mode == "mean",
            classification_threshold=classification_threshold,
            prediction_min=args.prediction_min,
            prediction_max=args.prediction_max,
        )
        save_predictions(
            task_dir / "test_predictions.csv", mol_ids, y_true, y_pred, task_type,
            classification_threshold=classification_threshold,
        )
    summary: dict[str, Any] = {
        "task": task,
        "task_type": task_type,
        "split": {"train": len(train_records), "val": len(val_records), "test": len(test_records)},
        "best_epoch": best_epoch,
        "val_conformer_mode": val_conformer_mode,
        "validation": best_validation_metrics,
        "test_conformer_mode": args.test_conformer_mode,
        "conformer_data": str(args.data_3d_root),
        "training": {
            "ranking_weight": args.ranking_weight,
            "ema_decay": args.ema_decay,
            "lr_schedule": args.lr_schedule,
            "regression_head": args.regression_head,
            "classification_average": args.classification_average,
            "epochs_requested": args.epochs,
            "batch_size": batch_size,
            "lr": args.lr,
            "warmup_ratio": args.warmup_ratio,
            "lr_decay": args.lr_decay,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "patience": args.patience,
            "val_fraction": args.val_fraction,
            "cv_fold": args.cv_fold,
            "split_seed": split_seed,
            "train_seed": args.seed,
            "gradient_checkpointing": args.gradient_checkpointing,
            "pooling": args.pooling,
            "coord_update_layers": model.coord_update_layers,
            "selection_metric": args.selection_metric,
            "regression_loss": args.regression_loss,
            "regression_sampling": args.regression_sampling,
            "regression_sampling_bins": args.regression_sampling_bins,
            "regression_sampling_power": args.regression_sampling_power,
            "huber_delta": args.huber_delta,
            "classification_weighting": args.classification_weighting,
            "classification_threshold_mode": args.classification_threshold_mode,
            "classification_threshold": classification_threshold,
            "validation_threshold": validation_threshold,
            "validation_threshold_f1": validation_threshold_f1,
            "prediction_min": args.prediction_min,
            "prediction_max": args.prediction_max,
            "trainable_encoder_layers": args.trainable_encoder_layers,
            "frozen_encoder_eval": args.frozen_encoder_eval,
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
            "pretrained": str(args.pretrained),
        },
        "test": test_metrics,
        "checkpoint": str(checkpoint_path),
    }
    with (task_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    if test_metrics is not None:
        print(f"[{task}] test={test_metrics}", flush=True)
    return summary


def main() -> None:
    args = parse_args()
    if args.ranking_weight < 0 or (args.ranking_weight and TASKS[args.task][1] != "classification"):
        raise ValueError("Ranking weight must be nonnegative and requires classification")
    if not 0 <= args.ema_decay < 1:
        raise ValueError("ema_decay must be in [0, 1)")
    if args.regression_head == "sigmoid" and TASKS[args.task][1] != "regression":
        raise ValueError("Sigmoid regression head requires a regression task")
    if args.epochs <= 0:
        raise ValueError("epochs must be positive")
    if args.batch_size < 0 or args.eval_batch_size <= 0:
        raise ValueError("batch sizes must be positive (training batch size may be 0 for task defaults)")
    if args.lr <= 0 or args.lr_decay <= 0:
        raise ValueError("lr and lr_decay must be positive")
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if args.weight_decay < 0:
        raise ValueError("weight_decay must be non-negative")
    if args.huber_delta <= 0:
        raise ValueError("huber_delta must be positive")
    if args.coord_update_layers < -1 or args.coord_update_layers > args.num_layers:
        raise ValueError(f"coord_update_layers must be -1..{args.num_layers}")
    if args.regression_sampling_bins < 2:
        raise ValueError("regression_sampling_bins must be at least 2")
    if not 0.0 <= args.regression_sampling_power <= 1.0:
        raise ValueError("regression_sampling_power must be in [0, 1]")
    if args.regression_sampling == "balanced_bins" and args.regression_sampling_power == 0.0:
        raise ValueError("balanced_bins requires regression_sampling_power > 0")
    if not 0.0 < args.classification_threshold < 1.0:
        raise ValueError("classification_threshold must be in (0, 1)")
    if (
        args.prediction_min is not None
        and args.prediction_max is not None
        and args.prediction_min >= args.prediction_max
    ):
        raise ValueError("prediction_min must be smaller than prediction_max")
    if not 0.0 <= args.adam_beta1 < 1.0 or not 0.0 <= args.adam_beta2 < 1.0:
        raise ValueError("Adam beta values must be in [0, 1)")
    if args.adam_eps <= 0:
        raise ValueError("adam_eps must be positive")
    if args.num_workers < 0:
        raise ValueError("num_workers must be non-negative")
    run_task(args.task, args)


if __name__ == "__main__":
    main()
