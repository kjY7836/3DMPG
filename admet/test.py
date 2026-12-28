#!/usr/bin/env python3
"""Evaluate a saved ADMET best.pt on the original scaffold test split."""
from __future__ import annotations

import argparse
import json
import sys
from argparse import Namespace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for search_path in (PROJECT_ROOT, MODULE_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from dataset import ADMET3DDataset, TASKS, load_manifest_records, scaffold_train_val_test_split  # noqa: E402
from model import ADMETFineTuner  # noqa: E402
from train import evaluate, make_loader, save_predictions, seed_everything  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Test a fine-tuned 3D ADMET checkpoint")
    parser.add_argument("--task", "--dataset", default="ames", choices=list(TASKS))
    parser.add_argument(
        "--checkpoint", type=Path, default=None,
        help="Fine-tuned best.pt; default: admet/outputs/<task>/best.pt",
    )
    parser.add_argument("--data-3d-root", type=Path, default=MODULE_DIR / "3Ddata")
    parser.add_argument("--output", type=Path, default=None, help="Prediction CSV output path")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--val-fraction", type=float, default=None,
        help="Validation fraction; defaults to the value saved in the checkpoint",
    )
    parser.add_argument("--batch-size", "--batch_size", type=int, default=64)
    parser.add_argument("--num-workers", "--num_workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", "--train-seed", dest="seed", type=int, default=None, help="Override the training seed")
    parser.add_argument(
        "--split-seed", "--split_seed", type=int, default=None,
        help="Override the scaffold split seed saved in the checkpoint",
    )
    parser.add_argument("--no-tqdm", action="store_true", help="Disable the dynamic test progress bar")
    parser.add_argument(
        "--conformer-mode", "--conformer_mode",
        choices=("first", "mean"), default=None,
        help="Use c0 only or mean predictions over all available conformers",
    )

    # Normally inferred from best.pt. These overrides also support older checkpoints.
    parser.add_argument("--hidden-dim", type=int, default=None)
    parser.add_argument("--num-layers", type=int, default=None)
    parser.add_argument("--heads", type=int, default=None)
    parser.add_argument("--rbf-kernels", type=int, default=None)
    parser.add_argument("--cutoff", type=float, default=None)
    parser.add_argument("--max-num-neighbors", type=int, default=None)
    parser.add_argument("--set2set-steps", type=int, default=None)
    parser.add_argument("--coord-update-layers", "--coord_update_layers", type=int, default=None)
    parser.add_argument(
        "--pooling",
        choices=(
            "set2set", "set2set_count", "mean", "mean_max",
            "mean_max_count", "mean_sum_max", "mean_sum_max_count", "attention",
        ),
        default=None,
        help="Override checkpoint pooling; normally inferred from best.pt",
    )
    parser.add_argument(
        "--classification-threshold", "--classification_threshold", type=float, default=None,
        help="Override the validation-derived/fixed probability threshold saved in the checkpoint",
    )
    parser.add_argument("--classification-average", choices=("probability", "logit"))
    parser.add_argument("--prediction-min", "--prediction_min", type=float, default=None)
    parser.add_argument("--prediction-max", "--prediction_max", type=float, default=None)
    parser.add_argument("--dropout", type=float, default=None)
    return parser.parse_args()


def _saved_args(payload: dict[str, Any]) -> dict[str, Any]:
    value = payload.get("args", {})
    if isinstance(value, Namespace):
        return vars(value)
    return value if isinstance(value, dict) else {}


def _resolve(cli_value: Any, saved: dict[str, Any], key: str, fallback: Any) -> Any:
    return cli_value if cli_value is not None else saved.get(key, fallback)


def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers must be non-negative")
    checkpoint = args.checkpoint or MODULE_DIR / "outputs" / args.task / "best.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found: {checkpoint}")

    device = torch.device(args.device)
    payload = torch.load(checkpoint, map_location=device, weights_only=False)
    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(f"Unsupported fine-tuned checkpoint: {checkpoint}")
    saved = _saved_args(payload)
    saved_task = payload.get("task")
    if saved_task and saved_task != args.task:
        raise ValueError(f"Checkpoint task is {saved_task!r}, but --task is {args.task!r}")
    task_type = str(payload.get("task_type", TASKS[args.task][1]))
    seed = int(_resolve(args.seed, saved, "seed", 42))
    split_seed = int(
        args.split_seed
        if args.split_seed is not None
        else (seed if saved.get("split_seed") is None else saved["split_seed"])
    )
    seed_everything(seed)

    model = ADMETFineTuner(
        hidden_dim=int(_resolve(args.hidden_dim, saved, "hidden_dim", 512)),
        num_layers=int(_resolve(args.num_layers, saved, "num_layers", 6)),
        heads=int(_resolve(args.heads, saved, "heads", 8)),
        rbf_kernels=int(_resolve(args.rbf_kernels, saved, "rbf_kernels", 96)),
        cutoff=float(_resolve(args.cutoff, saved, "cutoff", 6.0)),
        max_num_neighbors=int(_resolve(args.max_num_neighbors, saved, "max_num_neighbors", 32)),
        dropout=float(_resolve(args.dropout, saved, "dropout", 0.2)),
        set2set_steps=int(_resolve(args.set2set_steps, saved, "set2set_steps", 3)),
        pooling=str(_resolve(args.pooling, saved, "pooling", "set2set")),
        coord_update_layers=int(_resolve(args.coord_update_layers, saved, "coord_update_layers", -1)),
        use_gradient_checkpointing=False,
    ).to(device)
    model.load_state_dict(payload["model_state_dict"], strict=True)

    records = load_manifest_records(args.task, args.data_3d_root)
    val_fraction = float(_resolve(args.val_fraction, saved, "val_fraction", 0.1))
    train_records, val_records, test_records = scaffold_train_val_test_split(
        records, val_fraction=val_fraction, seed=split_seed, cv_fold=saved.get("cv_fold")
    )
    evaluation_records = val_records if args.split == "val" else test_records
    model.sigmoid_output = saved.get("regression_head") == "sigmoid"
    if args.conformer_mode is None:
        args.conformer_mode = saved.get(f"{args.split}_conformer_mode", "mean" if args.split == "test" else "first")
    average = args.classification_average or saved.get("classification_average", "probability")
    ensemble = args.conformer_mode == "mean"
    evaluation_set = ADMET3DDataset(
        evaluation_records,
        random_conformer=False,
        all_conformers=ensemble,
        seed=seed,
    )
    loader_args = Namespace(seed=seed, num_workers=args.num_workers, device=args.device)
    evaluation_loader = make_loader(evaluation_set, args.batch_size, False, loader_args)

    target_mean = float(payload.get("target_mean", 0.0))
    target_std = float(payload.get("target_std", 1.0))
    classification_threshold = float(
        args.classification_threshold
        if args.classification_threshold is not None
        else payload.get("classification_threshold", saved.get("classification_threshold", 0.5))
    )
    prediction_min = _resolve(args.prediction_min, saved, "prediction_min", None)
    prediction_max = _resolve(args.prediction_max, saved, "prediction_max", None)
    prediction_min = None if prediction_min is None else float(prediction_min)
    prediction_max = None if prediction_max is None else float(prediction_max)
    if task_type == "classification":
        positives = sum(record.value >= 0.5 for record in train_records)
        negatives = len(train_records) - positives
        if str(saved.get("classification_weighting", "balanced")) == "balanced":
            pos_weight = torch.tensor([negatives / max(1, positives)], dtype=torch.float32, device=device)
            criterion: nn.Module = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        else:
            criterion = nn.BCEWithLogitsLoss()
    else:
        regression_loss = str(saved.get("regression_loss", "mse"))
        criterion = (
            nn.HuberLoss(delta=float(saved.get("huber_delta", 1.0)))
            if regression_loss == "huber"
            else nn.MSELoss()
        )

    metrics, target, prediction, mol_ids = evaluate(
        model,
        evaluation_loader,
        criterion,
        device,
        task_type,
        target_mean=target_mean,
        target_std=target_std,
        description=f"{args.task} {args.split}",
        show_progress=not args.no_tqdm,
        aggregate_conformers=ensemble,
        classification_average=average,
        classification_threshold=classification_threshold,
        prediction_min=prediction_min,
        prediction_max=prediction_max,
    )
    output = args.output or checkpoint.parent / f"{args.split}_predictions_standalone.csv"
    save_predictions(
        output, mol_ids, target, prediction, task_type,
        classification_threshold=classification_threshold,
    )
    summary = {
        "task": args.task,
        "task_type": task_type,
        "checkpoint": str(checkpoint),
        "split": args.split,
        "split_size": len(evaluation_records),
        "test_size": len(test_records) if args.split == "test" else None,
        "val_fraction": val_fraction,
        "split_seed": split_seed,
        "train_seed": seed,
        "conformer_mode": args.conformer_mode,
        "classification_average": average if task_type == "classification" else None,
        "conformer_graphs": len(evaluation_set),
        "batch_size": args.batch_size,
        "classification_threshold": classification_threshold if task_type == "classification" else None,
        "prediction_min": prediction_min if task_type == "regression" else None,
        "prediction_max": prediction_max if task_type == "regression" else None,
        "metrics": metrics,
        "predictions": str(output),
    }
    summary_path = output.with_suffix(".json")
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
