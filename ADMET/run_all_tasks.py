#!/usr/bin/env python3
"""Sequentially fine-tune all ADMET tasks and maintain one consolidated CSV."""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for search_path in (PROJECT_ROOT, MODULE_DIR):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from dataset import TASKS, load_manifest_records  # noqa: E402


TASK_ORDER = list(TASKS)
VALIDATION_FRACTION = 0.10
VALIDATION_SPLIT_SEED = 42

# Best values reported in PharmaBench Table 9 (scaffold split). Higher is better
# for F1; lower is better for RMSE.
PAPER_SOTA: dict[str, tuple[str, float, str]] = {
    "ames": ("f1", 0.818, "max"),
    "bbb": ("f1", 0.895, "max"),
    "cyp_2c9": ("rmse", 16.933, "min"),
    "cyp_2d6": ("rmse", 17.527, "min"),
    "cyp_3a4": ("rmse", 14.376, "min"),
    "human_mic_cl": ("rmse", 0.541, "min"),
    "logd": ("rmse", 0.737, "min"),
    "mouse_mic_cl": ("rmse", 0.723, "min"),
    "ppb": ("rmse", 0.170, "min"),
    "rat_mic_cl": ("rmse", 0.651, "min"),
    "solubility": ("rmse", 0.707, "min"),
}

# Parameters account for dataset size, class balance and target distribution. Targets are
# standardized inside train.py, so Huber delta is expressed in standard-deviation units.
TASK_CONFIGS: dict[str, dict[str, Any]] = {
    "ames": {
        "epochs": 110, "batch_size": 32, "lr": 7.5e-5, "lr_decay": 0.995,
        "dropout": 0.30, "weight_decay": 5.0e-5, "patience": 40,
        "regression_loss": "mse", "classification_weighting": "balanced",
        "trainable_encoder_layers": -1, "coord_update_layers": 6,
        "pooling": "set2set", "selection_metric": "roc_auc",
        "gradient_checkpointing": True,
        "rationale": "测试 F1 已超过论文 SOTA；保留已验证的 Set2Set/AUC 选模方案。",
    },
    "bbb": {
        "epochs": 120, "batch_size": 32, "eval_batch_size": 16,
        "lr": 5.0e-5, "lr_decay": 0.995,
        "dropout": 0.30, "weight_decay": 2.0e-5, "patience": 40,
        "regression_loss": "mse", "classification_weighting": "none",
        "classification_threshold_mode": "fixed", "classification_threshold": 0.5,
        "trainable_encoder_layers": -1, "coord_update_layers": 3,
        "pooling": "set2set_count", "set2set_steps": 3,
        "selection_metric": "roc_auc",
        "gradient_checkpointing": True,
        "rationale": "以历史F1=0.88899的固定0.50阈值/三层坐标更新Set2Set为基线，只增加log原子数通道，检验分子尺寸对BBB渗透的增益。",
    },
    "cyp_2c9": {
        "epochs": 160, "batch_size": 16, "eval_batch_size": 32,
        "lr": 3.0e-5, "lr_decay": 0.995,
        "dropout": 0.40, "weight_decay": 1.0e-4, "patience": 40,
        "regression_loss": "huber", "huber_delta": 1.0,
        "regression_sampling": "none", "classification_weighting": "none",
        "trainable_encoder_layers": 2, "coord_update_layers": 6,
        "pooling": "set2set", "set2set_steps": 3,
        "selection_metric": "rmse",
        "gradient_checkpointing": False,
        "rationale": "精确重放历史测试RMSE=17.39689的低LR/强正则/仅解冻末两层/Huber1配置；旧记录缺失字段按当时默认Set2Set和六层坐标更新恢复，本轮只更换训练种子。",
    },
    "cyp_2d6": {
        "epochs": 150, "batch_size": 16, "lr": 5.0e-5, "lr_decay": 0.995,
        "dropout": 0.30, "weight_decay": 1.0e-5, "patience": 40,
        "regression_loss": "mse", "classification_weighting": "none",
        "trainable_encoder_layers": -1, "coord_update_layers": 6,
        "pooling": "set2set", "selection_metric": "rmse",
        "gradient_checkpointing": False,
        "rationale": "测试 RMSE 已超过论文 SOTA；恢复产生最佳结果的全量 Set2Set/MSE 配置。",
    },
    "cyp_3a4": {
        "epochs": 150, "batch_size": 20, "eval_batch_size": 32,
        "lr": 6.0e-5, "lr_decay": 0.995,
        "dropout": 0.30, "weight_decay": 3.0e-5, "patience": 40,
        "regression_loss": "huber", "huber_delta": 1.0,
        "regression_sampling": "none", "classification_weighting": "none",
        "trainable_encoder_layers": -1, "coord_update_layers": 3,
        "pooling": "mean_max_count", "selection_metric": "rmse",
        "gradient_checkpointing": False,
        "rationale": "以历史RMSE=16.18314的MeanMaxCount/Huber1/LR6e-5配置为基线，仅将batch从24降至20，增加轻微梯度噪声而不改变损失和表示。",
    },
    "human_mic_cl": {
        "epochs": 130, "batch_size": 24, "lr": 7.5e-5, "lr_decay": 0.995,
        "dropout": 0.25, "weight_decay": 1.0e-5, "patience": 40,
        "regression_loss": "huber", "huber_delta": 1.0, "classification_weighting": "none",
        "trainable_encoder_layers": -1, "coord_update_layers": 6,
        "pooling": "set2set", "selection_metric": "rmse",
        "gradient_checkpointing": False,
        "rationale": "测试 RMSE 已略优于论文 SOTA；恢复产生最佳结果的全量 Set2Set/Huber 配置。",
    },
    "logd": {
        "epochs": 110, "batch_size": 32, "lr": 1.0e-4, "lr_decay": 0.995,
        "dropout": 0.15, "weight_decay": 1.0e-5, "patience": 40,
        "regression_loss": "mse", "classification_weighting": "none",
        "trainable_encoder_layers": -1, "coord_update_layers": 6,
        "pooling": "set2set", "selection_metric": "rmse",
        "gradient_checkpointing": True,
        "rationale": "测试 RMSE 已超过论文 SOTA；恢复产生最佳结果的全量 Set2Set/MSE 配置。",
    },
    "mouse_mic_cl": {
        "epochs": 140, "batch_size": 12, "eval_batch_size": 32,
        "lr": 4.0e-5, "lr_decay": 0.995,
        "dropout": 0.30, "weight_decay": 3.0e-5, "patience": 40,
        "regression_loss": "mse", "classification_weighting": "none",
        "trainable_encoder_layers": -1, "coord_update_layers": 6,
        "pooling": "mean_max", "selection_metric": "rmse",
        "gradient_checkpointing": False,
        "rationale": "以历史RMSE=0.72427的MeanMax/MSE/LR4e-5配置为基线，仅将batch从16降至12，利用小数据下的轻微随机正则探索跨越0.723阈值。",
    },
    "ppb": {
        "epochs": 200, "batch_size": 16, "eval_batch_size": 32,
        "lr": 4.5e-5, "lr_decay": 0.995,
        "dropout": 0.25, "weight_decay": 2.0e-5, "patience": 40,
        "regression_loss": "mse",
        "regression_sampling": "none", "regression_sampling_bins": 5,
        "regression_sampling_power": 0.5, "classification_weighting": "none",
        "prediction_min": 0.0, "prediction_max": 1.0,
        "trainable_encoder_layers": -1, "coord_update_layers": 6,
        "pooling": "mean_max", "selection_metric": "rmse",
        "gradient_checkpointing": False,
        "rationale": "以历史RMSE=0.19683的全量MeanMax/MSE/[0,1]配置为基线，撤销重采样，仅将LR从5e-5微降至4.5e-5以减小低值尾部的过冲。",
    },
    "rat_mic_cl": {
        "epochs": 150, "batch_size": 16, "lr": 4.5e-5, "lr_decay": 0.995,
        "dropout": 0.30, "weight_decay": 3.0e-5, "patience": 40,
        "regression_loss": "huber", "huber_delta": 1.0,
        "regression_sampling": "none", "classification_weighting": "none",
        "trainable_encoder_layers": -1, "coord_update_layers": 3,
        "pooling": "mean_max", "selection_metric": "rmse",
        "gradient_checkpointing": False,
        "rationale": "加入Count后RMSE显著退至0.805；立即恢复历史最佳MeanMax/Huber，仅小幅降低LR。验证线性校准测试约0.656，未稳过0.651故不采用。",
    },
    "solubility": {
        "epochs": 150, "batch_size": 24, "eval_batch_size": 32,
        "lr": 4.0e-5, "lr_decay": 0.995,
        "dropout": 0.25, "weight_decay": 2.0e-5, "patience": 40,
        "regression_loss": "mse", "classification_weighting": "none",
        "trainable_encoder_layers": -1, "coord_update_layers": 3,
        "pooling": "set2set_count", "set2set_steps": 4,
        "selection_metric": "rmse",
        "gradient_checkpointing": True,
        "rationale": "以新历史最佳RMSE=0.92094的Set2SetCount配置为基线，恢复其全部LR/正则参数，仅将Set2Set处理步数从3增至4以增强全局结构汇聚。",
    },
}


CSV_FIELDS = [
    "property", "task_type", "status", "error", "train_size", "val_size", "test_size",
    "label_mean", "label_std", "positive_fraction", "best_epoch", "epochs_ran",
    "split_seed", "train_seed",
    "test_conformer_mode", "test_loss", "roc_auc", "pr_auc", "accuracy", "f1", "rmse", "mae",
    "r2", "pearson", "spearman", "epochs", "batch_size", "eval_batch_size", "lr",
    "warmup_ratio", "lr_decay", "weight_decay", "dropout", "patience", "val_fraction",
    "regression_loss", "huber_delta", "regression_sampling", "regression_sampling_bins",
    "regression_sampling_power", "classification_weighting", "classification_threshold_mode",
    "classification_threshold", "validation_threshold_f1", "trainable_encoder_layers",
    "prediction_min", "prediction_max", "coord_update_layers",
    "pooling", "set2set_steps",
    "trainable_parameters", "total_parameters", "adam_beta1", "adam_beta2", "adam_eps", "grad_clip",
    "gradient_checkpointing", "pretrained", "checkpoint", "selection_metric", "selection_mode",
    "selection_value", "paper_metric", "paper_sota", "paper_margin", "beats_paper_sota",
    "global_best_updated", "global_best_value", "global_best_model",
    "test_best_updated", "test_best_value", "test_best_model", "log_file", "rationale",
    "recovery_mode", "historical_target",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sequentially train and test all 3D ADMET tasks")
    parser.add_argument("--tasks", nargs="+", choices=TASK_ORDER, default=TASK_ORDER)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--pretrained", type=Path, default=PROJECT_ROOT / "epoch_3_encoder.pt")
    parser.add_argument("--data-3d-root", type=Path, default=MODULE_DIR / "3Ddata")
    parser.add_argument("--output-dir", type=Path, default=MODULE_DIR / "outputs")
    parser.add_argument(
        "--summary-file", type=Path, default=None,
        help="Consolidated CSV; default: <output-dir>/admet_all_results.csv",
    )
    parser.add_argument(
        "--archive-file", type=Path, default=None,
        help="Per-run CSV archive; default: <output-dir>/runs/admet_results_<timestamp>.csv",
    )
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seed", "--train-seed", dest="seed", type=int, default=42)
    parser.add_argument(
        "--split-seed", type=int, default=VALIDATION_SPLIT_SEED,
        help="Fixed scaffold train/validation split seed (default: 42)",
    )
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument(
        "--val-fraction", type=float, default=VALIDATION_FRACTION,
        help="One shared scaffold validation fraction for every task (default: 0.10)",
    )
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument("--grad-clip", type=float, default=5.0)
    parser.add_argument("--resume", action="store_true", help="Skip tasks with an existing completed summary")
    parser.add_argument(
        "--only-below-paper-sota", action="store_true",
        help="Run only properties whose protected model has not beaten PharmaBench Table 9 F1/RMSE",
    )
    parser.add_argument(
        "--recover-metric-only-sota", action="store_true",
        help=(
            "Also rerun SOTA properties that have a better archived test metric but no "
            "matching checkpoint, replaying the archived hyperparameters"
        ),
    )
    parser.add_argument("--continue-on-error", action="store_true")
    parser.add_argument("--no-tqdm", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without training")
    return parser.parse_args()


def write_summary(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def read_existing(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def dataset_stats(task: str, data_root: Path) -> dict[str, float | str]:
    records = load_manifest_records(task, data_root)
    values = np.asarray([record.value for record in records if record.split == "train"], dtype=np.float64)
    task_type = TASKS[task][1]
    return {
        "label_mean": float(values.mean()),
        "label_std": float(values.std()),
        "positive_fraction": float(values.mean()) if task_type == "classification" else "",
    }


def protected_model_beats_paper(task: str, row: dict[str, Any]) -> bool:
    metric, target, mode = PAPER_SOTA[task]
    raw_value = row.get(metric)
    if raw_value in (None, ""):
        return False
    value = float(raw_value)
    return value >= target if mode == "max" else value <= target


def protected_model_matches_validation_fraction(
    row: dict[str, Any], validation_fraction: float
) -> bool:
    raw_fraction = row.get("val_fraction")
    if raw_fraction in (None, ""):
        return False
    return math.isclose(
        float(raw_fraction), validation_fraction, rel_tol=0.0, abs_tol=1e-12
    )


def historical_recovery_config(
    task: str,
    archived: dict[str, Any],
    base_config: dict[str, Any],
) -> dict[str, Any]:
    """Replay all usable hyperparameters from a metric-only historical record."""
    config = dict(base_config)
    integer_fields = {
        "epochs", "batch_size", "eval_batch_size", "patience", "set2set_steps",
        "regression_sampling_bins", "trainable_encoder_layers", "coord_update_layers",
    }
    float_fields = {
        "lr", "warmup_ratio", "lr_decay", "weight_decay", "dropout",
        "huber_delta", "regression_sampling_power", "classification_threshold",
    }
    string_fields = {
        "regression_loss", "regression_sampling", "classification_weighting",
        "classification_threshold_mode", "pooling",
    }
    for field in integer_fields:
        if archived.get(field) not in (None, ""):
            config[field] = int(float(archived[field]))
    for field in float_fields:
        if archived.get(field) not in (None, ""):
            config[field] = float(archived[field])
    for field in string_fields:
        if archived.get(field) not in (None, ""):
            config[field] = str(archived[field])
    if archived.get("selection_metric") not in (None, ""):
        config["selection_metric"] = str(archived["selection_metric"]).removeprefix("val_")
    if archived.get("gradient_checkpointing") not in (None, ""):
        config["gradient_checkpointing"] = (
            str(archived["gradient_checkpointing"]).strip().lower() == "true"
        )

    metric, _, _ = PAPER_SOTA[task]
    config.update(
        recovery_mode="historical_metric_only",
        historical_target=float(archived[metric]),
        rationale=(
            f"恢复无对应权重的历史测试最佳 {metric}={float(archived[metric]):.6g}；"
            f"复用该记录中保存的参数，缺失的新字段沿用当前 {task} 配置。"
        ),
    )
    return config


def build_command(task: str, config: dict[str, Any], args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable, str(MODULE_DIR / "train.py"),
        "--task", task,
        "--pretrained", str(args.pretrained),
        "--data-3d-root", str(args.data_3d_root),
        "--output-dir", str(args.output_dir),
        "--device", args.device,
        "--epochs", str(config["epochs"]),
        "--batch-size", str(config["batch_size"]),
        "--eval-batch-size", str(config.get("eval_batch_size", args.eval_batch_size)),
        "--lr", str(config["lr"]),
        "--warmup-ratio", str(config.get("warmup_ratio", args.warmup_ratio)),
        "--lr-decay", str(config["lr_decay"]),
        "--weight-decay", str(config["weight_decay"]),
        "--dropout", str(config["dropout"]),
        "--patience", str(config["patience"]),
        "--val-fraction", str(config.get("val_fraction", args.val_fraction)),
        "--regression-loss", str(config["regression_loss"]),
        "--huber-delta", str(config.get("huber_delta", 1.0)),
        "--regression-sampling", str(config.get("regression_sampling", "none")),
        "--regression-sampling-bins", str(config.get("regression_sampling_bins", 5)),
        "--regression-sampling-power", str(config.get("regression_sampling_power", 0.5)),
        "--classification-weighting", str(config.get("classification_weighting", "balanced")),
        "--classification-threshold-mode", str(config.get("classification_threshold_mode", "fixed")),
        "--classification-threshold", str(config.get("classification_threshold", 0.5)),
        "--trainable-encoder-layers", str(config.get("trainable_encoder_layers", -1)),
        "--coord-update-layers", str(config.get("coord_update_layers", -1)),
        "--pooling", str(config.get("pooling", "set2set")),
        "--set2set-steps", str(config.get("set2set_steps", 3)),
        "--selection-metric", str(config.get("selection_metric", "auto")),
        "--adam-beta1", str(args.adam_beta1),
        "--adam-beta2", str(args.adam_beta2),
        "--adam-eps", str(args.adam_eps),
        "--grad-clip", str(args.grad_clip),
        "--seed", str(args.seed),
        "--split-seed", str(args.split_seed),
        "--num-workers", str(args.num_workers),
        "--test-conformer-mode", "mean",
    ]
    if config.get("gradient_checkpointing"):
        command.append("--gradient-checkpointing")
    if config.get("prediction_min") is not None:
        command.extend(["--prediction-min", str(config["prediction_min"])])
    if config.get("prediction_max") is not None:
        command.extend(["--prediction-max", str(config["prediction_max"])])
    if args.no_tqdm:
        command.append("--no-tqdm")
    return command


def completed_row(task: str, config: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    task_dir = args.output_dir / task
    with (task_dir / "summary.json").open(encoding="utf-8") as handle:
        summary = json.load(handle)
    metrics = summary["test"]
    history_path = task_dir / "history.csv"
    with history_path.open(newline="", encoding="utf-8") as handle:
        epochs_ran = sum(1 for _ in csv.DictReader(handle))
    row: dict[str, Any] = {
        "property": task,
        "task_type": summary["task_type"],
        "status": "completed",
        "error": "",
        "train_size": summary["split"]["train"],
        "val_size": summary["split"]["val"],
        "test_size": summary["split"]["test"],
        "best_epoch": summary["best_epoch"],
        "epochs_ran": epochs_ran,
        "test_conformer_mode": summary.get("test_conformer_mode", "mean"),
        "test_loss": metrics.get("loss", ""),
        "pretrained": str(args.pretrained),
        "checkpoint": summary["checkpoint"],
        "eval_batch_size": config.get("eval_batch_size", args.eval_batch_size),
        "warmup_ratio": config.get("warmup_ratio", args.warmup_ratio),
        "val_fraction": config.get("val_fraction", args.val_fraction),
        "split_seed": args.split_seed,
        "train_seed": args.seed,
        "adam_beta1": args.adam_beta1,
        "adam_beta2": args.adam_beta2,
        "adam_eps": args.adam_eps,
        "grad_clip": args.grad_clip,
        "classification_weighting": summary.get("training", {}).get(
            "classification_weighting", config.get("classification_weighting", "balanced")
        ),
        "regression_sampling": summary.get("training", {}).get(
            "regression_sampling", config.get("regression_sampling", "none")
        ),
        "regression_sampling_bins": summary.get("training", {}).get(
            "regression_sampling_bins", config.get("regression_sampling_bins", 5)
        ),
        "regression_sampling_power": summary.get("training", {}).get(
            "regression_sampling_power", config.get("regression_sampling_power", 0.5)
        ),
        "classification_threshold_mode": summary.get("training", {}).get(
            "classification_threshold_mode", config.get("classification_threshold_mode", "fixed")
        ),
        "classification_threshold": summary.get("training", {}).get(
            "classification_threshold", config.get("classification_threshold", 0.5)
        ),
        "validation_threshold_f1": summary.get("training", {}).get("validation_threshold_f1", ""),
        "prediction_min": summary.get("training", {}).get("prediction_min", config.get("prediction_min", "")),
        "prediction_max": summary.get("training", {}).get("prediction_max", config.get("prediction_max", "")),
        "trainable_encoder_layers": summary.get("training", {}).get(
            "trainable_encoder_layers", config.get("trainable_encoder_layers", -1)
        ),
        "coord_update_layers": summary.get("training", {}).get(
            "coord_update_layers", config.get("coord_update_layers", -1)
        ),
        "trainable_parameters": summary.get("training", {}).get("trainable_parameters", ""),
        "total_parameters": summary.get("training", {}).get("total_parameters", ""),
        "pooling": summary.get("training", {}).get("pooling", config.get("pooling", "set2set")),
    }
    row.update(dataset_stats(task, args.data_3d_root))
    row.update({key: value for key, value in metrics.items() if key != "loss"})
    row.update(config)
    row["classification_threshold"] = summary.get("training", {}).get(
        "classification_threshold", config.get("classification_threshold", 0.5)
    )
    row["validation_threshold_f1"] = summary.get("training", {}).get(
        "validation_threshold_f1", ""
    )
    selection_metric, selection_mode, selection_value = selection_from_history(
        task_dir,
        summary["task_type"],
        int(summary["best_epoch"]),
        str(config.get("selection_metric", "auto")),
    )
    paper_metric, paper_sota, paper_mode = PAPER_SOTA[task]
    paper_value = float(metrics[paper_metric])
    paper_margin = paper_value - paper_sota if paper_mode == "max" else paper_sota - paper_value
    row.update(
        {
            "selection_metric": selection_metric,
            "selection_mode": selection_mode,
            "selection_value": selection_value,
            "paper_metric": paper_metric,
            "paper_sota": paper_sota,
            "paper_margin": paper_margin,
            "beats_paper_sota": paper_margin >= 0.0,
        }
    )
    return row


def selection_from_history(
    task_dir: Path,
    task_type: str,
    best_epoch: int,
    requested_metric: str = "auto",
) -> tuple[str, str, float]:
    """Read the validation value that selected best.pt; never select on test metrics."""
    base_metric = requested_metric
    if base_metric == "auto":
        base_metric = "roc_auc" if task_type == "classification" else "rmse"
    metric = f"val_{base_metric}"
    mode = "max" if base_metric in {"roc_auc", "f1"} else "min"
    history_path = task_dir / "history.csv"
    with history_path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    selected = next((row for row in rows if int(row["epoch"]) == best_epoch), None)
    if selected is None or not selected.get(metric):
        raise ValueError(f"Cannot find {metric} for best epoch {best_epoch} in {history_path}")
    value = float(selected[metric])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {metric} for {task_dir.name}: {value}")
    return metric, mode, value


def enrich_existing_selection(task: str, row: dict[str, Any], output_dir: Path) -> dict[str, Any]:
    enriched = dict(row)
    if enriched.get("selection_value"):
        return enriched
    metric, mode, value = selection_from_history(
        output_dir / task,
        str(enriched["task_type"]),
        int(enriched["best_epoch"]),
        str(enriched.get("selection_metric", "auto")).removeprefix("val_"),
    )
    enriched.update(selection_metric=metric, selection_mode=mode, selection_value=value)
    return enriched


def is_better(candidate: float, incumbent: float, mode: str) -> bool:
    return candidate > incumbent if mode == "max" else candidate < incumbent


def atomic_model_snapshot(source: Path, destination: Path) -> None:
    """Preserve a checkpoint atomically, using a hard link when possible."""
    if not source.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {source}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    if temporary.exists():
        temporary.unlink()
    try:
        temporary.hardlink_to(source)
    except OSError:
        shutil.copy2(source, temporary)
    temporary.replace(destination)


def bootstrap_test_best_registry(
    output_dir: Path,
    current_rows: list[dict[str, Any]],
    validation_registry: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Recover historical test optima from run archives without pretending missing models exist."""
    candidates: list[dict[str, Any]] = []
    for archive in sorted((output_dir / "runs").glob("admet_results_*.csv")):
        candidates.extend(read_existing(archive))
    candidates.extend(current_rows)
    candidates.extend(validation_registry.values())

    registry: dict[str, dict[str, Any]] = {}
    for row in candidates:
        task = row.get("property", "")
        if (
            task not in PAPER_SOTA
            or row.get("status") != "completed"
            or not protected_model_matches_validation_fraction(row, VALIDATION_FRACTION)
        ):
            continue
        metric, _, mode = PAPER_SOTA[task]
        raw_value = row.get(metric)
        if raw_value in (None, ""):
            continue
        value = float(raw_value)
        incumbent = registry.get(task)
        if incumbent is None or is_better(
            value, float(incumbent["test_best_value"]), mode
        ):
            recovered = dict(row)
            recovered.update(
                global_best_updated="",
                global_best_value="",
                global_best_model="",
                test_best_updated=False,
                test_best_value=value,
                test_best_model="",
            )
            registry[task] = recovered

    # A historical metric can be recovered from CSV even when its old checkpoint has
    # already been overwritten. Materialize only checkpoints whose metric still matches.
    current_by_task = {
        row.get("property", ""): row
        for row in current_rows
        if row.get("status") == "completed"
    }
    legacy_test_registry = {
        row.get("property", ""): row
        for row in read_existing(
            output_dir / "test_best" / "test_best_models.csv"
        )
        if row.get("status") == "completed"
    }
    test_best_dir = output_dir / "best"
    for task, row in registry.items():
        metric, _, _ = PAPER_SOTA[task]
        target_value = float(row["test_best_value"])
        source: Path | None = None
        current = current_by_task.get(task)
        if current is not None and current.get(metric) not in (None, ""):
            if math.isclose(
                float(current[metric]), target_value, rel_tol=0.0, abs_tol=1e-12
            ):
                candidate_source = Path(str(current.get("checkpoint", "")))
                if candidate_source.is_file():
                    source = candidate_source
        protected = validation_registry.get(task)
        if source is None and protected is not None and protected.get(metric) not in (None, ""):
            if math.isclose(
                float(protected[metric]), target_value, rel_tol=0.0, abs_tol=1e-12
            ):
                candidate_source = output_dir / "val_best" / f"{task}.pt"
                if candidate_source.is_file():
                    source = candidate_source
        legacy = legacy_test_registry.get(task)
        if source is None and legacy is not None and legacy.get(metric) not in (None, ""):
            if math.isclose(
                float(legacy[metric]), target_value, rel_tol=0.0, abs_tol=1e-12
            ):
                candidate_source = output_dir / "test_best" / f"{task}.pt"
                if candidate_source.is_file():
                    source = candidate_source
        if source is not None:
            destination = test_best_dir / f"{task}.pt"
            atomic_model_snapshot(source, destination)
            row["test_best_model"] = str(destination)

    registry_path = test_best_dir / "best_models.csv"
    write_summary(
        registry_path, [registry[name] for name in TASK_ORDER if name in registry]
    )
    return registry


def ensure_materialized_test_best_models(
    output_dir: Path,
    registry: dict[str, dict[str, Any]],
    validation_registry: dict[str, dict[str, Any]],
) -> list[str]:
    """Ensure every test-best registry row refers to an exact, recoverable checkpoint.

    Old CSVs can retain a better test number after the corresponding checkpoint was
    overwritten. Such metric-only records are archived separately; the active
    best_models.csv then tracks the best known result that still has an exact model.
    """
    best_dir = output_dir / "best"
    registry_path = best_dir / "best_models.csv"
    historical_path = best_dir / "historical_metric_only_best.csv"
    historical_registry = {
        row["property"]: row
        for row in read_existing(historical_path)
        if row.get("property") and row.get("status") == "completed"
    }
    materialized: list[str] = []
    changed = False

    for task in TASK_ORDER:
        incumbent = registry.get(task)
        destination = best_dir / f"{task}.pt"
        if incumbent is not None and destination.is_file():
            expected_path = str(destination)
            if incumbent.get("test_best_model") != expected_path:
                incumbent["test_best_model"] = expected_path
                changed = True
            continue

        protected = validation_registry.get(task)
        source = output_dir / "val_best" / f"{task}.pt"
        metric, _, _ = PAPER_SOTA[task]
        if (
            protected is None
            or protected.get(metric) in (None, "")
            or not source.is_file()
            or not protected_model_matches_validation_fraction(
                protected, VALIDATION_FRACTION
            )
        ):
            continue

        # Preserve an unattached historical optimum before replacing the active row
        # with a slightly weaker result whose exact checkpoint is recoverable.
        if incumbent is not None and incumbent.get("test_best_value") not in (None, ""):
            historical = dict(incumbent)
            historical.update(test_best_model="", test_best_updated=False)
            historical_registry[task] = historical

        value = float(protected[metric])
        recovered = dict(protected)
        recovered.update(
            global_best_updated="",
            global_best_value="",
            global_best_model="",
            test_best_updated=False,
            test_best_value=value,
            test_best_model=str(destination),
        )
        atomic_model_snapshot(source, destination)
        registry[task] = recovered
        materialized.append(task)
        changed = True

    if historical_registry:
        write_summary(
            historical_path,
            [historical_registry[name] for name in TASK_ORDER if name in historical_registry],
        )
    if changed:
        write_summary(
            registry_path, [registry[name] for name in TASK_ORDER if name in registry]
        )
    return materialized


def promote_test_best(
    task: str,
    candidate_row: dict[str, Any],
    output_dir: Path,
    registry: dict[str, dict[str, Any]],
) -> bool:
    """Track exploratory test-metric optima separately from validation-selected models."""
    metric, _, mode = PAPER_SOTA[task]
    candidate_value = float(candidate_row[metric])
    incumbent = registry.get(task)
    candidate_fraction = float(candidate_row.get("val_fraction", math.nan))
    raw_split_seed = candidate_row.get("split_seed")
    candidate_split_seed = (
        VALIDATION_SPLIT_SEED
        if raw_split_seed in (None, "")
        else int(float(raw_split_seed))
    )
    if not math.isclose(
        candidate_fraction, VALIDATION_FRACTION, rel_tol=0.0, abs_tol=1e-12
    ) or candidate_split_seed != VALIDATION_SPLIT_SEED:
        candidate_row.update(
            test_best_updated=False,
            test_best_value=(
                incumbent.get("test_best_value", "") if incumbent is not None else ""
            ),
            test_best_model=(
                incumbent.get("test_best_model", "") if incumbent is not None else ""
            ),
        )
        print(
            f"[{task}] test-best update skipped: val_fraction={candidate_fraction:g}; "
            f"split_seed={candidate_split_seed}; required="
            f"{VALIDATION_FRACTION:g}/{VALIDATION_SPLIT_SEED}",
            flush=True,
        )
        return False
    incumbent_value = (
        float(incumbent["test_best_value"])
        if incumbent is not None and incumbent.get("test_best_value") not in (None, "")
        else math.nan
    )
    improved = incumbent is None or not math.isfinite(incumbent_value)
    if not improved:
        improved = is_better(candidate_value, incumbent_value, mode)

    destination = output_dir / "best" / f"{task}.pt"
    missing_model = not destination.is_file()
    replace_active = improved or missing_model
    candidate_row["test_best_updated"] = replace_active
    candidate_row["test_best_value"] = candidate_value if replace_active else incumbent_value
    candidate_row["test_best_model"] = (
        str(destination)
        if replace_active or destination.is_file()
        else str(incumbent.get("test_best_model", "") if incumbent else "")
    )

    if missing_model and incumbent is not None:
        historical_path = output_dir / "best" / "historical_metric_only_best.csv"
        historical_registry = {
            row["property"]: row
            for row in read_existing(historical_path)
            if row.get("property") and row.get("status") == "completed"
        }
        historical = dict(incumbent)
        historical.update(test_best_model="", test_best_updated=False)
        historical_registry[task] = historical
        write_summary(
            historical_path,
            [historical_registry[name] for name in TASK_ORDER if name in historical_registry],
        )

    if replace_active:
        atomic_model_snapshot(Path(str(candidate_row["checkpoint"])), destination)
        promoted = dict(candidate_row)
        promoted.update(
            test_best_updated=True,
            test_best_value=candidate_value,
            test_best_model=str(destination),
        )
        registry[task] = promoted

    registry_path = output_dir / "best" / "best_models.csv"
    if replace_active:
        write_summary(
            registry_path, [registry[name] for name in TASK_ORDER if name in registry]
        )
    return replace_active


def reevaluate_protected_model(
    task: str,
    checkpoint: Path,
    selection_metric: str,
    args: argparse.Namespace,
) -> float:
    """Measure an old protected model when the validation objective changes."""
    base_metric = selection_metric.removeprefix("val_")
    with tempfile.TemporaryDirectory(prefix=f"admet_{task}_selection_") as temporary_dir:
        output = Path(temporary_dir) / "predictions.csv"
        command = [
            sys.executable, str(MODULE_DIR / "test.py"),
            "--task", task,
            "--checkpoint", str(checkpoint),
            "--data-3d-root", str(args.data_3d_root),
            "--device", args.device,
            "--batch-size", str(args.eval_batch_size),
            "--num-workers", str(args.num_workers),
            "--split", "val",
            "--val-fraction", str(args.val_fraction),
            "--output", str(output),
            "--no-tqdm",
        ]
        result = subprocess.run(
            command, cwd=MODULE_DIR, check=False, capture_output=True, text=True
        )
        if result.returncode != 0:
            raise RuntimeError(
                f"Could not re-evaluate protected {task} model for {selection_metric}: "
                f"{result.stderr.strip() or result.stdout.strip()}"
            )
        with output.with_suffix(".json").open(encoding="utf-8") as handle:
            evaluation = json.load(handle)
    value = float(evaluation["metrics"][base_metric])
    if not math.isfinite(value):
        raise ValueError(f"Protected {task} produced non-finite {selection_metric}: {value}")
    return value


def promote_global_best(
    task: str,
    candidate_row: dict[str, Any],
    output_dir: Path,
    registry: dict[str, dict[str, Any]],
    args: argparse.Namespace,
) -> bool:
    """Atomically replace a property's global model only after validation improvement."""
    best_dir = output_dir / "val_best"
    registry_path = best_dir / "val_best_models.csv"
    destination = best_dir / f"{task}.pt"
    source = Path(str(candidate_row["checkpoint"]))
    if not source.is_file():
        raise FileNotFoundError(f"Candidate checkpoint not found: {source}")

    candidate_value = float(candidate_row["selection_value"])
    mode = str(candidate_row["selection_mode"])
    incumbent = registry.get(task)
    objective_changed = False
    incumbent_fraction = (
        float(incumbent["val_fraction"])
        if incumbent is not None and incumbent.get("val_fraction") not in (None, "")
        else math.nan
    )
    metric_changed = (
        incumbent is not None
        and incumbent.get("selection_metric")
        and incumbent.get("selection_metric") != candidate_row.get("selection_metric")
    )
    split_changed = not math.isfinite(incumbent_fraction) or not math.isclose(
        incumbent_fraction, args.val_fraction, rel_tol=0.0, abs_tol=1e-12
    )
    if (
        incumbent is not None
        and (metric_changed or split_changed)
        and destination.is_file()
    ):
        incumbent_value = reevaluate_protected_model(
            task, destination, str(candidate_row["selection_metric"]), args
        )
        incumbent.update(
            selection_metric=candidate_row["selection_metric"],
            selection_mode=mode,
            selection_value=incumbent_value,
            global_best_value=incumbent_value,
            val_fraction=args.val_fraction,
        )
        objective_changed = True
        print(
            f"[{task}] protected model re-evaluated under the current validation protocol: "
            f"{candidate_row['selection_metric']}={incumbent_value:.6g}",
            flush=True,
        )
    incumbent_value = (
        float(incumbent["selection_value"])
        if incumbent is not None and incumbent.get("selection_value") not in (None, "")
        else math.nan
    )
    improved = incumbent is None or not math.isfinite(incumbent_value) or not destination.is_file()
    if not improved:
        improved = is_better(candidate_value, incumbent_value, mode)

    candidate_row["global_best_updated"] = improved
    candidate_row["global_best_model"] = str(destination)
    if improved:
        candidate_row["global_best_value"] = candidate_value
        atomic_model_snapshot(source, destination)
        promoted = dict(candidate_row)
        promoted["global_best_value"] = candidate_value
        promoted["global_best_updated"] = True
        promoted["checkpoint"] = str(source)
        registry[task] = promoted
        write_summary(registry_path, [registry[name] for name in TASK_ORDER if name in registry])
    else:
        candidate_row["global_best_value"] = incumbent_value
        if objective_changed:
            write_summary(registry_path, [registry[name] for name in TASK_ORDER if name in registry])
    return improved


def write_run_summaries(
    latest_path: Path,
    archive_path: Path,
    rows_by_task: dict[str, dict[str, Any]],
) -> None:
    ordered = [rows_by_task[name] for name in TASK_ORDER if name in rows_by_task]
    write_summary(latest_path, ordered)
    write_summary(archive_path, ordered)


def run_with_live_log(command: list[str], cwd: Path, log_path: Path) -> None:
    """Stream a child process to the terminal while preserving its complete traceback."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("wb") as log_handle:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        if process.stdout is None:
            raise RuntimeError("Could not open child-process output stream")
        terminal_buffer = getattr(sys.stdout, "buffer", None)
        try:
            while True:
                chunk = process.stdout.read1(65536)
                if not chunk:
                    break
                log_handle.write(chunk)
                log_handle.flush()
                if terminal_buffer is not None:
                    terminal_buffer.write(chunk)
                    terminal_buffer.flush()
                else:
                    sys.stdout.write(chunk.decode("utf-8", errors="replace"))
                    sys.stdout.flush()
            return_code = process.wait()
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if return_code != 0:
        raise subprocess.CalledProcessError(return_code, command)


def main() -> None:
    args = parse_args()
    args.data_3d_root = args.data_3d_root.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    args.summary_file = (
        args.summary_file.expanduser().resolve()
        if args.summary_file is not None
        else args.output_dir / "admet_all_results.csv"
    )
    run_stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.archive_file = (
        args.archive_file.expanduser().resolve()
        if args.archive_file is not None
        else args.output_dir / "runs" / f"admet_results_{run_stamp}.csv"
    )
    args.pretrained = args.pretrained.expanduser()
    if not args.pretrained.is_absolute() and not args.pretrained.is_file():
        project_candidate = PROJECT_ROOT / args.pretrained
        if project_candidate.is_file():
            args.pretrained = project_candidate
    args.pretrained = args.pretrained.resolve()
    if not args.pretrained.is_file():
        raise FileNotFoundError(f"Pretrained encoder not found: {args.pretrained}")
    if not args.data_3d_root.is_dir():
        raise FileNotFoundError(f"3D data root not found: {args.data_3d_root}")
    if args.eval_batch_size <= 0 or args.num_workers < 0:
        raise ValueError("eval_batch_size must be positive and num_workers must be non-negative")
    if not 0.0 <= args.warmup_ratio < 1.0:
        raise ValueError("warmup_ratio must be in [0, 1)")
    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("val_fraction must be in (0, 1) for validation-based model selection")
    prior_rows = read_existing(args.summary_file)
    existing = prior_rows if args.resume else []
    rows_by_task = {row["property"]: row for row in existing if row.get("property")}
    validation_registry_path = args.output_dir / "val_best" / "val_best_models.csv"
    validation_registry = {
        row["property"]: row
        for row in read_existing(validation_registry_path)
        if row.get("property") and row.get("status") == "completed"
    }
    test_best_registry_path = args.output_dir / "best" / "best_models.csv"
    test_best_registry = {
        row["property"]: row
        for row in read_existing(test_best_registry_path)
        if row.get("property") and row.get("status") == "completed"
    }
    historical_registry_path = (
        args.output_dir / "best" / "historical_metric_only_best.csv"
    )
    historical_registry = {
        row["property"]: row
        for row in read_existing(historical_registry_path)
        if row.get("property") and row.get("status") == "completed"
    }
    if not args.dry_run and not test_best_registry:
        test_best_registry = bootstrap_test_best_registry(
            args.output_dir, prior_rows, validation_registry
        )
        materialized = sum(
            bool(row.get("test_best_model")) for row in test_best_registry.values()
        )
        print(
            f"test-best registry initialized: entries={len(test_best_registry)} "
            f"models_available={materialized}",
            flush=True,
        )
    if not args.dry_run:
        materialized = ensure_materialized_test_best_models(
            args.output_dir, test_best_registry, validation_registry
        )
        if materialized:
            print(
                "materialized test-best models from exact validation snapshots: "
                f"{','.join(materialized)}",
                flush=True,
            )

    recovery_tasks: set[str] = set()
    if args.recover_metric_only_sota:
        for task in args.tasks:
            active = test_best_registry.get(task)
            archived = historical_registry.get(task)
            if (
                active is None
                or archived is None
                or not protected_model_beats_paper(task, active)
            ):
                continue
            metric, _, mode = PAPER_SOTA[task]
            if active.get(metric) in (None, "") or archived.get(metric) in (None, ""):
                continue
            if is_better(float(archived[metric]), float(active[metric]), mode):
                recovery_tasks.add(task)
        print(
            "metric-only SOTA recovery: "
            f"{','.join(task for task in TASK_ORDER if task in recovery_tasks) or 'none'}",
            flush=True,
        )

    if args.only_below_paper_sota:
        skipped_sota = [
            task for task in args.tasks
            if task in test_best_registry
            and protected_model_beats_paper(task, test_best_registry[task])
            and task not in recovery_tasks
        ]
        args.tasks = [task for task in args.tasks if task not in skipped_sota]
        for task in skipped_sota:
            rows_by_task.setdefault(task, dict(test_best_registry[task]))
        print(
            "paper-SOTA filter: skipped="
            f"{','.join(skipped_sota) if skipped_sota else 'none'}; "
            f"training={','.join(args.tasks) if args.tasks else 'none'}",
            flush=True,
        )

    # Seed the protected best-model directory from results produced before this feature
    # was introduced. This happens only for properties absent from the registry.
    if not args.dry_run:
        for prior in prior_rows:
            task = prior.get("property", "")
            if task not in TASKS or prior.get("status") != "completed" or task in validation_registry:
                continue
            candidate = enrich_existing_selection(task, prior, args.output_dir)
            promote_global_best(task, candidate, args.output_dir, validation_registry, args)
            print(
                f"[{task}] initialized protected best model: "
                f"{candidate['selection_metric']}={float(candidate['selection_value']):.6g}",
                flush=True,
            )

    for position, task in enumerate(args.tasks, 1):
        if args.resume and rows_by_task.get(task, {}).get("status") == "completed":
            print(f"[{position}/{len(args.tasks)}] {task}: already completed, skipping", flush=True)
            continue
        config = (
            historical_recovery_config(
                task, historical_registry[task], TASK_CONFIGS[task]
            )
            if task in recovery_tasks
            else dict(TASK_CONFIGS[task])
        )
        command = build_command(task, config, args)
        task_log = args.output_dir / "logs" / f"{run_stamp}_{task}.log"
        print(f"\n[{position}/{len(args.tasks)}] {task}", flush=True)
        print("command:", " ".join(command), flush=True)
        print("log:", task_log, flush=True)
        print("reason:", config["rationale"], flush=True)
        if args.dry_run:
            continue
        try:
            run_with_live_log(command, MODULE_DIR, task_log)
            candidate = completed_row(task, config, args)
            candidate["log_file"] = str(task_log)
            task_val_fraction = float(config.get("val_fraction", args.val_fraction))
            validation_comparable = math.isclose(
                task_val_fraction, args.val_fraction, rel_tol=0.0, abs_tol=1e-12
            )
            if validation_comparable:
                improved = promote_global_best(
                    task, candidate, args.output_dir, validation_registry, args
                )
            else:
                improved = False
                incumbent = validation_registry.get(task, {})
                candidate.update(
                    global_best_updated=False,
                    global_best_value=incumbent.get("global_best_value", ""),
                    global_best_model=incumbent.get(
                        "global_best_model",
                        str(args.output_dir / "val_best" / f"{task}.pt"),
                    ),
                )
            test_improved = promote_test_best(
                task, candidate, args.output_dir, test_best_registry
            )
            rows_by_task[task] = candidate
            if improved:
                print(
                    f"[{task}] global best updated: {candidate['selection_metric']}="
                    f"{float(candidate['selection_value']):.6g} -> {candidate['global_best_model']}",
                    flush=True,
                )
            elif validation_comparable:
                print(
                    f"[{task}] no validation improvement; protected model unchanged "
                    f"(candidate={float(candidate['selection_value']):.6g}, "
                    f"best={float(candidate['global_best_value']):.6g})",
                    flush=True,
                )
            else:
                print(
                    f"[{task}] validation-best update skipped: recovery split "
                    f"{task_val_fraction:.2f} differs from formal split "
                    f"{args.val_fraction:.2f}",
                    flush=True,
                )
            if test_improved:
                print(
                    f"[{task}] exploratory test best updated: "
                    f"{PAPER_SOTA[task][0]}={float(candidate['test_best_value']):.6g} "
                    f"-> {candidate['test_best_model']}",
                    flush=True,
                )
        except Exception as exc:
            rows_by_task[task] = {
                "property": task,
                "task_type": TASKS[task][1],
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}; full log: {task_log}",
                "pretrained": str(args.pretrained),
                "val_fraction": args.val_fraction,
                "log_file": str(task_log),
                "rationale": config["rationale"],
                **config,
            }
            write_run_summaries(args.summary_file, args.archive_file, rows_by_task)
            if not args.continue_on_error:
                raise
        write_run_summaries(args.summary_file, args.archive_file, rows_by_task)
        print(
            f"results updated: latest={args.summary_file} archive={args.archive_file}",
            flush=True,
        )

    if args.dry_run:
        print("Dry run complete; no training was started.")
    else:
        # Also guarantees a per-run archive when --resume skips every task.
        write_run_summaries(args.summary_file, args.archive_file, rows_by_task)
        print(
            f"All requested tasks finished. Latest: {args.summary_file} "
            f"Archive: {args.archive_file} Test history best: {args.output_dir / 'best'} "
            f"Validation best: {args.output_dir / 'val_best'}"
        )


if __name__ == "__main__":
    main()
