from __future__ import annotations

import math

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    r2_score,
    roc_auc_score,
)
from scipy.stats import pearsonr, spearmanr


def classification_metrics(
    target: np.ndarray,
    logits: np.ndarray,
    threshold: float = 0.5,
) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    prob = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    has_two_classes = np.unique(target).size == 2
    return {
        "roc_auc": float(roc_auc_score(target, prob)) if has_two_classes else math.nan,
        "pr_auc": float(average_precision_score(target, prob)) if target.size else math.nan,
        "accuracy": float(accuracy_score(target, prob >= threshold)) if target.size else math.nan,
        "f1": float(f1_score(target, prob >= threshold, zero_division=0)) if target.size else math.nan,
    }


def optimal_f1_threshold(target: np.ndarray, logits: np.ndarray) -> tuple[float, float]:
    """Choose a probability threshold on validation predictions only."""
    target = np.asarray(target, dtype=np.float64)
    logits = np.asarray(logits, dtype=np.float64)
    if target.size == 0 or np.unique(target).size < 2:
        return 0.5, math.nan
    probability = 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))
    precision, recall, thresholds = precision_recall_curve(target, probability)
    if thresholds.size == 0:
        return 0.5, float(f1_score(target, probability >= 0.5, zero_division=0))
    denominator = precision[:-1] + recall[:-1]
    scores = np.divide(
        2.0 * precision[:-1] * recall[:-1],
        denominator,
        out=np.zeros_like(denominator),
        where=denominator > 0,
    )
    index = int(np.nanargmax(scores))
    return float(thresholds[index]), float(scores[index])


def regression_metrics(target: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    target = np.asarray(target, dtype=np.float64)
    prediction = np.asarray(prediction, dtype=np.float64)
    if not target.size:
        return {name: math.nan for name in ("rmse", "mae", "r2", "pearson", "spearman")}
    pearson = pearsonr(target, prediction).statistic if target.size > 1 else math.nan
    spearman = spearmanr(target, prediction).statistic if target.size > 1 else math.nan
    return {
        "rmse": float(mean_squared_error(target, prediction) ** 0.5),
        "mae": float(mean_absolute_error(target, prediction)),
        "r2": float(r2_score(target, prediction)) if target.size > 1 else math.nan,
        "pearson": float(pearson),
        "spearman": float(spearman),
    }
