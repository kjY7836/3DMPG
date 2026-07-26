from __future__ import annotations

import math
from typing import Dict, List

import numpy as np
import torch
from torch import Tensor


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    unique, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    del unique
    sums = np.bincount(inv, weights=ranks)
    avg = sums / counts
    return avg[inv] + 1.0


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float((a * a).sum() * (b * b).sum()))
    if denom <= 0.0:
        return float("nan")
    return float((a * b).sum() / denom)


def affinity_regression_metrics(y_true: Tensor, y_pred: Tensor) -> Dict[str, float]:
    yt = y_true.detach().float().cpu()
    yp = y_pred.detach().float().cpu()
    mask = torch.isfinite(yt) & torch.isfinite(yp)
    if int(mask.sum().item()) < 1:
        return {
            "rmse": float("nan"),
            "mae": float("nan"),
            "pearson": float("nan"),
            "spearman": float("nan"),
            "true_std": float("nan"),
            "pred_std": float("nan"),
            "pred_true_std_ratio": float("nan"),
        }
    yt = yt[mask]
    yp = yp[mask]
    diff = yp - yt
    rmse = float(torch.sqrt(torch.mean(diff * diff)).item())
    mae = float(torch.mean(torch.abs(diff)).item())
    a = yt.numpy()
    b = yp.numpy()
    pearson = _corr(a, b)
    spearman = _corr(_rankdata(a), _rankdata(b))
    true_std = float(torch.std(yt, unbiased=False).item())
    pred_std = float(torch.std(yp, unbiased=False).item())
    std_ratio = pred_std / true_std if true_std > 0.0 else float("nan")
    return {
        "rmse": rmse,
        "mae": mae,
        "pearson": pearson,
        "spearman": spearman,
        "true_std": true_std,
        "pred_std": pred_std,
        "pred_true_std_ratio": std_ratio,
    }


def pose_ranking_metrics(
    scores: Tensor,
    complex_index: Tensor,
    is_native: Tensor,
    rmsd: Tensor,
    margin: float = 0.2,
    valid_pose: Tensor | None = None,
) -> Dict[str, float]:
    scores = scores.detach().float().cpu().view(-1)
    complex_index = complex_index.detach().long().cpu().view(-1)
    is_native = is_native.detach().bool().cpu().view(-1)
    rmsd = rmsd.detach().float().cpu().view(-1)
    valid_pose = (
        valid_pose.detach().bool().cpu().view(-1)
        if valid_pose is not None
        else torch.ones_like(is_native)
    )
    pair_hits: List[float] = []
    violations: List[float] = []
    gaps: List[float] = []
    top1_hits: List[float] = []
    group_spearman: List[float] = []
    for group_id in torch.unique(complex_index).tolist():
        group = (complex_index == int(group_id)) & valid_pose
        native_mask = group & is_native
        decoy_mask = group & (~is_native)
        if int(native_mask.sum().item()) != 1 or not decoy_mask.any():
            continue
        native_score = float(scores[native_mask][0].item())
        decoy_scores = scores[decoy_mask]
        for decoy_score in decoy_scores.tolist():
            gap = native_score - float(decoy_score)
            gaps.append(gap)
            pair_hits.append(1.0 if gap > 0.0 else 0.0)
            violations.append(1.0 if gap < float(margin) else 0.0)
        group_scores = scores[group]
        group_native = is_native[group]
        top1_hits.append(1.0 if bool(group_native[int(torch.argmax(group_scores).item())]) else 0.0)
        score_arr = np.asarray(group_scores.tolist(), dtype=np.float64)
        neg_rmsd_arr = np.asarray((-rmsd[group]).tolist(), dtype=np.float64)
        rho = _corr(_rankdata(score_arr), _rankdata(neg_rmsd_arr))
        if np.isfinite(rho):
            group_spearman.append(rho)
    if not pair_hits:
        return {
            "rank_accuracy": float("nan"),
            "rank_violation_rate": float("nan"),
            "margin_accuracy": float("nan"),
            "native_top1_rate": float("nan"),
            "mean_score_gap": float("nan"),
            "score_neg_rmsd_spearman": float("nan"),
            "rankable_complexes": 0.0,
        }
    return {
        "rank_accuracy": float(np.mean(pair_hits)),
        "rank_violation_rate": float(np.mean(violations)),
        "margin_accuracy": float(1.0 - np.mean(violations)),
        "native_top1_rate": float(np.mean(top1_hits)),
        "mean_score_gap": float(np.mean(gaps)),
        "score_neg_rmsd_spearman": float(np.mean(group_spearman)) if group_spearman else float("nan"),
        "rankable_complexes": float(len(top1_hits)),
    }
