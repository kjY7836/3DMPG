from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import torch
from torch.amp import autocast
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch, Data

from affinityV2.data import load_ligand_native_graph, load_pocket_heavy_atom_graph, suppress_rdkit_logs
from affinityV2.metrics import affinity_regression_metrics
from affinityV2.model import AffinityScorerModel


@dataclass(frozen=True)
class CasfCoreRow:
    code: str
    logka: float
    target: int
    resolution: Optional[float] = None
    year: Optional[int] = None
    affinity_text: str = ""


def read_casf_core_set(core_set_path: str) -> List[CasfCoreRow]:
    rows: List[CasfCoreRow] = []
    with open(core_set_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 6:
                continue
            code = parts[0].lower()
            try:
                resolution = float(parts[1])
            except ValueError:
                resolution = None
            try:
                year = int(parts[2])
            except ValueError:
                year = None
            try:
                logka = float(parts[3])
            except ValueError:
                continue
            affinity_text = parts[4]
            try:
                target = int(parts[5])
            except ValueError:
                target = -1
            rows.append(
                CasfCoreRow(
                    code=code,
                    logka=logka,
                    target=target,
                    resolution=resolution,
                    year=year,
                    affinity_text=affinity_text,
                )
            )
    if not rows:
        raise ValueError(f"No CASF core rows parsed from {core_set_path}")
    return rows


class CasfScoringDataset(Dataset):
    """CASF scoring-power native complex dataset."""

    def __init__(
        self,
        casf_root: str,
        *,
        core_set_path: Optional[str] = None,
        skip_invalid: bool = True,
    ) -> None:
        self.casf_root = casf_root
        self.coreset_dir = os.path.join(casf_root, "coreset")
        self.core_set_path = core_set_path or os.path.join(casf_root, "power_scoring", "CoreSet.dat")
        if not os.path.isdir(self.coreset_dir):
            raise FileNotFoundError(f"CASF coreset directory not found: {self.coreset_dir}")
        if not os.path.isfile(self.core_set_path):
            raise FileNotFoundError(f"CoreSet.dat not found: {self.core_set_path}")
        rows = read_casf_core_set(self.core_set_path)
        if skip_invalid:
            valid: List[CasfCoreRow] = []
            for row in rows:
                if self._load_graphs(row.code) is not None:
                    valid.append(row)
            rows = valid
        if not rows:
            raise ValueError("No valid CASF scoring samples after graph parsing.")
        self.rows = rows

    def _complex_dir(self, code: str) -> str:
        return os.path.join(self.coreset_dir, code.lower())

    def _load_graphs(self, code: str) -> Optional[Tuple[Data, Data]]:
        d = self._complex_dir(code)
        lig = load_ligand_native_graph(d, code)
        pocket = load_pocket_heavy_atom_graph(d, code)
        if lig is None or pocket is None:
            return None
        if lig.x.numel() < 1 or pocket.x.numel() < 1:
            return None
        return lig, pocket

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> Tuple[Data, Data, torch.Tensor, str, int]:
        row = self.rows[idx]
        graphs = self._load_graphs(row.code)
        if graphs is None:
            raise RuntimeError(f"Failed to load CASF complex {row.code}")
        lig, pocket = graphs
        lig.complex_id = row.code
        pocket.complex_id = row.code
        return (
            lig,
            pocket,
            torch.tensor(row.logka, dtype=torch.float32),
            row.code,
            int(row.target),
        )


def collate_casf_batch(batch: Sequence[Tuple[Data, Data, torch.Tensor, str, int]]) -> Tuple[Batch, Batch, torch.Tensor, List[str], torch.Tensor]:
    ligs, pockets, ys, codes, targets = zip(*batch)
    return (
        Batch.from_data_list(list(ligs)),
        Batch.from_data_list(list(pockets)),
        torch.stack([y.float() for y in ys], dim=0),
        list(codes),
        torch.tensor(targets, dtype=torch.long),
    )


def model_kwargs_from_checkpoint(payload: Dict[str, Any]) -> Dict[str, Any]:
    args = payload.get("args", {}) if isinstance(payload, dict) else {}
    keep = {
        "hidden_dim",
        "num_layers",
        "heads",
        "ligand_r_cut",
        "pocket_r_cut",
        "interface_cutoff",
        "max_neighbors_per_lig",
        "max_pairs_per_graph",
        "pair_dim",
        "dropout",
    }
    return {k: args[k] for k in keep if k in args}


def load_model_state_compat(
    model: AffinityScorerModel,
    raw_state: Dict[str, torch.Tensor],
    *,
    require_contrastive_head: bool,
) -> None:
    """Load current or legacy V2 checkpoints without reusing the old pose head."""
    has_contrastive_head = any(key.startswith("contrastive_head.") for key in raw_state)
    if require_contrastive_head and not has_contrastive_head:
        raise ValueError("Checkpoint predates the contrastive-head V2 design and cannot be used for pose-sensitivity evaluation.")
    state = {key: value for key, value in raw_state.items() if not key.startswith("pose_head.")}
    info = model.load_state_dict(state, strict=False)
    disallowed_missing = [key for key in info.missing_keys if not key.startswith("contrastive_head.")]
    if disallowed_missing or info.unexpected_keys:
        raise RuntimeError(
            f"Incompatible checkpoint: missing={disallowed_missing}, unexpected={list(info.unexpected_keys)}"
        )


def load_affinity_model(
    checkpoint_path: str,
    device: torch.device,
    *,
    override_kwargs: Optional[Dict[str, Any]] = None,
    require_contrastive_head: bool = False,
) -> AffinityScorerModel:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if isinstance(payload, dict) and "model_state_dict" in payload:
        kwargs = model_kwargs_from_checkpoint(payload)
        if "y_mean" in payload:
            kwargs["y_mean"] = float(payload["y_mean"])
        if "y_std" in payload:
            kwargs["y_std"] = float(payload["y_std"])
        if override_kwargs:
            kwargs.update({k: v for k, v in override_kwargs.items() if v is not None})
        model = AffinityScorerModel(**kwargs)
        load_model_state_compat(
            model,
            dict(payload["model_state_dict"]),
            require_contrastive_head=require_contrastive_head,
        )
    else:
        kwargs = override_kwargs or {}
        model = AffinityScorerModel(**{k: v for k, v in kwargs.items() if v is not None})
        load_model_state_compat(model, dict(payload), require_contrastive_head=require_contrastive_head)
    model.to(device)
    model.eval()
    return model


def _rankdata(x: np.ndarray) -> np.ndarray:
    order = np.argsort(x, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(len(x), dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.bincount(inv, weights=ranks)
    return sums[inv] / counts[inv] + 1.0


def _corr(a: np.ndarray, b: np.ndarray) -> float:
    if a.size < 2:
        return float("nan")
    aa = a.astype(np.float64) - float(np.mean(a))
    bb = b.astype(np.float64) - float(np.mean(b))
    denom = float(np.sqrt(np.sum(aa * aa) * np.sum(bb * bb)))
    if denom <= 0.0:
        return float("nan")
    return float(np.sum(aa * bb) / denom)


def linear_fit_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    x = y_pred.astype(np.float64)
    y = y_true.astype(np.float64)
    if x.size < 2:
        return {"slope": float("nan"), "intercept": float("nan"), "casf_sd": float("nan"), "fit_rmse": float("nan")}
    slope, intercept = np.polyfit(x, y, deg=1)
    fitted = slope * x + intercept
    mse = float(np.mean((fitted - y) ** 2))
    n = int(x.size)
    casf_sd = float(np.sqrt((mse * n) / max(1, n - 1)))
    return {
        "slope": float(slope),
        "intercept": float(intercept),
        "casf_sd": casf_sd,
        "fit_rmse": float(np.sqrt(mse)),
    }


def bootstrap_pearson_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    n_bootstrap: int,
    seed: int,
    ci: float = 0.90,
) -> Tuple[float, float]:
    if n_bootstrap <= 0 or y_true.size < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    vals: List[float] = []
    n = y_true.size
    for _ in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        r = _corr(y_true[idx], y_pred[idx])
        if np.isfinite(r):
            vals.append(r)
    if not vals:
        return float("nan"), float("nan")
    alpha = (1.0 - ci) / 2.0
    lo, hi = np.quantile(np.asarray(vals), [alpha, 1.0 - alpha])
    return float(lo), float(hi)


def evaluate(
    model: AffinityScorerModel,
    loader: DataLoader,
    device: torch.device,
    *,
    use_amp: bool,
    amp_dtype: Optional[torch.dtype],
) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
    rows: List[Dict[str, Any]] = []
    all_true: List[torch.Tensor] = []
    all_pred: List[torch.Tensor] = []
    with torch.no_grad():
        for lig, pocket, y, codes, targets in loader:
            lig = lig.to(device, non_blocking=True)
            pocket = pocket.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            with autocast(device_type=device.type, enabled=use_amp and device.type == "cuda", dtype=amp_dtype):
                out = model(lig, pocket)
            pred = out["affinity_pred"].detach().float().cpu()
            true = y.detach().float().cpu()
            all_true.append(true)
            all_pred.append(pred)
            for code, target, yt, yp in zip(codes, targets.tolist(), true.tolist(), pred.tolist()):
                rows.append(
                    {
                        "code": code,
                        "target": int(target),
                        "logKa": float(yt),
                        "pred_pK": float(yp),
                        "error": float(yp - yt),
                        "abs_error": float(abs(yp - yt)),
                    }
                )
    y_true_t = torch.cat(all_true, dim=0)
    y_pred_t = torch.cat(all_pred, dim=0)
    metrics = affinity_regression_metrics(y_true_t, y_pred_t)
    yt = y_true_t.numpy().astype(np.float64)
    yp = y_pred_t.numpy().astype(np.float64)
    metrics.update(
        {
            "n": int(yt.size),
            "pearson_r": float(metrics["pearson"]),
            "spearman_r": float(metrics["spearman"]),
            "direct_rmse": float(metrics["rmse"]),
            "direct_mae": float(metrics["mae"]),
            "pearson_r_manual": _corr(yt, yp),
            "spearman_r_manual": _corr(_rankdata(yt), _rankdata(yp)),
        }
    )
    metrics.update(linear_fit_metrics(yt, yp))
    return rows, metrics


def write_prediction_files(rows: List[Dict[str, Any]], out_prefix: str) -> Dict[str, str]:
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    pred_csv = out_prefix + "_predictions.csv"
    pred_tsv = out_prefix + "_predictions.tsv"
    score_file = out_prefix + "_casf_score.tsv"
    fields = ["code", "target", "logKa", "pred_pK", "error", "abs_error"]
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    with open(pred_tsv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)
    with open(score_file, "w", encoding="utf-8") as f:
        f.write("#code\tscore\n")
        for row in rows:
            f.write(f"{row['code']}\t{row['pred_pK']:.6f}\n")
    return {"pred_csv": pred_csv, "pred_tsv": pred_tsv, "score_file": score_file}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate AffinityScorerModel V2 on CASF-2016 scoring power.")
    p.add_argument("--checkpoint", type=str, required=True, help="Trained affinity checkpoint from affinityV2.train.")
    p.add_argument("--casf_root", type=str, default=os.path.join(_ROOT, "docking", "data", "CASF-2016"))
    p.add_argument("--core_set", type=str, default=None, help="Optional path to CoreSet.dat or a CASF subset dat file.")
    p.add_argument("--out_prefix", type=str, default=os.path.join(_ROOT, "checkpoints", "affinity_v2_casf"))
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--precision", type=str, default="bf16", choices=("bf16", "fp16", "fp32"))
    p.add_argument("--bootstrap", type=int, default=1000, help="Bootstrap samples for Pearson R CI; set 0 to disable.")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--hidden_dim", type=int, default=None, help="Only needed when evaluating a raw state_dict without saved args.")
    p.add_argument("--num_layers", type=int, default=None)
    p.add_argument("--heads", type=int, default=None)
    p.add_argument("--pair_dim", type=int, default=None)
    p.add_argument("--dropout", type=float, default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    suppress_rdkit_logs()
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    use_amp = bool(args.amp and device.type == "cuda" and args.precision != "fp32")
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16 if args.precision == "fp16" else None

    override = {
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "heads": args.heads,
        "pair_dim": args.pair_dim,
        "dropout": args.dropout,
    }
    model = load_affinity_model(args.checkpoint, device, override_kwargs=override)
    dataset = CasfScoringDataset(args.casf_root, core_set_path=args.core_set, skip_invalid=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_casf_batch,
        pin_memory=device.type == "cuda",
    )
    rows, metrics = evaluate(model, loader, device, use_amp=use_amp, amp_dtype=amp_dtype)
    yt = np.asarray([r["logKa"] for r in rows], dtype=np.float64)
    yp = np.asarray([r["pred_pK"] for r in rows], dtype=np.float64)
    ci_lo, ci_hi = bootstrap_pearson_ci(yt, yp, n_bootstrap=args.bootstrap, seed=args.seed, ci=0.90)
    metrics["pearson_90ci_low"] = ci_lo
    metrics["pearson_90ci_high"] = ci_hi

    paths = write_prediction_files(rows, args.out_prefix)
    summary_path = args.out_prefix + "_summary.json"
    summary = {
        "checkpoint": args.checkpoint,
        "casf_root": args.casf_root,
        "core_set": args.core_set or os.path.join(args.casf_root, "power_scoring", "CoreSet.dat"),
        "metrics": metrics,
        "outputs": paths,
        "casf_official_command": (
            f"python {os.path.join(args.casf_root, 'power_scoring', 'scoring_power.py')} "
            f"-c {args.core_set or os.path.join(args.casf_root, 'power_scoring', 'CoreSet.dat')} "
            f"-s {paths['score_file']} -p positive -o {args.out_prefix}_official"
        ),
    }
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)

    print("CASF-2016 scoring power")
    print(f"N = {metrics['n']}")
    print(f"Direct RMSE(pK) = {metrics['direct_rmse']:.4f}")
    print(f"Direct MAE(pK)  = {metrics['direct_mae']:.4f}")
    print(f"Pearson R       = {metrics['pearson_r']:.4f}")
    print(f"Spearman rho    = {metrics['spearman_r']:.4f}")
    print(f"True/Pred std   = {metrics['true_std']:.4f} / {metrics['pred_std']:.4f} (ratio {metrics['pred_true_std_ratio']:.4f})")
    print(f"CASF fit SD     = {metrics['casf_sd']:.4f}")
    print(f"Linear fit      = logKa = {metrics['intercept']:.4f} + {metrics['slope']:.4f} * pred_pK")
    if np.isfinite(ci_lo):
        print(f"Pearson 90% CI  = [{ci_lo:.4f}, {ci_hi:.4f}]")
    print(f"Predictions     = {paths['pred_csv']}")
    print(f"CASF score file = {paths['score_file']}")
    print(f"Summary JSON    = {summary_path}")


if __name__ == "__main__":
    main()
