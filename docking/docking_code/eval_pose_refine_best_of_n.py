#!/usr/bin/env python3
"""Best-of-N / oracle-style evaluation for PoseRefineModel.

For each complex, select N input poses, run the refine model on all selected
poses, and mark the complex as successful if any refined pose is below a given
RMSD threshold.

The default protocol is aligned with Uni-Mol's CASF pose-refine evaluation:
use ``protein_ligand_binding_pose_prediction/test.lmdb`` and take the 10
pre-stored ligand conformations from each LMDB record's ``coordinates`` field.
The native/holo pose is used only as the RMSD target via ``holo_coordinates``.

Default Uni-Mol-style CASF test.lmdb evaluation:

python docking/docking_code/eval_pose_refine_best_of_n.py \
  --refine_ckpt checkpoints/pose_refine_ligand_rigid.pt \
  --gpu 0 \
  --amp \
  --output_json checkpoints/casf_test_lmdb_refine_best_of_10.json

Optional, CASF-2016 raw docking decoys instead of Uni-Mol test.lmdb:

python docking/docking_code/eval_pose_refine_best_of_n.py \
  --refine_ckpt checkpoints/pose_refine_ligand_rigid.pt \
  --casf_root docking/data/CASF-2016 \
  --num_candidates 10 \
  --thresholds 2.0 1.0 \
  --output_json checkpoints/casf_raw_decoys_refine_best_of_10.json
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from statistics import median
from typing import Any, Dict, List, Tuple

import torch
from torch import amp
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from docking.docking_code.eval_casf_pose_score import CASF2016DockingDataset, _as_existing_path
from docking.docking_code.geometry import per_graph_rmsd
from docking.docking_code.modeling import DockingBackbone, PoseRefineModel
from docking.docking_code.pose_dataset import PoseLmdbDataset, collate_pose_samples


def _default_unified_init() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "unified_init.pt")


def _device(gpu: int | None) -> torch.device:
    if gpu is not None and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _dataloader_worker_init(_worker_id: int) -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    try:
        torch.set_num_threads(1)
    except Exception:
        pass


def _resolve_lmdb(path: str, data_root: str, split: str) -> str:
    p = str(path).strip()
    if p:
        return _as_existing_path(p)
    root = _as_existing_path(str(data_root).strip())
    return os.path.join(root, f"{split}.lmdb")


def _load_refine_model(
    ckpt_path: str,
    device: torch.device,
    unified_init: str,
    no_unified_init: bool,
) -> Tuple[PoseRefineModel, Dict[str, Any], Dict[str, Any]]:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = dict(ckpt.get("args") or {}) if isinstance(ckpt, dict) else {}
    backbone = DockingBackbone(
        interface_cutoff=float(args.get("dist_dmax", 8.0)),
        num_cross_layers=int(args.get("num_cross_layers", 2)),
        use_gradient_checkpointing=False,
    )
    model = PoseRefineModel(
        backbone,
        max_step=float(args.get("max_step", 1.0)),
        refine_steps=int(args.get("refine_steps", 2)),
        refine_update=str(args.get("refine_update", "ligand_rigid_equiv")),
        use_rigid_head=bool(args.get("use_rigid_head", False)),
        coarse_fallback=bool(args.get("coarse_fallback", True)),
        flex_residual_scale=float(args.get("flex_residual_scale", 0.25)),
        max_flex_step=float(args.get("max_flex_step", 0.3)),
    ).to(device)
    if (not no_unified_init) and unified_init and os.path.isfile(unified_init):
        model.backbone.load_towers_from_unified_checkpoint(unified_init, strict=False)
    missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
    if missing:
        print(f"warning: missing keys when loading refine checkpoint: {len(missing)}")
    if unexpected:
        print(f"warning: unexpected keys when loading refine checkpoint: {len(unexpected)}")
    model.eval()
    return model, args, dict(ckpt.get("val") or {})


def _build_dataset(args: argparse.Namespace, ckpt_args: Dict[str, Any]) -> Tuple[Any, str]:
    if str(args.casf_root).strip():
        casf_root = _as_existing_path(str(args.casf_root).strip())
        codes = [c.strip().lower() for c in str(args.casf_codes).split(",") if c.strip()]
        ds = CASF2016DockingDataset(
            casf_root,
            rmsd_positive_thr=float(max(args.thresholds)),
            max_decoys_per_complex=int(max(0, args.max_decoys_per_complex)),
            min_decoys_per_complex=max(1, int(args.num_candidates) if args.require_full_n else 1),
            codes=codes or None,
        )
        return ds, casf_root

    data_root = str(args.data_root).strip() or "docking/data/protein_ligand_binding_pose_prediction"
    lmdb_path = _resolve_lmdb(str(args.lmdb), data_root, str(args.split))
    candidate_source = str(args.candidate_source).strip() or "stored"
    if candidate_source == "stored_plus_native" and not args.include_native:
        # Keep the candidate pool faithful to stored decoys by default. Including
        # holo/native in best-of-N would make the oracle metric meaningless.
        candidate_source = "stored"
    ds = PoseLmdbDataset(
        lmdb_path,
        candidates_per_complex=max(1, int(args.num_candidates)),
        seed=int(args.seed),
        native_pose_candidate=bool(args.include_native),
        pose_label_mode="rmsd",
        candidate_source=candidate_source,
        shuffle_within_complex=False,
        min_decoys_per_complex=max(1, int(args.num_candidates) if args.require_full_n else 1),
        max_decoys_per_complex=int(max(0, args.max_decoys_per_complex)),
        random_sample_decoys_per_epoch=False,
    )
    return ds, lmdb_path


def _select_indices_for_group(
    ds: Any,
    group: List[int],
    n: int,
    include_native: bool,
    strategy: str,
    rng: random.Random,
) -> List[int]:
    rows: List[Tuple[int, float, bool]] = []
    for idx in group:
        sample = ds[int(idx)]
        is_native = bool(getattr(sample, "is_native", False))
        if is_native and not include_native:
            continue
        rows.append((int(idx), float(getattr(sample, "rmsd", float("inf"))), is_native))
    if not rows:
        return []
    if strategy == "random":
        rng.shuffle(rows)
    elif strategy == "lowest_input_rmsd":
        rows.sort(key=lambda x: (x[1], x[0]))
    else:
        rows.sort(key=lambda x: x[0])
    return [idx for idx, _, _ in rows[: max(1, int(n))]]


def _candidate_plan(args: argparse.Namespace, ds: Any) -> Tuple[List[int], Dict[int, List[int]], int]:
    rng = random.Random(int(args.seed))
    selected: List[int] = []
    by_complex: Dict[int, List[int]] = {}
    skipped = 0
    groups = ds.group_flat_indices()
    if int(args.max_complexes) > 0:
        groups = groups[: int(args.max_complexes)]
    for group in groups:
        chosen = _select_indices_for_group(
            ds,
            list(group),
            int(args.num_candidates),
            bool(args.include_native),
            str(args.candidate_strategy),
            rng,
        )
        if args.require_full_n and len(chosen) < int(args.num_candidates):
            skipped += 1
            continue
        if not chosen:
            skipped += 1
            continue
        sample = ds[int(chosen[0])]
        cidx = int(sample.complex_index)
        selected.extend(chosen)
        by_complex[cidx] = chosen
    return selected, by_complex, skipped


@torch.no_grad()
def _run_refine_eval(
    model: PoseRefineModel,
    ds: Any,
    selected: List[int],
    device: torch.device,
    args: argparse.Namespace,
) -> Dict[int, List[Dict[str, Any]]]:
    nw = max(0, int(args.num_workers))
    dl_kw: Dict[str, Any] = {
        "batch_size": max(1, int(args.batch_size)),
        "shuffle": False,
        "num_workers": nw,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_pose_samples,
    }
    if nw > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 2
        dl_kw["worker_init_fn"] = _dataloader_worker_init
    loader = DataLoader(Subset(ds, selected), **dl_kw)
    rows_by_complex: Dict[int, List[Dict[str, Any]]] = {}
    for batch in tqdm(loader, desc="refine-best-of-n"):
        lig = batch["lig"].to(device, non_blocking=True)
        pkt = batch["pocket"].to(device, non_blocking=True)
        holo = batch["holo_pos"].to(device, non_blocking=True)
        with amp.autocast(device.type, enabled=bool(args.amp and device.type == "cuda")):
            out = model(lig, pkt)
        bsz = int(lig.batch.max().item()) + 1 if lig.batch.numel() > 0 else 1
        refined_rmsd = per_graph_rmsd(out["lig_pos_refined"], holo, lig.batch, bsz).float().cpu()
        input_rmsd = batch["rmsd"].float().cpu()
        complex_index = batch["complex_index"].long().cpu()
        candidate_index = batch["candidate_index"].long().cpu()
        is_native = batch.get("is_native", torch.zeros_like(input_rmsd)).float().cpu()
        complex_ids = list(batch["complex_id"])
        for i in range(int(refined_rmsd.numel())):
            ci = int(complex_index[i].item())
            rows_by_complex.setdefault(ci, []).append(
                {
                    "complex_id": str(complex_ids[i]),
                    "complex_index": ci,
                    "candidate_index": int(candidate_index[i].item()),
                    "is_native": bool(float(is_native[i].item()) > 0.5),
                    "input_rmsd": float(input_rmsd[i].item()),
                    "refined_rmsd": float(refined_rmsd[i].item()),
                }
            )
    return rows_by_complex


def _summarize(
    rows_by_complex: Dict[int, List[Dict[str, Any]]],
    thresholds: List[float],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    per_complex: List[Dict[str, Any]] = []
    best_refined: List[float] = []
    best_input: List[float] = []
    for ci in sorted(rows_by_complex):
        rows = rows_by_complex[ci]
        rows = sorted(rows, key=lambda r: (float(r["refined_rmsd"]), int(r["candidate_index"])))
        best = rows[0]
        br = float(best["refined_rmsd"])
        bi = min(float(r["input_rmsd"]) for r in rows)
        best_refined.append(br)
        best_input.append(bi)
        item: Dict[str, Any] = {
            "complex_id": best["complex_id"],
            "complex_index": int(ci),
            "n_candidates": int(len(rows)),
            "best_refined_rmsd": br,
            "best_input_rmsd": bi,
            "best_candidate_index": int(best["candidate_index"]),
        }
        for thr in thresholds:
            item[f"success_{thr:g}A"] = bool(br <= float(thr))
        item["candidates"] = rows
        per_complex.append(item)

    n = max(1, len(per_complex))
    summary: Dict[str, Any] = {
        "n_complex": int(len(per_complex)),
        "best_refined_rmsd_mean": float(sum(best_refined) / n) if best_refined else 0.0,
        "best_refined_rmsd_median": float(median(best_refined)) if best_refined else 0.0,
        "best_input_rmsd_mean": float(sum(best_input) / n) if best_input else 0.0,
        "best_input_rmsd_median": float(median(best_input)) if best_input else 0.0,
    }
    for thr in thresholds:
        key = f"success_{thr:g}A"
        summary[key] = float(sum(1 for x in best_refined if x <= float(thr)) / n) if best_refined else 0.0
    return summary, per_complex


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Pose refine Uni-Mol-style best-of-N/oracle RMSD evaluation")
    p.add_argument("--refine_ckpt", type=str, required=True)
    p.add_argument("--casf_root", type=str, default="", help="CASF-2016 raw root; if set, evaluate raw docking decoys")
    p.add_argument("--casf_codes", type=str, default="", help="Optional comma-separated CASF code subset")
    p.add_argument("--lmdb", type=str, default="", help="LMDB to evaluate when --casf_root is not set")
    p.add_argument(
        "--data_root",
        type=str,
        default="docking/data/protein_ligand_binding_pose_prediction",
        help="Used with --split if --lmdb is empty; default is Uni-Mol pose-prediction data root",
    )
    p.add_argument("--split", type=str, default="test", choices=["train", "valid", "test"])
    p.add_argument(
        "--candidate_source",
        type=str,
        default="stored",
        choices=["", "legacy", "stored", "stored_plus_native", "random_perturb", "mixed"],
        help="Default 'stored' uses only LMDB coordinates, matching Uni-Mol test.lmdb best-of-10",
    )
    p.add_argument("--num_candidates", type=int, default=10)
    p.add_argument("--candidate_strategy", type=str, default="first", choices=["first", "random", "lowest_input_rmsd"])
    p.add_argument("--include_native", action="store_true", help="Include native/holo pose in candidates; normally keep this off")
    p.add_argument("--require_full_n", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--thresholds", type=float, nargs="+", default=[2.0, 1.0])
    p.add_argument("--max_decoys_per_complex", type=int, default=0, help="0 means no truncation before best-of-N selection")
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_complexes", type=int, default=0, help="Debug subset; 0 means all")
    p.add_argument("--unified_init", type=str, default=_default_unified_init())
    p.add_argument("--no_unified_init", action="store_true")
    p.add_argument("--output_json", type=str, default="")
    p.add_argument("--no_per_candidate", action="store_true", help="Do not store candidate-level rows in output JSON")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    thresholds = sorted({float(x) for x in args.thresholds}, reverse=True)
    if not thresholds or any((not math.isfinite(x) or x <= 0) for x in thresholds):
        raise ValueError("--thresholds must contain positive finite values")

    device = _device(args.gpu)
    model, ckpt_args, ckpt_val = _load_refine_model(
        _as_existing_path(args.refine_ckpt),
        device,
        _as_existing_path(args.unified_init),
        bool(args.no_unified_init),
    )
    ds, data_path = _build_dataset(args, ckpt_args)
    selected, by_complex, skipped = _candidate_plan(args, ds)
    if not selected:
        raise RuntimeError("No candidates selected for best-of-N evaluation")

    print(
        f"device={device} data={data_path} n_complex={len(by_complex)} "
        f"selected_poses={len(selected)} skipped_complex={skipped} "
        f"best_of={int(args.num_candidates)} include_native={bool(args.include_native)}"
    )
    rows_by_complex = _run_refine_eval(model, ds, selected, device, args)
    summary, per_complex = _summarize(rows_by_complex, thresholds)
    summary.update(
        {
            "protocol": "unimol_test_lmdb_best_of_n" if not str(args.casf_root).strip() else "casf_raw_decoys_best_of_n",
            "best_of": int(args.num_candidates),
            "candidate_strategy": str(args.candidate_strategy),
            "candidate_source": str(args.candidate_source),
            "include_native": bool(args.include_native),
            "require_full_n": bool(args.require_full_n),
            "skipped_complex": int(skipped),
            "checkpoint_val": ckpt_val,
        }
    )
    print(json.dumps({"summary": summary}, ensure_ascii=False, indent=2))

    if args.no_per_candidate:
        for row in per_complex:
            row.pop("candidates", None)
    if str(args.output_json).strip():
        out_path = str(args.output_json).strip()
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "data": data_path,
                    "refine_ckpt": args.refine_ckpt,
                    "summary": summary,
                    "per_complex": per_complex,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )
        print(f"saved: {out_path}")


if __name__ == "__main__":
    main()
