from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict

import torch
from torch.utils.data import DataLoader

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from affinityV2.data import build_native_datasets, suppress_rdkit_logs
from affinityV2.evaluate_casf import load_affinity_model
from affinityV2.pose_data import AffinityPoseGroupDataset, collate_affinity_pose_groups
from affinityV2.train import evaluate_pose_groups


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate Affinity V2 native-vs-redocked pose sensitivity.")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--pose_lmdb", required=True)
    p.add_argument("--split", choices=("train", "val"), default="val")
    p.add_argument("--pl_root", default=os.path.join(_ROOT, "docking", "data", "r2020"))
    p.add_argument(
        "--pl_index",
        default=os.path.join(_ROOT, "docking", "data", "r2020", "index", "INDEX_general_PL.2020"),
    )
    p.add_argument("--casf_root", default=os.path.join(_ROOT, "docking", "data", "CASF-2016"))
    p.add_argument("--hard_decoys", type=int, default=1)
    p.add_argument("--mid_decoys", type=int, default=1)
    p.add_argument("--hard_rmsd_min", type=float, default=2.5)
    p.add_argument("--hard_rmsd_max", type=float, default=4.0)
    p.add_argument("--mid_rmsd_min", type=float, default=4.0)
    p.add_argument("--mid_rmsd_max", type=float, default=8.0)
    p.add_argument("--rank_margin", type=float, default=0.2)
    p.add_argument("--batch_size", type=int, default=2)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda")
    p.add_argument("--amp", action="store_true")
    p.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    p.add_argument("--out_json", default="")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    suppress_rdkit_logs()
    payload: Dict[str, Any] = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    saved_args = payload.get("args", {}) if isinstance(payload, dict) else {}
    dataset, _, generated_splits = build_native_datasets(
        args.pl_root,
        args.pl_index,
        args.casf_root,
        seed=int(saved_args.get("seed", 42)),
        val_fraction=float(saved_args.get("val_fraction", 0.1)),
        internal_test_fraction=float(saved_args.get("internal_test_fraction", 0.0)),
        max_samples=saved_args.get("max_samples"),
        skip_invalid=True,
    )
    splits = payload.get("splits", generated_splits) if isinstance(payload, dict) else generated_splits
    pose_dataset = AffinityPoseGroupDataset(
        dataset,
        splits[args.split],
        args.pose_lmdb,
        hard_decoys_per_complex=args.hard_decoys,
        mid_decoys_per_complex=args.mid_decoys,
        hard_rmsd_min=args.hard_rmsd_min,
        hard_rmsd_max=args.hard_rmsd_max,
        mid_rmsd_min=args.mid_rmsd_min,
        mid_rmsd_max=args.mid_rmsd_max,
        random_sample=False,
    )
    if pose_dataset.n_rankable < 1:
        raise SystemExit(f"No rankable complexes overlap split={args.split!r} and {args.pose_lmdb}")
    loader = DataLoader(
        pose_dataset,
        batch_size=max(1, args.batch_size),
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_affinity_pose_groups,
    )
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    use_amp = bool(args.amp and device.type == "cuda" and args.precision != "fp32")
    amp_dtype = torch.bfloat16 if args.precision == "bf16" else torch.float16 if args.precision == "fp16" else None
    model = load_affinity_model(args.checkpoint, device, require_contrastive_head=False)
    metrics = evaluate_pose_groups(model, loader, device, use_amp, amp_dtype, args.rank_margin)
    summary = {
        "checkpoint": args.checkpoint,
        "pose_lmdb": args.pose_lmdb,
        "split": args.split,
        "rankable_complexes_in_dataset": pose_dataset.n_rankable,
        "metrics": metrics,
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.out_json:
        os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
