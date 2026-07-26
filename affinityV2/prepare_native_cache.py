from __future__ import annotations

import argparse
import os
import sys
from typing import Dict

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import torch

from affinityV2.data import (
    build_native_datasets,
    suppress_rdkit_logs,
    target_mean_std,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Prepare V2 native-only affinity .pt cache.")
    p.add_argument("--pl_root", type=str, default=os.path.join(_ROOT, "docking", "data", "r2020"))
    p.add_argument(
        "--pl_index",
        type=str,
        default=os.path.join(_ROOT, "docking", "data", "r2020", "index", "INDEX_general_PL.2020"),
    )
    p.add_argument("--casf_root", type=str, default=os.path.join(_ROOT, "docking", "data", "CASF-2016"))
    p.add_argument("--out_dir", type=str, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--internal_test_fraction", type=float, default=0.0)
    p.add_argument("--max_samples", type=int, default=None)
    return p.parse_args()


def main() -> None:
    suppress_rdkit_logs()
    args = parse_args()
    dataset, _, splits = build_native_datasets(
        args.pl_root,
        args.pl_index,
        args.casf_root,
        seed=args.seed,
        val_fraction=args.val_fraction,
        internal_test_fraction=args.internal_test_fraction,
        max_samples=args.max_samples,
        skip_invalid=True,
    )
    os.makedirs(args.out_dir, exist_ok=True)
    y_mean, y_std = target_mean_std(dataset, splits["train"])
    split_by_idx: Dict[int, str] = {}
    for split_name, indices in splits.items():
        for idx in indices:
            split_by_idx[idx] = split_name

    manifest = {
        "y_mean": y_mean,
        "y_std": y_std,
        "splits": splits,
        "samples": [],
    }
    for idx, row in enumerate(dataset.rows):
        lig, pocket, y, _ = dataset[idx]
        split_id = split_by_idx.get(idx, "unused")
        item = {
            "complex_id": row.complex_id,
            "lig_x": lig.x,
            "lig_pos_native": lig.pos,
            "lig_edge_index": lig.edge_index,
            "lig_edge_attr": lig.edge_attr,
            "pocket_atom_x": pocket.x,
            "pocket_atom_pos": pocket.pos,
            "pocket_atom_residue_type": pocket.residue_type,
            "pocket_atom_residue_id": pocket.residue_id,
            "affinity_label": y,
            "y_mean": torch.tensor(y_mean, dtype=torch.float32),
            "y_std": torch.tensor(y_std, dtype=torch.float32),
            "split_id": split_id,
        }
        rel_path = f"{row.complex_id}.pt"
        torch.save(item, os.path.join(args.out_dir, rel_path))
        manifest["samples"].append({"complex_id": row.complex_id, "path": rel_path, "split_id": split_id})
    torch.save(manifest, os.path.join(args.out_dir, "manifest.pt"))
    print(
        f"Wrote {len(manifest['samples'])} native samples to {args.out_dir}; "
        f"train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}"
    )


if __name__ == "__main__":
    main()
