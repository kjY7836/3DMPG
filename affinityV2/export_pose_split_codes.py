from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from affinityV2.data import build_native_datasets, suppress_rdkit_logs


def _write_codes(path: str, codes: List[str]) -> None:
    with open(path, "w", encoding="utf-8") as handle:
        for code in sorted(codes):
            handle.write(code + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description="Export affinity V2 split codes for leakage-free redocking.")
    p.add_argument("--pl_root", default=os.path.join(_ROOT, "docking", "data", "r2020"))
    p.add_argument(
        "--pl_index",
        default=os.path.join(_ROOT, "docking", "data", "r2020", "index", "INDEX_general_PL.2020"),
    )
    p.add_argument("--casf_root", default=os.path.join(_ROOT, "docking", "data", "CASF-2016"))
    p.add_argument("--output_dir", default=os.path.join(_ROOT, "docking", "data", "affinity_v2_r2020_pose_splits"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--val_fraction", type=float, default=0.1)
    p.add_argument("--internal_test_fraction", type=float, default=0.0)
    p.add_argument(
        "--affinity_label_types",
        default="",
        help="Comma-separated affinity label types to keep, e.g. Ki,Kd. Empty keeps Ki/Kd/IC50.",
    )
    p.add_argument("--max_samples", type=int, default=None)
    args = p.parse_args()

    suppress_rdkit_logs()
    dataset, _, splits = build_native_datasets(
        args.pl_root,
        args.pl_index,
        args.casf_root,
        seed=args.seed,
        val_fraction=args.val_fraction,
        internal_test_fraction=args.internal_test_fraction,
        allowed_affinity_types=args.affinity_label_types.split(",") if args.affinity_label_types.strip() else None,
        max_samples=args.max_samples,
        skip_invalid=True,
    )
    os.makedirs(args.output_dir, exist_ok=True)
    manifest = {}
    for split_name, indices in splits.items():
        codes = [dataset.rows[i].complex_id for i in indices]
        path = os.path.join(args.output_dir, f"{split_name}_codes.txt")
        _write_codes(path, codes)
        manifest[split_name] = {"count": len(codes), "path": path}
    manifest["seed"] = args.seed
    manifest["val_fraction"] = args.val_fraction
    manifest["internal_test_fraction"] = args.internal_test_fraction
    manifest_path = os.path.join(args.output_dir, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
