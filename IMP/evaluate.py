from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from IMP.data import IMPGroupedDataset, collate_imp_samples
from IMP.modeling import IMPModelConfig, IMPPoseModel
from IMP.train import run_loader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate an IMP RT+masked-refinement checkpoint")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--num-candidates", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = IMPModelConfig(**checkpoint["config"])
    model = IMPPoseModel(cfg, init_weights=None)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.to(torch.device(args.device))
    manifest = args.manifest or (args.data_root / "manifest.jsonl")
    dataset = IMPGroupedDataset(args.data_root, manifest=manifest if manifest.exists() else None, strict=True)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_imp_samples,
    )
    metrics = run_loader(
        model,
        loader,
        torch.device(args.device),
        num_candidates=args.num_candidates,
        optimizer=None,
        teacher_force_probability=0.0,
        lambda_rt=1.0,
        lambda_anchor=0.25,
        lambda_refine=1.0,
        grad_clip=0.0,
        progress_desc="IMP evaluation",
    )
    for key in sorted(metrics):
        print(f"{key}: {metrics[key]:.8g}")


if __name__ == "__main__":
    main()
