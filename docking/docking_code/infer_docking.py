from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Tuple

import torch
from torch.utils.data import DataLoader, Subset

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from docking.docking_code.modeling import DockingBackbone, PoseRefineModel, PoseScoreModel
from docking.docking_code.pose_dataset import PoseLmdbDataset, collate_pose_samples


def _default_unified_init() -> str:
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "code", "unified_init.pt")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Docking inference: score -> refine -> re-score")
    p.add_argument("--lmdb", type=str, default="docking/data/protein_ligand_binding_pose_prediction/test.lmdb")
    p.add_argument("--score_ckpt", type=str, required=True)
    p.add_argument("--refine_ckpt", type=str, required=True)
    p.add_argument("--batch_size", type=int, default=4)
    p.add_argument("--num_workers", type=int, default=2)
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--candidates_per_complex", type=int, default=8)
    p.add_argument("--topk", type=int, default=3)
    p.add_argument("--output_json", type=str, default="docking_infer_results.json")
    p.add_argument("--unified_init", type=str, default=_default_unified_init())
    p.add_argument("--no_unified_init", action="store_true")
    return p.parse_args()


def _device(gpu: int | None) -> torch.device:
    if gpu is not None and torch.cuda.is_available():
        return torch.device(f"cuda:{gpu}")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_score_model(ckpt_path: str, device: torch.device, unified_init: str, no_unified_init: bool) -> PoseScoreModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PoseScoreModel(DockingBackbone()).to(device)
    if (not no_unified_init) and unified_init and os.path.isfile(unified_init):
        model.backbone.load_towers_from_unified_checkpoint(unified_init, strict=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    return model


def _load_refine_model(ckpt_path: str, device: torch.device, unified_init: str, no_unified_init: bool) -> PoseRefineModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = ckpt.get("args", {}) if isinstance(ckpt, dict) else {}
    model = PoseRefineModel(
        DockingBackbone(),
        max_step=float(ckpt_args.get("max_step", 1.0)),
        refine_steps=int(ckpt_args.get("refine_steps", 2)),
        refine_update=str(ckpt_args.get("refine_update", "ligand_rigid_equiv")),
        use_rigid_head=bool(ckpt_args.get("use_rigid_head", False)),
        coarse_fallback=bool(ckpt_args.get("coarse_fallback", True)),
        flex_residual_scale=float(ckpt_args.get("flex_residual_scale", 0.25)),
        max_flex_step=float(ckpt_args.get("max_flex_step", 0.3)),
    ).to(device)
    if (not no_unified_init) and unified_init and os.path.isfile(unified_init):
        model.backbone.load_towers_from_unified_checkpoint(unified_init, strict=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    return model


def _split_batch_rmsd(pred: torch.Tensor, target: torch.Tensor, batch: torch.Tensor, bsz: int) -> List[float]:
    out: List[float] = []
    for b in range(bsz):
        m = batch == b
        if not m.any():
            out.append(0.0)
            continue
        val = torch.sqrt(torch.mean(((pred[m] - target[m]) ** 2).sum(dim=-1))).item()
        out.append(float(val))
    return out


@torch.no_grad()
def _run_score(loader: DataLoader, score_model: PoseScoreModel, dev: torch.device) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    cand_counter = 0
    for batch in loader:
        lig = batch["lig"].to(dev, non_blocking=True)
        pkt = batch["pocket"].to(dev, non_blocking=True)
        cids = batch["complex_id"]
        s_out = score_model(lig, pkt)
        s_prob = torch.sigmoid(s_out["pose_score_logits"]).detach().cpu()
        for k, cid in enumerate(cids):
            rows.append({"complex_id": cid, "candidate_idx": cand_counter + k, "pose_score_prob": float(s_prob[k].item())})
        cand_counter += len(cids)
    return rows


@torch.no_grad()
def _run_refine(loader: DataLoader, refine_model: PoseRefineModel, dev: torch.device) -> List[Tuple[float, float]]:
    out_rows: List[Tuple[float, float]] = []
    for batch in loader:
        lig = batch["lig"].to(dev, non_blocking=True)
        pkt = batch["pocket"].to(dev, non_blocking=True)
        holo = batch["holo_pos"].to(dev, non_blocking=True)
        r_out = refine_model(lig, pkt)
        re_prob = torch.sigmoid(r_out["re_score_logits"]).detach().cpu()
        bsz = int(lig.batch.max().item()) + 1 if lig.batch.numel() > 0 else 1
        rmsd_list = _split_batch_rmsd(r_out["lig_pos_refined"], holo, lig.batch, bsz)
        for k in range(len(rmsd_list)):
            out_rows.append((float(re_prob[k].item()), float(rmsd_list[k])))
    return out_rows


@torch.no_grad()
def main() -> None:
    args = parse_args()
    dev = _device(args.gpu)
    ck_meta = torch.load(args.score_ckpt, map_location="cpu", weights_only=False)
    saved = ck_meta.get("args") or {}
    ds = PoseLmdbDataset(
        args.lmdb,
        seed=0,
        native_pose_candidate=False,
        pose_label_mode="rmsd",
        random_decoy_prob=0.0,
        shuffle_within_complex=False,
        candidates_per_complex=int(saved.get("candidates_per_complex", args.candidates_per_complex)),
        rmsd_positive_thr=float(saved.get("rmsd_positive_thr", 1.0)),
        candidate_source=str(saved.get("candidate_source", "legacy")),
        min_decoys_per_complex=int(saved.get("min_decoys_per_complex", 1)),
        max_decoys_per_complex=int(saved.get("max_decoys_per_complex", 0)),
    )
    score_model = _load_score_model(args.score_ckpt, dev, args.unified_init, args.no_unified_init)
    refine_model = _load_refine_model(args.refine_ckpt, dev, args.unified_init, args.no_unified_init)

    results: Dict[str, List[Dict[str, Any]]] = {}
    base_n = len(ds._db)
    for i in range(base_n):
        indices = ds.complex_indices_flat(i)
        if not indices:
            continue
        sub = Subset(ds, indices)
        loader_s = DataLoader(sub, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_pose_samples)
        scored = _run_score(loader_s, score_model, dev)
        scored.sort(key=lambda x: x["pose_score_prob"], reverse=True)
        chosen = scored[: max(1, int(args.topk))]
        rel_idx = sorted([r["candidate_idx"] for r in chosen])
        refine_subset = Subset(sub, rel_idx)
        loader_r = DataLoader(refine_subset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, collate_fn=collate_pose_samples)
        refined = _run_refine(loader_r, refine_model, dev)
        ref_map: Dict[int, Tuple[float, float]] = {idx: rr for idx, rr in zip(rel_idx, refined)}
        cand_rows: List[Dict[str, Any]] = []
        for base_row in chosen:
            re_prob, rmsd = ref_map[int(base_row["candidate_idx"])]
            cand_rows.append(
                {
                    "complex_id": base_row["complex_id"],
                    "candidate_idx": int(base_row["candidate_idx"]),
                    "pose_score_prob": float(base_row["pose_score_prob"]),
                    "refine_score_prob": float(re_prob),
                    "refined_rmsd": float(rmsd),
                }
            )
        cand_rows.sort(key=lambda x: (x["pose_score_prob"] + x["refine_score_prob"]), reverse=True)
        keep = cand_rows[: max(1, int(args.topk))]
        key = keep[0]["complex_id"] if keep else f"complex_{i}"
        results[key] = keep

    out_path = args.output_json
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"saved: {out_path}, n_complex={len(results)}")


if __name__ == "__main__":
    main()
