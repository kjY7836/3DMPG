#!/usr/bin/env python3
"""CASF / docking-power 风格评测：对每个 complex 的 native(holo)+decoys 打分，检验 native 是否按 logit 排第一。

在 ``pointcloud`` 目录下运行（与 ``train_pose_score.py`` 一致）::

python pointcloud/docking/docking_code/eval_casf_pose_score.py \
  --score_ckpt pointcloud/checkpoints/pose_score_aggressive.pt \
  --casf_root pointcloud/docking/data/CASF-2016 \
  --gpu 1 \
  --batch_size 8


默认直接读取 CASF-2016 原始目录中的 ``coreset`` + ``decoys_docking``。
也可传 ``--lmdb`` 使用含 ``holo_coordinates`` 与 ``coordinates``（decoy 列表）的旧 LMDB。
若数据为固定槽位且 candidate0 即 holo，可用 ``--candidate_source legacy --native_pose_candidate``。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from torch import amp
from torch.utils.data import DataLoader, Dataset
from torch_geometric.data import Batch as GeoBatch
from torch_geometric.data import Data

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from docking.docking_code.modeling import DockingBackbone, PoseScoreModel
from docking.docking_code.pose_dataset import (
    PoseGroupBatchSampler,
    PoseLmdbDataset,
    PoseSample,
    collate_pose_samples,
    evaluate_pose_score_from_logits,
    _to_atom_index,
)


@dataclass(frozen=True)
class _CasfPose:
    complex_id: str
    candidate_id: str
    atoms: List[str]
    coords: np.ndarray
    rmsd: float
    is_native: bool


@dataclass(frozen=True)
class _CasfComplex:
    complex_id: str
    native_coords: np.ndarray
    pocket_atoms: List[str]
    pocket_coords: np.ndarray
    poses: List[_CasfPose]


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


def _as_existing_path(path: str) -> str:
    p = str(path).strip()
    if not p:
        return p
    if os.path.exists(p):
        return p
    q = os.path.join(_ROOT, p)
    if os.path.exists(q):
        return q
    return p


def _read_casf_codes(casf_root: str) -> List[str]:
    core_file = os.path.join(casf_root, "power_scoring", "CoreSet.dat")
    codes: List[str] = []
    if os.path.isfile(core_file):
        with open(core_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                code = s.split()[0].lower()
                if len(code) == 4:
                    codes.append(code)
    if codes:
        return codes
    coreset = os.path.join(casf_root, "coreset")
    if not os.path.isdir(coreset):
        return []
    return sorted(name.lower() for name in os.listdir(coreset) if len(name) == 4 and os.path.isdir(os.path.join(coreset, name)))


def _read_sdf_atoms_coords(path: str) -> Tuple[List[str], np.ndarray]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    if len(lines) < 4:
        raise ValueError(f"SDF too short: {path}")
    counts_line = lines[3]
    counts = counts_line.split()
    if not counts:
        raise ValueError(f"SDF missing counts line: {path}")
    try:
        n_atoms = int(counts_line[0:3])
    except ValueError:
        n_atoms = int(counts[0])
    atoms: List[str] = []
    coords: List[Tuple[float, float, float]] = []
    for line in lines[4 : 4 + n_atoms]:
        sp = line.split()
        if len(sp) < 4:
            continue
        coords.append((float(sp[0]), float(sp[1]), float(sp[2])))
        atoms.append(sp[3])
    if len(atoms) != n_atoms:
        raise ValueError(f"SDF atom count mismatch: expected {n_atoms}, got {len(atoms)} in {path}")
    return atoms, np.asarray(coords, dtype=np.float32)


def _normalize_pdb_element(raw: str) -> str:
    s = raw.strip()
    if not s:
        return ""
    return s[0].upper() + s[1:].lower()


def _infer_pdb_element(line: str) -> str:
    elem = _normalize_pdb_element(line[76:78] if len(line) >= 78 else "")
    if elem:
        return elem
    atom_name = line[12:16].strip()
    letters = "".join(ch for ch in atom_name.lstrip("0123456789") if ch.isalpha())
    if not letters:
        return ""
    return letters[0].upper() + (letters[1].lower() if len(letters) > 1 and line.startswith("HETATM") else "")


def _read_pdb_atoms_coords(path: str, remove_h: bool = True) -> Tuple[List[str], np.ndarray]:
    atoms: List[str] = []
    coords: List[Tuple[float, float, float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not (line.startswith("ATOM  ") or line.startswith("HETATM")):
                continue
            altloc = line[16:17] if len(line) > 16 else " "
            if altloc not in (" ", "A"):
                continue
            elem = _infer_pdb_element(line)
            if not elem or (remove_h and elem in ("H", "D")):
                continue
            try:
                xyz = (float(line[30:38]), float(line[38:46]), float(line[46:54]))
            except ValueError:
                continue
            atoms.append(elem)
            coords.append(xyz)
    if not atoms:
        raise ValueError(f"PDB has no atoms: {path}")
    return atoms, np.asarray(coords, dtype=np.float32)


def _mol2_atom_element(atom_name: str, atom_type: str) -> str:
    base = (atom_type.split(".", 1)[0] or atom_name).strip()
    letters = "".join(ch for ch in base if ch.isalpha())
    if not letters:
        letters = "".join(ch for ch in atom_name if ch.isalpha())
    if not letters:
        return "OTHER"
    if len(letters) >= 2 and letters[:2].upper() in {"CL", "BR", "NA", "CA", "FE", "ZN", "MG", "MN", "CU", "CO", "NI"}:
        return letters[:2].title()
    return letters[0].upper()


def _read_multimol2_poses(path: str) -> Dict[str, Tuple[List[str], np.ndarray]]:
    poses: Dict[str, Tuple[List[str], np.ndarray]] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    i = 0
    while i < len(lines):
        if lines[i].strip().upper() != "@<TRIPOS>MOLECULE":
            i += 1
            continue
        name = lines[i + 1].strip() if i + 1 < len(lines) else f"pose_{len(poses)}"
        i += 2
        while i < len(lines) and lines[i].strip().upper() != "@<TRIPOS>ATOM":
            i += 1
        if i >= len(lines):
            break
        i += 1
        atoms: List[str] = []
        coords: List[Tuple[float, float, float]] = []
        while i < len(lines) and not lines[i].startswith("@<TRIPOS>"):
            sp = lines[i].split()
            if len(sp) >= 6:
                atoms.append(_mol2_atom_element(sp[1], sp[5]))
                coords.append((float(sp[2]), float(sp[3]), float(sp[4])))
            i += 1
        if atoms:
            poses[name] = (atoms, np.asarray(coords, dtype=np.float32))
    return poses


def _read_rmsd_dat(path: str) -> Dict[str, float]:
    rmsd: Dict[str, float] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            sp = s.split()
            if len(sp) < 2:
                continue
            try:
                rmsd[sp[0]] = float(sp[1])
            except ValueError:
                continue
    return rmsd


class CASF2016DockingDataset(Dataset):
    """Direct CASF-2016 docking-power dataset backed by coreset + decoys_docking files."""

    candidate_source = "casf2016"
    pool_mode = True

    def __init__(
        self,
        casf_root: str,
        rmsd_positive_thr: float = 2.0,
        max_decoys_per_complex: int = 0,
        min_decoys_per_complex: int = 1,
        codes: List[str] | None = None,
    ) -> None:
        self.casf_root = _as_existing_path(casf_root)
        self.rmsd_positive_thr = float(rmsd_positive_thr)
        self.max_decoys_per_complex = int(max(0, max_decoys_per_complex))
        self.min_decoys_per_complex = int(max(0, min_decoys_per_complex))
        self._complexes = self._load_complexes(codes)
        if not self._complexes:
            raise ValueError(f"CASF-2016 dataset is empty under {self.casf_root}")
        self._flat: List[Tuple[int, int]] = []
        self._groups: List[List[int]] = []
        flat_i = 0
        for ci, c in enumerate(self._complexes):
            group: List[int] = []
            for pi in range(len(c.poses)):
                self._flat.append((ci, pi))
                group.append(flat_i)
                flat_i += 1
            self._groups.append(group)

    def _load_complexes(self, codes: List[str] | None) -> List[_CasfComplex]:
        wanted = [c.lower() for c in codes] if codes else _read_casf_codes(self.casf_root)
        out: List[_CasfComplex] = []
        for code in wanted:
            cdir = os.path.join(self.casf_root, "coreset", code)
            sdf = os.path.join(cdir, f"{code}_ligand.sdf")
            pocket = os.path.join(cdir, f"{code}_pocket.pdb")
            decoys = os.path.join(self.casf_root, "decoys_docking", f"{code}_decoys.mol2")
            rmsd_dat = os.path.join(self.casf_root, "decoys_docking", f"{code}_rmsd.dat")
            if not (os.path.isfile(sdf) and os.path.isfile(pocket) and os.path.isfile(decoys) and os.path.isfile(rmsd_dat)):
                continue
            lig_atoms, native = _read_sdf_atoms_coords(sdf)
            pkt_atoms, pkt_coords = _read_pdb_atoms_coords(pocket, remove_h=True)
            decoy_map = _read_multimol2_poses(decoys)
            rmsd_map = _read_rmsd_dat(rmsd_dat)
            decoy_poses: List[_CasfPose] = []
            for pose_id, rmsd_val in rmsd_map.items():
                if pose_id.endswith("_ligand"):
                    continue
                item = decoy_map.get(pose_id)
                if item is None:
                    continue
                _mol2_atoms, coords = item
                # mol2 与 coreset SDF 重原子数不一致时无法与 crystal holo 逐原子对齐，跳过以免 refine/RMSD 崩溃。
                if int(coords.shape[0]) != int(native.shape[0]):
                    continue
                # 与 native 共用 SDF 拓扑/元素列，仅用 decoy 坐标（与 CASF docking-power 常用设定一致）。
                decoy_poses.append(_CasfPose(code, pose_id, lig_atoms, coords, float(rmsd_val), False))
            decoy_poses.sort(key=lambda p: p.candidate_id)
            if self.max_decoys_per_complex > 0:
                decoy_poses = decoy_poses[: self.max_decoys_per_complex]
            if len(decoy_poses) < self.min_decoys_per_complex:
                continue
            poses = [_CasfPose(code, f"{code}_ligand", lig_atoms, native, 0.0, True)] + decoy_poses
            out.append(_CasfComplex(code, native, pkt_atoms, pkt_coords, poses))
        return out

    def set_epoch(self, _epoch: int) -> None:
        return

    def group_flat_indices(self) -> List[List[int]]:
        return [list(g) for g in self._groups]

    def __len__(self) -> int:
        return len(self._flat)

    def __getitem__(self, idx: int) -> PoseSample:
        ci, pi = self._flat[int(idx)]
        c = self._complexes[ci]
        pose = c.poses[pi]
        lig = Data(x=_to_atom_index(pose.atoms), pos=torch.from_numpy(pose.coords).float())
        pkt = Data(x=_to_atom_index(c.pocket_atoms), pos=torch.from_numpy(c.pocket_coords).float())
        label = 1.0 if float(pose.rmsd) <= self.rmsd_positive_thr else 0.0
        return PoseSample(
            lig=lig,
            pocket=pkt,
            holo=torch.from_numpy(c.native_coords).float(),
            holo_pocket=torch.from_numpy(c.pocket_coords).float(),
            score_label=label,
            rmsd=float(pose.rmsd),
            complex_id=c.complex_id,
            complex_index=int(ci),
            candidate_index=int(pi),
            is_native=bool(pose.is_native),
        )


def _load_score_model(ckpt_path: str, device: torch.device, unified_init: str, no_unified_init: bool) -> PoseScoreModel:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = PoseScoreModel(DockingBackbone()).to(device)
    if (not no_unified_init) and unified_init and os.path.isfile(unified_init):
        model.backbone.load_towers_from_unified_checkpoint(unified_init, strict=False)
    model.load_state_dict(ckpt["model"], strict=False)
    model.eval()
    return model


@torch.no_grad()
def _collect_logits(
    model: PoseScoreModel,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    eval_micro_batch: int,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, List[str]]:
    logits_all: List[torch.Tensor] = []
    labels_all: List[torch.Tensor] = []
    rmsd_all: List[torch.Tensor] = []
    cidx_all: List[torch.Tensor] = []
    native_all: List[torch.Tensor] = []
    cid_rows: List[str] = []
    for batch in loader:
        y = batch["pose_label"]
        mb = int(eval_micro_batch)
        if mb <= 0:
            lig = batch["lig"].to(device, non_blocking=True)
            pkt = batch["pocket"].to(device, non_blocking=True)
            with amp.autocast(device.type, enabled=use_amp):
                out = model(lig, pkt)
            logits_all.append(out["pose_score_logits"].float().cpu())
        else:
            lig_list = batch["lig"].to_data_list()
            pkt_list = batch["pocket"].to_data_list()
            if len(lig_list) != len(pkt_list):
                raise RuntimeError("lig/pocket batch size mismatch in eval")
            chunk_logits: List[torch.Tensor] = []
            for st in range(0, len(lig_list), mb):
                ed = min(st + mb, len(lig_list))
                lig_sub = GeoBatch.from_data_list(lig_list[st:ed]).to(device, non_blocking=True)
                pkt_sub = GeoBatch.from_data_list(pkt_list[st:ed]).to(device, non_blocking=True)
                with amp.autocast(device.type, enabled=use_amp):
                    out = model(lig_sub, pkt_sub)
                chunk_logits.append(out["pose_score_logits"].float().cpu())
            logits_all.append(torch.cat(chunk_logits, dim=0) if chunk_logits else torch.empty(0))
        labels_all.append(y.float().cpu())
        rmsd_all.append(batch["rmsd"].float().cpu())
        cidx_all.append(batch["complex_index"].long().cpu())
        native_all.append(batch.get("is_native", torch.zeros_like(y)).float().cpu())
        cid_rows.extend(list(batch["complex_id"]))
    logits = torch.cat(logits_all, dim=0) if logits_all else torch.empty(0)
    labels = torch.cat(labels_all, dim=0) if labels_all else torch.empty(0)
    rmsd = torch.cat(rmsd_all, dim=0) if rmsd_all else torch.empty(0)
    cidx = torch.cat(cidx_all, dim=0) if cidx_all else torch.empty(0, dtype=torch.long)
    is_native = torch.cat(native_all, dim=0) if native_all else torch.zeros_like(labels)
    return logits, labels, rmsd, cidx, is_native, cid_rows


def _per_complex_rows(
    logits: torch.Tensor,
    rmsd: torch.Tensor,
    complex_index: torch.Tensor,
    is_native: torch.Tensor,
    complex_ids: List[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    uniq = torch.unique(complex_index)
    for u in uniq.tolist():
        m = complex_index == int(u)
        s = logits[m].float()
        r = rmsd[m]
        nm = is_native[m]
        first_i = int(torch.nonzero(m, as_tuple=False)[0].item())
        cid = str(complex_ids[first_i])
        if float(nm.sum().item()) < 0.5:
            rows.append({"complex_id": cid, "lm_db_group_index": int(u), "native_rank": None, "n_cand": int(s.numel())})
            continue
        idxs = torch.nonzero(nm > 0.5, as_tuple=False).squeeze(-1)
        if idxs.numel() != 1:
            rows.append(
                {
                    "complex_id": cid,
                    "lm_db_group_index": int(u),
                    "native_rank": None,
                    "n_cand": int(s.numel()),
                    "note": f"is_native count={int(idxs.numel())} (期望 1)",
                }
            )
            continue
        ni = int(idxs.item())
        # ni 为当前子张量内的相对下标
        order = torch.argsort(s, descending=True)
        rank = int((order == ni).nonzero(as_tuple=True)[0].item()) + 1
        top1_i = int(order[0].item())
        rows.append(
            {
                "complex_id": cid,
                "lm_db_group_index": int(u),
                "n_cand": int(s.numel()),
                "native_rank": rank,
                "native_top1": rank == 1,
                "top1_rmsd": float(r[top1_i].item()),
                "native_rmsd": float(r[ni].item()),
                "best_rmsd_in_pool": float(r.min().item()),
            }
        )
    return rows


def _mean_spearman_score_neg_rmsd(logits: torch.Tensor, rmsd: torch.Tensor, complex_index: torch.Tensor) -> float:
    """每个 complex 内：score 与 (-RMSD) 的 Spearman；再对可用 complex 取平均。"""
    corrs: List[float] = []
    uniq = torch.unique(complex_index)
    for u in uniq.tolist():
        m = complex_index == int(u)
        x = logits[m].double()
        y = (-rmsd[m]).double()
        n = int(x.numel())
        if n < 3:
            continue

        def _rank(t: torch.Tensor) -> torch.Tensor:
            # 平均秩处理并列
            vals, inv, counts = torch.unique(t, sorted=True, return_inverse=True, return_counts=True)
            ranks = torch.zeros_like(t, dtype=torch.double)
            pos = 0
            for k in range(vals.numel()):
                c = int(counts[k].item())
                avg_rank = pos + 1 + (c - 1) / 2.0
                ranks[inv == k] = avg_rank
                pos += c
            return ranks

        rx = _rank(x)
        ry = _rank(y)
        rx = rx - rx.mean()
        ry = ry - ry.mean()
        denom = rx.std(unbiased=False) * ry.std(unbiased=False)
        if float(denom.item()) < 1e-12:
            continue
        corrs.append(float((rx * ry).mean().item() / denom.item()))
    if not corrs:
        return float("nan")
    return float(sum(corrs) / len(corrs))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="评测 PoseScore：native(holo) 在 decoy 池中是否 logit 排名第 1（CASF docking power 风格，仅打分不 refine）"
    )
    p.add_argument("--score_ckpt", type=str, required=True, help="train_pose_score.py 保存的 .pt")
    p.add_argument(
        "--lmdb",
        type=str,
        default="",
        help="CASF（或同类）LMDB 路径；指定后使用旧 LMDB 评估路径",
    )
    p.add_argument(
        "--casf_root",
        type=str,
        default="docking/data/CASF-2016",
        help="CASF-2016 原始目录，需包含 coreset 与 decoys_docking；--lmdb 为空时默认使用",
    )
    p.add_argument(
        "--casf_codes",
        type=str,
        default="",
        help="可选：逗号分隔 PDB code 子集，例如 3ge7,3bv9；空则读取 power_scoring/CoreSet.dat",
    )
    p.add_argument(
        "--data_root",
        type=str,
        default="docking/data/protein_ligand_binding_pose_prediction",
        help="兼容旧用法：若 --lmdb 与 --casf_root 均不可用，则在此目录探测 CASF LMDB 文件名",
    )
    p.add_argument("--gpu", type=int, default=None)
    p.add_argument("--amp", action="store_true")
    p.add_argument("--batch_size", type=int, default=8, help="仅非 complex-batching 时使用")
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--complexes_per_batch", type=int, default=1, help="pool 模式下每步拼几个 complex（显存紧保持 1）")
    p.add_argument("--eval_micro_batch", type=int, default=16, help="评测前向按 pose 分块；<=0 表示不分块")
    p.add_argument("--eval_topk", type=int, default=5)
    p.add_argument("--hit_rmsd_thr", type=float, default=-1.0, help="<=0 时用 checkpoint 内 rmsd_positive_thr 或 2.0")
    p.add_argument("--unified_init", type=str, default=_default_unified_init())
    p.add_argument("--no_unified_init", action="store_true")
    p.add_argument("--output_json", type=str, default="", help="可选：写出每 complex native_rank 等")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--candidate_source",
        type=str,
        default="",
        choices=["", "legacy", "stored", "stored_plus_native", "random_perturb", "mixed"],
        help="空=优先用 checkpoint 内保存值，否则 stored_plus_native",
    )
    p.add_argument(
        "--native_pose_candidate",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="仅 legacy：candidate0 为 holo（与训练 --native_pose_train 一致）",
    )
    p.add_argument("--shuffle_within_complex", action="store_true", help="pool 模式：打乱组内顺序再评测（默认关，可复现）")
    p.add_argument("--min_decoys_per_complex", type=int, default=-1, help="<0 则用 checkpoint 或 1")
    p.add_argument("--max_decoys_per_complex", type=int, default=-1, help="<0 则用 checkpoint 或 0 表示不截断")
    return p.parse_args()


def _resolve_casf_lmdb(args: argparse.Namespace) -> str:
    if str(args.lmdb).strip():
        return _as_existing_path(str(args.lmdb).strip())
    root = _as_existing_path(str(args.data_root).strip())
    candidates = [
        os.path.join(root, "casf.lmdb"),
        os.path.join(root, "casf2016_core.lmdb"),
        os.path.join(root, "casf_core.lmdb"),
        os.path.join(root, "CASF2016_core.lmdb"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    raise FileNotFoundError(
        "未指定 --lmdb，--casf_root 也不可用，且在 data_root 下未找到 casf.lmdb / casf2016_core.lmdb 等。\n"
        "请传入 CASF-2016 原始目录，例如 --casf_root docking/data/CASF-2016，"
        "或传入旧格式 LMDB：--lmdb <path>.lmdb"
    )


def _resolve_eval_dataset(args: argparse.Namespace, rmsd_thr: float, min_d: int, max_d: int) -> Tuple[Any, str]:
    if str(args.lmdb).strip():
        return None, _resolve_casf_lmdb(args)
    casf_root = _as_existing_path(str(args.casf_root).strip())
    if casf_root and os.path.isdir(casf_root):
        codes = [c.strip().lower() for c in str(args.casf_codes).split(",") if c.strip()]
        ds = CASF2016DockingDataset(
            casf_root,
            rmsd_positive_thr=rmsd_thr,
            max_decoys_per_complex=max_d,
            min_decoys_per_complex=min_d,
            codes=codes or None,
        )
        return ds, casf_root
    return None, _resolve_casf_lmdb(args)


def main() -> None:
    args = parse_args()
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    dev = _device(args.gpu)

    ck_meta = torch.load(args.score_ckpt, map_location="cpu", weights_only=False)
    saved: Dict[str, Any] = dict(ck_meta.get("args") or {})

    cand_src = str(args.candidate_source).strip()
    if not cand_src:
        cand_src = str(saved.get("candidate_source", "stored_plus_native")).strip().lower()
    if cand_src == "mixed":
        cand_src = "legacy"

    min_d = int(args.min_decoys_per_complex)
    if min_d < 0:
        min_d = int(saved.get("min_decoys_per_complex", 1))
    max_d = int(args.max_decoys_per_complex)
    if max_d < 0:
        max_d = int(saved.get("max_decoys_per_complex", 0))

    cpc = int(saved.get("candidates_per_complex", 8))
    rmsd_thr = float(saved.get("rmsd_positive_thr", 2.0))
    hit_thr = float(args.hit_rmsd_thr)
    if hit_thr <= 0:
        hit_thr = rmsd_thr

    raw_ds, data_path = _resolve_eval_dataset(args, rmsd_thr, min_d, max_d)
    if raw_ds is not None:
        ds = raw_ds
        print(f"device={dev} casf_root={data_path}")
    else:
        lmdb_path = data_path
        if not os.path.isfile(lmdb_path):
            raise FileNotFoundError(lmdb_path)
        print(f"device={dev} lmdb={lmdb_path}")
        ds = PoseLmdbDataset(
            lmdb_path,
            seed=int(args.seed),
            max_samples=None,
            candidates_per_complex=cpc,
            rmsd_positive_thr=rmsd_thr,
            random_decoy_prob=0.0,
            native_pose_candidate=bool(args.native_pose_candidate),
            pose_label_mode="rmsd",
            candidate_source=cand_src,
            shuffle_within_complex=bool(args.shuffle_within_complex),
            min_decoys_per_complex=min_d,
            max_decoys_per_complex=max_d,
        )
    ds.set_epoch(0)
    print(
        f"dataset: candidate_source={ds.candidate_source} pool_mode={ds.pool_mode} "
        f"n_groups={len(ds.group_flat_indices())} len_flat={len(ds)}"
    )
    if (
        not ds.pool_mode
        and str(ds.candidate_source).lower() == "legacy"
        and not bool(args.native_pose_candidate)
    ):
        print(
            "warning: 当前为 legacy 且未开启 --native-pose-candidate，"
            "候选槽位通常来自 LMDB coordinates / 扰动补洞，**不把** holo_coordinates 当作可打分 pose；"
            "因此 is_native 全为 0，native_top1_rate / mean_native_rank 会恒为 0（属预期）。\n"
            "若 LMDB 含 holo + decoy 列表（例如 build_casf_core_lmdb_from_sdf_pdb.py 生成），"
            "请改用: --candidate_source stored_plus_native [--max_decoys_per_complex 48]"
        )

    nw = max(0, int(args.num_workers))
    dl_kw: Dict[str, Any] = {
        "num_workers": nw,
        "pin_memory": dev.type == "cuda",
        "collate_fn": collate_pose_samples,
    }
    if nw > 0:
        dl_kw["persistent_workers"] = True
        dl_kw["prefetch_factor"] = 2
        dl_kw["worker_init_fn"] = _dataloader_worker_init

    if str(ds.candidate_source).lower() == "casf2016":
        groups = ds.group_flat_indices()
        max_c = max(len(g) for g in groups) if groups else 1
        eval_k = max(1, min(int(args.eval_topk), max_c))
        loader = DataLoader(ds, batch_size=max(1, int(args.batch_size)), shuffle=False, **dl_kw)
    elif ds.pool_mode:
        groups = ds.group_flat_indices()
        max_c = max(len(g) for g in groups) if groups else 1
        eval_k = max(1, min(int(args.eval_topk), max_c))
        bsampler = PoseGroupBatchSampler(
            groups,
            complexes_per_batch=max(1, int(args.complexes_per_batch)),
            shuffle=False,
            seed=int(args.seed),
        )
        loader = DataLoader(ds, batch_sampler=bsampler, **dl_kw)
    else:
        eval_k = max(1, int(args.eval_topk))
        if eval_k > ds.candidates_per_complex:
            eval_k = ds.candidates_per_complex
        loader = DataLoader(ds, batch_size=int(args.batch_size), shuffle=False, **dl_kw)

    model = _load_score_model(args.score_ckpt, dev, args.unified_init, bool(args.no_unified_init))
    use_amp = bool(args.amp and dev.type == "cuda")

    logits, labels, rmsd, cidx, is_native, cids = _collect_logits(
        model,
        loader,
        dev,
        use_amp,
        eval_micro_batch=int(args.eval_micro_batch),
    )
    if logits.numel() == 0:
        raise RuntimeError("未收集到任何 logits，请检查 LMDB 与 candidate_source")

    vm = evaluate_pose_score_from_logits(
        logits,
        labels,
        rmsd=rmsd,
        complex_index=cidx,
        topk=eval_k,
        hit_rmsd_thr=hit_thr,
        is_native=is_native,
    )
    rho = _mean_spearman_score_neg_rmsd(logits, rmsd, cidx)

    print(
        f"native_top1_rate={vm.get('native_top1_rate', 0.0):.4f} "
        f"mean_native_rank={vm.get('mean_native_rank', 0.0):.4f} "
        f"median_native_rank={vm.get('median_native_rank', 0.0):.4f}"
    )
    print(
        f"top1_rmsd(mean)={vm.get('top1_rmsd', 0.0):.4f} "
        f"top{eval_k}_hit_rate={vm.get('topk_hit_rate', 0.0):.4f} "
        f"best_top{eval_k}_rmsd={vm.get('best_of_topk_rmsd', 0.0):.4f} "
        f"(hit_rmsd_thr={hit_thr})"
    )
    print(f"mean_spearman(score, -rmsd)_per_complex={rho:.4f}")

    if str(args.output_json).strip():
        per_rows = _per_complex_rows(logits, rmsd, cidx, is_native, cids)
        out = {
            "data": data_path,
            "score_ckpt": args.score_ckpt,
            "candidate_source": ds.candidate_source,
            "summary": {k: float(v) for k, v in vm.items()},
            "mean_spearman_score_neg_rmsd": rho,
            "per_complex": per_rows,
        }
        outp = str(args.output_json).strip()
        os.makedirs(os.path.dirname(outp) or ".", exist_ok=True)
        with open(outp, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)
        print(f"saved: {outp}")


if __name__ == "__main__":
    main()
