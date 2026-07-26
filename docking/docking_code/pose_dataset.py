from __future__ import annotations

import math
import random
from dataclasses import dataclass
from statistics import median
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Batch, Data

from data.lmdb_dataset import LMDBDataset
from docking.docking_code.geometry import per_graph_rmsd
from utils.molecular_utils import ATOM_TYPE_DICT


_ELEMENT_2CH = {"CL", "BR", "NA", "CA", "FE", "ZN", "MG", "MN", "CU", "CO", "NI", "LI", "AL", "SI", "SE", "AS", "HG", "SN", "AU", "GD", "CR"}


def _normalize_element(tok: str) -> str:
    t = str(tok).strip()
    if not t:
        return "OTHER"
    u = t.upper()
    if len(u) >= 2 and u[:2] in _ELEMENT_2CH:
        s = u[:2].title()
        return s if s in ATOM_TYPE_DICT else "OTHER"
    s = u[:1].upper()
    return s if s in ATOM_TYPE_DICT else "OTHER"


def _to_atom_index(tokens: Sequence[Any]) -> Tensor:
    out: List[int] = []
    for x in tokens:
        if isinstance(x, (int, np.integer)):
            v = int(x)
            if 0 <= v < len(ATOM_TYPE_DICT):
                out.append(v)
            else:
                out.append(ATOM_TYPE_DICT["OTHER"])
        else:
            out.append(ATOM_TYPE_DICT.get(_normalize_element(str(x)), ATOM_TYPE_DICT["OTHER"]))
    return torch.tensor(out, dtype=torch.long)


def _first_xyz(arr: Any) -> np.ndarray:
    """解析配体/口袋坐标为 (N, 3)。

    不再对「外层 list 的第一个元素」做启发式剥离：若 holo 为 ``[[x,y,z], ...]`` 的 list，
    旧逻辑会把整块坐标误当成多构象而只取 ``arr[0]``，得到 (1,3)，导致 RMSD 广播失真。
    支持：``(N,3)``、扁平 ``(3N,)``、多构象 ``(K,N,3)``（取第一个构象）。
    """
    x = np.asarray(arr, dtype=np.float32)
    if x.ndim == 3 and x.shape[-1] == 3:
        x = x[0]
    if x.ndim == 1 and x.size % 3 == 0:
        x = x.reshape(-1, 3)
    if x.ndim != 2 or x.shape[1] != 3:
        raise ValueError(f"expect (N,3) coordinates, got shape={tuple(x.shape)}")
    return x


def _normalize_pose_by_pocket_center(
    cand: np.ndarray,
    holo: np.ndarray,
    pocket: np.ndarray,
    holo_pocket: np.ndarray,
    enabled: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not bool(enabled):
        return cand, holo, pocket, holo_pocket
    center = np.asarray(pocket, dtype=np.float32).mean(axis=0, keepdims=True)
    return (
        np.asarray(cand, dtype=np.float32) - center,
        np.asarray(holo, dtype=np.float32) - center,
        np.asarray(pocket, dtype=np.float32) - center,
        np.asarray(holo_pocket, dtype=np.float32) - center,
    )


def _coord_candidates(raw: Any) -> List[Any]:
    """将 LMDB 的 coordinates 字段统一为候选列表。

    兼容以下常见格式：
    - list/tuple: [cand0, cand1, ...]
    - ndarray (K,N,3): K 个候选
    - ndarray (N,3): 1 个候选
    - ndarray(object) 1D: 每个元素一个候选
    其他格式返回空列表。
    """
    if isinstance(raw, list):
        return raw
    if isinstance(raw, tuple):
        return list(raw)
    if raw is None:
        return []
    try:
        x = np.asarray(raw)
    except Exception:
        return []
    if x.ndim == 3 and x.shape[-1] == 3:
        return [x[i] for i in range(int(x.shape[0]))]
    if x.ndim == 2 and x.shape[-1] == 3:
        return [x]
    if x.ndim == 1 and x.dtype == object:
        return list(raw)
    return []


def _stored_candidate_rmsd(d: Dict[str, Any], decoy_idx: int) -> Optional[float]:
    """读取与 ``coordinates[decoy_idx]`` 对齐的预计算 RMSD。

    新的 docking-decoy LMDB 会存 ``candidate_rmsd``；同时兼容几个常见别名。
    若字段不存在、越界或无法转成有限浮点数，则返回 ``None``，调用方回退到坐标 RMSD。
    """
    if int(decoy_idx) < 0:
        return None
    for key in ("candidate_rmsd", "decoy_rmsd", "coordinates_rmsd", "rmsd_list"):
        vals = d.get(key)
        if vals is None:
            continue
        try:
            if int(decoy_idx) >= len(vals):
                continue
            v = float(vals[int(decoy_idx)])
        except Exception:
            continue
        if math.isfinite(v):
            return v
    return None


def _candidate_rmsd_for_bucket(d: Dict[str, Any], coord_list: Sequence[Any], decoy_idx: int) -> Optional[float]:
    stored = _stored_candidate_rmsd(d, int(decoy_idx))
    if stored is not None:
        return stored
    try:
        holo = _first_xyz(d["holo_coordinates"])
        cand = _first_xyz(coord_list[int(decoy_idx)])
    except Exception:
        return None
    if cand.shape != holo.shape:
        return None
    try:
        val = float(np.sqrt(np.mean((cand.astype(np.float32) - holo.astype(np.float32)) ** 2) * 3.0))
    except Exception:
        return None
    return val if math.isfinite(val) else None


def _quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-8)
    s = math.sin(angle * 0.5)
    return np.asarray([math.cos(angle * 0.5), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float32)


def _quat_to_rot_np(q: np.ndarray) -> np.ndarray:
    q = q / (np.linalg.norm(q) + 1e-8)
    w, x, y, z = q
    return np.asarray(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float32,
    )


def _rigid_perturb(coords: np.ndarray, rot_deg: float, trans: float, atom_jitter: float) -> np.ndarray:
    """在 holo 上生成随机 decoy（numpy 几何扰动，非 RDKit 构象采样）。

    分布说明（近似）：
    - 旋转角：在 [-rot_deg, +rot_deg] 上**均匀**采样；
    - 旋转轴：由高斯向量归一化得到，轴方向在球面上近似均匀；
    - 平移：方向同上近似球面均匀，**模长在 [0, trans] 上均匀**；
    - 原子抖动：对每个坐标加 **N(0, atom_jitter^2)**，不是均匀分布。
    """
    c = coords.mean(axis=0, keepdims=True)
    axis = np.random.randn(3).astype(np.float32)
    angle = np.deg2rad(np.random.uniform(-rot_deg, rot_deg)).astype(np.float32)
    r = _quat_to_rot_np(_quat_from_axis_angle(axis, float(angle)))
    t_dir = np.random.randn(3).astype(np.float32)
    t = (t_dir / (np.linalg.norm(t_dir) + 1e-8)) * np.random.uniform(0.0, trans)
    out = (coords - c) @ r.T + c + t[None, :]
    if atom_jitter > 0:
        out = out + np.random.normal(0.0, atom_jitter, size=out.shape).astype(np.float32)
    return out.astype(np.float32)


@dataclass
class PoseSample:
    lig: Data
    pocket: Data
    holo: Tensor
    holo_pocket: Tensor
    score_label: float
    rmsd: float
    complex_id: str
    complex_index: int
    candidate_index: int
    is_native: bool = False


class PoseLmdbDataset(Dataset):
    """LMDB 复合物展开为 pose 候选。

    - **legacy / mixed**：固定 ``candidates_per_complex``；不足时用 ``_rigid_perturb`` 补齐（与旧行为一致）。
    - **stored**：仅用 LMDB ``coordinates`` 中 decoy，**不**用刚体扰动补齐；每 complex 候选数可变。
    - **stored_plus_native**：``holo + decoys``，贴近 CASF docking power 候选族；decoy 数不足则跳过该 complex。
    - **random_perturb**：仅刚体扰动假 decoy（消融/调试）。

    调试用 ``--val_native_sanity`` 等说明见类内注释（验证无近 native 时指标含义）。
    """

    def __init__(
        self,
        lmdb_path: str,
        max_samples: Optional[int] = None,
        candidates_per_complex: int = 6,
        rmsd_positive_thr: float = 1.0,
        rot_deg: float = 35.0,
        trans: float = 3.5,
        atom_jitter: float = 0.1,
        seed: int = 0,
        native_pose_candidate: bool = False,
        pose_label_mode: str = "rmsd",
        random_decoy_prob: float = 0.0,
        candidate_source: str = "legacy",
        shuffle_within_complex: bool = False,
        min_decoys_per_complex: int = 1,
        max_decoys_per_complex: int = 0,
        random_sample_decoys_per_epoch: bool = False,
        normalize_by_pocket_center: bool = False,
        decoy_bucket_sampling: bool = False,
        bucket_near_max: float = 6.0,
        bucket_hard_max: float = 15.0,
        near_decoys_per_complex: int = 2,
        hard_decoys_per_complex: int = 6,
        far_decoys_per_complex: int = 2,
        min_stored_direct_decoys_per_complex: int = 0,
        stored_direct_rmsd_cutoff: float = 15.0,
    ) -> None:
        src = str(candidate_source).strip().lower()
        if src == "mixed":
            src = "legacy"
        if src not in ("legacy", "stored", "stored_plus_native", "random_perturb"):
            raise ValueError(
                f"candidate_source must be legacy|stored|stored_plus_native|random_perturb|mixed, got {candidate_source!r}"
            )
        self.candidate_source = src
        self.shuffle_within_complex = bool(shuffle_within_complex)
        self.min_decoys_per_complex = int(max(0, min_decoys_per_complex))
        self.max_decoys_per_complex = int(max(0, max_decoys_per_complex))
        self.random_sample_decoys_per_epoch = bool(random_sample_decoys_per_epoch)
        self.normalize_by_pocket_center = bool(normalize_by_pocket_center)
        self.decoy_bucket_sampling = bool(decoy_bucket_sampling)
        self.bucket_near_max = float(max(0.0, bucket_near_max))
        self.bucket_hard_max = float(max(self.bucket_near_max, bucket_hard_max))
        self.near_decoys_per_complex = int(max(0, near_decoys_per_complex))
        self.hard_decoys_per_complex = int(max(0, hard_decoys_per_complex))
        self.far_decoys_per_complex = int(max(0, far_decoys_per_complex))
        self.min_stored_direct_decoys_per_complex = int(max(0, min_stored_direct_decoys_per_complex))
        self.stored_direct_rmsd_cutoff = float(max(0.0, stored_direct_rmsd_cutoff))

        self._db = LMDBDataset(lmdb_path, max_samples=max_samples)
        self.candidates_per_complex = int(candidates_per_complex)
        self.rmsd_positive_thr = float(rmsd_positive_thr)
        self.rot_deg = float(rot_deg)
        self.trans = float(trans)
        self.atom_jitter = float(atom_jitter)
        self.rng = random.Random(seed)
        self.seed = int(seed)
        self.native_pose_candidate = bool(native_pose_candidate)
        self.pose_label_mode = str(pose_label_mode).strip().lower()
        if self.pose_label_mode not in ("rmsd", "native_first"):
            raise ValueError(f"pose_label_mode must be 'rmsd' or 'native_first', got {pose_label_mode!r}")
        self.random_decoy_prob = float(max(0.0, min(1.0, random_decoy_prob)))

        self.force_random_perturb = self.candidate_source == "random_perturb"
        self._group_db_indices: List[int] = []
        self._group_members: List[List[Tuple[bool, int]]] = []
        self._group_decoy_pools: List[List[int]] = []
        self._group_decoy_rmsds: List[List[Optional[float]]] = []
        self._group_flat_indices: List[List[int]] = []
        self._flat_specs: List[Tuple[int, bool, int]] = []

        if self.pool_mode:
            self._build_pool_indices()
            # _flat_specs 由 set_epoch -> _rebuild_flat_specs 填充；此处应检查 group 是否为空
            if len(self._group_db_indices) == 0:
                raise ValueError(
                    "candidate pool 为空：请检查 LMDB coordinates 是否满足 min_decoys_per_complex，"
                    "或改用 --candidate_source legacy"
                )
            self.set_epoch(0)
        elif self.shuffle_within_complex:
            print("warning: --shuffle_within_complex 仅对 stored/stored_plus_native 有效，已忽略")

    @property
    def pool_mode(self) -> bool:
        return self.candidate_source in ("stored", "stored_plus_native")

    def _build_pool_indices(self) -> None:
        self._group_db_indices = []
        self._group_members = []
        self._group_decoy_pools = []
        self._group_decoy_rmsds = []
        self._group_flat_indices = []
        max_d = self.max_decoys_per_complex if self.max_decoys_per_complex > 0 else None
        min_d = self.min_decoys_per_complex
        for db_i in range(len(self._db)):
            d = self._db[db_i]
            coord_list = _coord_candidates(d.get("coordinates", []))
            n_raw = len(coord_list)
            decoy_pool = list(range(n_raw))
            decoy_rmsds = [_candidate_rmsd_for_bucket(d, coord_list, j) for j in range(n_raw)]
            if self.min_stored_direct_decoys_per_complex > 0:
                n_direct = sum(
                    1
                    for r in decoy_rmsds
                    if r is not None and math.isfinite(float(r)) and float(r) <= self.stored_direct_rmsd_cutoff
                )
                if n_direct < self.min_stored_direct_decoys_per_complex:
                    continue
            n_use = n_raw if (self.decoy_bucket_sampling and self.random_sample_decoys_per_epoch) else min(n_raw, max_d or n_raw)
            if self.candidate_source == "stored":
                if n_raw < min_d:
                    continue
                members = [(False, j) for j in range(n_use)]
            else:
                if n_raw < min_d:
                    continue
                members = [(True, -1)] + [(False, j) for j in range(n_use)]
            self._group_db_indices.append(db_i)
            self._group_members.append(members)
            self._group_decoy_pools.append(decoy_pool)
            self._group_decoy_rmsds.append(decoy_rmsds)
        flat = 0
        for members in self._group_members:
            self._group_flat_indices.append(list(range(flat, flat + len(members))))
            flat += len(members)

    def _rebuild_flat_specs(self) -> None:
        self._flat_specs = []
        self._group_flat_indices = []
        flat = 0
        for gi, db_i in enumerate(self._group_db_indices):
            self._group_flat_indices.append(list(range(flat, flat + len(self._group_members[gi]))))
            for is_nat, dj in self._group_members[gi]:
                self._flat_specs.append((db_i, is_nat, dj))
            flat += len(self._group_members[gi])

    @staticmethod
    def _sample_from_candidates(cands: List[int], n_take: int, rng: random.Random) -> List[int]:
        n = int(max(0, n_take))
        if n <= 0 or not cands:
            return []
        if n >= len(cands):
            out = list(cands)
            rng.shuffle(out)
            return out
        return rng.sample(list(cands), n)

    def _bucket_sample_decoys(self, pool: List[int], rmsds: List[Optional[float]], n_take: int, rng: random.Random) -> List[int]:
        if n_take <= 0 or not pool:
            return []
        near: List[int] = []
        hard: List[int] = []
        far: List[int] = []
        unknown: List[int] = []
        for j in pool:
            r = rmsds[j] if 0 <= int(j) < len(rmsds) else None
            if r is None or not math.isfinite(float(r)):
                unknown.append(int(j))
            elif float(r) <= self.bucket_near_max:
                near.append(int(j))
            elif float(r) <= self.bucket_hard_max:
                hard.append(int(j))
            else:
                far.append(int(j))
        selected: List[int] = []
        selected.extend(self._sample_from_candidates(near, self.near_decoys_per_complex, rng))
        selected.extend(self._sample_from_candidates(hard, self.hard_decoys_per_complex, rng))
        selected.extend(self._sample_from_candidates(far, self.far_decoys_per_complex, rng))
        seen = set(selected)
        remaining = [j for j in pool if int(j) not in seen]
        remaining.sort(
            key=lambda j: (
                float("inf") if rmsds[j] is None or not math.isfinite(float(rmsds[j])) else float(rmsds[j]),
                int(j),
            )
        )
        if len(selected) < n_take:
            for j in remaining:
                selected.append(int(j))
                if len(selected) >= n_take:
                    break
        if len(selected) > n_take:
            selected = selected[:n_take]
        rng.shuffle(selected)
        return selected

    def set_epoch(self, epoch: int) -> None:
        if not self.pool_mode:
            return
        if self.random_sample_decoys_per_epoch and self.max_decoys_per_complex > 0:
            rng = random.Random(self.seed + int(epoch))
            for gi, members in enumerate(self._group_members):
                pool = self._group_decoy_pools[gi]
                n_take = min(int(self.max_decoys_per_complex), len(pool))
                if n_take <= 0:
                    sampled: List[int] = []
                elif self.decoy_bucket_sampling:
                    sampled = self._bucket_sample_decoys(pool, self._group_decoy_rmsds[gi], n_take, rng)
                elif n_take >= len(pool):
                    sampled = list(pool)
                    rng.shuffle(sampled)
                else:
                    sampled = rng.sample(pool, n_take)
                native = [(True, -1)] if self.candidate_source == "stored_plus_native" else []
                self._group_members[gi] = native + [(False, j) for j in sampled]
        if self.shuffle_within_complex:
            rng = random.Random(self.seed + int(epoch))
            for members in self._group_members:
                rng.shuffle(members)
        self._rebuild_flat_specs()

    def group_flat_indices(self) -> List[List[int]]:
        if not self.pool_mode:
            return [
                [b * self.candidates_per_complex + j for j in range(self.candidates_per_complex)]
                for b in range(len(self._db))
            ]
        return [list(x) for x in self._group_flat_indices]

    def max_candidates_in_any_group(self) -> int:
        groups = self.group_flat_indices()
        if not groups:
            return 1
        return max(len(g) for g in groups)

    def complex_indices_flat(self, db_idx: int) -> List[int]:
        if self.pool_mode:
            for gi, di in enumerate(self._group_db_indices):
                if di == db_idx:
                    return list(self._group_flat_indices[gi])
            return []
        return [db_idx * self.candidates_per_complex + j for j in range(self.candidates_per_complex)]

    def __len__(self) -> int:
        if self.pool_mode:
            return len(self._flat_specs)
        return len(self._db) * self.candidates_per_complex

    def _make_one_pool(self, d: Dict[str, Any], base_idx: int, is_native: bool, decoy_j: int) -> PoseSample:
        atoms = _to_atom_index(d["atoms"])
        pocket_atoms = _to_atom_index(d["pocket_atoms"])
        holo_np = _first_xyz(d["holo_coordinates"])
        pocket_np = _first_xyz(d["pocket_coordinates"])
        holo_pocket_np = _first_xyz(d.get("holo_pocket_coordinates", d["pocket_coordinates"]))
        n_lig = int(atoms.size(0))
        n_pkt = int(pocket_atoms.size(0))
        if int(holo_np.shape[0]) != n_lig:
            raise ValueError(
                f"holo_coordinates 原子数 {int(holo_np.shape[0])} != len(atoms)={n_lig} (LMDB index={base_idx})"
            )
        if int(pocket_np.shape[0]) != n_pkt or int(holo_pocket_np.shape[0]) != n_pkt:
            raise ValueError(
                f"pocket 原子数不一致: pocket_xyz={int(pocket_np.shape[0])}, "
                f"holo_pocket_xyz={int(holo_pocket_np.shape[0])}, len(pocket_atoms)={n_pkt} (LMDB index={base_idx})"
            )
        if is_native:
            cand = holo_np.copy()
            cand_idx_out = 0
        else:
            coord_list = _coord_candidates(d.get("coordinates", []))
            stored_rmsd: Optional[float] = None
            if decoy_j < 0 or decoy_j >= len(coord_list):
                raise IndexError(f"LMDB index={base_idx} decoy_j={decoy_j} 越界或 coordinates 非候选列表")
            else:
                cand = _first_xyz(coord_list[decoy_j])
                cand_idx_out = int(decoy_j) + 1
                stored_rmsd = _stored_candidate_rmsd(d, int(decoy_j))
        if int(cand.shape[0]) != n_lig:
            raise ValueError(
                f"decoy 与 holo 配体原子数不一致 (LMDB index={base_idx}, is_native={is_native}, decoy_j={decoy_j})"
            )
        cand, holo_np, pocket_np, holo_pocket_np = _normalize_pose_by_pocket_center(
            cand,
            holo_np,
            pocket_np,
            holo_pocket_np,
            self.normalize_by_pocket_center,
        )
        lig = Data(x=atoms, pos=torch.from_numpy(cand).float())
        pkt = Data(x=pocket_atoms, pos=torch.from_numpy(pocket_np).float())
        h = torch.from_numpy(holo_np).float()
        hp = torch.from_numpy(holo_pocket_np).float()
        rmsd = torch.sqrt(torch.mean((lig.pos - h) ** 2) * 3.0).item()
        if not is_native and "stored_rmsd" in locals() and stored_rmsd is not None:
            rmsd = float(stored_rmsd)
        if self.pose_label_mode == "native_first":
            label = 1.0 if is_native else 0.0
        else:
            label = 1.0 if rmsd <= self.rmsd_positive_thr else 0.0
        cid = str(d.get("pocket", d.get("smi", f"sample_{base_idx}")))
        return PoseSample(
            lig=lig,
            pocket=pkt,
            holo=h,
            holo_pocket=hp,
            score_label=label,
            rmsd=rmsd,
            complex_id=cid,
            complex_index=int(base_idx),
            candidate_index=int(cand_idx_out),
            is_native=bool(is_native),
        )

    def _make_one(self, d: Dict[str, Any], cand_idx: int, base_idx: int) -> PoseSample:
        atoms = _to_atom_index(d["atoms"])
        pocket_atoms = _to_atom_index(d["pocket_atoms"])
        holo = _first_xyz(d["holo_coordinates"])
        pocket = _first_xyz(d["pocket_coordinates"])
        holo_pocket = _first_xyz(d.get("holo_pocket_coordinates", d["pocket_coordinates"]))
        n_lig = int(atoms.size(0))
        n_pkt = int(pocket_atoms.size(0))
        if int(holo.shape[0]) != n_lig:
            raise ValueError(
                f"holo_coordinates 原子数 {int(holo.shape[0])} != len(atoms)={n_lig} "
                f"(LMDB index={base_idx})；常见于坐标解析错误或 LMDB 字段错位，会直接导致 RMSD 无意义"
            )
        if int(pocket.shape[0]) != n_pkt or int(holo_pocket.shape[0]) != n_pkt:
            raise ValueError(
                f"pocket 原子数不一致: pocket_xyz={int(pocket.shape[0])}, "
                f"holo_pocket_xyz={int(holo_pocket.shape[0])}, len(pocket_atoms)={n_pkt} (LMDB index={base_idx})"
            )
        coord_list = _coord_candidates(d.get("coordinates", []))
        if self.force_random_perturb:
            cand = _rigid_perturb(holo, self.rot_deg, self.trans, self.atom_jitter)
            if cand.shape[0] != atoms.size(0):
                cand = _rigid_perturb(holo, self.rot_deg, self.trans, self.atom_jitter)
            cand, holo_n, pocket_n, holo_pocket_n = _normalize_pose_by_pocket_center(
                cand,
                holo,
                pocket,
                holo_pocket,
                self.normalize_by_pocket_center,
            )
            lig = Data(x=atoms, pos=torch.from_numpy(cand).float())
            pkt = Data(x=pocket_atoms, pos=torch.from_numpy(pocket_n).float())
            h = torch.from_numpy(holo_n).float()
            rmsd = torch.sqrt(torch.mean((lig.pos - h) ** 2) * 3.0).item()
            label = 1.0 if rmsd <= self.rmsd_positive_thr else 0.0
            cid = str(d.get("pocket", d.get("smi", f"sample_{base_idx}")))
            hp = torch.from_numpy(holo_pocket_n).float()
            return PoseSample(
                lig=lig,
                pocket=pkt,
                holo=h,
                holo_pocket=hp,
                score_label=label,
                rmsd=rmsd,
                complex_id=cid,
                complex_index=int(base_idx),
                candidate_index=int(cand_idx),
                is_native=False,
            )
        if self.native_pose_candidate and int(cand_idx) == 0:
            cand = holo.copy()
            stored_rmsd = None
        elif len(coord_list) > 0:
            decoy_idx = int(cand_idx) - 1 if self.native_pose_candidate else int(cand_idx)
            if decoy_idx >= 0 and decoy_idx < len(coord_list):
                cand = _first_xyz(coord_list[decoy_idx])
                stored_rmsd = _stored_candidate_rmsd(d, int(decoy_idx))
            else:
                cand = _rigid_perturb(holo, self.rot_deg, self.trans, self.atom_jitter)
                stored_rmsd = None
        else:
            cand = _rigid_perturb(holo, self.rot_deg, self.trans, self.atom_jitter)
            stored_rmsd = None
        if cand.shape[0] != atoms.size(0):
            cand = _rigid_perturb(holo, self.rot_deg, self.trans, self.atom_jitter)
            stored_rmsd = None
        if (
            self.random_decoy_prob > 0.0
            and not (self.native_pose_candidate and int(cand_idx) == 0)
            and self.rng.random() < self.random_decoy_prob
        ):
            cand = _rigid_perturb(holo, self.rot_deg, self.trans, self.atom_jitter)
            stored_rmsd = None
        cand, holo, pocket, holo_pocket = _normalize_pose_by_pocket_center(
            cand,
            holo,
            pocket,
            holo_pocket,
            self.normalize_by_pocket_center,
        )
        lig = Data(x=atoms, pos=torch.from_numpy(cand).float())
        pkt = Data(x=pocket_atoms, pos=torch.from_numpy(pocket).float())
        h = torch.from_numpy(holo).float()
        rmsd = torch.sqrt(torch.mean((lig.pos - h) ** 2) * 3.0).item()
        if self.pose_label_mode == "native_first" and self.native_pose_candidate:
            label = 1.0 if int(cand_idx) == 0 else 0.0
        else:
            label = 1.0 if rmsd <= self.rmsd_positive_thr else 0.0
        cid = str(d.get("pocket", d.get("smi", f"sample_{base_idx}")))
        hp = torch.from_numpy(holo_pocket).float()
        is_nat = bool(self.native_pose_candidate and int(cand_idx) == 0)
        if (not is_nat) and stored_rmsd is not None:
            rmsd = float(stored_rmsd)
        return PoseSample(
            lig=lig,
            pocket=pkt,
            holo=h,
            holo_pocket=hp,
            score_label=label,
            rmsd=rmsd,
            complex_id=cid,
            complex_index=int(base_idx),
            candidate_index=int(cand_idx),
            is_native=is_nat,
        )

    def __getitem__(self, idx: int) -> PoseSample:
        if self.pool_mode:
            db_i, is_nat, dj = self._flat_specs[idx]
            return self._make_one_pool(self._db[db_i], db_i, is_nat, dj)
        base = idx // self.candidates_per_complex
        cand = idx % self.candidates_per_complex
        d = self._db[base]
        return self._make_one(d, cand, base)

    def estimate_pos_rate(self, max_samples: int = 20000) -> float:
        n = len(self)
        if n <= 0:
            return 0.0
        k = min(int(max_samples), n)
        if k <= 0:
            return 0.0
        rng = random.Random(self.seed + 17)
        if k == n:
            indices = list(range(n))
        else:
            indices = rng.sample(range(n), k)
        pos = 0.0
        for idx in indices:
            pos += float(self[idx].score_label)
        return pos / float(len(indices))


def collate_pose_samples(samples: List[PoseSample]) -> Dict[str, Any]:
    b_l = Batch.from_data_list([s.lig for s in samples])
    b_p = Batch.from_data_list([s.pocket for s in samples])
    holo = torch.cat([s.holo for s in samples], dim=0)
    holo_pocket = torch.cat([s.holo_pocket for s in samples], dim=0)
    y = torch.tensor([s.score_label for s in samples], dtype=torch.float32)
    rmsd = torch.tensor([s.rmsd for s in samples], dtype=torch.float32)
    complex_id = [s.complex_id for s in samples]
    complex_index = torch.tensor([s.complex_index for s in samples], dtype=torch.long)
    candidate_index = torch.tensor([s.candidate_index for s in samples], dtype=torch.long)
    is_native = torch.tensor([1.0 if s.is_native else 0.0 for s in samples], dtype=torch.float32)
    return {
        "lig": b_l,
        "pocket": b_p,
        "holo_pos": holo,
        "holo_pocket_pos": holo_pocket,
        "pose_label": y,
        "rmsd": rmsd,
        "complex_id": complex_id,
        "complex_index": complex_index,
        "candidate_index": candidate_index,
        "is_native": is_native,
    }


@torch.no_grad()
def evaluate_pose_score_from_logits(
    logits: Tensor,
    labels: Tensor,
    rmsd: Tensor | None = None,
    complex_index: Tensor | None = None,
    topk: int = 3,
    hit_rmsd_thr: float = 1.0,
    is_native: Tensor | None = None,
) -> Dict[str, float]:
    """按 ``complex_index`` 分组：top-1 RMSD、top-k hit、oracle-within-topk；可选 native 排序指标（CASF-style）。"""
    pred = (torch.sigmoid(logits) >= 0.5).float()
    acc = float((pred == labels).float().mean().item()) if labels.numel() > 0 else 0.0
    pos = float(labels.mean().item()) if labels.numel() > 0 else 0.0
    out: Dict[str, float] = {"acc": acc, "pos_rate": pos}
    if rmsd is None or complex_index is None:
        return out
    if logits.numel() != rmsd.numel() or logits.numel() != complex_index.numel():
        return out
    if is_native is not None and is_native.numel() != logits.numel():
        is_native = None
    uniq = torch.unique(complex_index)
    if uniq.numel() == 0:
        out.update({"top1_rmsd": 0.0, "topk_hit_rate": 0.0, "best_of_topk_rmsd": 0.0})
        return out
    top1_vals: List[float] = []
    best_topk_vals: List[float] = []
    hit_topk = 0
    k = max(1, int(topk))
    native_ranks: List[int] = []
    native_top1_hits: List[float] = []
    for cid in uniq.tolist():
        m = complex_index == int(cid)
        s = logits[m]
        r = rmsd[m]
        if s.numel() == 0:
            continue
        ord_idx = torch.argsort(s, descending=True)
        r_sorted = r[ord_idx]
        top1_vals.append(float(r_sorted[0].item()))
        kk = min(k, int(r_sorted.numel()))
        topk_r = r_sorted[:kk]
        best_val = float(topk_r.min().item())
        best_topk_vals.append(best_val)
        if best_val <= float(hit_rmsd_thr):
            hit_topk += 1
        nm = is_native[m] if is_native is not None else None
        if nm is not None and float(nm.sum().item()) >= 1.0:
            idxs = torch.nonzero(nm > 0.5, as_tuple=False).squeeze(-1)
            if idxs.numel() == 1:
                ni = int(idxs.item())
                order = torch.argsort(s, descending=True)
                rank = int((order == ni).nonzero(as_tuple=True)[0].item()) + 1
                native_ranks.append(rank)
                native_top1_hits.append(1.0 if rank == 1 else 0.0)
            elif idxs.numel() > 1:
                pass
        elif nm is None and float(r.min().item()) < 5e-4:
            ni = int(torch.argmin(r).item())
            order = torch.argsort(s, descending=True)
            rank = int((order == ni).nonzero(as_tuple=True)[0].item()) + 1
            native_ranks.append(rank)
            native_top1_hits.append(1.0 if rank == 1 else 0.0)
    n = max(1, len(top1_vals))
    out["top1_rmsd"] = float(sum(top1_vals) / n)
    out["topk_hit_rate"] = float(hit_topk / n)
    out["best_of_topk_rmsd"] = float(sum(best_topk_vals) / n) if best_topk_vals else 0.0
    if native_ranks:
        out["native_top1_rate"] = float(sum(native_top1_hits) / len(native_top1_hits))
        out["mean_native_rank"] = float(sum(native_ranks) / len(native_ranks))
        out["median_native_rank"] = float(median(native_ranks))
    else:
        out["native_top1_rate"] = 0.0
        out["mean_native_rank"] = 0.0
        out["median_native_rank"] = 0.0
    return out


def debug_lmdb_record_shapes(ds: PoseLmdbDataset, idx: int = 0, prefix: str = "lmdb_raw") -> None:
    """打印 LMDB 单条里坐标字段的 np.asarray 形状，排查 frame / 维度假设是否与 _first_xyz 一致。"""
    n_db = len(ds._db)
    if n_db <= 0:
        print(f"[{prefix}] empty LMDB")
        return
    i = int(idx) % n_db
    d = ds._db[i]

    def _info(key: str) -> str:
        if key not in d:
            return f"{key}=<missing>"
        a = np.asarray(d[key])
        return f"{key} shape={tuple(a.shape)} dtype={a.dtype}"

    coord = d.get("coordinates")
    coord_info = "coordinates=<missing>"
    if coord is not None:
        if isinstance(coord, list) and len(coord) > 0:
            first = np.asarray(coord[0])
            coord_info = (
                f"coordinates len(list)={len(coord)} first_elem shape={tuple(first.shape)} dtype={first.dtype}"
            )
        else:
            a = np.asarray(coord)
            coord_info = f"coordinates shape={tuple(a.shape)} dtype={a.dtype}"

    print(f"[{prefix}] record idx={i} in_db={n_db}")
    print(f"  {_info('holo_coordinates')}")
    print(f"  {_info('pocket_coordinates')}")
    print(f"  {_info('holo_pocket_coordinates')}")
    print(f"  {coord_info}")


def debug_pose_dataset_rmsd_preview(ds: PoseLmdbDataset, num_complexes: int, prefix: str = "pose_ds") -> None:
    """打印前若干个 complex 的候选 RMSD / 标签 / 坐标形状，用于排查 LMDB 与 _first_xyz。"""
    n_db = len(ds._db)
    n = max(0, min(int(num_complexes), n_db))
    if n <= 0:
        print(f"[{prefix}] skip preview (empty dataset)")
        return
    if ds.pool_mode:
        groups = ds.group_flat_indices()
        print(
            f"[{prefix}] pool_mode candidate_source={ds.candidate_source}: "
            f"first {min(int(num_complexes), len(groups))} groups (variable sizes)"
        )
        for gi in range(min(int(num_complexes), len(groups))):
            db_i = ds._group_db_indices[gi]
            flat_ids = groups[gi]
            vals: List[Tuple[Any, ...]] = []
            best_r = float("inf")
            for flat_i in flat_ids:
                s = ds[flat_i]
                r = float(s.rmsd)
                best_r = min(best_r, r)
                vals.append(
                    (flat_i, bool(s.is_native), r, float(s.score_label), tuple(s.lig.pos.shape), tuple(s.holo.shape))
                )
            print(f"  group {gi} LMDB_idx={db_i} n_cand={len(flat_ids)} best_rmsd={best_r:.4f} {vals}")
        return
    print(
        f"[{prefix}] first {n} complexes: (cand, rmsd, label, lig.pos.shape, holo.shape); "
        f"candidates_per_complex={ds.candidates_per_complex}"
    )
    for base in range(n):
        vals: List[Tuple[Any, ...]] = []
        best_r = float("inf")
        for cand in range(ds.candidates_per_complex):
            s = ds[base * ds.candidates_per_complex + cand]
            r = float(s.rmsd)
            best_r = min(best_r, r)
            vals.append((cand, r, float(s.score_label), tuple(s.lig.pos.shape), tuple(s.holo.shape)))
        print(f"  complex {base} best_rmsd={best_r:.4f} {vals}")


class ComplexBatchSampler(Sampler[List[int]]):
    def __init__(
        self,
        num_complexes: int,
        candidates_per_complex: int,
        complexes_per_batch: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        self.num_complexes = int(num_complexes)
        self.candidates_per_complex = int(candidates_per_complex)
        self.complexes_per_batch = max(1, int(complexes_per_batch))
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        ids = list(range(self.num_complexes))
        if self.shuffle:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(ids)
        for i in range(0, len(ids), self.complexes_per_batch):
            chunk = ids[i : i + self.complexes_per_batch]
            if len(chunk) < self.complexes_per_batch and self.drop_last:
                continue
            batch_indices: List[int] = []
            for c in chunk:
                base = c * self.candidates_per_complex
                batch_indices.extend(base + j for j in range(self.candidates_per_complex))
            if batch_indices:
                yield batch_indices

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_complexes // self.complexes_per_batch
        return (self.num_complexes + self.complexes_per_batch - 1) // self.complexes_per_batch


class PoseGroupBatchSampler(Sampler[List[int]]):
    """可变候选数：每组为同一 complex 的全局 flat 索引列表；batch 由若干整组拼接。"""

    def __init__(
        self,
        group_flat_indices: List[List[int]],
        complexes_per_batch: int,
        shuffle: bool = True,
        drop_last: bool = False,
        seed: int = 0,
    ) -> None:
        self.group_flat_indices = group_flat_indices
        self.num_groups = len(group_flat_indices)
        self.complexes_per_batch = max(1, int(complexes_per_batch))
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __iter__(self) -> Iterator[List[int]]:
        order = list(range(self.num_groups))
        if self.shuffle:
            rng = random.Random(self.seed + self._epoch)
            rng.shuffle(order)
        cpp = self.complexes_per_batch
        for i in range(0, len(order), cpp):
            chunk = order[i : i + cpp]
            if len(chunk) < cpp and self.drop_last:
                continue
            batch_indices: List[int] = []
            for gi in chunk:
                batch_indices.extend(self.group_flat_indices[gi])
            if batch_indices:
                yield batch_indices

    def __len__(self) -> int:
        if self.drop_last:
            return self.num_groups // self.complexes_per_batch
        return (self.num_groups + self.complexes_per_batch - 1) // self.complexes_per_batch


@torch.no_grad()
def evaluate_refine_rmsd(refined: Tensor, holo: Tensor, batch: Tensor, bsz: int) -> Dict[str, float]:
    rmsd = per_graph_rmsd(refined, holo, batch, bsz)
    return {"rmsd_mean": float(rmsd.mean().item()) if rmsd.numel() > 0 else 0.0}
