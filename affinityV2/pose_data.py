from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from affinityV2.data import NativePdbbindAffinityDataset
from data.lmdb_dataset import LMDBDataset
from utils.molecular_utils import ATOM_TYPE_DICT


_TWO_LETTER_ELEMENTS = {
    "BR",
    "CA",
    "CL",
    "CO",
    "CU",
    "FE",
    "LI",
    "MG",
    "MN",
    "NA",
    "NI",
    "SE",
    "SI",
    "ZN",
}


def _element(token: Any) -> str:
    text = str(token).strip()
    if not text:
        return "OTHER"
    upper = text.upper()
    if len(upper) >= 2 and upper[:2] in _TWO_LETTER_ELEMENTS:
        return upper[:2].title()
    return upper[:1]


def _ligand_atom_types_and_heavy_mask(tokens: Sequence[Any]) -> Tuple[Tensor, np.ndarray]:
    atom_types: List[int] = []
    heavy_mask: List[bool] = []
    for token in tokens:
        elem = _element(token)
        keep = elem not in {"H", "D"}
        heavy_mask.append(keep)
        if keep:
            atom_types.append(ATOM_TYPE_DICT.get(elem, ATOM_TYPE_DICT["OTHER"]))
    return torch.tensor(atom_types, dtype=torch.long), np.asarray(heavy_mask, dtype=bool)


def _xyz(value: Any) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float32)
    if arr.ndim == 3 and arr.shape[-1] == 3:
        arr = arr[0]
    if arr.ndim == 1 and arr.size % 3 == 0:
        arr = arr.reshape(-1, 3)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"Expected coordinates shaped (N, 3), got {tuple(arr.shape)}")
    return arr


def _coordinate_candidates(value: Any) -> List[Any]:
    if isinstance(value, (list, tuple)):
        return list(value)
    try:
        arr = np.asarray(value)
    except Exception:
        return []
    if arr.ndim == 3 and arr.shape[-1] == 3:
        return [arr[i] for i in range(int(arr.shape[0]))]
    if arr.ndim == 2 and arr.shape[-1] == 3:
        return [arr]
    if arr.ndim == 1 and arr.dtype == object:
        return list(value)
    return []


def _candidate_rmsd(record: Dict[str, Any], candidate: np.ndarray, holo: np.ndarray, index: int) -> float:
    for key in ("candidate_rmsd", "decoy_rmsd", "coordinates_rmsd", "rmsd_list"):
        values = record.get(key)
        if values is None:
            continue
        try:
            value = float(values[index])
        except (IndexError, TypeError, ValueError):
            continue
        if math.isfinite(value):
            return value
    if candidate.shape != holo.shape:
        return float("nan")
    return float(np.sqrt(np.mean((candidate - holo) ** 2) * 3.0))


@dataclass(frozen=True)
class _PosePool:
    db_index: int
    hard_indices: Tuple[int, ...]
    mid_indices: Tuple[int, ...]


@dataclass
class AffinityPoseGroup:
    ligands: List[Data]
    pockets: List[Data]
    y_pk: float
    affinity_type_id: int
    rmsd: List[float]
    is_native: List[bool]
    complex_id: str
    semantic_ligand: Data
    semantic_pocket: Data


class AffinityPoseGroupDataset(Dataset):
    """Affinity complexes expanded to native plus one or two redocked poses."""

    def __init__(
        self,
        native_dataset: NativePdbbindAffinityDataset,
        native_indices: Sequence[int],
        pose_lmdb_path: str,
        *,
        hard_decoys_per_complex: int = 1,
        mid_decoys_per_complex: int = 0,
        hard_rmsd_min: float = 2.5,
        hard_rmsd_max: float = 4.0,
        mid_rmsd_min: float = 4.0,
        mid_rmsd_max: float = 8.0,
        random_sample: bool = True,
        seed: int = 42,
        max_lmdb_samples: Optional[int] = None,
    ) -> None:
        if not pose_lmdb_path:
            raise ValueError("pose_lmdb_path is required for pose-aware Stage 3")
        self.native_dataset = native_dataset
        self.native_indices = [int(i) for i in native_indices]
        self.hard_decoys_per_complex = max(0, int(hard_decoys_per_complex))
        self.mid_decoys_per_complex = max(0, int(mid_decoys_per_complex))
        self.hard_rmsd_min = float(hard_rmsd_min)
        self.hard_rmsd_max = float(hard_rmsd_max)
        self.mid_rmsd_min = float(mid_rmsd_min)
        self.mid_rmsd_max = float(mid_rmsd_max)
        self.random_sample = bool(random_sample)
        self.seed = int(seed)
        self.epoch = 0
        self.pose_db = LMDBDataset(pose_lmdb_path, max_samples=max_lmdb_samples)

        allowed = {native_dataset.rows[i].complex_id.lower() for i in self.native_indices}
        pools: Dict[str, _PosePool] = {}
        observed_codes: set[str] = set()
        for db_index in range(len(self.pose_db)):
            record = self.pose_db[db_index]
            code = str(record.get("pocket", record.get("complex_id", ""))).lower()
            if code:
                observed_codes.add(code)
            if code not in allowed:
                continue
            pool = self._inspect_record(record, db_index)
            if pool is None:
                continue
            previous = pools.get(code)
            if previous is None or self._pool_size(pool) > self._pool_size(previous):
                pools[code] = pool
        # The main-process scan opens LMDB once; workers must create their own handles.
        self.pose_db.close()
        self.lmdb_codes = observed_codes
        self.pose_pools = pools
        self.rankable_items = [
            item
            for item, native_index in enumerate(self.native_indices)
            if native_dataset.rows[native_index].complex_id.lower() in pools
        ]
        self.n_rankable = len(self.rankable_items)

    def is_rankable(self, item: int) -> bool:
        return self.native_dataset.rows[self.native_indices[item]].complex_id.lower() in self.pose_pools

    @staticmethod
    def _pool_size(pool: _PosePool) -> int:
        return len(pool.hard_indices) + len(pool.mid_indices)

    def _inspect_record(self, record: Dict[str, Any], db_index: int) -> Optional[_PosePool]:
        atoms = record.get("atoms")
        if not isinstance(atoms, (list, tuple)) or not atoms:
            return None
        _, heavy_mask = _ligand_atom_types_and_heavy_mask(atoms)
        if int(heavy_mask.sum()) < 1:
            return None
        try:
            holo_all = _xyz(record["holo_coordinates"])
        except (KeyError, ValueError):
            return None
        if holo_all.shape[0] != heavy_mask.size:
            return None
        holo = holo_all[heavy_mask]
        hard: List[int] = []
        mid: List[int] = []
        for candidate_index, raw in enumerate(_coordinate_candidates(record.get("coordinates", []))):
            try:
                candidate_all = _xyz(raw)
            except ValueError:
                continue
            if candidate_all.shape[0] != heavy_mask.size:
                continue
            candidate = candidate_all[heavy_mask]
            rmsd = _candidate_rmsd(record, candidate, holo, candidate_index)
            if not math.isfinite(rmsd):
                continue
            if self.hard_rmsd_min <= rmsd < self.hard_rmsd_max:
                hard.append(candidate_index)
            elif self.mid_rmsd_min <= rmsd < self.mid_rmsd_max:
                mid.append(candidate_index)
        if not hard and not mid:
            return None
        return _PosePool(db_index, tuple(hard), tuple(mid))

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __len__(self) -> int:
        return len(self.native_indices)

    def _select(self, candidates: Tuple[int, ...], count: int, code: str, bucket_offset: int) -> List[int]:
        if count <= 0 or not candidates:
            return []
        n = min(count, len(candidates))
        if not self.random_sample:
            return list(candidates[:n])
        code_seed = sum((i + 1) * ord(ch) for i, ch in enumerate(code))
        rng = random.Random(self.seed + self.epoch * 1_000_003 + code_seed + bucket_offset)
        return rng.sample(list(candidates), n)

    def __getitem__(self, item: int) -> AffinityPoseGroup:
        native_index = self.native_indices[item]
        row = self.native_dataset.rows[native_index]
        native_ligand, native_pocket, y_pk, affinity_type_id = self.native_dataset[native_index]
        code = row.complex_id.lower()
        pool = self.pose_pools.get(code)
        if pool is None:
            return AffinityPoseGroup(
                [native_ligand],
                [native_pocket],
                float(y_pk),
                int(affinity_type_id.item()),
                [0.0],
                [True],
                code,
                native_ligand,
                native_pocket,
            )

        record = self.pose_db[pool.db_index]
        atom_types, heavy_mask = _ligand_atom_types_and_heavy_mask(record["atoms"])
        holo = _xyz(record["holo_coordinates"])[heavy_mask]
        candidates = _coordinate_candidates(record.get("coordinates", []))
        selected = self._select(pool.hard_indices, self.hard_decoys_per_complex, code, 17)
        selected += self._select(pool.mid_indices, self.mid_decoys_per_complex, code, 31)

        ligands = [Data(x=atom_types.clone(), pos=torch.from_numpy(holo.copy()).float())]
        pockets = [native_pocket.clone()]
        rmsds = [0.0]
        is_native = [True]
        for candidate_index in selected:
            candidate = _xyz(candidates[candidate_index])[heavy_mask]
            rmsd = _candidate_rmsd(record, candidate, holo, candidate_index)
            ligands.append(Data(x=atom_types.clone(), pos=torch.from_numpy(candidate.copy()).float()))
            pockets.append(native_pocket.clone())
            rmsds.append(float(rmsd))
            is_native.append(False)
        return AffinityPoseGroup(
            ligands,
            pockets,
            float(y_pk),
            int(affinity_type_id.item()),
            rmsds,
            is_native,
            code,
            native_ligand,
            native_pocket,
        )


def _ligand_model_fields(data: Data) -> Data:
    return Data(x=data.x, pos=data.pos)


def _ligand_semantic_fields(data: Data) -> Data:
    edge_index = getattr(data, "edge_index", None)
    edge_attr = getattr(data, "edge_attr", None)
    if edge_index is None:
        edge_index = torch.empty((2, 0), dtype=torch.long)
    if edge_attr is None:
        edge_attr = torch.empty((0,), dtype=torch.long)
    return Data(x=data.x, edge_index=edge_index, edge_attr=edge_attr)


def _pocket_model_fields(data: Data) -> Data:
    return Data(
        x=data.x,
        pos=data.pos,
        residue_type=data.residue_type,
        residue_id=data.residue_id,
    )


def collate_affinity_pose_groups(groups: Sequence[AffinityPoseGroup]) -> Dict[str, Any]:
    ligands: List[Data] = []
    pockets: List[Data] = []
    semantic_ligands: List[Data] = []
    semantic_pockets: List[Data] = []
    y_pk: List[float] = []
    affinity_type_ids: List[int] = []
    rmsd: List[float] = []
    is_native: List[bool] = []
    complex_index: List[int] = []
    complex_ids: List[str] = []
    for group_index, group in enumerate(groups):
        n = len(group.ligands)
        if n != len(group.pockets) or n != len(group.rmsd) or n != len(group.is_native):
            raise ValueError(f"Malformed pose group for {group.complex_id}")
        if sum(group.is_native) != 1:
            raise ValueError(f"Pose group must contain exactly one native pose: {group.complex_id}")
        # LMDB/native schemas may carry different metadata fields. PyG requires
        # identical fields within a Batch, so expose only model inputs here.
        ligands.extend(_ligand_model_fields(data) for data in group.ligands)
        pockets.extend(_pocket_model_fields(data) for data in group.pockets)
        semantic_ligands.append(_ligand_semantic_fields(group.semantic_ligand))
        semantic_pockets.append(_pocket_model_fields(group.semantic_pocket))
        y_pk.extend([group.y_pk] * n)
        affinity_type_ids.extend([int(group.affinity_type_id)] * n)
        rmsd.extend(group.rmsd)
        is_native.extend(group.is_native)
        complex_index.extend([group_index] * n)
        complex_ids.extend([group.complex_id] * n)
    return {
        "lig": Batch.from_data_list(ligands),
        "pocket": Batch.from_data_list(pockets),
        "semantic_lig": Batch.from_data_list(semantic_ligands),
        "semantic_pocket": Batch.from_data_list(semantic_pockets),
        "y_pk": torch.tensor(y_pk, dtype=torch.float32),
        "affinity_type_id": torch.tensor(affinity_type_ids, dtype=torch.long),
        "rmsd": torch.tensor(rmsd, dtype=torch.float32),
        "is_native": torch.tensor(is_native, dtype=torch.bool),
        "complex_index": torch.tensor(complex_index, dtype=torch.long),
        "complex_id": complex_ids,
    }
