"""
PyG dataset utilities for conformer training with dynamic geometric graphs.

This module reads QM9 LMDB samples, uses ConformerSampleConfGV2Dataset
for conformer sampling, and returns torch_geometric.data.Data objects
that can be fed directly to a backbone that builds edges internally.
"""

from __future__ import annotations

import pickle
import sys
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import lmdb
import numpy as np
import torch
import contextlib
from torch.utils.data import Dataset
from torch_geometric.data import Data

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from utils.molecular_utils import ATOM_TYPE_DICT

@contextlib.contextmanager
def numpy_seed(seed, *addl_seeds):
    """Context manager which seeds the NumPy PRNG with the specified seed and
    restores the state afterward"""
    if seed is None:
        yield
        return
    if len(addl_seeds) > 0:
        seed = int(hash((seed, *addl_seeds)) % 1e6)
    state = np.random.get_state()
    np.random.seed(seed)
    try:
        yield
    finally:
        np.random.set_state(state)


class ConformerSampleConfGV2Dataset:    # 基于构象质量分数的采样版本，适用于 QM9 数据集
    def __init__(
        self,
        dataset,
        seed,
        atoms,
        coordinates,
        tgt_coordinates,
        beta=1.0,
        smooth=0.1,
        topN=10,
    ):
        self.dataset = dataset
        self.seed = seed
        self.atoms = atoms
        self.coordinates = coordinates
        self.tgt_coordinates = tgt_coordinates
        self.beta = beta
        self.smooth = smooth
        self.topN = topN
        self.set_epoch(None)

    def set_epoch(self, epoch, **unused):
        self.epoch = epoch

    @lru_cache(maxsize=16)
    def __cached_item__(self, index: int, epoch: int):
        atoms = np.array(self.dataset[index][self.atoms])
        assert len(atoms) > 0
        meta_df = self.dataset[index]["meta"]
        tgt_conf_ids = meta_df["gid"].unique()

        # Build valid gid -> valid rows map first, then sample gid from valid set only.
        expected_nodes = int(len(atoms))
        valid_gid_to_df = {}
        for conf_id in tgt_conf_ids:
            conf_df = meta_df[meta_df["gid"] == conf_id]
            conf_df = conf_df.sort_values("score").reset_index(drop=False)[: self.topN]

            valid_mask = []
            for _, row in conf_df.iterrows():
                rdkit_coords = np.asarray(row[self.coordinates], dtype=np.float32)
                tgt_coords = np.asarray(row[self.tgt_coordinates], dtype=np.float32)
                if rdkit_coords.ndim != 2 or rdkit_coords.shape != (expected_nodes, 3):
                    valid_mask.append(False)
                    continue
                if tgt_coords.ndim != 2 or tgt_coords.shape != (expected_nodes, 3):
                    valid_mask.append(False)
                    continue
                if (not np.isfinite(rdkit_coords).all()) or (not np.isfinite(tgt_coords).all()):
                    valid_mask.append(False)
                    continue
                valid_mask.append(True)

            if any(valid_mask):
                valid_gid_to_df[conf_id] = conf_df[valid_mask].reset_index(drop=True)

        if not valid_gid_to_df:
            raise ValueError(f"No valid conformer coordinates after filtering for index={index}")

        # randomly choose one valid conf group
        valid_conf_ids = np.array(list(valid_gid_to_df.keys()))
        with numpy_seed(self.seed, epoch, index):
            conf_id = np.random.choice(valid_conf_ids)
        conf_df = valid_gid_to_df[conf_id]

        # importance sampling with rmsd inverse score

        def normalize(x, beta=1.0, smooth=0.1):
            x = 1.0 / (x**beta + smooth)
            return x / x.sum()

        rmsd_score = conf_df["score"].values
        weight = normalize(
            rmsd_score, beta=self.beta, smooth=self.smooth
        )  # for smoothing purpose
        with numpy_seed(self.seed, epoch, index):
            idx = np.random.choice(len(conf_df), 1, replace=False, p=weight)
        # idx = [np.argmax(weight)]
        coordinates = conf_df.iloc[idx]["rdkit_coords"].values[0]
        tgt_coordinates = conf_df.iloc[idx]["tgt_coords"].values[0]
        return {
            self.atoms: atoms,
            self.coordinates: coordinates.astype(np.float32),
            self.tgt_coordinates: tgt_coordinates.astype(np.float32),
        }

    def __getitem__(self, index: int):
        return self.__cached_item__(index, self.epoch)


class Qm9TrainLmdbDataset:
    """Lightweight LMDB reader for the QM9 train schema.

    Expected record schema:
    {
        "atoms": List[str],
        "smi": str,
        "meta": pandas.DataFrame with columns including
                ["rdkit_coords", "tgt_coords", "score", "gid", "confid"].
    }
    """

    def __init__(self, lmdb_path: str):
        self.lmdb_path = lmdb_path
        self._env = None
        self._txn = None
        self._keys = self._load_keys()
        self.epoch = None

    def _load_keys(self) -> List[bytes]:
        env = lmdb.open(
            self.lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=False,
            meminit=False,
            max_readers=256,
        )
        try:
            txn = env.begin(write=False)
            return list(txn.cursor().iternext(values=False))
        finally:
            env.close()

    def _lazy_connect(self) -> None:
        if self._env is None:
            self._env = lmdb.open(
                self.lmdb_path,
                subdir=False,
                readonly=True,
                lock=False,
                readahead=False,
                meminit=False,
                max_readers=256,
            )
            self._txn = self._env.begin(write=False)

    def set_epoch(self, epoch, **unused) -> None:
        # Keep the same API style as wrapper datasets.
        self.epoch = epoch

    def __len__(self) -> int:
        return len(self._keys)

    @lru_cache(maxsize=2048)
    def __getitem__(self, index: int) -> Dict:
        self._lazy_connect()
        key = self._keys[index]
        raw = self._txn.get(key)
        if raw is None:
            raise IndexError(f"No sample at index {index}")

        sample = pickle.loads(raw)
        if "atoms" not in sample:
            raise KeyError("LMDB sample missing required key: atoms")
        if "meta" not in sample:
            raise KeyError("LMDB sample missing required key: meta")
        return sample

    def close(self) -> None:
        if self._env is not None:
            self._env.close()
            self._env = None
            self._txn = None

    def __del__(self):
        self.close()


class MolGNet3DConformerPyGDataset(Dataset):
    """PyG dataset that samples conformers with ConformerSampleConfGV2Dataset.

    Returned Data fields:
    - x:         [N] atom type indices (torch.long)
    - pos:       [N, 3] sampled rdkit coordinates (torch.float32)
    - tgt_pos:   [N, 3] sampled target coordinates (torch.float32)
    - y:         alias of tgt_pos for training convenience
    - idx:       sample index
    """

    def __init__(
        self,
        lmdb_path: str,
        seed: int = 42,
        beta: float = 1.0,
        smooth: float = 0.1,
        topN: int = 10,
        coordinates_key: str = "rdkit_coords",
        tgt_coordinates_key: str = "tgt_coords",
    ):
        super().__init__()

        self.raw_dataset = Qm9TrainLmdbDataset(lmdb_path)
        self.coordinates_key = coordinates_key
        self.tgt_coordinates_key = tgt_coordinates_key

        # Mandatory sampling by ConformerSampleConfGV2Dataset.
        self.sampler = ConformerSampleConfGV2Dataset(
            dataset=self.raw_dataset,
            seed=seed,
            atoms="atoms",
            coordinates=coordinates_key,
            tgt_coordinates=tgt_coordinates_key,
            beta=beta,
            smooth=smooth,
            topN=topN,
        )

        self.valid_indices = self._build_valid_indices()
        self.num_raw_samples = len(self.raw_dataset)
        self.num_valid_samples = len(self.valid_indices)
        self.num_invalid_samples = self.num_raw_samples - self.num_valid_samples
        if self.num_valid_samples == 0:
            raise RuntimeError(
                f"No valid samples found in {lmdb_path} after geometry quality filtering."
            )

    @staticmethod
    def _normalize_coords(arr: np.ndarray, expected_nodes: int) -> Optional[np.ndarray]:
        coords = np.asarray(arr, dtype=np.float32)
        if coords.ndim == 3:
            if coords.shape[0] == 0:
                return None
            coords = coords[0]
        if coords.ndim != 2 or coords.shape[1] != 3:
            return None
        if coords.shape[0] != expected_nodes:
            return None
        if not np.isfinite(coords).all():
            return None
        return coords

    def _has_valid_coord_pair(self, coords, tgt_coords, expected_nodes: int) -> bool:
        pos = self._normalize_coords(coords, expected_nodes)
        tgt = self._normalize_coords(tgt_coords, expected_nodes)
        return (pos is not None) and (tgt is not None)

    def _build_valid_indices(self) -> List[int]:
        valid_indices: List[int] = []
        for raw_index in range(len(self.raw_dataset)):
            raw = self.raw_dataset[raw_index]
            atoms = raw.get("atoms")
            meta = raw.get("meta")
            if atoms is None or meta is None:
                continue
            if self.coordinates_key not in meta or self.tgt_coordinates_key not in meta:
                continue

            num_nodes = len(atoms)
            if num_nodes <= 0:
                continue

            has_valid = False
            coords_list = list(meta[self.coordinates_key])
            tgt_list = list(meta[self.tgt_coordinates_key])
            for coords, tgt_coords in zip(coords_list, tgt_list):
                if self._has_valid_coord_pair(coords, tgt_coords, num_nodes):
                    has_valid = True
                    break
            if has_valid:
                valid_indices.append(raw_index)

        return valid_indices

    def set_epoch(self, epoch: Optional[int]) -> None:
        """Set epoch so sampler can change stochastic conformer choices."""
        self.sampler.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _atoms_to_indices(self, atoms: np.ndarray) -> torch.Tensor:
        atom_indices: List[int] = []
        other_idx = ATOM_TYPE_DICT["OTHER"]

        for atom in atoms.tolist():
            if isinstance(atom, (bytes, bytearray)):
                atom = atom.decode("utf-8")
            atom_indices.append(ATOM_TYPE_DICT.get(str(atom), other_idx))

        return torch.tensor(atom_indices, dtype=torch.long)

    def __getitem__(self, index: int) -> Data:
        raw_index = self.valid_indices[index]
        sampled = self.sampler[raw_index]

        atoms = np.asarray(sampled["atoms"])
        pos = torch.as_tensor(sampled[self.coordinates_key], dtype=torch.float32)
        tgt_pos = torch.as_tensor(sampled[self.tgt_coordinates_key], dtype=torch.float32)
        x = self._atoms_to_indices(atoms)

        if pos.ndim != 2 or pos.size(-1) != 3:
            raise ValueError(f"Expected pos shape [N, 3], got {tuple(pos.shape)}")
        if tgt_pos.ndim != 2 or tgt_pos.size(-1) != 3:
            raise ValueError(f"Expected tgt_pos shape [N, 3], got {tuple(tgt_pos.shape)}")
        if pos.size(0) != x.size(0) or tgt_pos.size(0) != x.size(0):
            raise ValueError("Number of atoms and coordinates do not match")
        if not torch.isfinite(pos).all():
            raise ValueError(f"pos contains NaN/Inf at raw_index={raw_index}")
        if not torch.isfinite(tgt_pos).all():
            raise ValueError(f"tgt_pos contains NaN/Inf at raw_index={raw_index}")

        data = Data(
            x=x,
            pos=pos,
            tgt_pos=tgt_pos,
            y=tgt_pos,
            idx=torch.tensor(raw_index, dtype=torch.long),
        )
        return data


def build_molgnet3d_train_dataset(
    lmdb_path: str = str(PROJECT_ROOT / "conformationgen/data/conformation_generation/qm9/train.lmdb"),
    seed: int = 42,
    topN: int = 10,
    beta: float = 1.0,
    smooth: float = 0.1,
) -> MolGNet3DConformerPyGDataset:
    """Factory helper for a training dataset with geometry-quality filtering."""
    return MolGNet3DConformerPyGDataset(
        lmdb_path=lmdb_path,
        seed=seed,
        topN=topN,
        beta=beta,
        smooth=smooth,
        coordinates_key="rdkit_coords",
        tgt_coordinates_key="tgt_coords",
    )


if __name__ == "__main__":
    from torch_geometric.loader import DataLoader

    dataset = build_molgnet3d_train_dataset()
    dataset.set_epoch(0)

    sample = dataset[0]
    print("Single sample:")
    print("x:", tuple(sample.x.shape), sample.x.dtype)
    print("pos:", tuple(sample.pos.shape), sample.pos.dtype)
    print("tgt_pos:", tuple(sample.tgt_pos.shape), sample.tgt_pos.dtype)

    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))
    print("\nBatched sample:")
    print("x:", tuple(batch.x.shape))
    print("pos:", tuple(batch.pos.shape))
    print("tgt_pos:", tuple(batch.tgt_pos.shape))
