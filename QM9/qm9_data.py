"""EGNN-compatible QM9 preprocessing, fixed splits, and data loading."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


NUM_RAW_MOLECULES = 133_885
NUM_EXCLUDED_MOLECULES = 3_054
NUM_INCLUDED_MOLECULES = NUM_RAW_MOLECULES - NUM_EXCLUDED_MOLECULES
NUM_TRAIN = 100_000
NUM_TEST = int(0.1 * NUM_INCLUDED_MOLECULES)
NUM_VALID = NUM_INCLUDED_MOLECULES - NUM_TRAIN - NUM_TEST
MAX_ATOMS = 29
SPLIT_SEED = 0
HARTREE_TO_EV = 27.2114

ATOM_TO_TYPE = {"H": 0, "C": 1, "N": 2, "O": 3, "F": 4}
RAW_PROPERTY_NAMES = (
    "A",
    "B",
    "C",
    "mu",
    "alpha",
    "homo",
    "lumo",
    "gap",
    "r2",
    "zpve",
    "U0",
    "U",
    "H",
    "G",
    "Cv",
)
THERMO_PROPERTY_NAMES = ("zpve", "U0", "U", "H", "G", "Cv")


@dataclass(frozen=True)
class TargetSpec:
    name: str
    raw_name: str
    unit: str
    storage_scale: float = 1.0
    report_scale: float = 1.0
    subtract_atomref: bool = False


# Order, labels, and displayed units follow Table 3 of the EGNN paper.
# The official EGNN code stores most energy targets in eV and reports their
# errors as meV; ZPVE is stored directly in meV.
TARGET_SPECS: Tuple[TargetSpec, ...] = (
    TargetSpec("alpha", "alpha", "bohr^3"),
    TargetSpec("gap", "gap", "meV", HARTREE_TO_EV, 1000.0),
    TargetSpec("homo", "homo", "meV", HARTREE_TO_EV, 1000.0),
    TargetSpec("lumo", "lumo", "meV", HARTREE_TO_EV, 1000.0),
    TargetSpec("mu", "mu", "D"),
    TargetSpec("Cv", "Cv", "cal/mol K", subtract_atomref=True),
    TargetSpec(
        "G",
        "G",
        "meV",
        HARTREE_TO_EV,
        1000.0,
        subtract_atomref=True,
    ),
    TargetSpec(
        "H",
        "H",
        "meV",
        HARTREE_TO_EV,
        1000.0,
        subtract_atomref=True,
    ),
    # The paper table labels R^2 as bohr^3; retain that label verbatim.
    TargetSpec("r2", "r2", "bohr^3"),
    TargetSpec(
        "U",
        "U",
        "meV",
        HARTREE_TO_EV,
        1000.0,
        subtract_atomref=True,
    ),
    TargetSpec(
        "U0",
        "U0",
        "meV",
        HARTREE_TO_EV,
        1000.0,
        subtract_atomref=True,
    ),
    TargetSpec(
        "zpve",
        "zpve",
        "meV",
        HARTREE_TO_EV * 1000.0,
        1.0,
        subtract_atomref=True,
    ),
)
TARGET_BY_NAME = {spec.name: spec for spec in TARGET_SPECS}
TARGET_INDEX = {spec.name: idx for idx, spec in enumerate(TARGET_SPECS)}

EGNN_REFERENCE_MAE = {
    "alpha": 0.071,
    "gap": 48.0,
    "homo": 29.0,
    "lumo": 25.0,
    "mu": 0.029,
    "Cv": 0.031,
    "G": 12.0,
    "H": 12.0,
    "r2": 0.106,
    "U": 12.0,
    "U0": 11.0,
    "zpve": 1.55,
}


def processed_paths(processed_dir: Path) -> Dict[str, Path]:
    return {
        "positions": processed_dir / "positions.npy",
        "atom_types": processed_dir / "atom_types.npy",
        "num_atoms": processed_dir / "num_atoms.npy",
        "targets": processed_dir / "targets.npy",
        "splits": processed_dir / "splits.npz",
        "metadata": processed_dir / "metadata.json",
    }


def is_processed_dataset_ready(processed_dir: Path) -> bool:
    paths = processed_paths(processed_dir)
    if not all(path.is_file() for path in paths.values()):
        return False
    try:
        metadata = json.loads(paths["metadata"].read_text(encoding="utf-8"))
        return (
            metadata.get("format_version") == 1
            and metadata.get("num_raw_molecules") == NUM_RAW_MOLECULES
            and metadata.get("num_included_molecules")
            == NUM_INCLUDED_MOLECULES
        )
    except (OSError, ValueError, TypeError):
        return False


def parse_uncharacterized(path: Path) -> np.ndarray:
    excluded: List[int] = []
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if fields and fields[0].isdigit():
                excluded.append(int(fields[0]) - 1)
    result = np.asarray(excluded, dtype=np.int64)
    if len(result) != NUM_EXCLUDED_MOLECULES:
        raise ValueError(
            f"{path} 应包含 {NUM_EXCLUDED_MOLECULES} 个排除编号，"
            f"实际为 {len(result)}"
        )
    if result.min() < 0 or result.max() >= NUM_RAW_MOLECULES:
        raise ValueError("uncharacterized.txt 中存在越界分子编号")
    if len(np.unique(result)) != len(result):
        raise ValueError("uncharacterized.txt 中存在重复分子编号")
    return result


def make_cormorant_splits(excluded: np.ndarray) -> Dict[str, np.ndarray]:
    """Reproduce Cormorant's exact QM9 split implementation."""
    included = np.asarray(
        sorted(set(range(NUM_RAW_MOLECULES)) - set(excluded.tolist())),
        dtype=np.int64,
    )
    if len(included) != NUM_INCLUDED_MOLECULES:
        raise ValueError(f"有效分子数异常: {len(included)}")

    # Cormorant used np.random.seed(0) + np.random.permutation, i.e. the
    # legacy MT19937 RandomState rather than NumPy's newer default_rng.
    permutation = np.random.RandomState(SPLIT_SEED).permutation(
        NUM_INCLUDED_MOLECULES
    )
    train_end = NUM_TRAIN
    valid_end = NUM_TRAIN + NUM_VALID
    splits = {
        "train": included[permutation[:train_end]],
        "valid": included[permutation[train_end:valid_end]],
        "test": included[permutation[valid_end:]],
    }
    expected = {"train": NUM_TRAIN, "valid": NUM_VALID, "test": NUM_TEST}
    actual = {name: len(indices) for name, indices in splits.items()}
    if actual != expected:
        raise AssertionError(f"划分数量错误: {actual} != {expected}")
    return splits


def parse_atomref(path: Path) -> Dict[str, Dict[str, float]]:
    references = {name: {} for name in THERMO_PROPERTY_NAMES}
    with path.open("r", encoding="utf-8") as stream:
        for line in stream:
            fields = line.split()
            if not fields or fields[0] not in ATOM_TO_TYPE:
                continue
            if len(fields) < 7:
                raise ValueError(f"atomref.txt 行格式错误: {line.rstrip()}")
            symbol = fields[0]
            for name, value in zip(THERMO_PROPERTY_NAMES, fields[1:7]):
                references[name][symbol] = float(value)
    for name, values in references.items():
        if set(values) != set(ATOM_TO_TYPE):
            raise ValueError(f"atomref.txt 缺少 {name} 的元素参考值")
    return references


def parse_xyz(
    path: Path,
) -> Tuple[int, int, np.ndarray, np.ndarray, Dict[str, np.float32]]:
    with path.open("r", encoding="utf-8") as stream:
        num_atoms_line = stream.readline()
        property_line = stream.readline()
        if not num_atoms_line or not property_line:
            raise ValueError(f"XYZ 文件头不完整: {path}")
        num_atoms = int(num_atoms_line)
        fields = property_line.split()
        if len(fields) < 17 or fields[0] != "gdb":
            raise ValueError(f"XYZ 性质行格式错误: {path}")
        molecule_id = int(fields[1])
        values = {
            name: np.float32(value)
            for name, value in zip(RAW_PROPERTY_NAMES, fields[2:17])
        }

        atom_types = np.empty(num_atoms, dtype=np.int8)
        positions = np.empty((num_atoms, 3), dtype=np.float32)
        for atom_idx in range(num_atoms):
            atom_fields = stream.readline().replace("*^", "e").split()
            if len(atom_fields) < 4 or atom_fields[0] not in ATOM_TO_TYPE:
                raise ValueError(f"XYZ 原子行格式错误: {path}:{atom_idx + 3}")
            atom_types[atom_idx] = ATOM_TO_TYPE[atom_fields[0]]
            positions[atom_idx] = [float(value) for value in atom_fields[1:4]]
    if not 1 <= num_atoms <= MAX_ATOMS:
        raise ValueError(f"{path} 的原子数超出范围: {num_atoms}")
    return molecule_id, num_atoms, atom_types, positions, values


def _atomref_sum(
    atom_types: np.ndarray,
    raw_name: str,
    atomrefs: Mapping[str, Mapping[str, float]],
) -> np.float32:
    type_to_symbol = {value: key for key, value in ATOM_TO_TYPE.items()}
    total = 0.0
    unique_types, counts = np.unique(atom_types, return_counts=True)
    for atom_type, count in zip(unique_types.tolist(), counts.tolist()):
        total += atomrefs[raw_name][type_to_symbol[atom_type]] * count
    # The official pipeline casts the float64 atom-reference array to the
    # float32 target dtype immediately before subtraction.
    return np.float32(total)


def prepare_qm9(
    raw_data_dir: Path,
    processed_dir: Path,
    *,
    force: bool = False,
    progress_interval: int = 10_000,
) -> Path:
    raw_data_dir = raw_data_dir.resolve()
    processed_dir = processed_dir.resolve()
    raw_xyz_dir = raw_data_dir / "dsgdb9nsd.xyz"
    uncharacterized = raw_data_dir / "uncharacterized.txt"
    atomref = raw_data_dir / "atomref.txt"

    if is_processed_dataset_ready(processed_dir) and not force:
        print(f"[跳过] 已处理数据存在: {processed_dir}")
        return processed_dir
    for required in (raw_xyz_dir, uncharacterized, atomref):
        if not required.exists():
            raise FileNotFoundError(
                f"缺少 QM9 原始数据 {required}；请先运行 download_qm9.py"
            )

    processed_dir.mkdir(parents=True, exist_ok=True)
    build_dir = processed_dir / f".building-{os.getpid()}"
    build_dir.mkdir(parents=False, exist_ok=False)
    build_paths = processed_paths(build_dir)

    print(f"[处理] 解析 {NUM_RAW_MOLECULES} 个 QM9 XYZ 文件")
    positions = np.lib.format.open_memmap(
        build_paths["positions"],
        mode="w+",
        dtype=np.float32,
        shape=(NUM_RAW_MOLECULES, MAX_ATOMS, 3),
    )
    atom_types = np.lib.format.open_memmap(
        build_paths["atom_types"],
        mode="w+",
        dtype=np.int8,
        shape=(NUM_RAW_MOLECULES, MAX_ATOMS),
    )
    num_atoms_array = np.lib.format.open_memmap(
        build_paths["num_atoms"],
        mode="w+",
        dtype=np.uint8,
        shape=(NUM_RAW_MOLECULES,),
    )
    targets = np.lib.format.open_memmap(
        build_paths["targets"],
        mode="w+",
        dtype=np.float32,
        shape=(NUM_RAW_MOLECULES, len(TARGET_SPECS)),
    )
    positions[:] = 0
    atom_types[:] = -1
    atomrefs = parse_atomref(atomref)

    for raw_index in range(NUM_RAW_MOLECULES):
        molecule_id = raw_index + 1
        xyz_path = raw_xyz_dir / f"dsgdb9nsd_{molecule_id:06d}.xyz"
        parsed_id, num_atoms, mol_types, mol_positions, raw_values = parse_xyz(
            xyz_path
        )
        if parsed_id != molecule_id:
            raise ValueError(
                f"文件名与数据编号不一致: {xyz_path} 内为 {parsed_id}"
            )
        num_atoms_array[raw_index] = num_atoms
        atom_types[raw_index, :num_atoms] = mol_types
        positions[raw_index, :num_atoms] = mol_positions

        for target_idx, spec in enumerate(TARGET_SPECS):
            value = raw_values[spec.raw_name]
            if spec.subtract_atomref:
                value = np.float32(
                    value
                    - _atomref_sum(
                        mol_types,
                        spec.raw_name,
                        atomrefs,
                    )
                )
            targets[raw_index, target_idx] = np.float32(
                value * np.float32(spec.storage_scale)
            )

        if progress_interval > 0 and molecule_id % progress_interval == 0:
            print(f"  已处理 {molecule_id}/{NUM_RAW_MOLECULES}")

    for array in (positions, atom_types, num_atoms_array, targets):
        array.flush()
    del positions, atom_types, num_atoms_array, targets

    excluded = parse_uncharacterized(uncharacterized)
    splits = make_cormorant_splits(excluded)
    np.savez_compressed(build_paths["splits"], **splits)

    metadata = {
        "format_version": 1,
        "num_raw_molecules": NUM_RAW_MOLECULES,
        "num_excluded_molecules": NUM_EXCLUDED_MOLECULES,
        "num_included_molecules": NUM_INCLUDED_MOLECULES,
        "max_atoms": MAX_ATOMS,
        "atom_type_mapping": ATOM_TO_TYPE,
        "targets": [asdict(spec) for spec in TARGET_SPECS],
        "subtract_atomref": True,
        "split": {
            "source": "Cormorant/Anderson split used by EGNN",
            "algorithm": (
                "remove 3054 uncharacterized; sort retained raw indices; "
                "np.random.RandomState(0).permutation; "
                "100000 train, 17748 valid, 13083 test"
            ),
            "seed": SPLIT_SEED,
            "counts": {
                "train": NUM_TRAIN,
                "valid": NUM_VALID,
                "test": NUM_TEST,
            },
        },
    }
    build_paths["metadata"].write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    final_paths = processed_paths(processed_dir)
    for name, source in build_paths.items():
        os.replace(source, final_paths[name])
    build_dir.rmdir()
    print(
        "[完成] EGNN 划分: "
        f"train={NUM_TRAIN}, valid={NUM_VALID}, test={NUM_TEST}"
    )
    return processed_dir


def load_splits(processed_dir: Path) -> Dict[str, np.ndarray]:
    split_path = processed_paths(processed_dir)["splits"]
    with np.load(split_path) as split_file:
        splits = {
            name: np.asarray(split_file[name], dtype=np.int64)
            for name in ("train", "valid", "test")
        }
    expected = {"train": NUM_TRAIN, "valid": NUM_VALID, "test": NUM_TEST}
    actual = {name: len(indices) for name, indices in splits.items()}
    if actual != expected:
        raise ValueError(f"处理后划分数量错误: {actual} != {expected}")
    return splits


def target_mean_mad(
    processed_dir: Path,
    train_indices: np.ndarray,
    target: str,
) -> Tuple[float, float]:
    target_idx = TARGET_INDEX[target]
    targets = np.load(
        processed_paths(processed_dir)["targets"],
        mmap_mode="r",
    )
    # Advanced indexing intentionally materializes only one 100k-vector.
    values = torch.from_numpy(
        np.asarray(targets[train_indices, target_idx], dtype=np.float32)
    )
    mean = values.mean()
    mad = torch.abs(values - mean).mean()
    if not torch.isfinite(mad) or mad <= 0:
        raise ValueError(f"{target} 的训练集 MAD 无效: {mad.item()}")
    return float(mean.item()), float(mad.item())


class QM9MemmapDataset(Dataset):
    def __init__(
        self,
        processed_dir: Path,
        indices: Iterable[int],
        target: str,
    ) -> None:
        if target not in TARGET_BY_NAME:
            raise KeyError(f"未知目标性质: {target}")
        paths = processed_paths(processed_dir)
        self.positions = np.load(paths["positions"], mmap_mode="r")
        self.atom_types = np.load(paths["atom_types"], mmap_mode="r")
        self.num_atoms = np.load(paths["num_atoms"], mmap_mode="r")
        self.targets = np.load(paths["targets"], mmap_mode="r")
        self.indices = np.asarray(list(indices), dtype=np.int64)
        self.target_idx = TARGET_INDEX[target]

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        raw_index = int(self.indices[index])
        num_atoms = int(self.num_atoms[raw_index])
        # Copies avoid exposing read-only memmap buffers to torch.
        atom_types = np.asarray(
            self.atom_types[raw_index, :num_atoms],
            dtype=np.int64,
        ).copy()
        positions = np.asarray(
            self.positions[raw_index, :num_atoms],
            dtype=np.float32,
        ).copy()
        target = np.float32(self.targets[raw_index, self.target_idx])
        return {
            "x": torch.from_numpy(atom_types),
            "pos": torch.from_numpy(positions),
            "y": torch.tensor(target, dtype=torch.float32),
            "raw_index": torch.tensor(raw_index, dtype=torch.long),
        }


def collate_qm9(
    samples: List[Dict[str, torch.Tensor]],
) -> Dict[str, torch.Tensor]:
    if not samples:
        raise ValueError("不能整理空 QM9 batch")
    counts = torch.tensor(
        [sample["x"].numel() for sample in samples],
        dtype=torch.long,
    )
    return {
        "x": torch.cat([sample["x"] for sample in samples], dim=0),
        "pos": torch.cat([sample["pos"] for sample in samples], dim=0),
        "batch": torch.repeat_interleave(
            torch.arange(len(samples), dtype=torch.long),
            counts,
        ),
        "y": torch.stack([sample["y"] for sample in samples]),
        "raw_index": torch.stack(
            [sample["raw_index"] for sample in samples]
        ),
    }
