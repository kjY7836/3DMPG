from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from torch.utils.data import Dataset
from torch_geometric.data import Data


PROJECT_ROOT = Path(__file__).resolve().parent.parent

# CLI task name -> (3Ddata directory, task type)
TASKS: dict[str, tuple[str, str]] = {
    "ames": ("ames", "classification"),
    "bbb": ("bbb", "classification"),
    "cyp_2c9": ("cyp_2c9", "regression"),
    "cyp_2d6": ("cyp_2d6", "regression"),
    "cyp_3a4": ("cyp_3a4", "regression"),
    "human_mic_cl": ("human_mic_cl", "regression"),
    "logd": ("logd", "regression"),
    "mouse_mic_cl": ("mouse_mic_cl", "regression"),
    "ppb": ("ppb", "regression"),
    "rat_mic_cl": ("rat_mic_cl", "regression"),
    "solubility": ("solubility", "regression"),
}

@dataclass(frozen=True)
class MoleculeRecord:
    mol_idx: int
    smiles: str
    value: float
    scaffold_id: str
    split: str
    conformers: tuple[Path, ...]


def _existing_conformer_paths(row: pd.Series, property_dir: Path) -> tuple[Path, ...]:
    names = [name.strip() for name in str(row.get("conf_files", "")).split(";") if name.strip()]
    scaffold_id = str(row.get("scaffold_id", "")).strip()
    return tuple(path for name in names if (path := property_dir / scaffold_id / name).is_file())


def load_manifest_records(
    task: str,
    data_3d_root: str | Path | None = None,
) -> list[MoleculeRecord]:
    """Load usable molecules while honoring the supplied scaffold train/test split."""
    if task not in TASKS:
        raise KeyError(f"Unknown task {task!r}; choose from {sorted(TASKS)}")
    folder, _ = TASKS[task]
    root = Path(data_3d_root) if data_3d_root else Path(__file__).resolve().parent / "3Ddata"
    property_dir = root / folder
    manifest_path = property_dir / "manifest.csv"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    frame = pd.read_csv(manifest_path)
    required = {"mol_idx", "Smiles_unify", "value", "scaffold_id", "scaffold_train_test_label", "conf_files"}
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{manifest_path} is missing columns: {missing}")

    records: list[MoleculeRecord] = []
    for _, row in frame.iterrows():
        try:
            value = float(row["value"])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        split = str(row["scaffold_train_test_label"]).strip().lower()
        if split not in {"train", "test"}:
            continue
        conformers = _existing_conformer_paths(row, property_dir)
        if not conformers:
            continue
        records.append(
            MoleculeRecord(
                mol_idx=int(row["mol_idx"]),
                smiles=str(row["Smiles_unify"]),
                value=value,
                scaffold_id=str(row["scaffold_id"]),
                split=split,
                conformers=conformers,
            )
        )
    if not records:
        raise RuntimeError(f"No usable 3D conformers found from {manifest_path}")
    return records


def scaffold_train_val_test_split(
    records: Sequence[MoleculeRecord],
    *,
    val_fraction: float = 0.1,
    seed: int = 42,
    cv_fold: int | None = None,
) -> tuple[list[MoleculeRecord], list[MoleculeRecord], list[MoleculeRecord]]:
    """Keep the supplied test split and optionally hold out whole train scaffolds for validation."""
    if not 0.0 <= val_fraction < 1.0:
        raise ValueError("val_fraction must be in [0, 1)")
    train_pool = [record for record in records if record.split == "train"]
    test = [record for record in records if record.split == "test"]
    if not train_pool:
        raise ValueError("The supplied scaffold split contains no training molecules")
    if not test:
        raise ValueError("The supplied scaffold split contains no test molecules")
    if cv_fold is None and val_fraction == 0.0:
        return train_pool, [], test

    by_scaffold: dict[str, list[MoleculeRecord]] = {}
    for record in train_pool:
        by_scaffold.setdefault(record.scaffold_id, []).append(record)
    groups = list(by_scaffold.values())
    random.Random(seed).shuffle(groups)
    if cv_fold is not None:
        if cv_fold not in range(5) or len(groups) < 5:
            raise ValueError("Five-fold CV requires at least five scaffolds and fold 0..4")
        sizes = [0] * 5
        held_out = set()
        for group in sorted(groups, key=len, reverse=True):
            fold = min(range(5), key=sizes.__getitem__)
            sizes[fold] += len(group)
            if fold == cv_fold:
                held_out.add(group[0].scaffold_id)
        return ([r for r in train_pool if r.scaffold_id not in held_out],
                [r for r in train_pool if r.scaffold_id in held_out], test)
    target = max(1, round(len(train_pool) * val_fraction))
    val_groups: list[list[MoleculeRecord]] = []
    count = 0
    for group in groups:
        if len(val_groups) + 1 == len(groups):
            break
        val_groups.append(group)
        count += len(group)
        if count >= target:
            break
    val_ids = {record.mol_idx for group in val_groups for record in group}
    train = [record for record in train_pool if record.mol_idx not in val_ids]
    val = [record for record in train_pool if record.mol_idx in val_ids]
    if not train or not val:
        raise ValueError("Unable to construct non-empty scaffold-disjoint train/validation sets")
    return train, val, test


class ADMET3DDataset(Dataset):
    """Read one SDF conformer per molecule.

    With ``random_conformer=True``, ``set_epoch`` changes the sampled conformer for every
    molecule. Sampling is derived from (seed, epoch, molecule id), so it is reproducible
    and independent of DataLoader worker scheduling.
    """

    def __init__(
        self,
        records: Iterable[MoleculeRecord],
        *,
        random_conformer: bool,
        all_conformers: bool = False,
        seed: int = 42,
    ) -> None:
        self.records = list(records)
        self.random_conformer = bool(random_conformer)
        self.all_conformers = bool(all_conformers)
        if self.random_conformer and self.all_conformers:
            raise ValueError("random_conformer and all_conformers cannot both be enabled")
        self.samples = (
            [(record_idx, conf_idx) for record_idx, record in enumerate(self.records) for conf_idx in range(len(record.conformers))]
            if self.all_conformers
            else [(record_idx, None) for record_idx in range(len(self.records))]
        )
        self.seed = int(seed)
        self.epoch = 0
        RDLogger.DisableLog("rdApp.warning")
        RDLogger.DisableLog("rdApp.error")

    def __len__(self) -> int:
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def conformer_index(self, index: int) -> int:
        record_index, fixed_conf = self.samples[index]
        if fixed_conf is not None:
            return fixed_conf
        record = self.records[record_index]
        if not self.random_conformer or len(record.conformers) == 1:
            return 0
        # A local RNG avoids shared mutable random state across worker processes.
        key = self.seed * 1_000_003 + self.epoch * 97_409 + record.mol_idx * 65_537
        return random.Random(key).randrange(len(record.conformers))

    @staticmethod
    def _read_sdf(path: Path) -> Chem.Mol:
        mol: Chem.Mol | None = None
        for sanitize in (True, False):
            supplier = Chem.SDMolSupplier(str(path), removeHs=False, sanitize=sanitize)
            mol = supplier[0] if supplier is not None and len(supplier) else None
            if mol is not None and mol.GetNumConformers() > 0:
                break
        if mol is None or mol.GetNumConformers() == 0:
            raise RuntimeError(f"Cannot read a 3D molecule from {path}")
        return mol

    def __getitem__(self, index: int) -> Data:
        record_index, _ = self.samples[index]
        record = self.records[record_index]
        conf_idx = self.conformer_index(index)
        path = record.conformers[conf_idx]
        mol = self._read_sdf(path)

        # Import the project's canonical atom mapping lazily, after train.py has added
        # the repository root to sys.path.
        from utils.molecular_utils import get_atom_features

        conf = mol.GetConformer()
        atom_types = [int(get_atom_features(atom)) for atom in mol.GetAtoms()]
        positions = [tuple(conf.GetAtomPosition(i)) for i in range(mol.GetNumAtoms())]
        if not atom_types:
            raise RuntimeError(f"Molecule has no atoms: {path}")
        return Data(
            x=torch.tensor(atom_types, dtype=torch.long),
            pos=torch.tensor(np.asarray(positions, dtype=np.float32), dtype=torch.float32),
            y=torch.tensor([record.value], dtype=torch.float32),
            mol_idx=torch.tensor([record.mol_idx], dtype=torch.long),
            conf_idx=torch.tensor([conf_idx], dtype=torch.long),
        )


def assert_disjoint_scaffolds(*splits: Sequence[MoleculeRecord]) -> None:
    scaffold_sets = [{record.scaffold_id for record in split} for split in splits if split]
    for i, left in enumerate(scaffold_sets):
        for right in scaffold_sets[i + 1 :]:
            overlap = left.intersection(right)
            if overlap:
                sample = sorted(overlap)[:5]
                raise ValueError(f"Scaffold leakage detected; examples: {sample}")
