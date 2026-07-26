from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence

import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

from .geometry import canonicalize_pair_target


ATOM_TYPE = {
    "H": 0,
    "C": 1,
    "N": 2,
    "O": 3,
    "F": 4,
    "P": 5,
    "S": 6,
    "Cl": 7,
    "Br": 8,
    "I": 9,
    "B": 10,
    "Si": 11,
    "Se": 12,
    "As": 13,
    "Li": 14,
    "Na": 15,
    "K": 16,
    "Mg": 17,
    "Ca": 18,
    "Zn": 19,
    "Fe": 20,
    "Cu": 21,
    "Mn": 22,
    "Co": 23,
    "Ni": 24,
    "OTHER": 25,
}
NUM_ATOM_TYPES = 29  # Match the unified-pretraining vocabulary, including virtual/MASK entries.


@dataclass(frozen=True)
class XYZRecord:
    symbols: tuple[str, ...]
    pos: Tensor
    comment: str = ""


def normalize_symbol(symbol: str) -> str:
    text = str(symbol).strip()
    if not text:
        return "OTHER"
    if len(text) == 1:
        return text.upper()
    return text[0].upper() + text[1:].lower()


def atom_type_index(symbol: str) -> int:
    return ATOM_TYPE.get(normalize_symbol(symbol), ATOM_TYPE["OTHER"])


def read_xyz(path: str | Path) -> XYZRecord:
    path = Path(path)
    lines = path.read_text(errors="strict").splitlines()
    if len(lines) < 2:
        raise ValueError(f"invalid XYZ file: {path}")
    try:
        count = int(lines[0].strip())
    except ValueError as exc:
        raise ValueError(f"invalid atom count in {path}: {lines[0]!r}") from exc
    if len(lines) < count + 2:
        raise ValueError(f"truncated XYZ file {path}: expected {count} atom lines")
    symbols: list[str] = []
    coords: list[list[float]] = []
    for line_no, line in enumerate(lines[2 : 2 + count], start=3):
        fields = line.split()
        if len(fields) < 4:
            raise ValueError(f"invalid XYZ atom line {path}:{line_no}: {line!r}")
        symbols.append(normalize_symbol(fields[0]))
        try:
            coords.append([float(fields[1]), float(fields[2]), float(fields[3])])
        except ValueError as exc:
            raise ValueError(f"invalid XYZ coordinate {path}:{line_no}: {line!r}") from exc
    pos = torch.tensor(coords, dtype=torch.float32)
    if not bool(torch.isfinite(pos).all()):
        raise ValueError(f"non-finite coordinates in {path}")
    return XYZRecord(tuple(symbols), pos, lines[1])


@dataclass(frozen=True)
class PairGroup:
    pair_id: str
    molecule_a: Path
    molecule_b: Path
    targets: tuple[Path, ...]
    configuration_ids: tuple[int, ...]


_INDIVIDUAL_RE = re.compile(r"^mol_(?P<id>\d+)_(?P<role>[12])\.xyz$", re.IGNORECASE)
_PAIR_RE = re.compile(r"^(?P<id>\d+)_(?P<config>\d+)\.xyz$", re.IGNORECASE)


def scan_extracted_dataset(root: str | Path) -> list[PairGroup]:
    """Scan ``root/individual`` and ``root/pairs`` for raw IMP XYZ files."""
    root = Path(root)
    individual_dir = root / "individual"
    pair_dir = root / "pairs"
    if not individual_dir.is_dir() or not pair_dir.is_dir():
        raise FileNotFoundError(f"expected {individual_dir} and {pair_dir}")

    molecules: dict[str, dict[int, Path]] = {}
    for path in individual_dir.glob("*.xyz"):
        match = _INDIVIDUAL_RE.match(path.name)
        if match:
            molecules.setdefault(match.group("id"), {})[int(match.group("role"))] = path
    targets: dict[str, list[tuple[int, Path]]] = {}
    for path in pair_dir.glob("*.xyz"):
        match = _PAIR_RE.match(path.name)
        if match:
            targets.setdefault(match.group("id"), []).append((int(match.group("config")), path))

    groups: list[PairGroup] = []
    for pair_id in sorted(set(molecules).intersection(targets), key=int):
        roles = molecules[pair_id]
        if 1 not in roles or 2 not in roles:
            continue
        ordered = sorted(targets[pair_id], key=lambda item: item[0])
        groups.append(
            PairGroup(
                pair_id=pair_id,
                molecule_a=roles[1],
                molecule_b=roles[2],
                targets=tuple(path for _, path in ordered),
                configuration_ids=tuple(config for config, _ in ordered),
            )
        )
    return groups


def load_manifest(path: str | Path) -> list[PairGroup]:
    path = Path(path)
    groups: list[PairGroup] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        base = path.parent
        try:
            groups.append(
                PairGroup(
                    pair_id=str(row["pair_id"]),
                    molecule_a=(base / row["molecule_a"]).resolve(),
                    molecule_b=(base / row["molecule_b"]).resolve(),
                    targets=tuple((base / value).resolve() for value in row["targets"]),
                    configuration_ids=tuple(int(value) for value in row["configuration_ids"]),
                )
            )
        except Exception as exc:
            raise ValueError(f"invalid manifest row {path}:{line_no}") from exc
    return groups


def write_manifest(groups: Sequence[PairGroup], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    for group in groups:
        rows.append(
            json.dumps(
                {
                    "pair_id": group.pair_id,
                    "molecule_a": str(group.molecule_a.resolve().relative_to(path.parent.resolve())),
                    "molecule_b": str(group.molecule_b.resolve().relative_to(path.parent.resolve())),
                    "targets": [str(item.resolve().relative_to(path.parent.resolve())) for item in group.targets],
                    "configuration_ids": list(group.configuration_ids),
                },
                ensure_ascii=False,
            )
        )
    path.write_text("\n".join(rows) + ("\n" if rows else ""))


class IMPGroupedDataset(Dataset):
    """One item per molecular pair, containing a variable target conformer set.

    Raw pair XYZ files are split strictly by the isolated molecule atom counts;
    the publisher's ``Separated_Version_new`` files are deliberately not used.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        manifest: str | Path | None = None,
        pair_ids: Optional[Iterable[str]] = None,
        min_configurations: int = 1,
        strict: bool = True,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        groups = load_manifest(manifest) if manifest is not None else scan_extracted_dataset(self.root)
        allowed = None if pair_ids is None else {str(value) for value in pair_ids}
        self.groups = [
            group
            for group in groups
            if len(group.targets) >= int(min_configurations) and (allowed is None or group.pair_id in allowed)
        ]
        self.strict = bool(strict)
        if not self.groups:
            raise RuntimeError(f"no valid IMP pair groups found under {self.root}")

    def __len__(self) -> int:
        return len(self.groups)

    def _load_group(self, group: PairGroup) -> dict:
        mol_a = read_xyz(group.molecule_a)
        mol_b = read_xyz(group.molecule_b)
        expected_symbols = mol_a.symbols + mol_b.symbols
        targets: list[Tensor] = []
        oracle_r: list[Tensor] = []
        oracle_t: list[Tensor] = []
        frame_rank: list[Tensor] = []
        config_ids: list[int] = []

        for config_id, target_path in zip(group.configuration_ids, group.targets):
            try:
                pair = read_xyz(target_path)
                n_a = len(mol_a.symbols)
                n_b = len(mol_b.symbols)
                if pair.symbols == expected_symbols:
                    target_a = pair.pos[:n_a]
                    target_b = pair.pos[n_a:]
                elif pair.symbols == mol_b.symbols + mol_a.symbols:
                    # Category-3 pair 1602 stores all configurations as B+A,
                    # while its isolated files and the rest of the dataset use
                    # A+B.  Accept only an exact whole-molecule block swap;
                    # arbitrary atom permutations remain a hard error.
                    target_b = pair.pos[:n_b]
                    target_a = pair.pos[n_b:]
                else:
                    raise ValueError(
                        f"raw pair atom order mismatch in {target_path}: "
                        f"expected A+B {expected_symbols} or B+A {mol_b.symbols + mol_a.symbols}, "
                        f"got {pair.symbols}"
                    )
                canonical = canonicalize_pair_target(mol_a.pos, mol_b.pos, target_a, target_b)
            except Exception:
                if self.strict:
                    raise
                continue
            targets.append(torch.cat([canonical["target_a"], canonical["target_b"]], dim=0))
            oracle_r.append(canonical["oracle_R"])
            oracle_t.append(canonical["oracle_t"])
            frame_rank.append(canonical["frame_singular_values"])
            config_ids.append(int(config_id))

        if not targets:
            raise ValueError(f"pair {group.pair_id} has no valid target configurations")
        a = Data(
            x=torch.tensor([atom_type_index(value) for value in mol_a.symbols], dtype=torch.long),
            pos=mol_a.pos,
            symbols=mol_a.symbols,
        )
        b = Data(
            x=torch.tensor([atom_type_index(value) for value in mol_b.symbols], dtype=torch.long),
            pos=mol_b.pos,
            symbols=mol_b.symbols,
        )
        return {
            "pair_id": group.pair_id,
            "a": a,
            "b": b,
            "targets": torch.stack(targets, dim=0),
            "oracle_R": torch.stack(oracle_r, dim=0),
            "oracle_t": torch.stack(oracle_t, dim=0),
            "frame_singular_values": torch.stack(frame_rank, dim=0),
            "configuration_ids": config_ids,
        }

    def __getitem__(self, index: int) -> dict:
        return self._load_group(self.groups[index])


def collate_imp_samples(samples: Sequence[dict]) -> dict:
    if not samples:
        raise ValueError("cannot collate an empty sample list")
    return {
        "pair_id": [sample["pair_id"] for sample in samples],
        "a": Batch.from_data_list([sample["a"] for sample in samples]),
        "b": Batch.from_data_list([sample["b"] for sample in samples]),
        "targets": [sample["targets"] for sample in samples],
        "oracle_R": [sample["oracle_R"] for sample in samples],
        "oracle_t": [sample["oracle_t"] for sample in samples],
        "frame_singular_values": [sample["frame_singular_values"] for sample in samples],
        "configuration_ids": [sample["configuration_ids"] for sample in samples],
    }
