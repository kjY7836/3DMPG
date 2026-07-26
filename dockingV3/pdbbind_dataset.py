from __future__ import annotations

import math
from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from torch import Tensor
from torch.utils.data import Dataset
from torch_geometric.data import Batch, Data

try:
    from .modeling import RESIDUE_TYPE_TO_INDEX
except ImportError:
    from dockingV3.modeling import RESIDUE_TYPE_TO_INDEX


ATOM_TYPE = {
    "H": 0,
    "C": 1,
    "N": 2,
    "O": 3,
    "F": 4,
    "P": 5,
    "S": 6,
    "CL": 7,
    "BR": 8,
    "I": 9,
    "B": 10,
    "SI": 11,
    "SE": 12,
    "AS": 13,
    "LI": 14,
    "NA": 15,
    "K": 16,
    "MG": 17,
    "CA": 18,
    "ZN": 19,
    "FE": 20,
    "CU": 21,
    "MN": 22,
    "CO": 23,
    "NI": 24,
    "OTHER": 25,
}

_ALTERNATE_LIGAND_REORDER_TOLERANCE = 0.25
_ALTERNATE_LIGAND_H_REORDER_TOLERANCE = 2.5
_RDKIT_MAX_RANDOM_SEED = 2_147_483_647


def _atom_index(sym: str) -> int:
    s = str(sym).strip().upper()
    if not s:
        return ATOM_TYPE["OTHER"]
    if len(s) >= 2 and s[:2] in ATOM_TYPE:
        return ATOM_TYPE[s[:2]]
    return ATOM_TYPE.get(s[:1], ATOM_TYPE["OTHER"])


def _stable_conformer_seed(base_seed: int, complex_id: str) -> int:
    """Return a directory-order-independent positive RDKit random seed."""
    digest = hashlib.sha256(str(complex_id).strip().lower().encode("utf-8")).digest()
    offset = int.from_bytes(digest[:8], byteorder="big", signed=False)
    seed = (int(base_seed) + offset) % _RDKIT_MAX_RANDOM_SEED
    return seed if seed > 0 else 1


def _parse_sdf(path: Path) -> Tuple[Tensor, Tensor]:
    lines = path.read_text(errors="ignore").splitlines()
    if len(lines) < 4:
        raise ValueError(f"invalid sdf: {path}")
    counts = lines[3]
    n_atoms = int(counts[0:3])
    xs: List[List[float]] = []
    types: List[int] = []
    for ln in lines[4 : 4 + n_atoms]:
        xs.append([float(ln[0:10]), float(ln[10:20]), float(ln[20:30])])
        types.append(_atom_index(ln[31:34]))
    return torch.tensor(types, dtype=torch.long), torch.tensor(xs, dtype=torch.float32)


def _parse_mol2(path: Path) -> Tuple[Tensor, Tensor]:
    xs: List[List[float]] = []
    types: List[int] = []
    in_atoms = False
    for raw in path.read_text(errors="ignore").splitlines():
        line = raw.strip()
        if line.startswith("@<TRIPOS>ATOM"):
            in_atoms = True
            continue
        if line.startswith("@<TRIPOS>") and in_atoms:
            break
        if not in_atoms or not line:
            continue
        parts = line.split()
        if len(parts) < 6:
            continue
        xs.append([float(parts[2]), float(parts[3]), float(parts[4])])
        types.append(_atom_index(parts[5].split(".")[0]))
    if not xs:
        raise ValueError(f"no mol2 atoms parsed: {path}")
    return torch.tensor(types, dtype=torch.long), torch.tensor(xs, dtype=torch.float32)


def _alternate_ligand_path(path: Path) -> Optional[Path]:
    suffix = path.suffix.lower()
    alternate = path.with_suffix(".mol2" if suffix == ".sdf" else ".sdf") if suffix in {".sdf", ".mol2"} else None
    return alternate if alternate is not None and alternate.exists() else None


def _ligand_features(path: Path) -> Tuple[Tensor, Tensor]:
    suffix = path.suffix.lower()
    if suffix == ".sdf":
        return _parse_sdf(path)
    if suffix == ".mol2":
        return _parse_mol2(path)
    raise ValueError(f"unsupported ligand format: {path}")


def _ligand_coords(path: Path) -> Tensor:
    return _ligand_features(path)[1]


def _reorder_conformers_to_reference(
    conformers: Tensor,
    source_native_pos: Tensor,
    reference_native_pos: Tensor,
    source_atom_types: Optional[Tensor] = None,
    reference_atom_types: Optional[Tensor] = None,
    max_coordinate_mismatch: float = _ALTERNATE_LIGAND_REORDER_TOLERANCE,
    max_h_coordinate_mismatch: float = _ALTERNATE_LIGAND_H_REORDER_TOLERANCE,
) -> Tensor:
    if conformers.ndim != 3 or conformers.shape[1:] != source_native_pos.shape:
        raise ValueError(
            "alternate ligand conformer/source shape mismatch: "
            f"conformers={tuple(conformers.shape)}, source={tuple(source_native_pos.shape)}"
        )
    if source_native_pos.ndim != 2 or reference_native_pos.ndim != 2 or source_native_pos.size(1) != 3 or reference_native_pos.size(1) != 3:
        raise ValueError(
            "alternate ligand coordinates must have shape [num_atoms, 3]: "
            f"source={tuple(source_native_pos.shape)}, reference={tuple(reference_native_pos.shape)}"
        )
    if source_native_pos.size(0) != reference_native_pos.size(0) and (
        source_atom_types is None or reference_atom_types is None
    ):
        raise ValueError(
            "alternate ligand atom count mismatch requires source/reference atom types: "
            f"source={source_native_pos.size(0)}, reference={reference_native_pos.size(0)}"
        )
    distances = torch.cdist(source_native_pos.float(), reference_native_pos.float())
    if source_atom_types is not None or reference_atom_types is not None:
        if source_atom_types is None or reference_atom_types is None:
            raise ValueError("source/reference atom types must be provided together")
        source_atom_types = source_atom_types.detach().cpu().long().view(-1)
        reference_atom_types = reference_atom_types.detach().cpu().long().view(-1)
        if source_atom_types.numel() != source_native_pos.size(0) or reference_atom_types.numel() != reference_native_pos.size(0):
            raise ValueError(
                "alternate ligand atom type count mismatch: "
                f"source={source_atom_types.numel()}, reference={reference_atom_types.numel()}"
            )
        distances = distances.masked_fill(source_atom_types[:, None] != reference_atom_types[None, :], float("inf"))
    mapping = torch.full((source_native_pos.size(0),), -1, dtype=torch.long)
    used_source = set()
    used_reference = set()
    pairs = sorted(
        (float(distances[i, j].item()), int(i), int(j))
        for i in range(source_native_pos.size(0))
        for j in range(reference_native_pos.size(0))
    )
    for distance, source_i, reference_i in pairs:
        if not math.isfinite(distance):
            break
        if source_i in used_source or reference_i in used_reference:
            continue
        mapping[source_i] = reference_i
        used_source.add(source_i)
        used_reference.add(reference_i)
    if len(used_reference) != reference_native_pos.size(0):
        raise ValueError("failed to map alternate ligand atom order")
    matched_source = mapping >= 0
    if bool((~matched_source).any()):
        if source_atom_types is None or bool((source_atom_types[~matched_source] != ATOM_TYPE["H"]).any()):
            raise ValueError("unmatched alternate ligand atoms must all be hydrogens")
    matched_source_indices = torch.nonzero(matched_source, as_tuple=False).view(-1)
    mapped_distances = torch.tensor(
        [float(distances[i, mapping[i]].item()) for i in matched_source_indices],
        dtype=distances.dtype,
    )
    if source_atom_types is not None:
        hydrogen = source_atom_types[matched_source] == ATOM_TYPE["H"]
        heavy_distances = mapped_distances[~hydrogen]
        h_distances = mapped_distances[hydrogen]
        max_heavy_distance = float(heavy_distances.max().item()) if heavy_distances.numel() > 0 else 0.0
        max_h_distance = float(h_distances.max().item()) if h_distances.numel() > 0 else 0.0
        if max_heavy_distance > float(max_coordinate_mismatch):
            raise ValueError(
                f"failed to map alternate ligand heavy atom order: max coordinate mismatch {max_heavy_distance:.4f} A"
            )
        if max_h_distance > float(max_h_coordinate_mismatch):
            raise ValueError(f"failed to map alternate ligand H atom order: max coordinate mismatch {max_h_distance:.4f} A")
    else:
        max_distance = float(mapped_distances.max().item()) if mapped_distances.numel() > 0 else 0.0
        if max_distance > float(max_coordinate_mismatch):
            raise ValueError(f"failed to map alternate ligand atom order: max coordinate mismatch {max_distance:.4f} A")
    reordered = conformers.new_empty((conformers.size(0), reference_native_pos.size(0), 3))
    reordered[:, mapping[matched_source]] = conformers[:, matched_source]
    return reordered


def _rdkit_conformers(
    path: Path,
    native_pos: Tensor,
    seed: int,
    optimize_steps: int = 200,
    num_conformers: int = 1,
    mode: str = "equibind",
) -> Tensor:
    try:
        from rdkit import Chem
        from rdkit import RDLogger
        from rdkit.Chem import AllChem, rdDistGeom
    except ImportError as exc:
        raise ImportError(
            "seed_conformer='rdkit' requires RDKit. Install RDKit in the training environment "
            "or use a non-RDKit seed protocol."
        ) from exc
    RDLogger.DisableLog("rdApp.*")

    suffix = path.suffix.lower()
    if suffix == ".sdf":
        mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=False)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=False)
    else:
        raise ValueError(f"unsupported ligand format for RDKit conformer: {path}")
    if mol is None:
        raise ValueError(f"RDKit failed to read ligand: {path}")
    if mol.GetNumAtoms() != native_pos.size(0):
        raise ValueError(
            f"RDKit atom count mismatch for {path}: got {mol.GetNumAtoms()}, expected {native_pos.size(0)}"
        )
    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass

    mol.RemoveAllConformers()
    mode = str(mode)
    params = AllChem.ETKDGv2() if mode == "equibind" else AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.useRandomCoords = False
    conf_ids = list(rdDistGeom.EmbedMultipleConfs(mol, int(max(1, num_conformers)), params)) if mode == "equibind" else list(
        AllChem.EmbedMultipleConfs(mol, numConfs=int(max(1, num_conformers)), params=params)
    )
    if not conf_ids:
        params.useRandomCoords = True
        conf_ids = list(rdDistGeom.EmbedMultipleConfs(mol, int(max(1, num_conformers)), params)) if mode == "equibind" else list(
            AllChem.EmbedMultipleConfs(mol, numConfs=int(max(1, num_conformers)), params=params)
        )
    if not conf_ids:
        raise ValueError(f"RDKit ETKDG failed for {path}")
    if optimize_steps > 0:
        if mode == "equibind":
            AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=int(optimize_steps))
        else:
            for conf_id in conf_ids:
                try:
                    props = AllChem.MMFFGetMoleculeProperties(mol, mmffVariant="MMFF94s")
                    if props is not None:
                        AllChem.MMFFOptimizeMolecule(mol, props, confId=int(conf_id), maxIters=int(optimize_steps))
                    else:
                        AllChem.UFFOptimizeMolecule(mol, confId=int(conf_id), maxIters=int(optimize_steps))
                except Exception:
                    try:
                        AllChem.UFFOptimizeMolecule(mol, confId=int(conf_id), maxIters=int(optimize_steps))
                    except Exception:
                        pass

    all_xs = []
    for conf_id in conf_ids:
        conf = mol.GetConformer(int(conf_id))
        xs = [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(mol.GetNumAtoms())]
        all_xs.append(xs)
    return torch.tensor(all_xs, dtype=native_pos.dtype)


def _pdb_atom_name(line: str) -> str:
    return line[12:16].strip()


def _pdb_resname(line: str) -> str:
    return line[17:20].strip().upper() or "UNK"


def _pdb_xyz(line: str) -> List[float]:
    return [float(line[30:38]), float(line[38:46]), float(line[46:54])]


def _parse_pocket_pdb(path: Path) -> Tuple[Tensor, Tensor, Tensor]:
    ca_types: List[int] = []
    ca_pos: List[List[float]] = []
    all_pos: List[List[float]] = []
    seen = set()
    for line in path.read_text(errors="ignore").splitlines():
        if not (line.startswith("ATOM") or line.startswith("HETATM")):
            continue
        xyz = _pdb_xyz(line)
        all_pos.append(xyz)
        if _pdb_atom_name(line) != "CA" or not line.startswith("ATOM"):
            continue
        key = (line[21:22], line[22:27], line[17:20])
        if key in seen:
            continue
        seen.add(key)
        res = _pdb_resname(line)
        ca_types.append(RESIDUE_TYPE_TO_INDEX.get(res, RESIDUE_TYPE_TO_INDEX["UNK"]))
        ca_pos.append(xyz)
    if not ca_pos:
        raise ValueError(f"no C-alpha atoms parsed: {path}")
    return (
        torch.tensor(ca_types, dtype=torch.long),
        torch.tensor(ca_pos, dtype=torch.float32),
        torch.tensor(all_pos, dtype=torch.float32),
    )


def _parse_protein_pdb(
    path: Path,
    native_ligand_pos: Tensor,
    *,
    chain_selection: str = "equibind",
    chain_radius: float = 10.0,
) -> Tuple[Tensor, Tensor, Tensor, Tuple[str, ...]]:
    """Parse an EquiBind-style receptor from a full protein PDB.

    ``equibind`` retains every complete amino-acid chain having any valid
    residue atom within ``chain_radius`` of the native ligand.  If no chain
    matches, the nearest valid chain is retained.  ``all`` retains every valid
    chain.  Model nodes are C-alpha atoms; all atoms from the retained valid
    residues are returned separately for contact-label construction.
    """
    chain_selection = str(chain_selection).lower()
    if chain_selection not in {"equibind", "all"}:
        raise ValueError("chain_selection must be one of: equibind, all")
    if native_ligand_pos.ndim != 2 or native_ligand_pos.size(1) != 3:
        raise ValueError(f"native ligand coordinates must have shape [N, 3], got {tuple(native_ligand_pos.shape)}")

    # Keep one coordinate for each PDB atom identity. Prefer blank/A altlocs,
    # matching the conventional first-conformer interpretation used by
    # Bio.PDB in EquiBind preprocessing.
    residues: Dict[Tuple[str, str, str, str], Dict[str, List[float]]] = {}
    residue_order: List[Tuple[str, str, str, str]] = []
    for line in path.read_text(errors="ignore").splitlines():
        if not line.startswith("ATOM"):
            continue
        altloc = line[16:17]
        if altloc not in {" ", "A"}:
            continue
        resname = _pdb_resname(line)
        if resname == "HOH":
            continue
        chain_id = line[21:22]
        resseq = line[22:26]
        icode = line[26:27]
        residue_key = (chain_id, resseq, icode, resname)
        if residue_key not in residues:
            residues[residue_key] = {}
            residue_order.append(residue_key)
        atom_name = _pdb_atom_name(line)
        residues[residue_key].setdefault(atom_name, _pdb_xyz(line))

    valid_by_chain: Dict[str, List[Tuple[Tuple[str, str, str, str], Dict[str, List[float]]]]] = {}
    for residue_key in residue_order:
        atoms = residues[residue_key]
        if not {"N", "CA", "C"}.issubset(atoms):
            continue
        valid_by_chain.setdefault(residue_key[0], []).append((residue_key, atoms))
    if not valid_by_chain:
        raise ValueError(f"no complete amino-acid residues parsed: {path}")

    chain_distances: Dict[str, float] = {}
    ligand = native_ligand_pos.detach().cpu().float()
    for chain_id, chain_residues in valid_by_chain.items():
        chain_atoms = torch.tensor(
            [xyz for _, atoms in chain_residues for xyz in atoms.values()],
            dtype=torch.float32,
        )
        chain_distances[chain_id] = float(torch.cdist(ligand, chain_atoms).min().item())

    if chain_selection == "all":
        selected_chains = tuple(valid_by_chain.keys())
    else:
        selected_chains = tuple(
            chain_id for chain_id in valid_by_chain if chain_distances[chain_id] < float(chain_radius)
        )
        if not selected_chains:
            selected_chains = (min(chain_distances, key=chain_distances.get),)

    ca_types: List[int] = []
    ca_pos: List[List[float]] = []
    all_pos: List[List[float]] = []
    for chain_id in selected_chains:
        for residue_key, atoms in valid_by_chain[chain_id]:
            ca_types.append(RESIDUE_TYPE_TO_INDEX.get(residue_key[3], RESIDUE_TYPE_TO_INDEX["UNK"]))
            ca_pos.append(atoms["CA"])
            all_pos.extend(atoms.values())
    return (
        torch.tensor(ca_types, dtype=torch.long),
        torch.tensor(ca_pos, dtype=torch.float32),
        torch.tensor(all_pos, dtype=torch.float32),
        selected_chains,
    )


def _complex_structure_path(root: str | Path, cid: str, kind: str) -> Path:
    root = Path(root)
    candidates = (
        root / str(cid) / f"{cid}_{kind}.pdb",
        root / f"{cid}_{kind}.pdb",
    )
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"missing {kind} PDB for {cid}: tried {', '.join(str(path) for path in candidates)}")


def _ids_from_name_list(path: Path) -> Set[str]:
    ids: Set[str] = set()
    if not path.exists():
        raise FileNotFoundError(f"complex list not found: {path}")
    for raw in path.read_text(errors="ignore").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        ids.add(line.split()[0].lower())
    if not ids:
        raise ValueError(f"no complex ids found in {path}")
    return ids


def _random_so3(dtype: torch.dtype = torch.float32) -> Tensor:
    q = torch.randn(4, dtype=dtype)
    q = q / q.norm().clamp_min(1e-8)
    w, x, y, z = q.unbind()
    return torch.stack(
        [
            torch.stack([1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)]),
            torch.stack([2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)]),
            torch.stack([2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)]),
        ],
        dim=0,
    )


def _uniform_translation_ball(max_radius: float, dtype: torch.dtype = torch.float32) -> Tensor:
    direction = torch.randn(3, dtype=dtype)
    direction = direction / direction.norm().clamp_min(1e-8)
    radius = torch.rand((), dtype=dtype).pow(1.0 / 3.0) * float(max_radius)
    return direction * radius


def _training_random_rt(native_pos: Tensor, max_translate: float) -> Tensor:
    c = native_pos.mean(dim=0, keepdim=True)
    r = _random_so3(native_pos.dtype).to(native_pos)
    t = _uniform_translation_ball(max_translate, native_pos.dtype).to(native_pos)
    return (native_pos - c).matmul(r.transpose(0, 1)) + c + t


@dataclass
class RTSample:
    lig: Data
    pocket: Data
    target_pos: Tensor
    rec_all_atom_pos: Tensor
    complex_id: str
    ligand_path: str
    receptor_path: str = ""
    selected_chain_ids: Tuple[str, ...] = ()


class PdbbindPLRTDataset(Dataset):
    """PDBBind P-L folder dataset for V3 RT training.

    Expected ligand files are ``{id}_ligand.sdf`` or ``{id}_ligand.mol2``.
    The receptor source is selected with ``receptor_kind``. Model input is
    C-alpha only; retained receptor atoms are used for contact labels/checks.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        max_samples: Optional[int] = None,
        seed_conformer: str = "rdkit",
        max_translate: float = 12.0,
        conformer_seed: int = 13,
        rdkit_opt_steps: int = 200,
        conformer_cache_dir: Optional[str | Path] = None,
        num_conformers: int = 1,
        rdkit_mode: str = "equibind",
        pocket_root: Optional[str | Path] = None,
        receptor_root: Optional[str | Path] = None,
        receptor_kind: str = "pocket",
        receptor_file_kind: Optional[str] = None,
        chain_selection: str = "equibind",
        chain_radius: float = 10.0,
        complex_id_list: Optional[str | Path] = None,
    ) -> None:
        self.root = Path(root)
        self.seed_conformer = str(seed_conformer)
        if self.seed_conformer not in {"rdkit", "training_random_rt"}:
            raise ValueError("seed_conformer must be one of: rdkit, training_random_rt")
        self.max_translate = float(max_translate)
        self.conformer_seed = int(conformer_seed)
        self.rdkit_opt_steps = int(rdkit_opt_steps)
        self.num_conformers = int(max(1, num_conformers))
        self.rdkit_mode = str(rdkit_mode)
        if pocket_root is not None and receptor_root is not None:
            raise ValueError("pocket_root and receptor_root are aliases; provide only one")
        self.receptor_root = Path(receptor_root if receptor_root is not None else pocket_root) if (receptor_root is not None or pocket_root is not None) else None
        self.pocket_root = self.receptor_root  # Backward-compatible public alias.
        self.receptor_kind = str(receptor_kind).lower()
        if self.receptor_kind not in {"pocket", "protein"}:
            raise ValueError("receptor_kind must be one of: pocket, protein")
        self.receptor_file_kind = str(receptor_file_kind or self.receptor_kind).strip().lower()
        if not self.receptor_file_kind:
            raise ValueError("receptor_file_kind must not be empty")
        self.chain_selection = str(chain_selection).lower()
        if self.chain_selection not in {"equibind", "all"}:
            raise ValueError("chain_selection must be one of: equibind, all")
        self.chain_radius = float(chain_radius)
        if self.chain_radius <= 0:
            raise ValueError("chain_radius must be positive")
        self.conformer_cache_dir = Path(conformer_cache_dir) if conformer_cache_dir is not None else None
        if self.conformer_cache_dir is not None:
            self.conformer_cache_dir.mkdir(parents=True, exist_ok=True)
        self._conformer_cache: dict[tuple[str, str], Tensor] = {}
        structure_pattern = f"*_{self.receptor_file_kind}.pdb"
        dirs = [p for p in self.root.rglob("*") if p.is_dir() and any(p.glob(structure_pattern))]
        dirs.sort()
        self.requested_complex_ids: Optional[Set[str]] = None
        self.missing_complex_ids: Set[str] = set()
        if complex_id_list is not None:
            allowed = _ids_from_name_list(Path(complex_id_list))
            self.requested_complex_ids = allowed
            self.missing_complex_ids = allowed - {p.name.lower() for p in dirs}
            dirs = [p for p in dirs if p.name.lower() in allowed]
        if max_samples is not None:
            dirs = dirs[: int(max_samples)]
        self.complex_dirs = dirs
        if not self.complex_dirs:
            raise ValueError(f"no PDBBind complex folders found under {self.root}")

    def __len__(self) -> int:
        return len(self.complex_dirs)

    def _ligand(self, d: Path, cid: str) -> Tuple[Tensor, Tensor, Path]:
        sdf = d / f"{cid}_ligand.sdf"
        mol2 = d / f"{cid}_ligand.mol2"
        candidates = (mol2, sdf) if self.seed_conformer.startswith("rdkit") else (sdf, mol2)
        last_exc: Optional[Exception] = None
        for path in candidates:
            if not path.exists():
                continue
            try:
                if path.suffix.lower() == ".sdf":
                    x, pos = _parse_sdf(path)
                else:
                    x, pos = _parse_mol2(path)
                return x, pos, path
            except Exception as exc:
                last_exc = exc
        if last_exc is not None:
            raise last_exc
        raise FileNotFoundError(f"missing ligand sdf/mol2 for {cid}")

    def _cached_rdkit_conformers(
        self,
        idx: int,
        cid: str,
        lig_path: Path,
        native_pos: Tensor,
        native_atom_types: Optional[Tensor] = None,
    ) -> Tensor:
        seed = _stable_conformer_seed(self.conformer_seed, cid)
        key = (str(cid).lower(), lig_path.name)
        cached = self._conformer_cache.get(key)
        if cached is not None:
            return cached.clone()

        cache_path = None
        if self.conformer_cache_dir is not None:
            cache_name = (
                f"{cid}_seed{seed}_k{self.num_conformers}_{self.rdkit_mode}_opt{self.rdkit_opt_steps}_"
                f"{lig_path.suffix.lower().lstrip('.')}_{native_pos.size(0)}atoms.pt"
            )
            cache_path = self.conformer_cache_dir / cache_name
            if cache_path.exists():
                pos = torch.load(cache_path, map_location="cpu", weights_only=False)
                if not isinstance(pos, Tensor) or pos.ndim != 3 or pos.shape[1:] != native_pos.shape:
                    raise ValueError(f"invalid cached conformer: {cache_path}")
                pos = pos.to(dtype=native_pos.dtype)
                self._conformer_cache[key] = pos
                return pos.clone()

        try:
            pos = _rdkit_conformers(
                lig_path,
                native_pos,
                seed,
                self.rdkit_opt_steps,
                self.num_conformers,
                mode=self.rdkit_mode,
            )
        except Exception as primary_exc:
            alternate = _alternate_ligand_path(lig_path)
            if alternate is None:
                raise
            alternate_atom_types, alternate_native_pos = _ligand_features(alternate)
            try:
                pos = _rdkit_conformers(
                    alternate,
                    alternate_native_pos,
                    seed,
                    self.rdkit_opt_steps,
                    self.num_conformers,
                    mode=self.rdkit_mode,
                )
                reorder_kwargs = {}
                if native_atom_types is not None:
                    reorder_kwargs = {
                        "source_atom_types": alternate_atom_types,
                        "reference_atom_types": native_atom_types,
                    }
                pos = _reorder_conformers_to_reference(pos, alternate_native_pos, native_pos, **reorder_kwargs)
            except Exception as alternate_exc:
                raise RuntimeError(
                    f"RDKit conformer generation failed for both {lig_path} and {alternate}: "
                    f"primary={primary_exc}; alternate={alternate_exc}"
                ) from alternate_exc
        self._conformer_cache[key] = pos
        if cache_path is not None:
            torch.save(pos.cpu(), cache_path)
        return pos.clone()

    def _sample_cached_rdkit_conformer(
        self,
        idx: int,
        cid: str,
        lig_path: Path,
        native_pos: Tensor,
        native_atom_types: Optional[Tensor] = None,
    ) -> Tensor:
        conformers = self._cached_rdkit_conformers(idx, cid, lig_path, native_pos, native_atom_types)
        conf_idx = int(torch.randint(conformers.size(0), ()).item()) if conformers.size(0) > 1 else 0
        return conformers[conf_idx].clone()

    def __getitem__(self, idx: int) -> RTSample:
        d = self.complex_dirs[int(idx)]
        cid = d.name
        lig_x, native_pos, lig_path = self._ligand(d, cid)
        receptor_path = (
            _complex_structure_path(self.receptor_root, cid, self.receptor_file_kind)
            if self.receptor_root is not None
            else d / f"{cid}_{self.receptor_file_kind}.pdb"
        )
        if self.receptor_kind == "protein":
            poc_x, poc_pos, all_pos, selected_chain_ids = _parse_protein_pdb(
                receptor_path,
                native_pos,
                chain_selection=self.chain_selection,
                chain_radius=self.chain_radius,
            )
        else:
            poc_x, poc_pos, all_pos = _parse_pocket_pdb(receptor_path)
            selected_chain_ids = ()
        if self.seed_conformer == "rdkit":
            seed_pos = self._sample_cached_rdkit_conformer(int(idx), cid, lig_path, native_pos, lig_x)
        elif self.seed_conformer == "training_random_rt":
            seed_pos = _training_random_rt(native_pos, self.max_translate)
        else:
            raise ValueError(f"unknown seed_conformer: {self.seed_conformer}")
        return RTSample(
            lig=Data(x=lig_x, pos=seed_pos),
            pocket=Data(x=poc_x, pos=poc_pos),
            target_pos=native_pos,
            rec_all_atom_pos=all_pos,
            complex_id=cid,
            ligand_path=str(lig_path),
            receptor_path=str(receptor_path),
            selected_chain_ids=selected_chain_ids,
        )


def collate_rt_samples(samples: Sequence[RTSample]) -> dict:
    lig = Batch.from_data_list([s.lig for s in samples])
    pocket = Batch.from_data_list([s.pocket for s in samples])
    return {
        "lig": lig,
        "pocket": pocket,
        "target_pos": torch.cat([s.target_pos for s in samples], dim=0),
        "complex_id": [s.complex_id for s in samples],
        "ligand_path": [s.ligand_path for s in samples],
        "receptor_path": [s.receptor_path for s in samples],
        "selected_chain_ids": [s.selected_chain_ids for s in samples],
        "rec_all_atom_pos": [s.rec_all_atom_pos for s in samples],
    }
