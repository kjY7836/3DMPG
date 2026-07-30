#!/usr/bin/env python3
"""Evaluate DockingV3 RT initialization on the fixed PDBBind time-split test set.

Every method receives the same cached RDKit conformer for each
``(repeat, complex_id)`` sample. Optional SMINA branches compare standalone
SMINA with model-initialized SMINA on that shared input.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import torch
from torch.utils.data import DataLoader, Dataset, Subset

V3_ROOT = Path(__file__).resolve().parents[1]
POINTCLOUD_ROOT = V3_ROOT.parent
if str(POINTCLOUD_ROOT) not in sys.path:
    sys.path.insert(0, str(POINTCLOUD_ROOT))

from docking.losses import make_oracle_rt
from docking.modeling import RTInitializerConfig, RTInitializerModel
from docking.pdbbind_dataset import ATOM_TYPE, PdbbindPLRTDataset, _parse_protein_pdb, collate_rt_samples


try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - tqdm is optional.
    tqdm = None


_CONFIG_KEYS = set(RTInitializerConfig.__dataclass_fields__.keys())
_HYDROGEN_TYPE = int(ATOM_TYPE["H"])
_SYMMETRY_PERM_CACHE: Dict[str, List[torch.Tensor]] = {}
_DIFFDOCK_PDB_MAPPING_CACHE: Dict[str, tuple[List[torch.Tensor], List[int], List[int]]] = {}
_RECEPTOR_PREP_LOCKS: Dict[str, threading.Lock] = {}
_RECEPTOR_PREP_LOCKS_LOCK = threading.Lock()


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Test DockingV3 RT initializer on the fixed PDBBind time split.")
    p.add_argument("--data_root", type=str, default=str(V3_ROOT / "test/compare/data/PDBBind"))
    p.add_argument("--pdbbind_timesplit_file", type=str, default=str(V3_ROOT / "data_splits/timesplit_test.txt"))
    p.add_argument("--checkpoint", type=str, default=str(V3_ROOT / "checkpoints/rt_initializer_best.pt"))
    p.add_argument("--output_csv", type=str, default=str(V3_ROOT / "test/rt_test_predictions.csv"))
    p.add_argument("--summary_json", type=str, default=str(V3_ROOT / "test/rt_test_summary.json"))
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--success_thresholds", type=str, default="2.0,3.0,4.0,5.0")

    p.add_argument("--rdkit_mode", choices=["equibind", "fast"], default="equibind")
    p.add_argument("--rdkit_opt_steps", type=int, default=200)
    p.add_argument("--num_conformers", type=int, default=1)
    p.add_argument("--num_repeats", type=int, default=1)
    p.add_argument("--best_of_n", action="store_true")
    p.add_argument("--conformer_cache_dir", type=str, default="")
    p.add_argument("--hidden_dim", type=int, default=0, help="Override checkpoint config when > 0.")
    p.add_argument("--num_layers", type=int, default=0, help="Override checkpoint config when > 0.")
    p.add_argument("--no_checkpoint_config", action="store_true")
    p.add_argument(
        "--model_receptor_kind",
        choices=["auto", "pocket", "protein"],
        default="protein",
        help=(
            "Model receptor source; defaults to EquiBind-compatible protein input. "
            "auto restores data_config from the checkpoint (legacy checkpoints use pocket)."
        ),
    )
    p.add_argument("--model_chain_selection", choices=["auto", "equibind", "all"], default="equibind")
    p.add_argument(
        "--model_protein_receptor_variant",
        choices=["raw", "processed"],
        default="raw",
        help="Model receptor: raw uses {id}_protein.pdb; processed uses {id}_protein_processed.pdb.",
    )
    p.add_argument(
        "--smina_protein_receptor_variant",
        choices=["raw", "processed"],
        default="processed",
        help=(
            "EquiBind-style SMINA receptor: raw uses {id}_protein.pdb; processed uses the "
            "Open Babel + Reduce {id}_protein_processed.pdb."
        ),
    )
    p.add_argument(
        "--protein_receptor_variant",
        choices=["raw", "processed"],
        default=None,
        help="Deprecated compatibility option that overrides both model and SMINA receptor variants.",
    )
    p.add_argument(
        "--model_chain_radius",
        type=float,
        default=10.0,
        help="Native-ligand chain-selection radius in A; EquiBind uses 10 A. Set <= 0 to restore the checkpoint value.",
    )

    p.add_argument("--run_smina", action="store_true", help="Run standalone smina blind docking in a receptor-covering box.")
    p.add_argument("--run_model_smina", action="store_true", help="Run smina after model RT prediction.")
    p.add_argument(
        "--smina_only",
        action="store_true",
        help="Skip model RMSD eval; only run --run_smina / --run_model_smina (requires one of them).",
    )
    p.add_argument("--smina_bin", type=str, default="smina")
    p.add_argument(
        "--smina_protocol",
        choices=["pdbqt", "diffdock"],
        default="pdbqt",
        help="pdbqt keeps the previous prepared-PDBQT smina path; diffdock matches the GNINA --cnn_scoring none baseline.",
    )
    p.add_argument(
        "--smina_model_box",
        choices=["predicted", "receptor"],
        default="predicted",
        help=(
            "Search box for --run_model_smina: "
            "'predicted' autoboxes the model pose; "
            "'receptor' uses the same pocket/protein autobox as bare smina "
            "(model pose is still the docking starting ligand)."
        ),
    )
    p.add_argument(
        "--smina_model_box_padding",
        type=float,
        default=5.0,
        help="Buffer in A around the predicted ligand bounding box when --smina_model_box predicted.",
    )
    p.add_argument("--smina_work_dir", type=str, default=str(V3_ROOT / "test/smina_work"))
    p.add_argument(
        "--smina_receptor_kind",
        choices=["protein", "pocket", "equibind"],
        default="equibind",
        help=(
            "SMINA receptor source. equibind reads the protein PDB and retains the complete "
            "native-ligand-selected chains used by the model."
        ),
    )
    p.add_argument(
        "--smina_autobox_add",
        dest="smina_autobox_add",
        type=float,
        default=4.0,
        help="Buffer in A for smina --autobox_ligand around the prepared receptor.",
    )
    p.add_argument("--smina_exhaustiveness", type=int, default=8)
    p.add_argument("--smina_num_modes", type=int, default=10)
    p.add_argument("--smina_jobs", type=int, default=1, help="Number of concurrent smina subprocesses.")
    p.add_argument("--smina_cpu", type=int, default=16)
    p.add_argument("--smina_seed", type=int, default=-1, help="Pass --seed only when >= 0; default leaves smina's random seed unchanged.")
    p.add_argument("--smina_timeout", type=float, default=300.0)
    p.add_argument("--smina_no_gpu", action="store_true", help="Pass --no_gpu in the DiffDock/GNINA protocol.")
    p.add_argument(
        "--smina_rmsd_method",
        choices=["obrms", "rdkit_graph"],
        default="obrms",
        help="RMSD evaluator for DiffDock/GNINA PDB poses; obrms matches the EquiBind paper.",
    )
    p.add_argument("--obrms_bin", type=str, default="obrms")
    p.add_argument(
        "--no_smina_diffdock_rdkit_init",
        action="store_true",
        help="In DiffDock protocol, reuse the dataset RDKit seed instead of regenerating the GNINA baseline ligand PDB.",
    )
    p.add_argument(
        "--diffdock_data_root",
        type=str,
        default="",
        help=(
            "Optional DiffDock processed PDBBind root. When set with --smina_protocol diffdock, "
            "use {cid}_protein_processed.pdb and {cid}_ligand.sdf/mol2 from this root for the "
            "bare GNINA/SMINA baseline."
        ),
    )
    p.add_argument("--pythonsh", type=str, default="pythonsh")
    p.add_argument(
        "--prepare_receptor4",
        type=str,
        default="prepare_receptor4.py",
    )
    p.add_argument(
        "--prepare_ligand4",
        type=str,
        default="prepare_ligand4.py",
    )
    p.add_argument(
        "--obabel_bin",
        type=str,
        default="obabel",
        help="Open Babel fallback for receptors that ADFRsuite cannot prepare.",
    )
    p.add_argument("--keep_smina_inputs", action="store_true")
    p.add_argument("--no_progress", action="store_true")
    return p.parse_args(argv)


def _thresholds(raw: str) -> List[float]:
    vals = [float(x.strip()) for x in str(raw).split(",") if x.strip()]
    if not vals:
        raise ValueError("--success_thresholds must contain at least one numeric threshold")
    return vals


def _read_strings(path: str | Path) -> List[str]:
    return [line.strip() for line in Path(path).read_text().splitlines() if line.strip()]


def _device(name: str) -> torch.device:
    if str(name).startswith("cuda") and not torch.cuda.is_available():
        print("warning: CUDA requested but unavailable; falling back to CPU", flush=True)
        return torch.device("cpu")
    return torch.device(name)


def _progress(xs: Iterable[Any], desc: str, enabled: bool) -> Iterable[Any]:
    if enabled and tqdm is not None:
        return tqdm(xs, desc=desc, dynamic_ncols=True)
    return xs


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = dict(batch)
    out["lig"] = out["lig"].to(device, non_blocking=True)
    out["pocket"] = out["pocket"].to(device, non_blocking=True)
    out["target_pos"] = out["target_pos"].to(device, non_blocking=True)
    return out


def _load_checkpoint(path: str, device: torch.device) -> Dict[str, Any]:
    ckpt_path = Path(path)
    if not ckpt_path.exists():
        raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")
    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    if not isinstance(ckpt, dict):
        raise ValueError(f"checkpoint must be a dict, got {type(ckpt).__name__}")
    return ckpt


def _build_config(args: argparse.Namespace, ckpt: Dict[str, Any]) -> RTInitializerConfig:
    cfg_dict: Dict[str, Any] = {}
    raw_cfg = ckpt.get("config") if isinstance(ckpt, dict) else None
    if isinstance(raw_cfg, dict) and not args.no_checkpoint_config:
        cfg_dict.update({k: v for k, v in raw_cfg.items() if k in _CONFIG_KEYS})
    if int(args.hidden_dim) > 0:
        cfg_dict["hidden_dim"] = int(args.hidden_dim)
    if int(args.num_layers) > 0:
        cfg_dict["num_layers"] = int(args.num_layers)
    return RTInitializerConfig(**cfg_dict)


def _load_model(args: argparse.Namespace, device: torch.device) -> RTInitializerModel:
    ckpt = _load_checkpoint(args.checkpoint, device)
    data_cfg = ckpt.get("data_config", {}) if isinstance(ckpt, dict) else {}
    if not isinstance(data_cfg, dict):
        data_cfg = {}
    if str(args.model_receptor_kind) == "auto":
        args.model_receptor_kind = str(data_cfg.get("receptor_kind", "pocket"))
    if str(args.model_chain_selection) == "auto":
        args.model_chain_selection = str(data_cfg.get("chain_selection", "equibind"))
    if float(args.model_chain_radius) <= 0:
        args.model_chain_radius = float(data_cfg.get("chain_radius", 10.0))
    cfg = _build_config(args, ckpt)
    model = RTInitializerModel(cfg, init_weights=None).to(device)
    state = ckpt.get("model", ckpt.get("state_dict", ckpt))
    if not isinstance(state, dict):
        raise ValueError("checkpoint does not contain a model/state_dict mapping")
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing:
        print(f"warning: missing keys when loading checkpoint: {len(missing)}", flush=True)
    if unexpected:
        print(f"warning: unexpected keys when loading checkpoint: {len(unexpected)}", flush=True)
    model.eval()
    return model


def _resolve_data_root(args: argparse.Namespace) -> str:
    return str(args.data_root)


def _build_dataset(args: argparse.Namespace) -> Dataset:
    cache_dir = args.conformer_cache_dir.strip() or None
    data_root = _resolve_data_root(args)
    receptor_kind = "pocket" if str(args.model_receptor_kind) == "auto" else str(args.model_receptor_kind)
    chain_selection = "equibind" if str(args.model_chain_selection) == "auto" else str(args.model_chain_selection)
    chain_radius = float(args.model_chain_radius) if float(args.model_chain_radius) > 0 else 10.0
    receptor_file_kind = _model_protein_receptor_file_kind(args) if receptor_kind == "protein" else receptor_kind
    ds = PdbbindPLRTDataset(
        data_root,
        max_samples=args.max_samples or None,
        seed_conformer="rdkit",
        conformer_seed=args.seed,
        rdkit_opt_steps=args.rdkit_opt_steps,
        conformer_cache_dir=cache_dir,
        num_conformers=args.num_conformers,
        rdkit_mode=args.rdkit_mode,
        receptor_kind=receptor_kind,
        receptor_file_kind=receptor_file_kind,
        chain_selection=chain_selection,
        chain_radius=chain_radius,
        complex_id_list=args.pdbbind_timesplit_file,
    )
    args.resolved_data_root = data_root
    print(
        f"model receptor input: kind={receptor_kind}, file={receptor_file_kind}, chain_selection={chain_selection}, "
        f"chain_radius={chain_radius:g}A, representation=C-alpha",
        flush=True,
    )
    if ds.requested_complex_ids is not None:
        missing_ids = sorted(ds.missing_complex_ids)
        print(
            f"PDBBind complex list: requested={len(ds.requested_complex_ids)}, "
            f"available={len(ds)}, missing={len(missing_ids)}",
            flush=True,
        )
        if missing_ids:
            preview = ", ".join(missing_ids[:20])
            suffix = f", ... ({len(missing_ids) - 20} more)" if len(missing_ids) > 20 else ""
            print(f"warning: missing requested complex folders: {preview}{suffix}", flush=True)
    return ds


def _complex_dir(ds: Dataset, idx: int) -> Path:
    dirs = getattr(ds, "complex_dirs", None)
    if dirs is None:
        raise TypeError("smina evaluation requires a PdbbindPLRTDataset with complex_dirs")
    return Path(dirs[int(idx)])


def _receptor_path(complex_dir: Path, cid: str, kind: str) -> Path:
    preferred = complex_dir / f"{cid}_{kind}.pdb"
    fallback = complex_dir / f"{cid}_pocket.pdb"
    if preferred.exists():
        return preferred
    if fallback.exists():
        return fallback
    raise FileNotFoundError(f"missing receptor pdb for {cid}: tried {preferred} and {fallback}")


def _protein_receptor_variant(args: argparse.Namespace, consumer: str) -> str:
    shared = getattr(args, "protein_receptor_variant", None)
    if shared is not None and str(shared).strip():
        variant = str(shared).strip().lower()
    else:
        attr = f"{consumer}_protein_receptor_variant"
        default = "raw" if consumer == "model" else "processed"
        variant = str(getattr(args, attr, default)).strip().lower()
    if variant not in {"raw", "processed"}:
        raise ValueError(f"unknown {consumer} protein receptor variant: {variant}")
    return variant


def _protein_receptor_file_kind(args: argparse.Namespace, consumer: str) -> str:
    variant = _protein_receptor_variant(args, consumer)
    if variant == "raw":
        return "protein"
    return "protein_processed"


def _model_protein_receptor_file_kind(args: argparse.Namespace) -> str:
    return _protein_receptor_file_kind(args, "model")


def _smina_protein_receptor_file_kind(args: argparse.Namespace) -> str:
    return _protein_receptor_file_kind(args, "smina")


def _equibind_source_receptor_path(complex_dir: Path, cid: str, args: argparse.Namespace) -> Path:
    file_kind = _smina_protein_receptor_file_kind(args)
    protein = complex_dir / f"{cid}_{file_kind}.pdb"
    if not protein.is_file():
        raise FileNotFoundError(
            f"missing {_protein_receptor_variant(args, 'smina')} protein PDB "
            f"required for EquiBind receptor selection: {protein}"
        )
    return protein


def _diffdock_ligand_path(d: Path, cid: str) -> Optional[Path]:
    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError("DiffDock/GNINA baseline ligand selection requires RDKit") from exc

    sdf = d / f"{cid}_ligand.sdf"
    mol2 = d / f"{cid}_ligand.mol2"
    if sdf.exists() and Chem.MolFromMolFile(str(sdf), removeHs=False, sanitize=True) is not None:
        return sdf
    if mol2.exists() and Chem.MolFromMol2File(str(mol2), removeHs=False, sanitize=True) is not None:
        return mol2
    if sdf.exists():
        return sdf
    if mol2.exists():
        return mol2
    return None


def _diffdock_baseline_paths(args: argparse.Namespace, complex_dir: Path, cid: str, fallback_ligand: Path) -> tuple[Path, Path, str]:
    root_raw = str(getattr(args, "diffdock_data_root", "")).strip()
    if root_raw:
        d = Path(root_raw) / str(cid)
        receptor = d / f"{cid}_{_smina_protein_receptor_file_kind(args)}.pdb"
        ligand = _diffdock_ligand_path(d, cid)
        if not receptor.is_file() or ligand is None:
            missing = []
            if not receptor.is_file():
                missing.append("protein")
            if ligand is None:
                missing.append("ligand")
            raise FileNotFoundError(f"missing DiffDock processed {'/'.join(missing)} files for {cid} under {d}")
        return receptor, ligand, "diffdock_data_root"
    receptor = (
        _equibind_source_receptor_path(complex_dir, cid, args)
        if str(args.smina_receptor_kind) == "equibind"
        else _receptor_path(complex_dir, cid, str(args.smina_receptor_kind))
    )
    return receptor, _diffdock_ligand_path(complex_dir, cid) or fallback_ligand, "dataset"


def _pdb_all_coords(path: Path) -> torch.Tensor:
    xs = []
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("ATOM") or line.startswith("HETATM"):
            xs.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if not xs:
        raise ValueError(f"no receptor atoms parsed from {path}")
    return torch.tensor(xs, dtype=torch.float32)


def _box_from_coords(coords: torch.Tensor, padding: float) -> tuple[torch.Tensor, torch.Tensor]:
    lo = coords.float().min(dim=0).values
    hi = coords.float().max(dim=0).values
    center = (lo + hi) * 0.5
    size = (hi - lo).clamp_min(1e-3) + float(padding) * 2.0
    return center, size


def _equibind_receptor_pdb(
    receptor: Path,
    native_ligand_pos: torch.Tensor,
    complex_id: str,
    args: argparse.Namespace,
) -> Path:
    """Materialize the complete protein chains selected by EquiBind preprocessing."""
    chain_selection = str(getattr(args, "model_chain_selection", "equibind"))
    if chain_selection == "auto":
        chain_selection = "equibind"
    chain_radius = float(getattr(args, "model_chain_radius", 10.0))
    if chain_radius <= 0:
        chain_radius = 10.0
    _, _, _, selected_chain_ids = _parse_protein_pdb(
        receptor,
        native_ligand_pos,
        chain_selection=chain_selection,
        chain_radius=chain_radius,
    )
    selected_chains = set(selected_chain_ids)

    residue_atoms: Dict[tuple[str, str, str, str], set[str]] = {}
    atom_records: List[tuple[tuple[str, str, str, str], str]] = []
    for line in receptor.read_text(errors="ignore").splitlines():
        if not line.startswith("ATOM"):
            continue
        if line[16:17] not in {" ", "A"}:
            continue
        resname = line[17:20].strip().upper()
        if resname == "HOH":
            continue
        key = (line[21:22], line[22:26], line[26:27], resname)
        residue_atoms.setdefault(key, set()).add(line[12:16].strip())
        atom_records.append((key, line))

    valid_residues = {
        key
        for key, atom_names in residue_atoms.items()
        if key[0] in selected_chains and {"N", "CA", "C"}.issubset(atom_names)
    }
    output_lines: List[str] = []
    previous_chain: Optional[str] = None
    for key, line in atom_records:
        if key not in valid_residues:
            continue
        if previous_chain is not None and key[0] != previous_chain:
            output_lines.append("TER")
        output_lines.append(line)
        previous_chain = key[0]
    if not output_lines:
        raise ValueError(f"no EquiBind-selected receptor atoms retained for {complex_id}: {receptor}")
    output_lines.extend(["TER", "END"])

    out = Path(args.smina_work_dir) / "equibind_receptors" / f"{complex_id}_protein_equibind.pdb"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(output_lines) + "\n")
    return out


def _log_affinity(path: Path) -> float:
    if not path.exists():
        return float("nan")
    text = path.read_text(errors="ignore")
    for pat in (
        r"minimizedAffinity\s+(-?\d+(?:\.\d+)?)",
        r"Affinity:\s+(-?\d+(?:\.\d+)?)",
        r"^\s*1\s+(-?\d+(?:\.\d+)?)\s+",
    ):
        m = re.search(pat, text, flags=re.MULTILINE)
        if m:
            return float(m.group(1))
    return float("nan")


def _single_centroid_distance(pred: torch.Tensor, target: torch.Tensor) -> float:
    if pred.shape != target.shape:
        return float("nan")
    return float((pred.float().mean(dim=0) - target.float().mean(dim=0)).norm().item())


def _heavy_mask(atom_types: torch.Tensor) -> torch.Tensor:
    return atom_types.detach().cpu().long().view(-1) != _HYDROGEN_TYPE


def _masked_pos(pos: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return pos[mask.to(device=pos.device)].detach().cpu()


def _heavy_positions(pos: torch.Tensor, heavy_mask: torch.Tensor, label: str, ligand_template: Path) -> torch.Tensor:
    pos_cpu = pos.detach().cpu()
    mask = heavy_mask.detach().cpu().bool().view(-1)
    if int(pos_cpu.size(0)) != int(mask.numel()):
        raise ValueError(
            f"{label}/heavy mask atom count mismatch for {ligand_template}: "
            f"{label} has {int(pos_cpu.size(0))} atoms, heavy mask has {int(mask.numel())}"
        )
    return pos_cpu[mask]


def _rdkit_mol_for_symmetry(path: Path):
    try:
        from rdkit import Chem
        from rdkit import RDLogger
    except ImportError as exc:
        raise ImportError("symmetry-corrected RMSD requires RDKit in the active environment") from exc

    RDLogger.DisableLog("rdApp.*")
    suffix = path.suffix.lower()
    mol = None
    if suffix == ".sdf":
        mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMolFile(str(path), removeHs=False, sanitize=False)
    elif suffix == ".mol2":
        mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=True)
        if mol is None:
            mol = Chem.MolFromMol2File(str(path), removeHs=False, sanitize=False)
    else:
        raise ValueError(f"unsupported ligand format for symmetry RMSD: {path}")
    if mol is None:
        raise ValueError(f"RDKit failed to read ligand for symmetry RMSD: {path}")
    return mol


def _ligand_pos_and_heavy_mask(path: Path, dtype: torch.dtype = torch.float32) -> tuple[torch.Tensor, torch.Tensor]:
    mol = _rdkit_mol_for_symmetry(path)
    pos = torch.tensor(mol.GetConformer().GetPositions(), dtype=dtype)
    heavy = torch.tensor([atom.GetAtomicNum() != 1 for atom in mol.GetAtoms()], dtype=torch.bool)
    if int(heavy.numel()) != int(pos.size(0)):
        raise ValueError(f"ligand atom/mask length mismatch for {path}")
    return pos, heavy


def _symmetry_permutations(ligand_template: Path, heavy_mask: torch.Tensor) -> List[torch.Tensor]:
    heavy_mask = heavy_mask.detach().cpu().bool().view(-1)
    cache_key = f"{Path(ligand_template).resolve()}::{','.join('1' if bool(x) else '0' for x in heavy_mask.tolist())}"
    cached = _SYMMETRY_PERM_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        from rdkit import Chem
    except ImportError as exc:
        raise ImportError("symmetry-corrected RMSD requires RDKit in the active environment") from exc

    mol = _rdkit_mol_for_symmetry(ligand_template)
    if mol.GetNumAtoms() != int(heavy_mask.numel()):
        raise ValueError(
            f"RDKit atom count mismatch for {ligand_template}: got {mol.GetNumAtoms()}, expected {int(heavy_mask.numel())}"
        )

    heavy_idx = torch.nonzero(heavy_mask, as_tuple=False).view(-1).long()
    full_to_heavy = torch.full((int(heavy_mask.numel()),), -1, dtype=torch.long)
    full_to_heavy[heavy_idx] = torch.arange(int(heavy_idx.numel()), dtype=torch.long)
    identity = torch.arange(int(heavy_idx.numel()), dtype=torch.long)

    raw_perms = mol.GetSubstructMatches(mol, uniquify=False)
    try:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=False))
    except AttributeError:
        ranks = list(Chem.rdmolfiles.CanonicalRankAtoms(mol, breakTies=False))
    perms: List[torch.Tensor] = []
    seen = set()
    for raw in raw_perms:
        if len(raw) != int(heavy_mask.numel()):
            continue
        # Keep only stereochemistry-compatible automorphisms, matching Uni-Mol's RMSD convention.
        if any(ranks[int(raw_i)] != ranks[i] for i, raw_i in enumerate(raw)):
            continue
        mapped_full = torch.tensor([int(raw[int(i)]) for i in heavy_idx.tolist()], dtype=torch.long)
        mapped_heavy = full_to_heavy[mapped_full]
        if bool((mapped_heavy < 0).any()):
            continue
        key = tuple(int(x) for x in mapped_heavy.tolist())
        if key in seen:
            continue
        seen.add(key)
        perms.append(mapped_heavy)
    if tuple(identity.tolist()) not in seen:
        perms.insert(0, identity)
    _SYMMETRY_PERM_CACHE[cache_key] = perms
    return perms


def _symmetry_heavy_rmsd(pred_heavy: torch.Tensor, target_heavy: torch.Tensor, perms: List[torch.Tensor]) -> float:
    pred = pred_heavy.detach().cpu().float()
    target = target_heavy.detach().cpu().float()
    if pred.shape != target.shape or pred.ndim != 2 or pred.size(-1) != 3:
        return float("nan")
    vals = []
    for perm in perms:
        if int(perm.numel()) != int(pred.size(0)):
            continue
        vals.append(torch.sqrt(torch.mean(torch.sum((pred[perm] - target) ** 2, dim=-1))))
    if not vals:
        return float("nan")
    return float(torch.stack(vals).min().item())


def _symmetry_heavy_oracle_rmsd(seed_heavy: torch.Tensor, target_heavy: torch.Tensor, perms: List[torch.Tensor]) -> float:
    seed = seed_heavy.detach().cpu().float()
    target = target_heavy.detach().cpu().float()
    if seed.shape != target.shape or seed.ndim != 2 or seed.size(0) < 3:
        return float("nan")
    vals = []
    for perm in perms:
        if int(perm.numel()) != int(seed.size(0)):
            continue
        src = seed[perm]
        batch = torch.zeros(src.size(0), dtype=torch.long)
        oracle_R, oracle_t = make_oracle_rt(src, target, batch)
        if oracle_R.numel() == 0 or oracle_t.numel() == 0:
            continue
        aligned = torch.bmm(oracle_R[batch], src.unsqueeze(-1)).squeeze(-1) + oracle_t[batch]
        vals.append(torch.sqrt(torch.mean(torch.sum((aligned - target) ** 2, dim=-1))))
    if not vals:
        return float("nan")
    return float(torch.stack(vals).min().item())


def _resolve_smina_bin(path: str) -> str:
    p = Path(path)
    if p.exists():
        if not os.access(p, os.X_OK):
            raise PermissionError(f"smina binary is not executable: {p}")
        return str(p.resolve())
    found = shutil.which(path)
    if found:
        return found
    raise FileNotFoundError(f"smina binary not found: {path}; pass --smina_bin /path/to/smina")


def _check_diffdock_gnina_bin(path: str) -> None:
    proc = subprocess.run(
        [str(path), "--help"],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=15,
    )
    help_text = proc.stdout or ""
    if "--cnn_scoring" not in help_text and "cnn_scoring" not in help_text:
        raise RuntimeError(
            "DiffDock SMINA baseline requires a GNINA executable that accepts "
            "`--cnn_scoring none`. The resolved binary does not support that option: "
            f"{path}. Set GNINA_BIN=/path/to/gnina or use --smina_protocol pdbqt for the old PDBQT smina path."
        )


def _resolve_executable(path: str, name: str) -> str:
    p = Path(path)
    if p.exists():
        if not os.access(p, os.X_OK):
            raise PermissionError(f"{name} is not executable: {p}")
        return str(p)
    found = shutil.which(path)
    if found:
        return found
    raise FileNotFoundError(f"{name} not found: {path}")


def _run_checked(cmd: List[str], log_path: Path, timeout: float, cwd: Optional[Path] = None) -> None:
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=float(timeout) if float(timeout) > 0 else None,
            cwd=str(cwd) if cwd is not None else None,
        )
        output = proc.stdout or ""
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(output + f"\n[TIMEOUT after {float(timeout):.1f}s]\n")
        raise
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(output)
    if proc.returncode != 0:
        raise RuntimeError(output[-2000:])


def _write_rdkit_pdb_pose(template: Path, coords: torch.Tensor, out: Path) -> None:
    from rdkit import Chem

    mol = _rdkit_mol_for_symmetry(template)
    pos = coords.detach().cpu().float()
    if mol.GetNumAtoms() != int(pos.size(0)):
        raise ValueError(f"RDKit atom count mismatch for {template}: got {mol.GetNumAtoms()}, expected {pos.size(0)}")
    conf = Chem.Conformer(mol.GetNumAtoms())
    for i, xyz in enumerate(pos.tolist()):
        conf.SetAtomPosition(i, xyz)
    mol.RemoveAllConformers()
    mol.AddConformer(conf, assignId=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    Chem.MolToPDBFile(mol, str(out))


def _diffdock_rdkit_pose(template: Path, native_pos: torch.Tensor) -> torch.Tensor:
    from rdkit.Chem import AllChem

    mol = _rdkit_mol_for_symmetry(template)
    if mol.GetNumAtoms() != int(native_pos.size(0)):
        raise ValueError(f"RDKit atom count mismatch for {template}: got {mol.GetNumAtoms()}, expected {native_pos.size(0)}")
    mol.RemoveAllConformers()
    ps = AllChem.ETKDGv2()
    conf_id = AllChem.EmbedMolecule(mol, ps)
    if conf_id == -1:
        ps.useRandomCoords = True
        conf_id = AllChem.EmbedMolecule(mol, ps)
        if conf_id == -1:
            raise ValueError(f"RDKit ETKDG failed for {template}")
        try:
            AllChem.MMFFOptimizeMolecule(mol, confId=int(conf_id))
        except Exception:
            pass
    return torch.tensor(mol.GetConformer(int(conf_id)).GetPositions(), dtype=native_pos.dtype)


def _pdb_atom_is_hydrogen(line: str) -> bool:
    element = line[76:78].strip().upper() if len(line) >= 78 else ""
    if element:
        return element.startswith("H")
    name = line[12:16].strip().upper()
    return name.startswith("H") or (len(name) > 1 and name[0].isdigit() and name[1] == "H")


def _pdb_heavy_poses(path: Path) -> List[torch.Tensor]:
    poses = []
    cur = []
    saw_model = False
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("MODEL"):
            saw_model = True
            cur = []
        elif line.startswith("ENDMDL"):
            if cur:
                poses.append(torch.tensor(cur, dtype=torch.float32))
            cur = []
        elif (line.startswith("ATOM") or line.startswith("HETATM")) and not _pdb_atom_is_hydrogen(line):
            cur.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    if cur and not saw_model:
        poses.append(torch.tensor(cur, dtype=torch.float32))
    if not poses:
        raise ValueError(f"no poses parsed from DiffDock/GNINA pdb output: {path}")
    return poses


def _pdb_model_blocks(path: Path) -> List[str]:
    lines = path.read_text(errors="ignore").splitlines()
    blocks: List[str] = []
    current: List[str] = []
    saw_model = False
    for line in lines:
        if line.startswith("MODEL"):
            saw_model = True
            current = [line]
            continue
        if current:
            current.append(line)
            if line.startswith("ENDMDL"):
                blocks.append("\n".join(current) + "\n")
                current = []
    if current:
        blocks.append("\n".join(current) + "\n")
    if not saw_model:
        return ["\n".join(lines) + "\n"] if lines else []
    if not blocks:
        raise ValueError(f"no complete MODEL blocks parsed from DiffDock/GNINA pdb output: {path}")
    return blocks


def _parse_obrms_rmsd(output: str) -> float:
    for line in reversed(str(output).splitlines()):
        match = re.search(r"\bRMSD\b.*?([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)\s*$", line)
        if match:
            value = float(match.group(1))
            if math.isfinite(value) and value >= 0:
                return value
    raise ValueError(f"could not parse obrms RMSD from output: {str(output)[-1000:]}")


def _obrms_pose_rmsds(output_pose: Path, ligand_template: Path, obrms_bin: str) -> List[float]:
    blocks = _pdb_model_blocks(output_pose)
    rmsds: List[float] = []
    for rank, block in enumerate(blocks, start=1):
        pose_path = output_pose.with_name(f"{output_pose.stem}_obrms_pose_{rank:02d}.pdb")
        try:
            pose_path.write_text(block)
            proc = subprocess.run(
                [str(obrms_bin), str(ligand_template), str(pose_path)],
                text=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                timeout=60.0,
            )
            if proc.returncode != 0:
                raise RuntimeError(
                    f"obrms failed for pose {rank} with status {proc.returncode}: {(proc.stdout or '')[-1000:]}"
                )
            rmsds.append(_parse_obrms_rmsd(proc.stdout or ""))
        finally:
            try:
                pose_path.unlink()
            except FileNotFoundError:
                pass
    if not rmsds:
        raise ValueError(f"obrms found no poses in {output_pose}")
    return rmsds


def _rdkit_mol_from_pdb_output(path: Path):
    try:
        from rdkit import Chem
        from rdkit import RDLogger
    except ImportError as exc:
        raise ImportError("DiffDock/GNINA PDB RMSD requires RDKit in the active environment") from exc

    RDLogger.DisableLog("rdApp.*")
    mol = Chem.MolFromPDBFile(str(path), removeHs=False, sanitize=False)
    if mol is None:
        raise ValueError(f"RDKit failed to read DiffDock/GNINA pdb output: {path}")
    if mol.GetNumConformers() == 0:
        raise ValueError(f"no conformers parsed from DiffDock/GNINA pdb output: {path}")
    return mol


def _rdkit_heavy_graph(mol: Any):
    try:
        import networkx as nx
    except ImportError as exc:
        raise ImportError("DiffDock/GNINA PDB RMSD requires networkx for graph atom matching") from exc

    graph = nx.Graph()
    heavy_atoms: List[int] = []
    full_to_heavy: Dict[int, int] = {}
    for atom in mol.GetAtoms():
        if int(atom.GetAtomicNum()) <= 1:
            continue
        heavy_i = len(heavy_atoms)
        atom_i = int(atom.GetIdx())
        heavy_atoms.append(atom_i)
        full_to_heavy[atom_i] = heavy_i
        graph.add_node(heavy_i, atomic_num=int(atom.GetAtomicNum()))
    for bond in mol.GetBonds():
        a = int(bond.GetBeginAtomIdx())
        b = int(bond.GetEndAtomIdx())
        if a in full_to_heavy and b in full_to_heavy:
            graph.add_edge(full_to_heavy[a], full_to_heavy[b])
    return graph, heavy_atoms


def _heavy_conformer_coords(mol: Any, heavy_atoms: List[int], conf_id: int, dtype: torch.dtype) -> torch.Tensor:
    conf = mol.GetConformer(int(conf_id))
    coords = []
    for atom_i in heavy_atoms:
        p = conf.GetAtomPosition(int(atom_i))
        coords.append([float(p.x), float(p.y), float(p.z)])
    return torch.tensor(coords, dtype=dtype)


def _diffdock_pdb_atom_mappings(
    ligand_template: Path,
    output_pose: Path,
    ref_mol: Any,
    pred_mol: Any,
    max_mappings: int = 50000,
) -> tuple[List[torch.Tensor], List[int], List[int]]:
    cache_key = f"{Path(ligand_template).resolve()}::{Path(output_pose).resolve()}::{int(ref_mol.GetNumAtoms())}::{int(pred_mol.GetNumAtoms())}"
    cached = _DIFFDOCK_PDB_MAPPING_CACHE.get(cache_key)
    if cached is not None:
        return cached

    try:
        from networkx.algorithms import isomorphism as iso
    except ImportError as exc:
        raise ImportError("DiffDock/GNINA PDB RMSD requires networkx for graph atom matching") from exc

    ref_graph, ref_heavy_atoms = _rdkit_heavy_graph(ref_mol)
    pred_graph, pred_heavy_atoms = _rdkit_heavy_graph(pred_mol)
    if len(ref_heavy_atoms) != len(pred_heavy_atoms):
        raise ValueError(
            "DiffDock/GNINA heavy atom count mismatch: "
            f"predicted PDB has {len(pred_heavy_atoms)}, ligand template has {len(ref_heavy_atoms)}"
        )

    node_match = iso.categorical_node_match("atomic_num", None)
    matcher = iso.GraphMatcher(pred_graph, ref_graph, node_match=node_match)
    mappings: List[torch.Tensor] = []
    seen = set()
    for raw_mapping in matcher.isomorphisms_iter():
        pred_order_by_ref = [-1] * len(ref_heavy_atoms)
        for pred_i, ref_i in raw_mapping.items():
            pred_order_by_ref[int(ref_i)] = int(pred_i)
        if any(i < 0 for i in pred_order_by_ref):
            continue
        key = tuple(pred_order_by_ref)
        if key in seen:
            continue
        seen.add(key)
        mappings.append(torch.tensor(pred_order_by_ref, dtype=torch.long))
        if len(mappings) >= int(max_mappings):
            break
    if not mappings:
        raise ValueError(
            "no heavy-atom graph isomorphism between DiffDock/GNINA PDB output "
            f"and ligand template: output={output_pose}, template={ligand_template}"
        )
    out = (mappings, ref_heavy_atoms, pred_heavy_atoms)
    _DIFFDOCK_PDB_MAPPING_CACHE[cache_key] = out
    return out


def _mapped_pdb_heavy_poses(
    output_pose: Path,
    ligand_template: Path,
    target_heavy: torch.Tensor,
) -> tuple[List[torch.Tensor], int]:
    ref_mol = _rdkit_mol_for_symmetry(ligand_template)
    pred_mol = _rdkit_mol_from_pdb_output(output_pose)
    mappings, ref_heavy_atoms, pred_heavy_atoms = _diffdock_pdb_atom_mappings(
        ligand_template,
        output_pose,
        ref_mol,
        pred_mol,
    )
    if len(ref_heavy_atoms) != int(target_heavy.size(0)):
        raise ValueError(
            f"ligand template heavy atom count mismatch for {ligand_template}: "
            f"template has {len(ref_heavy_atoms)}, target has {int(target_heavy.size(0))}"
        )

    poses: List[torch.Tensor] = []
    for conf_id in range(int(pred_mol.GetNumConformers())):
        pred_heavy = _heavy_conformer_coords(pred_mol, pred_heavy_atoms, conf_id, target_heavy.dtype)
        rmsd_candidates = []
        mapped_candidates = []
        for mapping in mappings:
            mapped = pred_heavy[mapping]
            mapped_candidates.append(mapped)
            rmsd_candidates.append(torch.sqrt(torch.mean(torch.sum((mapped.float() - target_heavy.float()) ** 2, dim=-1))))
        best_i = int(torch.stack(rmsd_candidates).argmin().item())
        poses.append(mapped_candidates[best_i])
    if not poses:
        raise ValueError(f"no poses parsed from DiffDock/GNINA pdb output: {output_pose}")
    return poses, len(mappings)


def _ranked_pdb_pose_metrics(
    output_pose: Path,
    ligand_template: Path,
    target_heavy: torch.Tensor,
    *,
    rmsd_method: str,
    obrms_bin: str,
) -> Dict[str, Any]:
    if str(rmsd_method) == "obrms":
        poses = [pose.to(dtype=target_heavy.dtype) for pose in _pdb_heavy_poses(output_pose)]
        rmsds = _obrms_pose_rmsds(output_pose, ligand_template, obrms_bin)
        num_mappings = 0
    else:
        poses, num_mappings = _mapped_pdb_heavy_poses(output_pose, ligand_template, target_heavy)
        rmsds = [
            float(torch.sqrt(torch.mean(torch.sum((pose.float() - target_heavy.float()) ** 2, dim=-1))).item())
            for pose in poses
        ]
    if len(rmsds) != len(poses):
        raise ValueError(
            f"RMSD/pose count mismatch for {output_pose}: got {len(rmsds)} RMSDs and {len(poses)} poses"
        )
    for rank, pose in enumerate(poses, start=1):
        if pose.shape != target_heavy.shape:
            raise ValueError(
                f"DiffDock/GNINA heavy atom count mismatch in pose {rank}: "
                f"got {tuple(pose.shape)}, expected {tuple(target_heavy.shape)}"
            )
    centroid_distances = [_single_centroid_distance(pose, target_heavy) for pose in poses]
    top5_count = min(5, len(poses))
    top5_i = min(range(top5_count), key=lambda i: float(rmsds[i]))
    top5_centroid_i = min(range(top5_count), key=lambda i: float(centroid_distances[i]))
    top10_count = min(10, len(poses))
    top10_i = min(range(top10_count), key=lambda i: float(rmsds[i]))
    top10_centroid_i = min(range(top10_count), key=lambda i: float(centroid_distances[i]))
    return {
        "ligand_rmsd": rmsds[0],
        "pred_rmsd": rmsds[0],
        "centroid_distance": centroid_distances[0],
        "top5_ligand_rmsd": rmsds[top5_i],
        "top5_pred_rmsd": rmsds[top5_i],
        "top5_centroid_distance": centroid_distances[top5_centroid_i],
        "top5_pose_rank": top5_i + 1,
        "top5_centroid_pose_rank": top5_centroid_i + 1,
        "top10_ligand_rmsd": rmsds[top10_i],
        "top10_pred_rmsd": rmsds[top10_i],
        "top10_centroid_distance": centroid_distances[top10_centroid_i],
        "top10_pose_rank": top10_i + 1,
        "top10_centroid_pose_rank": top10_centroid_i + 1,
        "smina_num_poses": len(poses),
        "smina_rmsd_num_atom_mappings": int(num_mappings),
    }


def _prepare_receptor_pdbqt(receptor: Path, cid: str, args: argparse.Namespace) -> Path:
    out = Path(args.smina_work_dir) / "prepared_receptors" / f"{cid}_{args.smina_receptor_kind}.pdbqt"
    key = str(out.resolve())
    with _RECEPTOR_PREP_LOCKS_LOCK:
        lock = _RECEPTOR_PREP_LOCKS.setdefault(key, threading.Lock())
    with lock:
        if out.exists() and out.stat().st_size > 0:
            return out
        out.parent.mkdir(parents=True, exist_ok=True)
        try:
            _run_checked(
                [
                    str(args.pythonsh),
                    str(args.prepare_receptor4),
                    "-r",
                    str(receptor),
                    "-o",
                    str(out),
                    "-A",
                    "checkhydrogens",
                ],
                out.with_suffix(".log"),
                float(args.smina_timeout),
            )
        except Exception:
            try:
                out.unlink()
            except FileNotFoundError:
                pass
            _run_checked(
                [
                    _resolve_executable(str(args.obabel_bin), "Open Babel binary"),
                    "-ipdb",
                    str(receptor.resolve()),
                    "-opdbqt",
                    "-O",
                    str(out.resolve()),
                    "-xr",
                ],
                out.with_suffix(".obabel.log"),
                float(args.smina_timeout),
            )
    return out


def _prepare_ligand_pdbqt(ligand_pdb: Path, ligand_pdbqt: Path, args: argparse.Namespace) -> None:
    _run_checked(
        [
            str(args.pythonsh),
            str(args.prepare_ligand4),
            "-l",
            ligand_pdb.name,
            "-o",
            str(ligand_pdbqt.resolve()),
        ],
        ligand_pdbqt.with_suffix(".prepare.log"),
        float(args.smina_timeout),
        cwd=ligand_pdb.parent,
    )


def _pdbqt_is_hydrogen(line: str) -> bool:
    parts = line.split()
    return bool(parts) and parts[-1].upper().startswith("H")


def _pdbqt_atom_coord(line: str) -> List[float]:
    return [float(line[30:38]), float(line[38:46]), float(line[46:54])]


def _pdbqt_heavy_poses(path: Path) -> List[torch.Tensor]:
    poses = []
    cur = []
    saw_model = False
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("MODEL"):
            saw_model = True
            cur = []
        elif line.startswith("ENDMDL"):
            if cur:
                poses.append(torch.tensor(cur, dtype=torch.float32))
            cur = []
        elif (line.startswith("ATOM") or line.startswith("HETATM")) and not _pdbqt_is_hydrogen(line):
            cur.append(_pdbqt_atom_coord(line))
    if cur and not saw_model:
        poses.append(torch.tensor(cur, dtype=torch.float32))
    if not poses:
        raise ValueError(f"no poses parsed from smina pdbqt output: {path}")
    return poses


def _pdbqt_affinity(path: Path) -> float:
    for line in path.read_text(errors="ignore").splitlines():
        if line.startswith("REMARK minimizedAffinity"):
            return float(line.split()[-1])
    return float("nan")


def _prepared_to_native_heavy_order(ligand_pdbqt: Path, seed_heavy: torch.Tensor) -> torch.Tensor:
    poses = _pdbqt_heavy_poses(ligand_pdbqt)
    if len(poses) != 1:
        raise ValueError(f"expected one prepared ligand pose, got {len(poses)}: {ligand_pdbqt}")
    prepared = poses[0].float()
    seed = seed_heavy.detach().cpu().float()
    if prepared.shape != seed.shape:
        raise ValueError(f"prepared ligand heavy atom count mismatch: got {tuple(prepared.shape)}, expected {tuple(seed.shape)}")
    distances = torch.cdist(prepared, seed)
    mapping = torch.full((prepared.size(0),), -1, dtype=torch.long)
    used_prepared = set()
    used_native = set()
    pairs = sorted(
        (float(distances[i, j].item()), int(i), int(j))
        for i in range(prepared.size(0))
        for j in range(seed.size(0))
    )
    for _, prepared_i, native_i in pairs:
        if prepared_i in used_prepared or native_i in used_native:
            continue
        mapping[prepared_i] = native_i
        used_prepared.add(prepared_i)
        used_native.add(native_i)
    if bool((mapping < 0).any()):
        raise ValueError("failed to map prepared ligand atom order")
    max_distance = max(float(distances[i, mapping[i]].item()) for i in range(mapping.numel()))
    if max_distance > 0.1:
        raise ValueError(f"failed to map prepared ligand atom order: max coordinate mismatch {max_distance:.4f} A")
    return mapping


def _ranked_pose_metrics(
    output_pose: Path,
    target_heavy: torch.Tensor,
    sym_perms: List[torch.Tensor],
    prepared_to_native_heavy: torch.Tensor,
) -> Dict[str, Any]:
    poses = []
    for prepared_pose in _pdbqt_heavy_poses(output_pose):
        pose = torch.empty_like(prepared_pose)
        pose[prepared_to_native_heavy] = prepared_pose
        poses.append(pose.to(dtype=target_heavy.dtype))
    for rank, pose in enumerate(poses, start=1):
        if pose.shape != target_heavy.shape:
            raise ValueError(
                f"smina heavy atom count mismatch in pose {rank}: "
                f"got {tuple(pose.shape)}, expected {tuple(target_heavy.shape)}"
            )
    rmsds = [_symmetry_heavy_rmsd(pose, target_heavy, sym_perms) for pose in poses]
    centroid_distances = [_single_centroid_distance(pose, target_heavy) for pose in poses]
    top5_count = min(5, len(poses))
    top5_i = min(range(top5_count), key=lambda i: float(rmsds[i]))
    top5_centroid_i = min(range(top5_count), key=lambda i: float(centroid_distances[i]))
    top10_count = min(10, len(poses))
    top10_i = min(range(top10_count), key=lambda i: float(rmsds[i]))
    top10_centroid_i = min(range(top10_count), key=lambda i: float(centroid_distances[i]))
    return {
        "ligand_rmsd": rmsds[0],
        "pred_rmsd": rmsds[0],
        "centroid_distance": centroid_distances[0],
        "top5_ligand_rmsd": rmsds[top5_i],
        "top5_pred_rmsd": rmsds[top5_i],
        "top5_centroid_distance": centroid_distances[top5_centroid_i],
        "top5_pose_rank": top5_i + 1,
        "top5_centroid_pose_rank": top5_centroid_i + 1,
        "top10_ligand_rmsd": rmsds[top10_i],
        "top10_pred_rmsd": rmsds[top10_i],
        "top10_centroid_distance": centroid_distances[top10_centroid_i],
        "top10_pose_rank": top10_i + 1,
        "top10_centroid_pose_rank": top10_centroid_i + 1,
        "smina_num_poses": len(poses),
    }


def _run_smina_pose(
    *,
    method: str,
    smina_bin: str,
    ligand_template: Path,
    receptor: Path,
    init_pos: torch.Tensor,
    target_pos: torch.Tensor,
    heavy_mask: torch.Tensor,
    sym_perms: List[torch.Tensor],
    complex_id: str,
    repeat: int,
    idx: int,
    input_source: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    work = Path(args.smina_work_dir) / f"repeat_{int(repeat):03d}" / str(complex_id)
    stem = f"{int(idx):05d}_{method}"
    protocol = str(args.smina_protocol)
    input_pdb = work / f"{stem}_input.pdb"
    input_pdbqt = work / f"{stem}_input.pdbqt"
    output_pose = work / f"{stem}_out.{'pdb' if protocol == 'diffdock' else 'pdbqt'}"
    log_path = work / f"{stem}.log"
    stdout_path = work / f"{stem}.stdout"
    model_box_mode = str(getattr(args, "smina_model_box", "predicted"))
    if method == "model_smina" and model_box_mode == "receptor":
        smina_mode = "receptor_autobox"
    elif method == "model_smina":
        smina_mode = "predicted_ligand_autobox"
    else:
        smina_mode = "receptor_autobox"
    row: Dict[str, Any] = {
        "method": method,
        "smina_mode": smina_mode,
        "smina_protocol": protocol,
        "smina_input_source": str(input_source),
        "smina_receptor_path": str(receptor),
        "smina_ligand_template_path": str(ligand_template),
        "complex_id": str(complex_id),
        "repeat": int(repeat),
        "metric_atoms": (
            "heavy_openbabel_obrms"
            if protocol == "diffdock" and str(getattr(args, "smina_rmsd_method", "obrms")) == "obrms"
            else "heavy_graph_symmetry" if protocol == "diffdock" else "heavy_symmetry"
        ),
        "smina_rmsd_atom_matching": (
            "openbabel_obrms"
            if protocol == "diffdock" and str(getattr(args, "smina_rmsd_method", "obrms")) == "obrms"
            else "rdkit_graph_isomorphism" if protocol == "diffdock" else "native_order_symmetry"
        ),
        "input_rmsd": float("nan"),
        "oracle_rmsd": float("nan"),
        "smina_affinity": float("nan"),
        "smina_minimized_rmsd": float("nan"),
        "smina_status": "failed",
        "smina_error": "",
        "smina_box_center_x": float("nan"),
        "smina_box_center_y": float("nan"),
        "smina_box_center_z": float("nan"),
        "smina_box_size_x": float("nan"),
        "smina_box_size_y": float("nan"),
        "smina_box_size_z": float("nan"),
    }
    try:
        init_heavy = _heavy_positions(init_pos, heavy_mask, "init_pos", ligand_template)
        target_heavy = _heavy_positions(target_pos, heavy_mask, "target_pos", ligand_template)
        use_predicted_box = method == "model_smina" and model_box_mode != "receptor"
        if use_predicted_box:
            box_coords = init_heavy
            box_padding = float(args.smina_model_box_padding)
        else:
            box_coords = _pdb_all_coords(receptor)
            box_padding = float(args.smina_autobox_add)
        center, size = _box_from_coords(box_coords, box_padding)
        row.update(
            {
                "input_rmsd": _symmetry_heavy_rmsd(init_heavy, target_heavy, sym_perms),
                "oracle_rmsd": _symmetry_heavy_oracle_rmsd(init_heavy, target_heavy, sym_perms),
                "smina_box_center_x": float(center[0].item()),
                "smina_box_center_y": float(center[1].item()),
                "smina_box_center_z": float(center[2].item()),
                "smina_box_size_x": float(size[0].item()),
                "smina_box_size_y": float(size[1].item()),
                "smina_box_size_z": float(size[2].item()),
            }
        )
        work.mkdir(parents=True, exist_ok=True)
        _write_rdkit_pdb_pose(ligand_template, init_pos, input_pdb)
        if protocol == "diffdock":
            autobox_ligand = input_pdb if use_predicted_box else receptor
            cmd = [
                smina_bin,
                "--receptor",
                str(receptor),
                "--ligand",
                str(input_pdb),
                "--num_modes",
                str(int(args.smina_num_modes)),
                "-o",
                str(output_pose),
                "--autobox_ligand",
                str(autobox_ligand),
                "--autobox_add",
                f"{box_padding:g}",
                "--log",
                str(log_path),
                "--exhaustiveness",
                str(int(args.smina_exhaustiveness)),
                "--cnn_scoring",
                "none",
            ]
            if bool(args.smina_no_gpu):
                cmd.append("--no_gpu")
            if int(args.smina_cpu) > 0:
                cmd.extend(["--cpu", str(int(args.smina_cpu))])
            if int(args.smina_seed) >= 0:
                cmd.extend(["--seed", str(int(args.smina_seed) + int(repeat) * 100000 + int(idx))])
        else:
            receptor_pdbqt = _prepare_receptor_pdbqt(receptor, str(complex_id), args)
            _prepare_ligand_pdbqt(input_pdb, input_pdbqt, args)
            prepared_to_native_heavy = _prepared_to_native_heavy_order(input_pdbqt, init_heavy)
            autobox_ligand = input_pdbqt if use_predicted_box else receptor_pdbqt
            cmd = [
                smina_bin,
                "-r",
                str(receptor_pdbqt),
                "-l",
                str(input_pdbqt),
                "--autobox_ligand",
                str(autobox_ligand),
                "--autobox_add",
                f"{box_padding:g}",
                "--num_modes",
                str(int(args.smina_num_modes)),
                "--out",
                str(output_pose),
                "--log",
                str(log_path),
                "--exhaustiveness",
                str(int(args.smina_exhaustiveness)),
            ]
            if int(args.smina_cpu) > 0:
                cmd.extend(["--cpu", str(int(args.smina_cpu))])
            if int(args.smina_seed) >= 0:
                cmd.extend(["--seed", str(int(args.smina_seed) + int(repeat) * 100000 + int(idx))])
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=float(args.smina_timeout) if float(args.smina_timeout) > 0 else None,
        )
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(proc.stdout or "")
        if proc.returncode != 0:
            raise RuntimeError((proc.stdout or "")[-2000:])
        pose_metrics = (
            _ranked_pdb_pose_metrics(
                output_pose,
                ligand_template,
                target_heavy,
                rmsd_method=str(getattr(args, "smina_rmsd_method", "obrms")),
                obrms_bin=str(args.obrms_bin),
            )
            if protocol == "diffdock"
            else _ranked_pose_metrics(output_pose, target_heavy, sym_perms, prepared_to_native_heavy)
        )
        row.update(
            {
                **pose_metrics,
                "pred_translation_norm": float("nan"),
                "smina_affinity": _log_affinity(log_path) if protocol == "diffdock" else _pdbqt_affinity(output_pose),
                "smina_status": "ok",
            }
        )
        if not math.isfinite(float(row["smina_affinity"])):
            row["smina_affinity"] = _log_affinity(log_path)
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        stdout_path.parent.mkdir(parents=True, exist_ok=True)
        stdout_path.write_text(output + f"\n[TIMEOUT after {float(args.smina_timeout):.1f}s]\n")
        row["smina_error"] = f"timeout after {float(args.smina_timeout):.1f}s"
    except Exception as exc:
        row["smina_error"] = str(exc).replace("\n", " ")[:1000]
    finally:
        if not bool(args.keep_smina_inputs):
            for path in (input_pdb, input_pdbqt):
                try:
                    path.unlink()
                except FileNotFoundError:
                    pass
    row.setdefault("ligand_rmsd", float("nan"))
    row.setdefault("pred_rmsd", row["ligand_rmsd"])
    row.setdefault("centroid_distance", float("nan"))
    row.setdefault("pred_translation_norm", float("nan"))
    row.setdefault("top5_ligand_rmsd", float("nan"))
    row.setdefault("top5_pred_rmsd", row["top5_ligand_rmsd"])
    row.setdefault("top5_centroid_distance", float("nan"))
    row.setdefault("top5_pose_rank", float("nan"))
    row.setdefault("top5_centroid_pose_rank", float("nan"))
    row.setdefault("top10_ligand_rmsd", float("nan"))
    row.setdefault("top10_pred_rmsd", row["top10_ligand_rmsd"])
    row.setdefault("top10_centroid_distance", float("nan"))
    row.setdefault("top10_pose_rank", float("nan"))
    row.setdefault("top10_centroid_pose_rank", float("nan"))
    row.setdefault("smina_num_poses", 0)
    return row


def _run_smina_global(
    *,
    smina_bin: str,
    ligand_template: Path,
    receptor: Path,
    seed_pos: torch.Tensor,
    target_pos: torch.Tensor,
    heavy_mask: torch.Tensor,
    sym_perms: List[torch.Tensor],
    complex_id: str,
    repeat: int,
    idx: int,
    input_source: str,
    args: argparse.Namespace,
) -> Dict[str, Any]:
    return _run_smina_pose(
        method="smina",
        smina_bin=smina_bin,
        ligand_template=ligand_template,
        receptor=receptor,
        init_pos=seed_pos,
        target_pos=target_pos,
        heavy_mask=heavy_mask,
        sym_perms=sym_perms,
        complex_id=complex_id,
        repeat=repeat,
        idx=idx,
        input_source=input_source,
        args=args,
    )


def _rows_from_batch(
    batch: Dict[str, Any],
    out: Dict[str, torch.Tensor],
    *,
    repeat: int,
) -> List[Dict[str, Any]]:
    lig = batch["lig"]
    target_pos = batch["target_pos"]
    bsz = int(lig.batch.max().item()) + 1 if lig.batch.numel() > 0 else 1
    trans_norm = out["t"].norm(dim=-1).float().detach().cpu()

    rows: List[Dict[str, Any]] = []
    for i, cid in enumerate(batch["complex_id"]):
        graph_mask = lig.batch == int(i)
        heavy = graph_mask & (lig.x.long().view(-1) != _HYDROGEN_TYPE)
        graph_heavy_mask = (lig.x[graph_mask].long().view(-1) != _HYDROGEN_TYPE).detach().cpu()
        pred_heavy = _masked_pos(out["pred_pos"], heavy)
        input_heavy = _masked_pos(lig.pos, heavy)
        target_heavy = _masked_pos(target_pos, heavy)
        sym_perms = _symmetry_permutations(Path(batch["ligand_path"][i]), graph_heavy_mask)
        pred_rmsd = _symmetry_heavy_rmsd(pred_heavy, target_heavy, sym_perms)
        input_rmsd = _symmetry_heavy_rmsd(input_heavy, target_heavy, sym_perms)
        oracle_rmsd = _symmetry_heavy_oracle_rmsd(input_heavy, target_heavy, sym_perms)
        centroid = _single_centroid_distance(pred_heavy, target_heavy)
        rows.append(
            {
                "complex_id": str(cid),
                "repeat": int(repeat),
                "metric_atoms": "heavy_symmetry",
                "input_rmsd": float(input_rmsd),
                "ligand_rmsd": float(pred_rmsd),
                "pred_rmsd": float(pred_rmsd),
                "oracle_rmsd": float(oracle_rmsd),
                "centroid_distance": float(centroid),
                "pred_translation_norm": float(trans_norm[i].item()),
            }
        )
    return rows


@torch.no_grad()
def run_eval(model: RTInitializerModel, ds: Dataset, args: argparse.Namespace, device: torch.device) -> List[Dict[str, Any]]:
    all_rows: List[Dict[str, Any]] = []
    repeats = max(1, int(args.num_repeats))
    for repeat in _progress(range(repeats), "test repeats", not args.no_progress):
        torch.manual_seed(int(args.seed) + int(repeat))
        loader = DataLoader(
            ds if repeats == 1 else Subset(ds, range(len(ds))),
            batch_size=max(1, int(args.batch_size)),
            shuffle=False,
            num_workers=max(0, int(args.num_workers)),
            pin_memory=device.type == "cuda",
            collate_fn=collate_rt_samples,
        )
        for batch in _progress(loader, f"repeat {repeat + 1}/{repeats}", not args.no_progress):
            batch = _to_device(batch, device)
            out = model(batch["lig"], batch["pocket"])
            all_rows.extend(_rows_from_batch(batch, out, repeat=repeat))
    return all_rows


@torch.no_grad()
def run_smina_eval(model: Optional[RTInitializerModel], ds: Dataset, args: argparse.Namespace, device: torch.device) -> List[Dict[str, Any]]:
    smina_bin = _resolve_smina_bin(args.smina_bin)
    model_rows: List[Dict[str, Any]] = []
    smina_rows: List[Dict[str, Any]] = []
    repeats = max(1, int(args.num_repeats))
    do_seed = bool(args.run_smina)
    do_model = bool(args.run_model_smina)
    report_model = not bool(args.smina_only)
    need_pred = do_model or report_model
    if need_pred and model is None:
        raise ValueError("model is required for model rows or --run_model_smina")
    smina_jobs = max(1, int(args.smina_jobs))
    for repeat in _progress(range(repeats), "smina repeats", not args.no_progress):
        torch.manual_seed(int(args.seed) + int(repeat))
        tasks: List[tuple[int, Any, Dict[str, Any]]] = []
        seq = 0
        for idx in _progress(range(len(ds)), f"smina repeat {repeat + 1}/{repeats}", not args.no_progress):
            sample = ds[int(idx)]
            cid = str(sample.complex_id)
            d = _complex_dir(ds, int(idx))
            fallback_ligand_template = Path(sample.ligand_path)
            dataset_target_pos = sample.target_pos.detach().cpu()
            dataset_heavy = _heavy_mask(sample.lig.x)
            if str(args.smina_protocol) == "diffdock":
                receptor, ligand_template, input_source = _diffdock_baseline_paths(args, d, cid, fallback_ligand_template)
            else:
                receptor = (
                    _equibind_source_receptor_path(d, cid, args)
                    if str(args.smina_receptor_kind) == "equibind"
                    else _receptor_path(d, cid, str(args.smina_receptor_kind))
                )
                ligand_template = fallback_ligand_template
                input_source = "dataset"
            if str(args.smina_protocol) == "diffdock":
                target_pos, heavy = _ligand_pos_and_heavy_mask(ligand_template, sample.target_pos.detach().cpu().dtype)
            else:
                target_pos = dataset_target_pos
                heavy = dataset_heavy
            if str(args.smina_receptor_kind) == "equibind":
                receptor = _equibind_receptor_pdb(receptor, target_pos, cid, args)
            dataset_seed_pos = sample.lig.pos.detach().cpu()
            seed_pos = dataset_seed_pos
            if (
                do_seed
                and str(args.smina_protocol) == "diffdock"
                and not bool(args.no_smina_diffdock_rdkit_init)
            ):
                try:
                    seed_pos = _diffdock_rdkit_pose(ligand_template, target_pos)
                except Exception as exc:
                    print(
                        f"warning: DiffDock RDKit init failed for {cid} ({ligand_template.name}); "
                        f"falling back to dataset RDKit seed: {str(exc).replace(chr(10), ' ')[:300]}",
                        flush=True,
                    )
            sym_perms = _symmetry_permutations(ligand_template, heavy)
            model_ligand_template = fallback_ligand_template
            model_target_pos = dataset_target_pos
            model_heavy = dataset_heavy
            model_sym_perms = _symmetry_permutations(model_ligand_template, model_heavy) if do_model else sym_perms
            model_input_source = "dataset_model_ligand" if str(args.smina_protocol) == "diffdock" else input_source
            pred_pos: Optional[torch.Tensor] = None
            if need_pred:
                batch = _to_device(collate_rt_samples([sample]), device)
                out = model(batch["lig"], batch["pocket"])
                pred_pos = out["pred_pos"].detach().cpu()
                if report_model:
                    direct_rows = _rows_from_batch(batch, out, repeat=repeat)
                    for row in direct_rows:
                        row["method"] = "model"
                    model_rows.extend(direct_rows)
            if do_seed:
                tasks.append(
                    (
                        seq,
                        _run_smina_global,
                        {
                            "smina_bin": smina_bin,
                            "ligand_template": ligand_template,
                            "receptor": receptor,
                            "seed_pos": seed_pos,
                            "target_pos": target_pos,
                            "heavy_mask": heavy,
                            "sym_perms": sym_perms,
                            "complex_id": cid,
                            "repeat": repeat,
                            "idx": int(idx),
                            "input_source": input_source,
                            "args": args,
                        },
                    )
                )
                seq += 1
            if do_model and pred_pos is not None:
                tasks.append(
                    (
                        seq,
                        _run_smina_pose,
                        {
                            "method": "model_smina",
                            "smina_bin": smina_bin,
                            "ligand_template": model_ligand_template,
                            "receptor": receptor,
                            "init_pos": pred_pos,
                            "target_pos": model_target_pos,
                            "heavy_mask": model_heavy,
                            "sym_perms": model_sym_perms,
                            "complex_id": cid,
                            "repeat": repeat,
                            "idx": int(idx),
                            "input_source": model_input_source,
                            "args": args,
                        },
                    )
                )
                seq += 1
        if smina_jobs == 1:
            smina_rows.extend(fn(**kwargs) for _, fn, kwargs in tasks)
        else:
            repeat_rows: List[tuple[int, Dict[str, Any]]] = []
            with ThreadPoolExecutor(max_workers=smina_jobs) as pool:
                future_to_seq = {pool.submit(fn, **kwargs): task_seq for task_seq, fn, kwargs in tasks}
                futures = as_completed(future_to_seq)
                for future in _progress(futures, f"smina jobs repeat {repeat + 1}/{repeats}", not args.no_progress):
                    repeat_rows.append((future_to_seq[future], future.result()))
            smina_rows.extend(row for _, row in sorted(repeat_rows, key=lambda x: x[0]))
    return model_rows + smina_rows


def run_diffdock_smina_baseline(args: argparse.Namespace) -> tuple[List[Dict[str, Any]], Dict[str, Any]]:
    if not str(args.diffdock_data_root).strip():
        raise ValueError("--diffdock_data_root is required for standalone DiffDock/GNINA baseline")
    if bool(args.run_model_smina):
        raise ValueError("standalone DiffDock/GNINA baseline is only for bare --run_smina")
    if bool(args.no_smina_diffdock_rdkit_init):
        raise ValueError("standalone DiffDock/GNINA baseline requires DiffDock-style RDKit ligand initialization")

    smina_bin = _resolve_smina_bin(args.smina_bin)
    names_all = _read_strings(args.pdbbind_timesplit_file)
    names = names_all[: int(args.max_samples)] if int(args.max_samples) > 0 else names_all
    rows: List[Dict[str, Any]] = []
    missing: List[str] = []
    repeats = max(1, int(args.num_repeats))
    smina_jobs = max(1, int(args.smina_jobs))
    for repeat in _progress(range(repeats), "diffdock smina repeats", not args.no_progress):
        tasks: List[tuple[int, Any, Dict[str, Any]]] = []
        seq = 0
        for idx, cid in enumerate(_progress(names, f"diffdock smina repeat {repeat + 1}/{repeats}", not args.no_progress)):
            try:
                receptor, ligand_template, input_source = _diffdock_baseline_paths(args, Path(), str(cid), Path())
                target_pos, heavy = _ligand_pos_and_heavy_mask(ligand_template)
                if str(args.smina_receptor_kind) == "equibind":
                    receptor = _equibind_receptor_pdb(receptor, target_pos, str(cid), args)
                seed_pos = _diffdock_rdkit_pose(ligand_template, target_pos)
                sym_perms = _symmetry_permutations(ligand_template, heavy)
            except Exception as exc:
                missing.append(str(cid))
                print(f"warning: skipping {cid}: {str(exc).replace(chr(10), ' ')[:500]}", flush=True)
                continue
            tasks.append(
                (
                    seq,
                    _run_smina_global,
                    {
                        "smina_bin": smina_bin,
                        "ligand_template": ligand_template,
                        "receptor": receptor,
                        "seed_pos": seed_pos,
                        "target_pos": target_pos,
                        "heavy_mask": heavy,
                        "sym_perms": sym_perms,
                        "complex_id": str(cid),
                        "repeat": repeat,
                        "idx": int(idx),
                        "input_source": input_source,
                        "args": args,
                    },
                )
            )
            seq += 1
        if smina_jobs == 1:
            rows.extend(fn(**kwargs) for _, fn, kwargs in tasks)
        else:
            repeat_rows: List[tuple[int, Dict[str, Any]]] = []
            with ThreadPoolExecutor(max_workers=smina_jobs) as pool:
                future_to_seq = {pool.submit(fn, **kwargs): task_seq for task_seq, fn, kwargs in tasks}
                for future in _progress(as_completed(future_to_seq), f"diffdock smina jobs repeat {repeat + 1}/{repeats}", not args.no_progress):
                    repeat_rows.append((future_to_seq[future], future.result()))
            rows.extend(row for _, row in sorted(repeat_rows, key=lambda x: x[0]))
    return rows, {
        "requested_complex_ids": len(names_all),
        "evaluated_complex_ids": len({str(r["complex_id"]) for r in rows}),
        "missing_complex_ids": sorted(set(missing)),
        "resolved_data_root": str(args.diffdock_data_root),
    }


def _best_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_id: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        cid = str(row["complex_id"])
        val = float(row["pred_rmsd"])
        old = float(by_id[cid]["pred_rmsd"]) if cid in by_id else float("nan")
        if cid not in by_id or (math.isfinite(val) and (not math.isfinite(old) or val < old)):
            by_id[cid] = dict(row)
    return [by_id[cid] for cid in sorted(by_id)]


def _rows_by_method(rows: List[Dict[str, Any]]) -> Dict[str, List[Dict[str, Any]]]:
    out: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        method = str(row.get("method", "model"))
        out.setdefault(method, []).append(row)
    return out


def _report_rows(rows: List[Dict[str, Any]], best_of_n: bool) -> List[Dict[str, Any]]:
    if not best_of_n:
        return rows
    out: List[Dict[str, Any]] = []
    for method in sorted(_rows_by_method(rows)):
        out.extend(_best_rows(_rows_by_method(rows)[method]))
    return out


def _mean(vals: List[float]) -> float:
    vals = [v for v in vals if math.isfinite(float(v))]
    return float(sum(vals) / len(vals)) if vals else float("nan")


def _percentile(vals: List[float], q: float) -> float:
    vals = sorted(v for v in vals if math.isfinite(float(v)))
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return float(vals[0])
    pos = (len(vals) - 1) * float(q) / 100.0
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(vals[lo])
    weight = pos - lo
    return float(vals[lo] * (1.0 - weight) + vals[hi] * weight)


def _add_metric_summary(out: Dict[str, Any], prefix: str, vals: List[float], thresholds: List[float]) -> None:
    out[f"{prefix}_mean"] = _mean(vals)
    out[f"{prefix}_p25"] = _percentile(vals, 25.0)
    out[f"{prefix}_p50"] = _percentile(vals, 50.0)
    out[f"{prefix}_p75"] = _percentile(vals, 75.0)
    for thr in thresholds:
        out[f"{prefix}_lt_{thr:g}A_rate"] = _mean([1.0 if float(v) < float(thr) else 0.0 for v in vals])


def _summary(rows: List[Dict[str, Any]], thresholds: List[float]) -> Dict[str, Any]:
    ligand_rmsd = [float(r.get("ligand_rmsd", r["pred_rmsd"])) for r in rows]
    inp = [float(r["input_rmsd"]) for r in rows]
    oracle = [float(r["oracle_rmsd"]) for r in rows]
    centroid = [float(r["centroid_distance"]) for r in rows]
    out: Dict[str, Any] = {
        "num_rows": len(rows),
        "num_complexes": len({str(r["complex_id"]) for r in rows}),
        "input_rmsd_mean": _mean(inp),
        "oracle_rmsd_mean": _mean(oracle),
    }
    _add_metric_summary(out, "ligand_rmsd", ligand_rmsd, thresholds)
    _add_metric_summary(out, "centroid_distance", centroid, thresholds)
    out["pred_rmsd_mean"] = out["ligand_rmsd_mean"]
    out["pred_rmsd_median"] = out["ligand_rmsd_p50"]
    for thr in thresholds:
        out[f"rmsd_lt_{thr:g}_rate"] = out[f"ligand_rmsd_lt_{thr:g}A_rate"]
    if any("top5_ligand_rmsd" in r for r in rows):
        top5_ligand_rmsd = [float(r.get("top5_ligand_rmsd", float("nan"))) for r in rows]
        top5_centroid_distance = [float(r.get("top5_centroid_distance", float("nan"))) for r in rows]
        _add_metric_summary(out, "top5_ligand_rmsd", top5_ligand_rmsd, thresholds)
        _add_metric_summary(out, "top5_centroid_distance", top5_centroid_distance, thresholds)
        out["top5_pred_rmsd_mean"] = out["top5_ligand_rmsd_mean"]
        out["top5_pred_rmsd_median"] = out["top5_ligand_rmsd_p50"]
        for thr in thresholds:
            out[f"top5_rmsd_lt_{thr:g}_rate"] = out[f"top5_ligand_rmsd_lt_{thr:g}A_rate"]
    if any("top10_ligand_rmsd" in r for r in rows):
        top10_ligand_rmsd = [float(r.get("top10_ligand_rmsd", float("nan"))) for r in rows]
        top10_centroid_distance = [float(r.get("top10_centroid_distance", float("nan"))) for r in rows]
        _add_metric_summary(out, "top10_ligand_rmsd", top10_ligand_rmsd, thresholds)
        _add_metric_summary(out, "top10_centroid_distance", top10_centroid_distance, thresholds)
        out["top10_pred_rmsd_mean"] = out["top10_ligand_rmsd_mean"]
        out["top10_pred_rmsd_median"] = out["top10_ligand_rmsd_p50"]
        for thr in thresholds:
            out[f"top10_rmsd_lt_{thr:g}_rate"] = out[f"top10_ligand_rmsd_lt_{thr:g}A_rate"]
    return out


def _write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    base_fields = [
        "method",
        "complex_id",
        "repeat",
        "metric_atoms",
        "input_rmsd",
        "ligand_rmsd",
        "top5_ligand_rmsd",
        "top10_ligand_rmsd",
        "pred_rmsd",
        "top5_pred_rmsd",
        "top10_pred_rmsd",
        "oracle_rmsd",
        "centroid_distance",
        "top5_centroid_distance",
        "top10_centroid_distance",
        "top5_pose_rank",
        "top5_centroid_pose_rank",
        "top10_pose_rank",
        "top10_centroid_pose_rank",
        "smina_num_poses",
        "pred_translation_norm",
        "smina_affinity",
        "smina_minimized_rmsd",
        "smina_status",
        "smina_error",
    ]
    extra = sorted({k for row in rows for k in row.keys()} - set(base_fields))
    fieldnames = [k for k in base_fields if any(k in row for row in rows)] + extra
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
        f.write("\n")


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    device = _device(args.device)
    thresholds = _thresholds(args.success_thresholds)
    torch.manual_seed(int(args.seed))
    if args.smina_only and not (args.run_smina or args.run_model_smina):
        raise SystemExit("--smina_only requires --run_smina and/or --run_model_smina")
    if args.run_smina or args.run_model_smina:
        args.smina_bin = _resolve_smina_bin(args.smina_bin)
        if str(args.smina_protocol) == "diffdock":
            _check_diffdock_gnina_bin(args.smina_bin)
            if str(args.smina_rmsd_method) == "obrms":
                args.obrms_bin = _resolve_executable(str(args.obrms_bin), "Open Babel obrms binary")
        if str(args.smina_protocol) == "pdbqt":
            args.pythonsh = _resolve_executable(str(args.pythonsh), "AutoDockTools pythonsh")
            args.prepare_receptor4 = _resolve_executable(
                str(args.prepare_receptor4),
                "AutoDockTools prepare_receptor4.py",
            )
            args.prepare_ligand4 = _resolve_executable(
                str(args.prepare_ligand4),
                "AutoDockTools prepare_ligand4.py",
            )

    standalone_diffdock = bool(
        args.smina_only
        and args.run_smina
        and not args.run_model_smina
        and str(args.smina_protocol) == "diffdock"
        and str(args.diffdock_data_root).strip()
    )
    ds_metadata: Dict[str, Any] = {}
    rows: List[Dict[str, Any]] = []
    if standalone_diffdock:
        rows, ds_metadata = run_diffdock_smina_baseline(args)
    else:
        needs_model = (not bool(args.smina_only)) or bool(args.run_model_smina)
        model = _load_model(args, device) if needs_model else None
        ds = _build_dataset(args)
        ds_metadata = {
            "resolved_data_root": str(getattr(args, "resolved_data_root", _resolve_data_root(args))),
            "requested_complex_ids": len(getattr(ds, "requested_complex_ids", None) or []),
            "missing_complex_ids": sorted(getattr(ds, "missing_complex_ids", set())),
        }
        if args.run_smina or args.run_model_smina:
            rows = run_smina_eval(model, ds, args, device)
        elif not args.smina_only:
            rows = run_eval(model, ds, args, device)
    report_rows = _report_rows(rows, bool(args.best_of_n))
    by_method = _rows_by_method(report_rows)
    primary_method = "model" if "model" in by_method else (sorted(by_method)[0] if by_method else "none")
    primary_rows = by_method.get(primary_method, report_rows)
    summary = _summary(primary_rows, thresholds)
    if len(by_method) > 1 or "model" not in by_method:
        summary["primary_method"] = primary_method
        summary["method_summaries"] = {method: _summary(method_rows, thresholds) for method, method_rows in sorted(by_method.items())}
    smina_protocol = str(args.smina_protocol)
    diffdock_protocol = smina_protocol == "diffdock"
    summary.update(
        {
            "checkpoint": str(args.checkpoint),
            "dataset": "pdbbind_timesplit",
            "data_root": str(ds_metadata.get("resolved_data_root", getattr(args, "resolved_data_root", _resolve_data_root(args)))),
            "diffdock_data_root": str(args.diffdock_data_root),
            "pdbbind_timesplit_file": str(args.pdbbind_timesplit_file),
            "requested_complex_ids": int(ds_metadata.get("requested_complex_ids", 0)),
            "missing_complex_ids": list(ds_metadata.get("missing_complex_ids", [])),
            "metric_atoms": (
                "heavy_openbabel_obrms"
                if diffdock_protocol and str(args.smina_rmsd_method) == "obrms"
                else "heavy_graph_symmetry" if diffdock_protocol else "heavy_symmetry"
            ),
            "seed_conformer": "rdkit",
            "conformer_seed_policy": "sha256_complex_id",
            "rdkit_mode": str(args.rdkit_mode),
            "model_receptor_kind": str(args.model_receptor_kind),
            "model_protein_receptor_variant": _protein_receptor_variant(args, "model"),
            "model_protein_receptor_file_kind": _model_protein_receptor_file_kind(args),
            "model_chain_selection": str(args.model_chain_selection),
            "model_chain_radius": float(args.model_chain_radius),
            "run_smina": bool(args.run_smina),
            "run_model_smina": bool(args.run_model_smina),
            "smina_only": bool(args.smina_only),
            "smina_bin": str(args.smina_bin),
            "smina_protocol": smina_protocol,
            "smina_backend": "gnina_cnn_scoring_none" if diffdock_protocol else "smina_pdbqt",
            "smina_rmsd_method": str(args.smina_rmsd_method),
            "obrms_bin": str(args.obrms_bin),
            "smina_rmsd_atom_matching": (
                "openbabel_obrms"
                if diffdock_protocol and str(args.smina_rmsd_method) == "obrms"
                else "rdkit_graph_isomorphism" if diffdock_protocol else "native_order_symmetry"
            ),
            "smina_model_mode": str(args.smina_model_box),
            "smina_receptor_kind": str(args.smina_receptor_kind),
            "smina_protein_receptor_variant": _protein_receptor_variant(args, "smina"),
            "smina_protein_receptor_file_kind": _smina_protein_receptor_file_kind(args),
            "smina_chain_selection": (
                str(args.model_chain_selection) if str(args.smina_receptor_kind) == "equibind" else None
            ),
            "smina_chain_radius": (
                float(args.model_chain_radius) if str(args.smina_receptor_kind) == "equibind" else None
            ),
            "smina_input_format": "pdb" if diffdock_protocol else "pdbqt",
            "smina_global_ligand_input": (
                "diffdock_rdkit_pose"
                if diffdock_protocol and not bool(args.no_smina_diffdock_rdkit_init)
                else "dataset_seed_pose"
            ),
            "smina_global_box": "autobox_ligand_receptor_pdb" if diffdock_protocol else "autobox_ligand_receptor_pdbqt",
            "smina_global_box_padding": float(args.smina_autobox_add),
            "smina_autobox_add": float(args.smina_autobox_add),
            "smina_model_box": (
                (
                    "autobox_ligand_predicted_ligand_pdb"
                    if diffdock_protocol
                    else "autobox_ligand_predicted_ligand_pdbqt"
                )
                if str(args.smina_model_box) == "predicted"
                else (
                    "autobox_ligand_receptor_pdb"
                    if diffdock_protocol
                    else "autobox_ligand_receptor_pdbqt"
                )
            ),
            "smina_model_box_padding": float(args.smina_model_box_padding),
            "smina_model_box_mode": str(args.smina_model_box),
            "smina_jobs": int(args.smina_jobs),
            "smina_cpu": int(args.smina_cpu),
            "smina_timeout": float(args.smina_timeout),
            "smina_seed": int(args.smina_seed),
            "smina_no_gpu": bool(args.smina_no_gpu),
            "smina_diffdock_rdkit_init": bool(diffdock_protocol and not bool(args.no_smina_diffdock_rdkit_init)),
            "pythonsh": str(args.pythonsh),
            "prepare_receptor4": str(args.prepare_receptor4),
            "prepare_ligand4": str(args.prepare_ligand4),
            "obabel_bin": str(args.obabel_bin),
            "num_repeats": int(args.num_repeats),
            "num_conformers": int(args.num_conformers),
            "best_of_n": bool(args.best_of_n),
        }
    )

    _write_csv(args.output_csv, report_rows)
    _write_json(args.summary_json, summary)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)
    print(f"wrote csv: {args.output_csv}", flush=True)
    print(f"wrote summary: {args.summary_json}", flush=True)


if __name__ == "__main__":
    main()
