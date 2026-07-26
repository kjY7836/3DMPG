#!/usr/bin/env python3
"""Build train/valid LMDBs from native poses plus real docking decoys.

The output schema is compatible with ``PoseLmdbDataset``:

    atoms, holo_coordinates, coordinates, candidate_rmsd,
    pocket_atoms, pocket_coordinates, holo_pocket_coordinates, pocket, smi

This script intentionally writes train.lmdb and valid.lmdb only. It does not
create a test split, because final benchmarks should remain untouched.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import shutil
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


@dataclass(frozen=True)
class DecoyPose:
    candidate_id: str
    atoms: List[str]
    coords: np.ndarray
    rmsd: float
    bin_name: str


@dataclass(frozen=True)
class ComplexRecord:
    code: str
    ligand_atoms: List[str]
    holo_coords: np.ndarray
    pocket_atoms: List[str]
    pocket_coords: np.ndarray
    decoys: List[DecoyPose]


def _as_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(str(path).strip()))


def _read_codes_from_file(path: str) -> List[str]:
    out: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            out.extend(x.strip().lower() for x in s.replace(",", " ").split() if x.strip())
    return out


def _parse_code_list(value: str) -> List[str]:
    s = str(value).strip()
    if not s:
        return []
    if os.path.isfile(s):
        return _read_codes_from_file(s)
    return [x.strip().lower() for x in s.replace(",", " ").split() if x.strip()]


def _discover_codes(input_root: str) -> List[str]:
    core_file = os.path.join(input_root, "power_scoring", "CoreSet.dat")
    if os.path.isfile(core_file):
        codes = []
        with open(core_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                code = s.split()[0].lower()
                if len(code) == 4:
                    codes.append(code)
        if codes:
            return sorted(set(codes))
    coreset = os.path.join(input_root, "coreset")
    if not os.path.isdir(coreset):
        raise FileNotFoundError(f"missing coreset directory under {input_root}")
    return sorted(
        name.lower()
        for name in os.listdir(coreset)
        if len(name) == 4 and os.path.isdir(os.path.join(coreset, name))
    )


def _read_sdf_atoms_coords(path: str) -> Tuple[List[str], np.ndarray]:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    if len(lines) < 4:
        raise ValueError(f"SDF too short: {path}")
    counts_line = lines[3]
    parts = counts_line.split()
    if not parts:
        raise ValueError(f"SDF missing counts line: {path}")
    try:
        n_atoms = int(counts_line[0:3])
    except ValueError:
        n_atoms = int(parts[0])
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
    out: Dict[str, float] = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            sp = s.split()
            if len(sp) < 2:
                continue
            try:
                out[sp[0]] = float(sp[1])
            except ValueError:
                continue
    return out


def _bin_name(rmsd: float, near_max: float, hard_max: float, mid_max: float) -> str:
    r = float(rmsd)
    if r < float(near_max):
        return "near"
    if r < float(hard_max):
        return "hard"
    if r < float(mid_max):
        return "mid"
    return "far"


def _sample_bin(items: List[DecoyPose], n: int, rng: random.Random) -> List[DecoyPose]:
    if n <= 0 or not items:
        return []
    if len(items) <= n:
        return list(items)
    return rng.sample(items, n)


def _interleave_bins(bins: Dict[str, List[DecoyPose]]) -> List[DecoyPose]:
    order = ["near", "hard", "mid", "far"]
    out: List[DecoyPose] = []
    max_len = max((len(bins.get(k, [])) for k in order), default=0)
    for i in range(max_len):
        for key in order:
            arr = bins.get(key, [])
            if i < len(arr):
                out.append(arr[i])
    return out


def _select_decoys(decoys: List[DecoyPose], args: argparse.Namespace, code: str) -> List[DecoyPose]:
    if bool(args.keep_all_decoys):
        return sorted(decoys, key=lambda x: (x.bin_name, x.rmsd, x.candidate_id))

    rng = random.Random(int(args.seed) + sum(ord(c) for c in code))
    bins: Dict[str, List[DecoyPose]] = {"near": [], "hard": [], "mid": [], "far": []}
    for d in decoys:
        bins[d.bin_name].append(d)

    for key in bins:
        bins[key].sort(key=lambda x: (x.rmsd, x.candidate_id))

    selected_by_bin = {
        "near": _sample_bin(bins["near"], int(args.near_per_complex), rng),
        "hard": _sample_bin(bins["hard"], int(args.hard_per_complex), rng),
        "mid": _sample_bin(bins["mid"], int(args.mid_per_complex), rng),
        "far": _sample_bin(bins["far"], int(args.far_per_complex), rng),
    }
    selected_ids = {x.candidate_id for xs in selected_by_bin.values() for x in xs}
    selected = _interleave_bins(selected_by_bin)

    max_decoys = int(args.max_decoys_per_complex)
    if max_decoys <= 0:
        return selected

    remaining = [x for x in decoys if x.candidate_id not in selected_ids]
    # Prefer extra hard negatives, then near, mid, far.
    remaining.sort(
        key=lambda x: (
            {"hard": 0, "near": 1, "mid": 2, "far": 3}.get(x.bin_name, 9),
            abs(float(x.rmsd) - 3.0),
            x.candidate_id,
        )
    )
    for item in remaining:
        if len(selected) >= max_decoys:
            break
        selected.append(item)
    return selected[:max_decoys]


def _load_complex(input_root: str, code: str, args: argparse.Namespace) -> ComplexRecord:
    cdir = os.path.join(input_root, "coreset", code)
    sdf = os.path.join(cdir, f"{code}_ligand.sdf")
    pocket = os.path.join(cdir, f"{code}_pocket.pdb")
    decoys_file = os.path.join(input_root, "decoys_docking", f"{code}_decoys.mol2")
    rmsd_file = os.path.join(input_root, "decoys_docking", f"{code}_rmsd.dat")
    missing = [p for p in (sdf, pocket, decoys_file, rmsd_file) if not os.path.isfile(p)]
    if missing:
        raise FileNotFoundError(f"{code}: missing files: {missing}")

    lig_atoms, holo_coords = _read_sdf_atoms_coords(sdf)
    pocket_atoms, pocket_coords = _read_pdb_atoms_coords(pocket, remove_h=not bool(args.keep_pocket_hydrogen))
    pose_map = _read_multimol2_poses(decoys_file)
    rmsd_map = _read_rmsd_dat(rmsd_file)

    decoys: List[DecoyPose] = []
    for cand_id, rmsd in rmsd_map.items():
        if cand_id.endswith("_ligand") or float(rmsd) <= 1e-8:
            continue
        item = pose_map.get(cand_id)
        if item is None:
            continue
        atoms, coords = item
        if len(atoms) != len(lig_atoms) or int(coords.shape[0]) != int(holo_coords.shape[0]):
            if bool(args.strict_atom_count):
                continue
        if int(coords.shape[0]) != int(holo_coords.shape[0]):
            continue
        b = _bin_name(float(rmsd), args.near_max, args.hard_max, args.mid_max)
        decoys.append(DecoyPose(cand_id, atoms, coords.astype(np.float32), float(rmsd), b))

    selected = _select_decoys(decoys, args, code)
    return ComplexRecord(code, lig_atoms, holo_coords.astype(np.float32), pocket_atoms, pocket_coords.astype(np.float32), selected)


def _to_lmdb_item(rec: ComplexRecord) -> Dict[str, Any]:
    bin_counts: Dict[str, int] = {}
    for d in rec.decoys:
        bin_counts[d.bin_name] = bin_counts.get(d.bin_name, 0) + 1
    return {
        "atoms": rec.ligand_atoms,
        "coordinates": [d.coords for d in rec.decoys],
        "candidate_rmsd": [float(d.rmsd) for d in rec.decoys],
        "candidate_ids": [d.candidate_id for d in rec.decoys],
        "candidate_bins": [d.bin_name for d in rec.decoys],
        "pocket_atoms": rec.pocket_atoms,
        "pocket_coordinates": rec.pocket_coords,
        "holo_coordinates": rec.holo_coords,
        "holo_pocket_coordinates": rec.pocket_coords,
        "smi": "",
        "pocket": rec.code,
        "scaffold": "",
        "decoy_source": "docking_decoy_builder",
        "decoy_bin_counts": bin_counts,
    }


def _write_lmdb(path: str, items: Sequence[Dict[str, Any]]) -> None:
    import lmdb

    if os.path.exists(path):
        shutil.rmtree(path) if os.path.isdir(path) else os.remove(path)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    map_size = max(1 << 30, int(len(items) + 1) * 64 * 1024 * 1024)
    env = lmdb.open(path, subdir=False, map_size=map_size, lock=True, readahead=False, meminit=False)
    try:
        with env.begin(write=True) as txn:
            for i, item in enumerate(items):
                txn.put(str(i).encode("ascii"), pickle.dumps(item, protocol=-1))
    finally:
        env.sync()
        env.close()


def _split_codes(codes: List[str], args: argparse.Namespace) -> Tuple[List[str], List[str]]:
    include = set(_parse_code_list(args.include_codes))
    exclude = set(_parse_code_list(args.exclude_codes))
    valid_explicit = set(_parse_code_list(args.valid_codes))
    train_explicit = set(_parse_code_list(args.train_codes))

    usable = [c for c in codes if (not include or c in include) and c not in exclude]
    if train_explicit or valid_explicit:
        train = [c for c in usable if c in train_explicit and c not in valid_explicit]
        valid = [c for c in usable if c in valid_explicit]
        if not train:
            train = [c for c in usable if c not in set(valid)]
        return sorted(train), sorted(valid)

    rng = random.Random(int(args.seed))
    shuffled = list(usable)
    rng.shuffle(shuffled)
    n_valid = max(1, int(round(len(shuffled) * float(args.valid_fraction)))) if len(shuffled) > 1 else 0
    valid = sorted(shuffled[:n_valid])
    train = sorted(shuffled[n_valid:])
    return train, valid


def _build_split(input_root: str, codes: Iterable[str], args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    skipped: List[Dict[str, str]] = []
    summaries: List[Dict[str, Any]] = []
    for code in codes:
        try:
            rec = _load_complex(input_root, code, args)
            if len(rec.decoys) < int(args.min_decoys_per_complex):
                skipped.append({"code": code, "reason": f"selected_decoys<{int(args.min_decoys_per_complex)}"})
                continue
            item = _to_lmdb_item(rec)
            items.append(item)
            summaries.append(
                {
                    "code": code,
                    "n_decoys": len(rec.decoys),
                    "bin_counts": item["decoy_bin_counts"],
                    "min_rmsd": min(item["candidate_rmsd"]) if item["candidate_rmsd"] else None,
                    "max_rmsd": max(item["candidate_rmsd"]) if item["candidate_rmsd"] else None,
                }
            )
        except Exception as exc:
            skipped.append({"code": code, "reason": str(exc)})
    return items, {"kept": summaries, "skipped": skipped}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build train/valid LMDBs from docking decoy pools")
    p.add_argument("--input_root", required=True, help="CASF-style root with coreset/ and decoys_docking/")
    p.add_argument("--output_dir", required=True, help="Output directory containing train.lmdb and valid.lmdb")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--valid_fraction", type=float, default=0.1)
    p.add_argument("--train_codes", type=str, default="", help="Comma/list file. Optional explicit train codes")
    p.add_argument("--valid_codes", type=str, default="", help="Comma/list file. Optional explicit valid codes")
    p.add_argument("--include_codes", type=str, default="", help="Optional whitelist codes")
    p.add_argument("--exclude_codes", type=str, default="", help="Optional blacklist codes, e.g. final benchmark codes")
    p.add_argument("--min_decoys_per_complex", type=int, default=16)
    p.add_argument("--max_decoys_per_complex", type=int, default=64, help="<=0 means keep selected count without cap")
    p.add_argument("--keep_all_decoys", action="store_true")
    p.add_argument("--near_max", type=float, default=2.0)
    p.add_argument("--hard_max", type=float, default=4.0)
    p.add_argument("--mid_max", type=float, default=8.0)
    p.add_argument("--near_per_complex", type=int, default=8)
    p.add_argument("--hard_per_complex", type=int, default=24)
    p.add_argument("--mid_per_complex", type=int, default=24)
    p.add_argument("--far_per_complex", type=int, default=8)
    p.add_argument("--keep_pocket_hydrogen", action="store_true")
    p.add_argument("--strict_atom_count", action="store_true", help="Skip decoy if atom count differs from native ligand")
    p.add_argument("--dry_run", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    input_root = _as_path(args.input_root)
    output_dir = _as_path(args.output_dir)
    if not os.path.isdir(input_root):
        raise FileNotFoundError(input_root)

    all_codes = _discover_codes(input_root)
    train_codes, valid_codes = _split_codes(all_codes, args)
    if not train_codes:
        raise RuntimeError("empty train split")
    if not valid_codes:
        raise RuntimeError("empty valid split; provide --valid_codes or increase --valid_fraction")

    train_items, train_report = _build_split(input_root, train_codes, args)
    valid_items, valid_report = _build_split(input_root, valid_codes, args)
    if not train_items:
        raise RuntimeError("no train records kept")
    if not valid_items:
        raise RuntimeError("no valid records kept")

    manifest = {
        "input_root": input_root,
        "output_dir": output_dir,
        "seed": int(args.seed),
        "valid_fraction": float(args.valid_fraction),
        "bins": {"near": [0.0, args.near_max], "hard": [args.near_max, args.hard_max], "mid": [args.hard_max, args.mid_max], "far": [args.mid_max, None]},
        "requested_per_complex": {
            "near": int(args.near_per_complex),
            "hard": int(args.hard_per_complex),
            "mid": int(args.mid_per_complex),
            "far": int(args.far_per_complex),
            "max_decoys": int(args.max_decoys_per_complex),
            "keep_all_decoys": bool(args.keep_all_decoys),
        },
        "train_codes": train_codes,
        "valid_codes": valid_codes,
        "train": train_report,
        "valid": valid_report,
        "note": "Only train/valid LMDBs are generated. No test LMDB is written.",
    }

    os.makedirs(output_dir, exist_ok=True)
    manifest_path = os.path.join(output_dir, "split_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"input_root={input_root}")
    print(f"train kept={len(train_items)} skipped={len(train_report['skipped'])}")
    print(f"valid kept={len(valid_items)} skipped={len(valid_report['skipped'])}")
    print(f"manifest={manifest_path}")

    if bool(args.dry_run):
        print("dry_run: not writing LMDB files")
        return

    train_path = os.path.join(output_dir, "train.lmdb")
    valid_path = os.path.join(output_dir, "valid.lmdb")
    _write_lmdb(train_path, train_items)
    _write_lmdb(valid_path, valid_items)
    print(f"saved train: {train_path}")
    print(f"saved valid: {valid_path}")


if __name__ == "__main__":
    main()
