#!/usr/bin/env python3
"""Generate PDBbind train/valid docking-decoy LMDBs with Vina/QVina.

Input is a PDBbind-style directory:

    <pdbbind-root>/<pdbid>/<pdbid>_ligand.mol2
    <pdbbind-root>/<pdbid>/<pdbid>_protein.pdb
    <pdbbind-root>/<pdbid>/<pdbid>_pocket.pdb

The script runs docking for train/valid complexes only and writes:

    output_dir/train.lmdb
    output_dir/valid.lmdb
    output_dir/split_manifest.json

No test LMDB is created.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import pickle
import random
import shutil
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


AD_TYPE_TO_ELEMENT = {
    "A": "C",
    "C": "C",
    "HD": "H",
    "H": "H",
    "N": "N",
    "NA": "N",
    "NS": "N",
    "OA": "O",
    "OS": "O",
    "O": "O",
    "SA": "S",
    "S": "S",
    "P": "P",
    "F": "F",
    "CL": "Cl",
    "Cl": "Cl",
    "BR": "Br",
    "Br": "Br",
    "I": "I",
    "ZN": "Zn",
    "Zn": "Zn",
    "FE": "Fe",
    "Fe": "Fe",
    "MG": "Mg",
    "Mg": "Mg",
    "MN": "Mn",
    "Mn": "Mn",
    "CA": "Ca",
    "Ca": "Ca",
}


@dataclass(frozen=True)
class ComplexFiles:
    code: str
    complex_dir: str
    ligand: str
    receptor: str
    pocket: str


@dataclass(frozen=True)
class PreparedLigand:
    atoms: List[str]
    coords: np.ndarray


def _abs(path: str) -> str:
    return os.path.abspath(os.path.expanduser(str(path).strip()))


def _maybe_repo_path(path: str) -> str:
    p = str(path).strip()
    if not p:
        return p
    if os.path.exists(p):
        return p
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    q = os.path.join(root, p)
    return q if os.path.exists(q) else p


def _read_codes_arg(value: str) -> List[str]:
    s = str(value).strip()
    if not s:
        return []
    if os.path.isfile(s):
        out: List[str] = []
        with open(s, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                t = line.strip()
                if not t or t.startswith("#"):
                    continue
                out.extend(x.strip().lower() for x in t.replace(",", " ").split() if x.strip())
        return out
    return [x.strip().lower() for x in s.replace(",", " ").split() if x.strip()]


def _casf_codes(casf_root: str) -> List[str]:
    root = _maybe_repo_path(casf_root)
    if not root or not os.path.isdir(root):
        return []
    core_file = os.path.join(root, "power_scoring", "CoreSet.dat")
    if os.path.isfile(core_file):
        codes = []
        with open(core_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                c = s.split()[0].lower()
                if len(c) == 4:
                    codes.append(c)
        return sorted(set(codes))
    coreset = os.path.join(root, "coreset")
    if os.path.isdir(coreset):
        return sorted(name.lower() for name in os.listdir(coreset) if len(name) == 4)
    return []


def _discover_pdbbind(root: str, receptor_kind: str) -> List[ComplexFiles]:
    root = _abs(root)
    out: List[ComplexFiles] = []
    for cur, dirs, _files in os.walk(root):
        dirs.sort()
        code = os.path.basename(cur).lower()
        if len(code) != 4:
            continue
        lig_mol2 = os.path.join(cur, f"{code}_ligand.mol2")
        lig_sdf = os.path.join(cur, f"{code}_ligand.sdf")
        protein = os.path.join(cur, f"{code}_protein.pdb")
        pocket = os.path.join(cur, f"{code}_pocket.pdb")
        ligand = lig_mol2 if os.path.isfile(lig_mol2) else lig_sdf
        receptor = pocket if receptor_kind == "pocket" else protein
        if os.path.isfile(ligand) and os.path.isfile(receptor) and os.path.isfile(pocket):
            out.append(ComplexFiles(code, cur, ligand, receptor, pocket))
    out.sort(key=lambda x: x.code)
    return out


def _split_complexes(items: List[ComplexFiles], args: argparse.Namespace) -> Tuple[List[ComplexFiles], List[ComplexFiles], List[str]]:
    exclude = set(_read_codes_arg(args.exclude_codes))
    exclude.update(_casf_codes(args.exclude_casf_root))
    include = set(_read_codes_arg(args.include_codes))
    valid_explicit = set(_read_codes_arg(args.valid_codes))
    train_explicit = set(_read_codes_arg(args.train_codes))

    usable = [x for x in items if x.code not in exclude and (not include or x.code in include)]
    if valid_explicit or train_explicit:
        valid = [x for x in usable if x.code in valid_explicit]
        train = [x for x in usable if x.code in train_explicit and x.code not in valid_explicit]
        if not train:
            train = [x for x in usable if x.code not in {v.code for v in valid}]
        return sorted(train, key=lambda x: x.code), sorted(valid, key=lambda x: x.code), sorted(exclude)

    rng = random.Random(int(args.seed))
    shuffled = list(usable)
    rng.shuffle(shuffled)
    n_valid = max(1, int(round(len(shuffled) * float(args.valid_fraction)))) if len(shuffled) > 1 else 0
    valid = sorted(shuffled[:n_valid], key=lambda x: x.code)
    train = sorted(shuffled[n_valid:], key=lambda x: x.code)
    return train, valid, sorted(exclude)


def _run(cmd: Sequence[str], log_path: str | None = None, cwd: str | None = None, timeout_sec: float | None = None) -> None:
    try:
        proc = subprocess.run(
            cmd,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            cwd=cwd,
            timeout=timeout_sec if timeout_sec and timeout_sec > 0 else None,
        )
        output = proc.stdout
    except subprocess.TimeoutExpired as exc:
        output = exc.stdout or ""
        if isinstance(output, bytes):
            output = output.decode("utf-8", errors="replace")
        if log_path:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            with open(log_path, "w", encoding="utf-8", errors="replace") as f:
                f.write(output)
                f.write(f"\n[TIMEOUT] command exceeded {timeout_sec:.1f} seconds\n")
        where = f" cwd={cwd}" if cwd else ""
        raise RuntimeError(f"command timeout after {timeout_sec:.1f}s{where}: {' '.join(cmd)}\n{output[-4000:]}")
    if log_path:
        os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
        with open(log_path, "w", encoding="utf-8", errors="replace") as f:
            f.write(output)
    if proc.returncode != 0:
        where = f" cwd={cwd}" if cwd else ""
        raise RuntimeError(f"command failed ({proc.returncode}){where}: {' '.join(cmd)}\n{output[-4000:]}")


def _resolve_executable(command: str) -> str:
    if os.path.isfile(command):
        return os.path.abspath(command)
    resolved = shutil.which(command)
    if resolved:
        return resolved
    raise FileNotFoundError(command)


def _autodock_utility_default(filename: str) -> str:
    resolved = shutil.which(filename)
    if resolved:
        return resolved
    module_name = f"AutoDockTools.Utilities24.{os.path.splitext(filename)[0]}"
    try:
        spec = importlib.util.find_spec(module_name)
    except (ImportError, ModuleNotFoundError):
        spec = None
    return str(spec.origin) if spec is not None and spec.origin else filename


def _prepare_receptor(item: ComplexFiles, out_dir: str, args: argparse.Namespace) -> str:
    out = os.path.abspath(os.path.join(out_dir, f"{item.code}_receptor.pdbqt"))
    if os.path.isfile(out) and not bool(args.force):
        return out
    cmd = [
        args.pythonsh,
        args.prepare_receptor4,
        "-r",
        os.path.basename(item.receptor),
        "-o",
        out,
        "-A",
        "checkhydrogens",
    ]
    _run(cmd, os.path.join(out_dir, f"{item.code}_prepare_receptor.log"), cwd=item.complex_dir, timeout_sec=float(args.command_timeout))
    return out


def _prepare_ligand(item: ComplexFiles, out_dir: str, args: argparse.Namespace) -> str:
    out = os.path.abspath(os.path.join(out_dir, f"{item.code}_ligand.pdbqt"))
    if os.path.isfile(out) and not bool(args.force):
        return out
    cmd = [
        args.pythonsh,
        args.prepare_ligand4,
        "-l",
        os.path.basename(item.ligand),
        "-o",
        out,
    ]
    cleanup = str(args.ligand_cleanup).strip()
    if cleanup:
        cmd.extend(["-U", cleanup])
    _run(cmd, os.path.join(out_dir, f"{item.code}_prepare_ligand.log"), cwd=item.complex_dir, timeout_sec=float(args.command_timeout))
    return out


def _element_from_pdbqt_line(line: str) -> str:
    parts = line.split()
    ad_type = parts[-1] if parts else ""
    if ad_type in AD_TYPE_TO_ELEMENT:
        return AD_TYPE_TO_ELEMENT[ad_type]
    name = line[12:16].strip()
    letters = "".join(ch for ch in name.lstrip("0123456789") if ch.isalpha())
    if not letters:
        return "OTHER"
    if len(letters) >= 2 and letters[:2].upper() in {"CL", "BR", "ZN", "FE", "MG", "MN", "CA"}:
        return letters[:2].title()
    return letters[0].upper()


def _read_single_pdbqt(path: str) -> PreparedLigand:
    atoms: List[str] = []
    coords: List[Tuple[float, float, float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            atoms.append(_element_from_pdbqt_line(line))
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not atoms:
        raise ValueError(f"no ligand atoms parsed from {path}")
    return PreparedLigand(atoms, np.asarray(coords, dtype=np.float32))


def _read_multimodel_pdbqt(path: str) -> List[np.ndarray]:
    models: List[List[Tuple[float, float, float]]] = []
    cur: List[Tuple[float, float, float]] = []
    saw_model = False
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if line.startswith("MODEL"):
                saw_model = True
                cur = []
            elif line.startswith("ENDMDL"):
                if cur:
                    models.append(cur)
                cur = []
            elif line.startswith("ATOM") or line.startswith("HETATM"):
                cur.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if cur and not saw_model:
        models.append(cur)
    return [np.asarray(m, dtype=np.float32) for m in models if m]


def _box_from_coords(coords: np.ndarray, padding: float, min_size: float) -> Tuple[np.ndarray, np.ndarray]:
    lo = coords.min(axis=0)
    hi = coords.max(axis=0)
    center = (lo + hi) * 0.5
    size = np.maximum(hi - lo + float(padding) * 2.0, float(min_size))
    return center.astype(float), size.astype(float)


def _run_vina(item: ComplexFiles, receptor_pdbqt: str, ligand_pdbqt: str, holo: PreparedLigand, out_dir: str, args: argparse.Namespace) -> str:
    out = os.path.join(out_dir, f"{item.code}_poses.pdbqt")
    if os.path.isfile(out) and not bool(args.force):
        return out
    center, size = _box_from_coords(holo.coords, float(args.box_padding), float(args.min_box_size))
    cmd = [
        args.vina_bin,
        "--receptor",
        receptor_pdbqt,
        "--ligand",
        ligand_pdbqt,
        "--center_x",
        f"{center[0]:.4f}",
        "--center_y",
        f"{center[1]:.4f}",
        "--center_z",
        f"{center[2]:.4f}",
        "--size_x",
        f"{size[0]:.4f}",
        "--size_y",
        f"{size[1]:.4f}",
        "--size_z",
        f"{size[2]:.4f}",
        "--exhaustiveness",
        str(int(args.exhaustiveness)),
        "--num_modes",
        str(int(args.num_modes)),
        "--energy_range",
        str(float(args.energy_range)),
        "--seed",
        str(int(args.seed) + sum(ord(c) for c in item.code)),
        "--cpu",
        str(int(args.cpu)),
        "--out",
        out,
        "--log",
        os.path.join(out_dir, f"{item.code}_vina.log"),
    ]
    _run(cmd, os.path.join(out_dir, f"{item.code}_vina.stdout"), timeout_sec=float(args.command_timeout))
    return out


def _rmsd_direct(a: np.ndarray, b: np.ndarray) -> float:
    if a.shape != b.shape:
        return float("inf")
    return float(np.sqrt(np.mean((a - b) ** 2) * 3.0))


def _bin_name(rmsd: float, near_max: float, hard_max: float, mid_max: float) -> str:
    if rmsd < near_max:
        return "near"
    if rmsd < hard_max:
        return "hard"
    if rmsd < mid_max:
        return "mid"
    return "far"


def _take_evenly_by_rmsd(indices: List[int], rmsds: Sequence[float], n: int, closest_only: bool = False) -> List[int]:
    if n <= 0 or not indices:
        return []
    ordered = sorted(indices, key=lambda i: float(rmsds[i]))
    if len(ordered) <= n:
        return ordered
    if closest_only:
        return ordered[:n]
    picks = np.linspace(0, len(ordered) - 1, num=n)
    return [ordered[int(round(x))] for x in picks]


def _select_balanced_decoys(rmsds: Sequence[float], bins: Sequence[str], args: argparse.Namespace) -> List[int]:
    if not bool(args.balance_decoy_bins):
        return list(range(len(rmsds)))

    by_bin: Dict[str, List[int]] = {"near": [], "hard": [], "mid": [], "far": []}
    for i, b in enumerate(bins):
        by_bin.setdefault(str(b), []).append(i)

    selected: List[int] = []
    targets = {
        "near": int(args.near_per_complex),
        "hard": int(args.hard_per_complex),
        "mid": int(args.mid_per_complex),
        "far": int(args.far_per_complex),
    }
    for b in ("near", "hard", "mid", "far"):
        selected.extend(_take_evenly_by_rmsd(by_bin.get(b, []), rmsds, targets[b], closest_only=(b == "far")))

    selected = list(dict.fromkeys(selected))
    selected_set = set(selected)
    min_keep = max(0, int(args.min_decoys_per_complex))
    if len(selected) < min_keep:
        rest = [i for i in range(len(rmsds)) if i not in selected_set]
        # Fill with the geometrically closest remaining poses; these are the most useful extra competitors.
        for i in sorted(rest, key=lambda j: float(rmsds[j])):
            selected.append(i)
            selected_set.add(i)
            if len(selected) >= min_keep:
                break

    max_keep = int(args.max_decoys_per_complex)
    if max_keep > 0 and len(selected) > max_keep:
        selected = selected[:max_keep]

    return sorted(set(selected), key=lambda i: float(rmsds[i]))


def _make_item(item: ComplexFiles, holo: PreparedLigand, poses: List[np.ndarray], args: argparse.Namespace) -> Dict[str, Any]:
    coords: List[np.ndarray] = []
    rmsds: List[float] = []
    ids: List[str] = []
    bins: List[str] = []
    seen: set[Tuple[int, ...]] = set()
    for i, pose in enumerate(poses):
        if pose.shape != holo.coords.shape:
            continue
        r = _rmsd_direct(pose, holo.coords)
        if not math.isfinite(r):
            continue
        # Remove exact duplicates from repeated docking runs/modes.
        key = tuple(np.round(pose.reshape(-1) * 1000).astype(int).tolist())
        if key in seen:
            continue
        seen.add(key)
        coords.append(pose.astype(np.float32))
        rmsds.append(float(r))
        ids.append(f"{item.code}_vina_{i + 1}")
        bins.append(_bin_name(float(r), float(args.near_max), float(args.hard_max), float(args.mid_max)))

    raw_bin_counts: Dict[str, int] = {}
    for b in bins:
        raw_bin_counts[b] = raw_bin_counts.get(b, 0) + 1

    keep_idx = _select_balanced_decoys(rmsds, bins, args)
    coords = [coords[i] for i in keep_idx]
    rmsds = [rmsds[i] for i in keep_idx]
    ids = [ids[i] for i in keep_idx]
    bins = [bins[i] for i in keep_idx]

    bin_counts: Dict[str, int] = {}
    for b in bins:
        bin_counts[b] = bin_counts.get(b, 0) + 1

    return {
        "atoms": holo.atoms,
        "coordinates": coords,
        "candidate_rmsd": rmsds,
        "candidate_ids": ids,
        "candidate_bins": bins,
        "decoy_bin_counts": bin_counts,
        "decoy_bin_counts_raw": raw_bin_counts,
        "pocket_atoms": _read_pdb_atoms(item.pocket),
        "pocket_coordinates": _read_pdb_coords(item.pocket),
        "holo_coordinates": holo.coords.astype(np.float32),
        "holo_pocket_coordinates": _read_pdb_coords(item.pocket),
        "smi": "",
        "pocket": item.code,
        "scaffold": "",
        "decoy_source": "pdbbind_vina",
        "source_dir": item.complex_dir,
    }


def _read_pdb_atoms(path: str) -> List[str]:
    atoms: List[str] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            elem = line[76:78].strip() if len(line) >= 78 else ""
            if not elem:
                name = line[12:16].strip()
                letters = "".join(ch for ch in name.lstrip("0123456789") if ch.isalpha())
                elem = letters[:2] if line.startswith("HETATM") and len(letters) >= 2 else letters[:1]
            elem = elem.strip()
            if elem.upper().startswith(("H", "D")):
                continue
            atoms.append(elem[:1].upper() + elem[1:2].lower())
    return atoms


def _read_pdb_coords(path: str) -> np.ndarray:
    coords: List[Tuple[float, float, float]] = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            elem = line[76:78].strip() if len(line) >= 78 else ""
            name = line[12:16].strip()
            token = elem or "".join(ch for ch in name.lstrip("0123456789") if ch.isalpha())[:1]
            if token.upper().startswith(("H", "D")):
                continue
            coords.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    if not coords:
        raise ValueError(f"no pocket coords parsed from {path}")
    return np.asarray(coords, dtype=np.float32)


def _write_lmdb(path: str, items: Sequence[Dict[str, Any]]) -> None:
    import lmdb

    if os.path.exists(path):
        os.remove(path) if os.path.isfile(path) else shutil.rmtree(path)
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


def _process_one(task: Tuple[str, ComplexFiles, argparse.Namespace]) -> Tuple[Dict[str, Any] | None, Dict[str, Any], str]:
    name, item, args = task
    work = os.path.join(args.work_dir, name, item.code)
    os.makedirs(work, exist_ok=True)
    try:
        receptor_pdbqt = _prepare_receptor(item, work, args)
        ligand_pdbqt = _prepare_ligand(item, work, args)
        holo = _read_single_pdbqt(ligand_pdbqt)
        poses_file = _run_vina(item, receptor_pdbqt, ligand_pdbqt, holo, work, args)
        poses = _read_multimodel_pdbqt(poses_file)
        lmdb_item = _make_item(item, holo, poses, args)
        n_decoys = len(lmdb_item["coordinates"])
        if n_decoys < int(args.min_decoys_per_complex):
            raise RuntimeError(f"too few valid docking poses: {n_decoys}")
        rmsds = [float(x) for x in lmdb_item["candidate_rmsd"]]
        min_rmsd = min(rmsds)
        if float(args.max_best_rmsd) > 0.0 and min_rmsd > float(args.max_best_rmsd):
            raise RuntimeError(f"best decoy RMSD {min_rmsd:.3f} > max_best_rmsd={float(args.max_best_rmsd):.3f}")
        bins = lmdb_item.get("candidate_bins", [])
        n_near = sum(1 for b in bins if b == "near")
        n_hard = sum(1 for b in bins if b == "hard")
        n_near_hard = n_near + n_hard
        if n_near_hard < int(args.min_near_hard_decoys):
            raise RuntimeError(
                f"near+hard decoys {n_near_hard} < min_near_hard_decoys={int(args.min_near_hard_decoys)}"
            )
        report = {
            "code": item.code,
            "status": "kept",
            "n_decoys": n_decoys,
            "min_rmsd": min_rmsd,
            "max_rmsd": max(rmsds),
            "bin_counts": lmdb_item.get("decoy_bin_counts", {}),
            "raw_bin_counts": lmdb_item.get("decoy_bin_counts_raw", {}),
            "source_dir": item.complex_dir,
        }
        msg = (
            f"[{name}] kept {item.code}: n_decoys={n_decoys} min_rmsd={min_rmsd:.3f} "
            f"bins={lmdb_item.get('decoy_bin_counts', {})} raw_bins={lmdb_item.get('decoy_bin_counts_raw', {})}"
        )
        return lmdb_item, report, msg
    except Exception as exc:
        report = {"code": item.code, "status": "skipped", "reason": str(exc), "source_dir": item.complex_dir}
        return None, report, f"[{name}] skipped {item.code}: {exc}"


def _process_split(name: str, items: Sequence[ComplexFiles], args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    kept: List[Dict[str, Any]] = []
    report: List[Dict[str, Any]] = []
    todo = list(items)
    if int(args.max_complexes) > 0:
        todo = todo[: int(args.max_complexes)]
    workers = max(1, int(args.workers))
    if workers == 1:
        for item in todo:
            lmdb_item, row, msg = _process_one((name, item, args))
            if lmdb_item is not None:
                kept.append(lmdb_item)
            report.append(row)
            print(msg, flush=True)
        return kept, report

    print(f"[{name}] parallel processing: workers={workers}, vina_cpu_per_worker={int(args.cpu)}, complexes={len(todo)}", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_process_one, (name, item, args)) for item in todo]
        for fut in as_completed(futs):
            lmdb_item, row, msg = fut.result()
            if lmdb_item is not None:
                kept.append(lmdb_item)
            report.append(row)
            print(msg, flush=True)
    kept.sort(key=lambda x: str(x.get("pocket", "")))
    report.sort(key=lambda x: str(x.get("code", "")))
    return kept, report


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser("Build PDBbind train/valid docking-decoy LMDBs using Vina/QVina")
    p.add_argument("--pdbbind_root", default="docking/data/P-L")
    p.add_argument("--output_dir", default="docking/data/pdbbind_vina_pose_decoys")
    p.add_argument("--work_dir", default="docking/data/pdbbind_vina_pose_decoys_work")
    p.add_argument("--vina_bin", default="vina")
    p.add_argument("--pythonsh", default=shutil.which("pythonsh") or sys.executable)
    p.add_argument("--prepare_ligand4", default=_autodock_utility_default("prepare_ligand4.py"))
    p.add_argument("--prepare_receptor4", default=_autodock_utility_default("prepare_receptor4.py"))
    p.add_argument("--receptor_kind", choices=["pocket", "protein"], default="pocket")
    p.add_argument(
        "--ligand_cleanup",
        default="nphs_lps",
        help="prepare_ligand4 -U cleanup. Use none/empty to omit -U; default removes non-polar H/lone pairs",
    )
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--valid_fraction", type=float, default=0.1)
    p.add_argument("--train_codes", default="")
    p.add_argument("--valid_codes", default="")
    p.add_argument("--include_codes", default="")
    p.add_argument("--exclude_codes", default="")
    p.add_argument("--exclude_casf_root", default="docking/data/CASF-2016", help="CASF codes are excluded by default if this exists")
    p.add_argument("--num_modes", type=int, default=40)
    p.add_argument("--exhaustiveness", type=int, default=8)
    p.add_argument("--energy_range", type=float, default=8.0)
    p.add_argument("--cpu", type=int, default=1)
    p.add_argument(
        "--command_timeout",
        type=float,
        default=1800.0,
        help="Seconds allowed for each prepare/vina subprocess. <=0 disables timeout.",
    )
    p.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of complexes processed in parallel. Keep workers * cpu within available cores.",
    )
    p.add_argument("--box_padding", type=float, default=6.0)
    p.add_argument("--min_box_size", type=float, default=18.0)
    p.add_argument("--min_decoys_per_complex", type=int, default=8)
    p.add_argument(
        "--max_decoys_per_complex",
        type=int,
        default=24,
        help="After bin balancing, keep at most this many docking decoys per complex. <=0 keeps all selected.",
    )
    p.add_argument(
        "--balance_decoy_bins",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Stratify each complex by RMSD bins before writing LMDB. Use --no-balance_decoy_bins to disable.",
    )
    p.add_argument("--near_per_complex", type=int, default=4, help="Target near decoys per complex after balancing.")
    p.add_argument("--hard_per_complex", type=int, default=8, help="Target hard decoys per complex after balancing.")
    p.add_argument("--mid_per_complex", type=int, default=8, help="Target mid decoys per complex after balancing.")
    p.add_argument("--far_per_complex", type=int, default=4, help="Target far decoys per complex after balancing.")
    p.add_argument(
        "--max_best_rmsd",
        type=float,
        default=6.0,
        help="Skip a complex if its best docking decoy RMSD is larger than this. <=0 disables.",
    )
    p.add_argument(
        "--min_near_hard_decoys",
        type=int,
        default=1,
        help="Require at least this many decoys in near/hard bins (RMSD < hard_max).",
    )
    p.add_argument("--near_max", type=float, default=2.0)
    p.add_argument("--hard_max", type=float, default=4.0)
    p.add_argument("--mid_max", type=float, default=8.0)
    p.add_argument("--max_complexes", type=int, default=0, help="Debug cap per split; 0 means no cap")
    p.add_argument("--force", action="store_true")
    p.add_argument("--dry_run", action="store_true", help="Only discover/split complexes; do not dock or write LMDB")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.pdbbind_root = _abs(_maybe_repo_path(args.pdbbind_root))
    args.output_dir = _abs(_maybe_repo_path(args.output_dir))
    args.work_dir = _abs(_maybe_repo_path(args.work_dir))
    if str(args.ligand_cleanup).strip().lower() in {"none", "null", "no", "false"}:
        args.ligand_cleanup = ""
    if not os.path.isdir(args.pdbbind_root):
        raise FileNotFoundError(args.pdbbind_root)
    args.vina_bin = _resolve_executable(args.vina_bin)
    args.pythonsh = _resolve_executable(args.pythonsh)
    args.prepare_ligand4 = _resolve_executable(args.prepare_ligand4)
    args.prepare_receptor4 = _resolve_executable(args.prepare_receptor4)

    complexes = _discover_pdbbind(args.pdbbind_root, args.receptor_kind)
    train, valid, excluded = _split_complexes(complexes, args)
    if not train or not valid:
        raise RuntimeError(f"empty split: train={len(train)} valid={len(valid)}")

    os.makedirs(args.output_dir, exist_ok=True)
    manifest: Dict[str, Any] = {
        "pdbbind_root": os.path.abspath(args.pdbbind_root),
        "output_dir": os.path.abspath(args.output_dir),
        "work_dir": os.path.abspath(args.work_dir),
        "receptor_kind": args.receptor_kind,
        "seed": int(args.seed),
        "n_discovered": len(complexes),
        "n_train_codes": len(train),
        "n_valid_codes": len(valid),
        "excluded_codes": excluded,
        "quality_filters": {
            "max_best_rmsd": float(args.max_best_rmsd),
            "min_near_hard_decoys": int(args.min_near_hard_decoys),
            "near_max": float(args.near_max),
            "hard_max": float(args.hard_max),
            "mid_max": float(args.mid_max),
            "min_decoys_per_complex": int(args.min_decoys_per_complex),
            "max_decoys_per_complex": int(args.max_decoys_per_complex),
            "balance_decoy_bins": bool(args.balance_decoy_bins),
            "near_per_complex": int(args.near_per_complex),
            "hard_per_complex": int(args.hard_per_complex),
            "mid_per_complex": int(args.mid_per_complex),
            "far_per_complex": int(args.far_per_complex),
        },
        "command_timeout": float(args.command_timeout),
        "train_codes": [x.code for x in train],
        "valid_codes": [x.code for x in valid],
        "note": "Generated from local PDBbind only. No test LMDB is written. CASF codes are excluded when --exclude_casf_root is present.",
    }
    if bool(args.dry_run):
        print(json.dumps(manifest, ensure_ascii=False, indent=2)[:8000])
        return

    train_items, train_report = _process_split("train", train, args)
    valid_items, valid_report = _process_split("valid", valid, args)
    if not train_items:
        raise RuntimeError("no train items kept")
    if not valid_items:
        raise RuntimeError("no valid items kept")

    _write_lmdb(os.path.join(args.output_dir, "train.lmdb"), train_items)
    _write_lmdb(os.path.join(args.output_dir, "valid.lmdb"), valid_items)
    manifest["train_report"] = train_report
    manifest["valid_report"] = valid_report
    manifest["n_train_kept"] = len(train_items)
    manifest["n_valid_kept"] = len(valid_items)
    with open(os.path.join(args.output_dir, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f"saved train.lmdb / valid.lmdb under {args.output_dir}")


if __name__ == "__main__":
    main()
