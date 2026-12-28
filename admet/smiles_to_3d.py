#!/usr/bin/env python3
"""将 ADMET CSV 中的 SMILES 转为 3D 构象，按性质 / Murcko 骨架归档。

输出目录结构::

    3Ddata/
      {property}/
        {scaffold_id}/
          mol_{idx}_c0.sdf
          ...
          mol_{idx}_c4.sdf
        manifest.csv

每个分子生成 ``num_confs`` 个加氢、ETKDG 嵌入并 MMFF/UFF 优化的构象。
骨架使用 Bemis–Murcko scaffold；文件夹名用骨架 SMILES 的短哈希，避免特殊字符。
默认用 32 进程并行处理分子。
"""

from __future__ import annotations

import argparse
import hashlib
import multiprocessing as mp
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdDistGeom
from rdkit.Chem.Scaffolds import MurckoScaffold

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover
    def tqdm(iterable, **kwargs):
        return iterable

RDLogger.DisableLog("rdApp.*")
MP_CTX = mp.get_context("fork")

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "3Ddata"

SAFE_NAME_RE = re.compile(r"[^A-Za-z0-9_\-]+")


def _is_missing(x: Any) -> bool:
    if x is None:
        return True
    try:
        return bool(pd.isna(x))
    except Exception:
        return False


def scaffold_id(smiles: str) -> Tuple[str, str]:
    """返回 (scaffold_smiles, scaffold_folder_name)。无环分子用自身 canonical SMILES。"""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return "INVALID", "INVALID"
    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        scaf = Chem.MolToSmiles(core) if core is not None and core.GetNumAtoms() > 0 else Chem.MolToSmiles(mol)
    except Exception:
        scaf = Chem.MolToSmiles(mol)
    digest = hashlib.md5(scaf.encode("utf-8")).hexdigest()[:12]
    return scaf, f"scaf_{digest}"


def sanitize_property(name: str) -> str:
    name = str(name).strip() or "unknown"
    return SAFE_NAME_RE.sub("_", name)


def optimize_conformers(mol: Chem.Mol) -> None:
    """对全部构象做力场优化：优先 MMFF，失败则 UFF。"""
    try:
        props = AllChem.MMFFGetMoleculeProperties(mol)
        if props is not None:
            AllChem.MMFFOptimizeMoleculeConfs(mol, maxIters=500)
            return
    except Exception:
        pass
    try:
        AllChem.UFFOptimizeMoleculeConfs(mol, maxIters=500)
    except Exception:
        for conf in mol.GetConformers():
            cid = conf.GetId()
            try:
                AllChem.UFFOptimizeMolecule(mol, confId=cid, maxIters=500)
            except Exception:
                continue


def _embed_parameters(
    seed: int,
    *,
    random_coords: bool,
    max_iterations: int,
    rescue: bool,
) -> Any:
    """构建始终保留手性约束的 ETKDG 参数。"""
    params = AllChem.ETKDGv3() if hasattr(AllChem, "ETKDGv3") else AllChem.ETKDGv2()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.pruneRmsThresh = 0.25
    params.useRandomCoords = bool(random_coords)
    params.enforceChirality = True
    if hasattr(params, "maxIterations"):
        params.maxIterations = int(max_iterations)
    if random_coords and hasattr(params, "boxSizeMult"):
        params.boxSizeMult = 5.0
    if rescue:
        # 启用桥环/小环扭转项，并保留最终手性检查。不要设置
        # ignoreSmoothingFailures：当前 RDKit 对部分刚性桥环会在该模式下异常退出。
        for name, value in (
            ("useSmallRingTorsions", True),
            ("useMacrocycleTorsions", True),
            ("useMacrocycle14config", True),
        ):
            if hasattr(params, name):
                setattr(params, name, value)
    return params


def _try_embed_multiple(base_mol: Chem.Mol, num_confs: int, params: Any) -> Optional[Chem.Mol]:
    """在全新 Mol 上尝试多构象，避免失败阶段的残留状态影响下一阶段。"""
    candidate = Chem.Mol(base_mol)
    candidate.RemoveAllConformers()
    ids = list(rdDistGeom.EmbedMultipleConfs(candidate, numConfs=num_confs, params=params))
    valid = {int(conf_id) for conf_id in ids if int(conf_id) >= 0}
    if not valid:
        return None
    for conf in list(candidate.GetConformers()):
        if conf.GetId() not in valid:
            candidate.RemoveConformer(conf.GetId())
    return candidate if candidate.GetNumConformers() else None


def generate_conformers(
    smiles: str,
    num_confs: int = 5,
    seed: int = 42,
    rescue_attempts: int = 20,
) -> Optional[Chem.Mol]:
    """SMILES -> 加氢 + 分阶段 ETKDG + 力场优化；全程保留输入手性。"""
    parsed = Chem.MolFromSmiles(smiles)
    if parsed is None:
        return None
    base = Chem.AddHs(parsed)
    rescue_attempts = max(0, int(rescue_attempts))

    # 逐步增加计算代价；普通分子通常在第一阶段直接完成。
    stages = [
        ("etkdg", False, 200, False, seed),
        ("random_coords", True, 1000, False, seed + 1009),
        ("ring_rescue", True, 2000, True, seed + 2027),
    ]
    result: Optional[Chem.Mol] = None
    method = ""
    for stage_name, random_coords, max_iterations, rescue, stage_seed in stages:
        params = _embed_parameters(
            stage_seed,
            random_coords=random_coords or base.GetNumAtoms() >= 60,
            max_iterations=max_iterations,
            rescue=rescue,
        )
        result = _try_embed_multiple(base, num_confs, params)
        if result is not None:
            method = stage_name
            break

    # 对仍失败或构象不足的刚性分子，使用多个独立随机种子逐个救援。
    if result is None:
        result = Chem.Mol(base)
        result.RemoveAllConformers()
    for attempt in range(rescue_attempts):
        if result.GetNumConformers() >= num_confs:
            break
        hard_rescue = result.GetNumConformers() == 0
        candidate = Chem.Mol(base)
        candidate.RemoveAllConformers()
        params = _embed_parameters(
            seed + 10_000 + attempt * 7_919,
            random_coords=True,
            max_iterations=2000,
            rescue=hard_rescue,
        )
        if AllChem.EmbedMolecule(candidate, params) < 0:
            continue
        result.AddConformer(Chem.Conformer(candidate.GetConformer(0)), assignId=True)
        if not method:
            method = "multi_seed_rescue"

    if result.GetNumConformers() == 0:
        return None
    result.SetProp("_EmbedMethod", method or "rescue")
    optimize_conformers(result)
    return result


def write_single_conf_sdfs(mol: Chem.Mol, out_prefix: Path, num_confs: int) -> List[str]:
    """每个构象写一个 SDF（保留氢），返回写出的文件名列表。"""
    written: List[str] = []
    conf_ids = [c.GetId() for c in mol.GetConformers()][:num_confs]
    for i, cid in enumerate(conf_ids):
        single = Chem.Mol(mol)
        single.RemoveAllConformers()
        single.AddConformer(Chem.Conformer(mol.GetConformer(cid)), assignId=True)
        path = out_prefix.parent / f"{out_prefix.name}_c{i}.sdf"
        writer = Chem.SDWriter(str(path))
        writer.write(single)
        writer.close()
        written.append(path.name)
    return written


def load_property_frames(data_dir: Path) -> dict:
    """读取 data/*.csv，按 property 列聚合。"""
    frames: dict = {}
    for csv_path in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv_path)
        if "Smiles_unify" not in df.columns:
            raise ValueError(f"{csv_path} 缺少 Smiles_unify 列")
        if "property" not in df.columns:
            prop = csv_path.stem.replace("_cls_final_data", "").replace("_reg_final_data", "")
            df["property"] = prop
        for prop, sub in df.groupby(df["property"].astype(str)):
            key = sanitize_property(prop)
            part = sub.copy()
            part["_source_csv"] = csv_path.name
            if key in frames:
                frames[key] = pd.concat([frames[key], part], ignore_index=True)
            else:
                frames[key] = part.reset_index(drop=True)
    return frames


def _base_record(job: Dict[str, Any], scaf_smi: str = "", scaf_name: str = "") -> Dict[str, Any]:
    return {
        "mol_idx": int(job["mol_idx"]),
        "Smiles_unify": job["Smiles_unify"],
        "value": job["value"],
        "property": job["property"],
        "scaffold": scaf_smi,
        "scaffold_id": scaf_name,
        "scaffold_train_test_label": job["scaffold_train_test_label"],
        "random_train_test_label": job["random_train_test_label"],
        "source_csv": job["source_csv"],
    }


def _process_one_job(job: Dict[str, Any]) -> Dict[str, Any]:
    """单个分子任务（在独立子进程中执行）。"""
    RDLogger.DisableLog("rdApp.*")

    idx = int(job["mol_idx"])
    prop = job["property"]
    smiles = job["Smiles_unify"]
    value = job["value"]
    scaf_label = job["scaffold_train_test_label"]
    rand_label = job["random_train_test_label"]
    prop_dir = Path(job["prop_dir"])
    num_confs = int(job["num_confs"])
    seed = int(job["seed"])
    rescue_attempts = int(job.get("rescue_attempts", 20))
    skip_existing = bool(job["skip_existing"])

    scaf_smi, scaf_name = scaffold_id(smiles)
    scaf_dir = prop_dir / scaf_name
    scaf_dir.mkdir(parents=True, exist_ok=True)

    prefix = scaf_dir / f"mol_{idx:06d}"
    expected = [scaf_dir / f"mol_{idx:06d}_c{i}.sdf" for i in range(num_confs)]
    record = _base_record(job, scaf_smi, scaf_name)

    if skip_existing and all(p.exists() for p in expected):
        record.update(
            {
                "n_confs": num_confs,
                "conf_files": ";".join(p.name for p in expected),
                "status": "skipped",
            }
        )
        return record

    try:
        mol3d = generate_conformers(
            smiles,
            num_confs=num_confs,
            seed=seed + idx,
            rescue_attempts=rescue_attempts,
        )
        if mol3d is None:
            record.update({"n_confs": 0, "conf_files": "", "status": "embed_fail"})
            return record

        mol3d.SetProp("_Name", f"{prop}_mol_{idx:06d}")
        mol3d.SetProp("Smiles_unify", smiles)
        mol3d.SetProp("property", prop)
        mol3d.SetProp("scaffold", scaf_smi)
        mol3d.SetProp("scaffold_id", scaf_name)
        if not _is_missing(value):
            mol3d.SetProp("value", str(value))
        if not _is_missing(scaf_label):
            mol3d.SetProp("scaffold_train_test_label", str(scaf_label))
        if not _is_missing(rand_label):
            mol3d.SetProp("random_train_test_label", str(rand_label))

        conf_files = write_single_conf_sdfs(mol3d, prefix, num_confs)
        n_conf = len(conf_files)
        record.update(
            {
                "n_confs": n_conf,
                "conf_files": ";".join(conf_files),
                "embed_method": mol3d.GetProp("_EmbedMethod") if mol3d.HasProp("_EmbedMethod") else "",
                "status": "ok" if n_conf >= num_confs else "partial",
            }
        )
        return record
    except Exception as exc:
        record.update(
            {
                "n_confs": 0,
                "conf_files": "",
                "status": f"error:{type(exc).__name__}",
            }
        )
        return record


def _job_worker(job: Dict[str, Any], queue: mp.Queue) -> None:
    try:
        queue.put(_process_one_job(job))
    except Exception as exc:  # pragma: no cover
        scaf_smi, scaf_name = scaffold_id(str(job.get("Smiles_unify", "")))
        rec = _base_record(job, scaf_smi, scaf_name)
        rec.update({"n_confs": 0, "conf_files": "", "status": f"error:{type(exc).__name__}"})
        queue.put(rec)


def _process_one_job_with_timeout(job: Dict[str, Any]) -> Dict[str, Any]:
    """为单个分子加硬超时：超时后 terminate，避免卡死整个性质。"""
    timeout = float(job.get("timeout", 120))
    # 已存在的可直接在本线程快速跳过，避免无谓起进程
    if job.get("skip_existing"):
        smiles = job["Smiles_unify"]
        scaf_smi, scaf_name = scaffold_id(smiles)
        scaf_dir = Path(job["prop_dir"]) / scaf_name
        num_confs = int(job["num_confs"])
        idx = int(job["mol_idx"])
        expected = [scaf_dir / f"mol_{idx:06d}_c{i}.sdf" for i in range(num_confs)]
        if all(p.exists() for p in expected):
            rec = _base_record(job, scaf_smi, scaf_name)
            rec.update(
                {
                    "n_confs": num_confs,
                    "conf_files": ";".join(p.name for p in expected),
                    "status": "skipped",
                }
            )
            return rec

    queue: mp.Queue = MP_CTX.Queue(1)
    proc = MP_CTX.Process(target=_job_worker, args=(job, queue))
    proc.start()
    proc.join(timeout)
    if proc.is_alive():
        proc.terminate()
        proc.join(5)
        if proc.is_alive():
            proc.kill()
            proc.join(5)
        scaf_smi, scaf_name = scaffold_id(str(job.get("Smiles_unify", "")))
        rec = _base_record(job, scaf_smi, scaf_name)
        rec.update({"n_confs": 0, "conf_files": "", "status": "timeout"})
        return rec

    if not queue.empty():
        return queue.get()

    scaf_smi, scaf_name = scaffold_id(str(job.get("Smiles_unify", "")))
    rec = _base_record(job, scaf_smi, scaf_name)
    rec.update({"n_confs": 0, "conf_files": "", "status": "error:EmptyResult"})
    return rec


def _row_to_job(
    idx: int,
    row: pd.Series,
    prop: str,
    prop_dir: Path,
    num_confs: int,
    seed: int,
    skip_existing: bool,
    timeout: float,
    rescue_attempts: int,
) -> Dict[str, Any]:
    return {
        "mol_idx": idx,
        "property": prop,
        "Smiles_unify": str(row["Smiles_unify"]).strip(),
        "value": None if _is_missing(row["value"] if "value" in row else None) else row["value"],
        "scaffold_train_test_label": (
            ""
            if "scaffold_train_test_label" not in row or _is_missing(row["scaffold_train_test_label"])
            else row["scaffold_train_test_label"]
        ),
        "random_train_test_label": (
            ""
            if "random_train_test_label" not in row or _is_missing(row["random_train_test_label"])
            else row["random_train_test_label"]
        ),
        "source_csv": "" if "_source_csv" not in row or _is_missing(row["_source_csv"]) else row["_source_csv"],
        "prop_dir": str(prop_dir),
        "num_confs": num_confs,
        "seed": seed,
        "skip_existing": skip_existing,
        "timeout": timeout,
        "rescue_attempts": rescue_attempts,
    }


def process_property(
    prop: str,
    df: pd.DataFrame,
    out_root: Path,
    num_confs: int,
    seed: int,
    skip_existing: bool,
    max_mols: Optional[int],
    workers: int,
    timeout: float,
    rescue_attempts: int,
) -> pd.DataFrame:
    prop_dir = out_root / prop
    prop_dir.mkdir(parents=True, exist_ok=True)

    n = len(df) if max_mols is None else min(len(df), max_mols)
    jobs = [
        _row_to_job(
            idx,
            df.iloc[idx],
            prop,
            prop_dir,
            num_confs,
            seed,
            skip_existing,
            timeout,
            rescue_attempts,
        )
        for idx in range(n)
    ]

    records: List[Optional[Dict[str, Any]]] = [None] * n
    workers = max(1, int(workers))

    # 用线程池调度带超时的子进程：某个分子卡死可被 terminate，不会堵死整批
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = [executor.submit(_process_one_job_with_timeout, job) for job in jobs]
        for fut in tqdm(as_completed(futures), total=len(futures), desc=f"{prop}@{workers}w", leave=True):
            rec = fut.result()
            records[int(rec["mol_idx"])] = rec

    manifest = pd.DataFrame([r for r in records if r is not None])
    if not manifest.empty:
        manifest = manifest.sort_values("mol_idx").reset_index(drop=True)
    manifest_path = prop_dir / "manifest.csv"
    manifest.to_csv(manifest_path, index=False)
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="ADMET SMILES -> 3D 构象（按骨架归档）")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--num-confs", type=int, default=5, help="每个分子生成的构象数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--properties",
        nargs="*",
        default=None,
        help="只处理指定性质（默认全部）",
    )
    parser.add_argument("--max-mols", type=int, default=None, help="每个性质最多处理分子数（调试用）")
    parser.add_argument("--skip-existing", action="store_true", help="已有 5 个 SDF 则跳过")
    parser.add_argument(
        "--workers",
        type=int,
        default=32,
        help="并行进程数（默认 32；每个进程内 RDKit 单线程）",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="单个分子最长秒数，超时标记 timeout 并跳过（默认 120）",
    )
    parser.add_argument(
        "--rescue-attempts",
        type=int,
        default=20,
        help="常规 ETKDG 失败后使用多少个独立随机种子救援（默认 20；0 禁用）",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.num_confs <= 0:
        raise ValueError("num_confs 必须为正数")
    if args.workers <= 0 or args.timeout <= 0:
        raise ValueError("workers 和 timeout 必须为正数")
    if args.rescue_attempts < 0:
        raise ValueError("rescue_attempts 不能为负数")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    frames = load_property_frames(args.data_dir)
    if not frames:
        raise SystemExit(f"未在 {args.data_dir} 找到可用 CSV")

    props = sorted(frames.keys())
    if args.properties:
        wanted = {sanitize_property(p) for p in args.properties}
        props = [p for p in props if p in wanted]
        missing = wanted - set(props)
        if missing:
            print(f"[warn] 未找到性质: {sorted(missing)}")

    print(
        f"将处理 {len(props)} 个性质 -> {args.out_dir}  "
        f"(workers={args.workers}, timeout={args.timeout}s, "
        f"rescue_attempts={args.rescue_attempts})"
    )
    summaries = []
    for prop in props:
        manifest = process_property(
            prop=prop,
            df=frames[prop],
            out_root=args.out_dir,
            num_confs=args.num_confs,
            seed=args.seed,
            skip_existing=args.skip_existing,
            max_mols=args.max_mols,
            workers=args.workers,
            timeout=args.timeout,
            rescue_attempts=args.rescue_attempts,
        )
        ok = int((manifest["status"] == "ok").sum()) if len(manifest) else 0
        partial = int((manifest["status"] == "partial").sum()) if len(manifest) else 0
        skipped = int((manifest["status"] == "skipped").sum()) if len(manifest) else 0
        fail = len(manifest) - ok - partial - skipped
        summaries.append(
            {
                "property": prop,
                "n_mols": len(manifest),
                "ok": ok,
                "partial": partial,
                "skipped": skipped,
                "fail_or_other": int(fail),
                "n_scaffolds": int(manifest["scaffold_id"].nunique()) if len(manifest) else 0,
            }
        )
        print(
            f"[{prop}] mols={len(manifest)} scaffolds={summaries[-1]['n_scaffolds']} "
            f"ok={ok} partial={partial} skipped={skipped}"
        )

    summary = pd.DataFrame(summaries)
    summary.to_csv(args.out_dir / "summary.csv", index=False)
    print(f"完成。汇总写入 {args.out_dir / 'summary.csv'}")


if __name__ == "__main__":
    main()
