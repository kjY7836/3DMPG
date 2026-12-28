# Copyright (c) DP Techonology, Inc. and its affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pandas as pd
import numpy as np
import os
import copy
import pickle
from collections import defaultdict
from io import BytesIO
from pathlib import Path
import lmdb
from rdkit import Chem
from tqdm import tqdm
from rdkit.Chem import rdMolTransforms
from rdkit.Chem import AllChem
from rdkit.Chem.rdForceFieldHelpers import MMFFOptimizeMolecule
from rdkit.Chem import rdMolAlign as MA
from scipy.spatial.transform import Rotation
from multiprocessing import Pool
from sklearn.cluster import KMeans
import argparse


def get_torsions(m):
    m = Chem.RemoveHs(m)
    torsionList = []
    torsionSmarts = "[!$(*#*)&!D1]-&!@[!$(*#*)&!D1]"
    torsionQuery = Chem.MolFromSmarts(torsionSmarts)
    matches = m.GetSubstructMatches(torsionQuery)
    for match in matches:
        idx2 = match[0]
        idx3 = match[1]
        bond = m.GetBondBetweenAtoms(idx2, idx3)
        jAtom = m.GetAtomWithIdx(idx2)
        kAtom = m.GetAtomWithIdx(idx3)
        for b1 in jAtom.GetBonds():
            if b1.GetIdx() == bond.GetIdx():
                continue
            idx1 = b1.GetOtherAtomIdx(idx2)
            for b2 in kAtom.GetBonds():
                if (b2.GetIdx() == bond.GetIdx()) or (b2.GetIdx() == b1.GetIdx()):
                    continue
                idx4 = b2.GetOtherAtomIdx(idx3)
                # skip 3-membered rings
                if idx4 == idx1:
                    continue
                # skip torsions that include hydrogens
                if (m.GetAtomWithIdx(idx1).GetAtomicNum() == 1) or (
                    m.GetAtomWithIdx(idx4).GetAtomicNum() == 1
                ):
                    continue
                if m.GetAtomWithIdx(idx4).IsInRing():
                    torsionList.append((idx4, idx3, idx2, idx1))
                    break
                else:
                    torsionList.append((idx1, idx2, idx3, idx4))
                    break
            break
    return torsionList


def SetDihedral(conf, atom_idx, new_vale):
    rdMolTransforms.SetDihedralRad(
        conf, atom_idx[0], atom_idx[1], atom_idx[2], atom_idx[3], new_vale
    )


def GetDihedral(conf, atom_idx):
    return rdMolTransforms.GetDihedralRad(
        conf, atom_idx[0], atom_idx[1], atom_idx[2], atom_idx[3]
    )


def single_conf_gen_bonds(tgt_mol, num_confs=1000, seed=42):
    mol = copy.deepcopy(tgt_mol)
    mol = Chem.AddHs(mol)
    allconformers = AllChem.EmbedMultipleConfs(
        mol, numConfs=num_confs, randomSeed=seed, clearConfs=True
    )
    mol = Chem.RemoveHs(mol)
    rotable_bonds = get_torsions(mol)
    for i in range(len(allconformers)):
        np.random.seed(i)
        values = 3.1415926 * 2 * np.random.rand(len(rotable_bonds))
        for idx in range(len(rotable_bonds)):
            SetDihedral(mol.GetConformers()[i], rotable_bonds[idx], values[idx])
        Chem.rdMolTransforms.CanonicalizeConformer(mol.GetConformers()[i])
    return mol


def single_conf_gen(tgt_mol, num_confs=1000, seed=42):
    mol = copy.deepcopy(tgt_mol)
    mol = Chem.AddHs(mol)
    allconformers = AllChem.EmbedMultipleConfs(
        mol, numConfs=num_confs, randomSeed=seed, clearConfs=True
    )
    sz = len(allconformers)
    for i in range(sz):
        try:
            AllChem.MMFFOptimizeMolecule(mol, confId=i)
        except:
            continue
    mol = Chem.RemoveHs(mol)
    return mol


def single_conf_gen_no_MMFF(tgt_mol, num_confs=1000, seed=42):
    mol = copy.deepcopy(tgt_mol)
    mol = Chem.AddHs(mol)
    allconformers = AllChem.EmbedMultipleConfs(
        mol, numConfs=num_confs, randomSeed=seed, clearConfs=True
    )
    mol = Chem.RemoveHs(mol)
    return mol


def clustering(mol, M=1000, N=100):
    rdkit_mol = single_conf_gen(mol, num_confs=M)
    rdkit_mol = Chem.RemoveHs(rdkit_mol)
    total_sz = 0
    sz = len(rdkit_mol.GetConformers())
    tgt_coords = rdkit_mol.GetConformers()[0].GetPositions().astype(np.float32)
    tgt_coords = tgt_coords - np.mean(tgt_coords, axis=0)
    rdkit_coords_list = []
    for i in range(sz):
        _coords = rdkit_mol.GetConformers()[i].GetPositions().astype(np.float32)
        _coords = _coords - _coords.mean(axis=0)  # need to normalize first
        _R, _score = Rotation.align_vectors(_coords, tgt_coords)
        rdkit_coords_list.append(np.dot(_coords, _R.as_matrix()))
    total_sz += sz

    ### add no MMFF optimize conformers
    rdkit_mol = single_conf_gen_no_MMFF(mol, num_confs=int(M // 4), seed=43)
    rdkit_mol = Chem.RemoveHs(rdkit_mol)
    sz = len(rdkit_mol.GetConformers())
    for i in range(sz):
        _coords = rdkit_mol.GetConformers()[i].GetPositions().astype(np.float32)
        _coords = _coords - _coords.mean(axis=0)  # need to normalize first
        _R, _score = Rotation.align_vectors(_coords, tgt_coords)
        rdkit_coords_list.append(np.dot(_coords, _R.as_matrix()))
    total_sz += sz

    ### add uniform rotation bonds conformers
    rdkit_mol = single_conf_gen_bonds(mol, num_confs=int(M // 4), seed=43)
    rdkit_mol = Chem.RemoveHs(rdkit_mol)
    sz = len(rdkit_mol.GetConformers())
    for i in range(sz):
        _coords = rdkit_mol.GetConformers()[i].GetPositions().astype(np.float32)
        _coords = _coords - _coords.mean(axis=0)  # need to normalize first
        _R, _score = Rotation.align_vectors(_coords, tgt_coords)
        rdkit_coords_list.append(np.dot(_coords, _R.as_matrix()))
    total_sz += sz

    rdkit_coords_flatten = np.array(rdkit_coords_list).reshape(total_sz, -1)
    cluster_size = N
    ids = (
        KMeans(
            n_clusters=cluster_size, random_state=42, n_init=10
        )
        .fit_predict(rdkit_coords_flatten)
        .tolist()
    )
    coords_list = [rdkit_coords_list[ids.index(i)] for i in range(cluster_size)]
    return coords_list


def single_process_data(content):
    smi, tgt_mol_list = content[0], content[1]
    M = min(20 * len(tgt_mol_list), 2000)
    N = 2 * len(tgt_mol_list)
    tgt_mol = copy.deepcopy(tgt_mol_list[0])
    tgt_mol = Chem.RemoveHs(tgt_mol)
    rdkit_cluster_coords_list = clustering(tgt_mol, M=M, N=N)
    atoms = [atom.GetSymbol() for atom in tgt_mol.GetAtoms()]
    sz = len(rdkit_cluster_coords_list)
    ## check target molecule atoms is the same as the input molecule
    for _mol in tgt_mol_list:
        _mol = Chem.RemoveHs(_mol)
        _atoms = [atom.GetSymbol() for atom in _mol.GetAtoms()]
        assert _atoms == atoms, print(smi)

    tgt_coords = tgt_mol.GetConformer().GetPositions().astype(np.float32)
    dump_list = []
    for i in range(sz):
        dump_list.append(
            {
                "atoms": atoms,
                "coordinates": [rdkit_cluster_coords_list[i]],
                "smi": smi,
                "target": tgt_coords,
            }
        )
    return dump_list


def write_lmdb(content_list, output_dir, name, nthreads=16):

    os.makedirs(output_dir, exist_ok=True)
    output_name = os.path.join(output_dir, f"{name}.lmdb")
    print(output_name)
    try:
        os.remove(output_name)
    except:
        pass
    env_new = lmdb.open(
        output_name,
        subdir=False,
        readonly=False,
        lock=False,
        readahead=False,
        meminit=False,
        max_readers=1,
        map_size=int(100e9),
    )
    txn_write = env_new.begin(write=True)
    with Pool(nthreads) as pool:
        i = 0
        for inner_output in tqdm(pool.imap(inner_process, content_list)):
            if inner_output is not None:
                for item in inner_output:
                    txn_write.put(
                        f"{i}".encode("ascii"), pickle.dumps(item, protocol=-1)
                    )
                    i += 1
        print("{} process {} lines".format(output_name, i))
        txn_write.commit()
        env_new.close()


def inner_process(content):
    try:
        return single_process_data(content)
    except:
        return None


def _is_invalid_reference_entry(smi, mol_list, filter_invalid_mode="quality"):
    if filter_invalid_mode == "none":
        return False
    if filter_invalid_mode != "quality":
        raise ValueError("filter_invalid_mode must be 'none' or 'quality'")

    if not isinstance(mol_list, list) or len(mol_list) == 0:
        return True

    try:
        mol = Chem.RemoveHs(copy.deepcopy(mol_list[0]))
        if mol is None:
            return True
        num_atoms = int(mol.GetNumAtoms())
        if num_atoms <= 0:
            return True
        if mol.GetNumConformers() <= 0:
            return True
        coords = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float32)
        if coords.ndim != 2 or coords.shape[1] != 3:
            return True
        if coords.shape[0] != num_atoms:
            return True
        if not np.isfinite(coords).all():
            return True
        return False
    except Exception:
        return True


class PredictionUnpickler(pickle.Unpickler):
    """Read prediction tensors on CPU even when inference saved them on CUDA."""

    def find_class(self, module, name):
        if module == "torch.storage" and name == "_load_from_bytes":
            import torch

            return lambda payload: torch.load(BytesIO(payload), map_location="cpu", weights_only=True)
        return super().find_class(module, name)


def data_pre(
    predict_path,
    data_path,
    normalize=True,
    filter_invalid_mode="quality",
    strict_missing_predict=False,
):

    data = pd.read_pickle(data_path)
    data = data.groupby("smi")["mol"].apply(list).reset_index()

    raw_ref_size = len(data)
    molecule_rows = {}
    atom_counts = {}
    for smi, mol_list in data.itertuples(index=False, name=None):
        status = "missing_prediction"
        if _is_invalid_reference_entry(smi, mol_list, filter_invalid_mode):
            status = "invalid_reference"
        elif "." in smi:
            status = "disconnected"
        else:
            atom_counts[smi] = Chem.RemoveHs(mol_list[0]).GetNumAtoms()
        molecule_rows[smi] = {
            "smi": smi,
            "reference_conformers": len(mol_list),
            "predicted_conformers": 0,
            "status": status,
        }

    with open(predict_path, "rb") as file:
        predict = PredictionUnpickler(file).load()
    predicted_coords = defaultdict(list)
    invalid_prediction_smis = set()
    for batch in predict:
        for i in range(batch["bsz"]):
            smi = batch["smi_name"][i]
            if smi not in atom_counts:
                continue
            n_atoms = atom_counts[smi]
            coords = batch["coord_predict"][i, :n_atoms].cpu().float().numpy()
            if coords.shape != (n_atoms, 3) or not np.isfinite(coords).all():
                invalid_prediction_smis.add(smi)
                continue
            if normalize:
                coords = coords - coords.mean(axis=0)
            predicted_coords[smi].append(coords)

    n_miss = len(atom_counts.keys() - predicted_coords.keys())
    if n_miss > 0:
        if strict_missing_predict:
            raise ValueError(f"{n_miss} reference molecules have no valid prediction in {predict_path}.")
        print(f"[data_pre] excluded {n_miss} molecules without valid predictions from the aggregate.")

    evaluated_smis, ref_mols_list, gen_mols_list = [], [], []
    for smi, mol_list in data.itertuples(index=False, name=None):
        if smi in invalid_prediction_smis:
            molecule_rows[smi]["status"] = "invalid_prediction"
        if smi not in predicted_coords:
            continue
        pos_list = predicted_coords[smi]
        molecule_rows[smi]["predicted_conformers"] = len(pos_list)
        if smi not in invalid_prediction_smis:
            molecule_rows[smi]["status"] = "ok"
        evaluated_smis.append(smi)
        ref_mols_list.append(mol_list)
        gen_mols = [set_rdmol_positions(mol_list[0], pos) for pos in pos_list]
        gen_mols_list.append(gen_mols)

    dropped_invalid_ref = sum(row["status"] == "invalid_reference" for row in molecule_rows.values())
    dropped_dot = sum(row["status"] == "disconnected" for row in molecule_rows.values())
    stats = {
        "raw_ref_size": raw_ref_size,
        "after_invalid_filter": raw_ref_size - dropped_invalid_ref,
        "dropped_invalid_ref": dropped_invalid_ref,
        "dropped_missing_predict": n_miss,
        "dropped_multi_fragment": dropped_dot,
        "effective_denominator": len(ref_mols_list),
        "evaluated_smis": evaluated_smis,
        "molecule_rows": molecule_rows,
    }
    print(
        "[data_pre] denominator summary: "
        f"raw_ref={stats['raw_ref_size']}, "
        f"drop_invalid={stats['dropped_invalid_ref']}, "
        f"drop_missing_pred={stats['dropped_missing_predict']}, "
        f"drop_multifrag={stats['dropped_multi_fragment']}, "
        f"effective={stats['effective_denominator']}"
    )
    return ref_mols_list, gen_mols_list, stats


def get_rmsd_min(ref_mols, gen_mols, use_ff=False, threshold=0.5, include_best=False):
    refs = [Chem.RemoveHs(mol) for mol in ref_mols]
    rmsd_mat_min = np.full(len(refs), np.inf, dtype=np.float32)
    for gen_mol in gen_mols:
        gen_mol_c = Chem.Mol(gen_mol)
        if use_ff:
            MMFFOptimizeMolecule(gen_mol_c)
        gen_mol_c = Chem.RemoveHs(gen_mol_c)
        for j, ref_mol in enumerate(refs):
            # RDKit aligns the probe in place. Use a fresh copy for each pair.
            rmsd = MA.GetBestRMS(Chem.Mol(gen_mol_c), ref_mol)
            rmsd_mat_min[j] = min(rmsd_mat_min[j], rmsd)
    metrics = (rmsd_mat_min <= threshold).mean(), rmsd_mat_min.mean()
    if include_best:
        return (*metrics, rmsd_mat_min.min())
    return metrics


def set_rdmol_positions(rdkit_mol, pos):
    rdkit_mol = Chem.RemoveHs(rdkit_mol)
    assert rdkit_mol.GetConformer(0).GetPositions().shape[0] == pos.shape[0]
    mol = copy.deepcopy(rdkit_mol)
    for i in range(pos.shape[0]):
        mol.GetConformer(0).SetAtomPosition(i, pos[i].tolist())
    return mol


def print_results(cov, mat):
    print("COV_mean: ", np.mean(cov), ";COV_median: ", np.median(cov))
    print("MAT_mean: ", np.mean(mat), ";MAT_median: ", np.median(mat))


def single_process(content):
    ref_mols, gen_mols, use_ff, threshold = content
    return get_rmsd_min(ref_mols, gen_mols, use_ff, threshold, include_best=True)


def process(content):
    try:
        return single_process(content)
    except (ValueError, RuntimeError):
        return None


def cal_metrics(
    predict_path,
    data_path,
    use_ff=False,
    threshold=0.5,
    nthreads=40,
    filter_invalid_mode="quality",
    strict_missing_predict=False,
    return_rows=False,
):
    ref_mols_list, gen_mols_list, stats = data_pre(
        predict_path,
        data_path,
        normalize=True,
        filter_invalid_mode=filter_invalid_mode,
        strict_missing_predict=strict_missing_predict,
    )

    if not ref_mols_list and not return_rows:
        raise RuntimeError("No valid samples remain for metric calculation after filtering.")

    print("cal_metrics...")
    print(f"[cal_metrics] effective denominator: {stats['effective_denominator']}")
    cov_list, mat_list = [], []
    rows = stats["molecule_rows"]
    content_list = [(ref_mols, gen_mols, use_ff, threshold) for ref_mols, gen_mols in zip(ref_mols_list, gen_mols_list)]
    with Pool(nthreads) as pool:
        results = tqdm(pool.imap(process, content_list), total=len(content_list))
        for inner_output, smi in zip(results, stats["evaluated_smis"]):
            if inner_output is None:
                rows[smi]["status"] = "rmsd_failed"
                continue
            cov, mat, best = inner_output
            rows[smi].update(cov=cov, mat_angstrom=mat, best_rmsd_angstrom=best)
            cov_list.append(cov)
            mat_list.append(mat)
    if cov_list:
        print_results(cov_list, mat_list)
    if return_rows:
        columns = ["smi", "reference_conformers", "predicted_conformers", "status", "cov", "mat_angstrom", "best_rmsd_angstrom"]
        return pd.DataFrame.from_records(list(rows.values()), columns=columns)
    return True


def write_molecule_csv(csv_path, mpg, threshold):
    keys = ["smi", "reference_conformers"]
    table = mpg.set_index(keys).add_prefix("mpg_")
    table.insert(0, "threshold_angstrom", threshold)
    path = Path(csv_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(path, encoding="utf-8-sig")
    print(f"[cal_metrics] wrote {len(table)} molecules to {path}")


def main():
    parser = argparse.ArgumentParser(
        description="generate initial rdkit test data and cal metrics"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="cal_metrics",
        choices=["gen_data", "cal_metrics"],
    )
    parser.add_argument(
        "--reference-file",
        type=str,
        default="./conformation_generation/qm9/test_data_200.pkl",
        help="Location of the reference set",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./conformation_generation/qm9",
        help="Location of the generated data",
    )
    parser.add_argument("--nthreads", type=int, default=40, help="num of threads")
    parser.add_argument(
        "--predict-file",
        type=str,
        default="./infer_confgen/save_confgen_test.out.pkl",
        help="Location of the prediction file",
    )
    parser.add_argument(
        "--threshold",
        default=0.5,
        type=float,
        help="threshold for cal metrics, qm9: 0.5; drugs: 1.25",
    )
    parser.add_argument(
        "--filter-invalid-mode",
        type=str,
        default="quality",
        choices=["none", "quality"],
        help="Filter invalid reference molecules by geometry quality checks (shape/NaN/Inf/missing conformer).",
    )
    parser.add_argument(
        "--strict-missing-predict",
        action="store_true",
        help="Raise error if reference SMILES are missing in predictions instead of dropping from denominator.",
    )
    parser.add_argument("--per-molecule-csv", help="Write one row per reference SMILES to this CSV.")
    args = parser.parse_args()
    if args.mode == "gen_data":
        # generate test data
        output_dir = args.output_dir
        name = "test"
        data = pd.read_pickle(args.reference_file)
        content_list = (
            pd.DataFrame(data).groupby("smi")["mol"].apply(list).reset_index().values
        )
        print(content_list[0])
        write_lmdb(content_list, output_dir, name, nthreads=args.nthreads)


    elif args.mode == "cal_metrics":
        # cal metrics
        metric_options = dict(
            threshold=args.threshold,
            nthreads=args.nthreads,
            filter_invalid_mode=args.filter_invalid_mode,
            strict_missing_predict=args.strict_missing_predict,
        )
        mpg = cal_metrics(
            args.predict_file,
            args.reference_file,
            return_rows=bool(args.per_molecule_csv),
            **metric_options,
        )
        if args.per_molecule_csv:
            write_molecule_csv(args.per_molecule_csv, mpg, args.threshold)


if __name__ == "__main__":
    main()




"""
# filter-invalid-mode 默认 quality：按几何质量过滤（坐标形状/NaN/Inf/缺失构象），不再按是否有化学键过滤。可选 "none"（不过滤）。
不需要更改dropout 或 pos_recycle
qm9
python conf_gen_cal_metrics.py \
  --mode cal_metrics \
  --predict-file ./infer/qm9/qm9_pos_no_recycle_rcut6_cos_4e-5.out.pkl \
  --reference-file ./conformation_generation/qm9/test_data_200.pkl \
  --threshold 0.5

drugs
python conf_gen_cal_metrics.py \
  --mode cal_metrics \
  --predict-file ./infer/drugs/drugs_pos_recycle_rcut6_4e-5.out.pkl \
  --reference-file ./conformation_generation/drugs/test_data_200.pkl \
  --threshold 1.25
"""
