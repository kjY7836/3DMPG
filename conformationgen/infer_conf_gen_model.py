"""Inference script for ConformerRecycleFineTuner.

This script loads a trained checkpoint from empg/train_conf_gen_model.py,
runs inference on test.lmdb, and exports UniMol-compatible out.pkl records
for unimol/utils/conf_gen_cal_metrics.py.
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lmdb
import numpy as np
import torch
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for path in (MODULE_DIR, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from conf_gen_model import ConformerRecycleFineTuner, RecycleFineTuneConfig
from model_factory import build_conformer_backbone, normalize_train_model
from utils.molecular_utils import ATOM_TYPE_DICT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Infer with ConformerRecycleFineTuner and export out.pkl")
    parser.add_argument("--test-lmdb", type=str, required=True, help="Path to test.lmdb")
    parser.add_argument("--ckpt", type=str, required=True, help="Path to trained checkpoint")
    parser.add_argument("--output-pkl", type=str, required=True, help="Output .out.pkl path")

    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--strict-load", action="store_true")
    parser.add_argument("--expected-dropout", type=float, help="Check the training dropout saved in the checkpoint.")
    parser.add_argument("--max-steps", type=int, default=0, help="For quick debugging only")
    return parser.parse_args()


def choose_device(device_arg: str) -> torch.device:
    if device_arg:
        return torch.device(device_arg)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def extract_state_dict(raw_ckpt: object) -> Dict[str, torch.Tensor]:
    if isinstance(raw_ckpt, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if key in raw_ckpt and isinstance(raw_ckpt[key], dict):
                return raw_ckpt[key]
        if raw_ckpt and all(isinstance(v, torch.Tensor) for v in raw_ckpt.values()):
            return raw_ckpt
    raise ValueError("Unsupported checkpoint format: cannot find model parameters")


def adapt_checkpoint_keys(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    emolgnet_root_keys = {"node_embedding", "edge_embedding", "layers", "output_proj"}
    adapted: Dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        name = key
        if name.startswith("module."):
            name = name[len("module.") :]
        if name.startswith("encoder."):
            name = "backbone.encoder." + name[len("encoder.") :]
        elif name.startswith("backbone."):
            parts = name.split(".")
            if len(parts) > 1 and parts[1] in emolgnet_root_keys:
                name = "backbone.encoder." + name[len("backbone.") :]
        adapted[name] = value
    return adapted


class TestLmdbPyGDataset(torch.utils.data.Dataset):
    """Reader for test.lmdb with fields: atoms, coordinates, smi, target."""

    def __init__(self, lmdb_path: str):
        super().__init__()

        self.lmdb_path = lmdb_path
        self._env = None
        self._txn = None
        self.num_raw_samples = 0
        self.num_invalid_samples = 0
        self.invalid_smis: List[str] = []
        self._keys = self._load_keys()
        self.num_valid_samples = len(self._keys)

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
            cursor = txn.cursor()
            keys: List[bytes] = []

            for key, raw in cursor:
                self.num_raw_samples += 1
                sample = pickle.loads(raw)
                ok, smi = self._is_valid_sample(sample)
                if ok:
                    keys.append(key)
                else:
                    self.num_invalid_samples += 1
                    self.invalid_smis.append(smi)

            return keys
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

    def __len__(self) -> int:
        return len(self._keys)

    @staticmethod
    def _atoms_to_indices(atoms: List[str]) -> torch.Tensor:
        other_idx = ATOM_TYPE_DICT.get("OTHER", 0)
        atom_idx = [ATOM_TYPE_DICT.get(str(a), other_idx) for a in atoms]
        return torch.tensor(atom_idx, dtype=torch.long)

    @staticmethod
    def _select_first_conformer(coords: np.ndarray) -> np.ndarray:
        arr = np.asarray(coords, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] == 0:
                raise ValueError("coordinates has zero conformers")
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Invalid coordinates shape: {arr.shape}")
        return arr

    @staticmethod
    def _ensure_target(target: np.ndarray) -> np.ndarray:
        arr = np.asarray(target, dtype=np.float32)
        if arr.ndim == 3:
            if arr.shape[0] == 0:
                raise ValueError("target has zero conformers")
            arr = arr[0]
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Invalid target shape: {arr.shape}")
        return arr

    @classmethod
    def _is_valid_sample(cls, sample: Dict) -> tuple[bool, str]:
        atoms = sample.get("atoms")
        coords = sample.get("coordinates")
        target = sample.get("target")
        smi = str(sample.get("smi", ""))

        if atoms is None or coords is None or target is None:
            return False, smi

        num_nodes = len(atoms)
        if num_nodes <= 0:
            return False, smi

        try:
            pos = cls._select_first_conformer(coords)
            tgt = cls._ensure_target(target)
        except Exception:
            return False, smi

        if pos.shape[0] != num_nodes or tgt.shape[0] != num_nodes:
            return False, smi
        if (not np.isfinite(pos).all()) or (not np.isfinite(tgt).all()):
            return False, smi

        return True, smi

    def __getitem__(self, index: int) -> Data:
        self._lazy_connect()
        raw = self._txn.get(self._keys[index])
        if raw is None:
            raise IndexError(f"No sample for index {index}")

        sample = pickle.loads(raw)
        atoms = sample.get("atoms")
        smi = sample.get("smi")
        coords = sample.get("coordinates")
        target = sample.get("target")

        if atoms is None or smi is None or coords is None or target is None:
            raise KeyError(f"Missing required fields in sample index={index}, keys={list(sample.keys())}")

        x = self._atoms_to_indices(atoms)
        pos = self._select_first_conformer(coords)
        tgt = self._ensure_target(target)

        if pos.shape[0] != x.shape[0] or tgt.shape[0] != x.shape[0]:
            raise ValueError(
                f"Atom/coord mismatch index={index}: atoms={x.shape[0]}, pos={pos.shape}, tgt={tgt.shape}"
            )
        if not np.isfinite(pos).all() or not np.isfinite(tgt).all():
            raise ValueError(f"NaN/Inf coordinates at index={index}")

        # Keep behavior close to UniMol/EMPG training preprocessing.
        pos = pos - pos.mean(axis=0, keepdims=True)
        tgt = tgt - tgt.mean(axis=0, keepdims=True)

        return Data(
            x=x,
            pos=torch.tensor(pos, dtype=torch.float32),
            tgt_pos=torch.tensor(tgt, dtype=torch.float32),
            y=torch.tensor(tgt, dtype=torch.float32),
            smi=str(smi),
            idx=torch.tensor(index, dtype=torch.long),
        )


def _extract_smi_names(batch_data, bsz: int) -> List[str]:
    smi_val = getattr(batch_data, "smi", None)
    if smi_val is None:
        return [f"sample_{i}" for i in range(bsz)]
    if isinstance(smi_val, (list, tuple)):
        return [str(x) for x in smi_val]
    # Single graph case.
    return [str(smi_val)]


def _num_nodes_per_graph(batch: Optional[torch.Tensor], total_nodes: int) -> List[int]:
    if batch is None:
        return [int(total_nodes)]
    if batch.numel() == 0:
        return []
    num_graphs = int(batch.max().item()) + 1
    counts = torch.bincount(batch, minlength=num_graphs)
    return [int(v.item()) for v in counts]


def _pad_coords(coords: torch.Tensor, num_nodes: List[int]) -> torch.Tensor:
    if len(num_nodes) == 0:
        return coords.new_zeros((0, 0, 3))
    max_nodes = max(num_nodes)
    padded = coords.new_zeros((len(num_nodes), max_nodes, 3))
    offset = 0
    for i, n in enumerate(num_nodes):
        if n > 0:
            padded[i, :n] = coords[offset : offset + n]
        offset += n
    return padded


def _split_by_batch(values: torch.Tensor, batch: Optional[torch.Tensor]) -> List[torch.Tensor]:
    if batch is None:
        return [values]
    if batch.numel() == 0:
        return []
    num_graphs = int(batch.max().item()) + 1
    return [values[batch == gid] for gid in range(num_graphs)]


def _pad_square(dense_list: List[torch.Tensor]) -> torch.Tensor:
    if len(dense_list) == 0:
        return torch.zeros((0, 0, 0), dtype=torch.float32)
    device = dense_list[0].device
    dtype = dense_list[0].dtype
    max_nodes = max(int(x.size(0)) for x in dense_list)
    padded = torch.zeros((len(dense_list), max_nodes, max_nodes), device=device, dtype=dtype)
    for i, mat in enumerate(dense_list):
        n = int(mat.size(0))
        if n > 0:
            padded[i, :n, :n] = mat
    return padded


def _build_unimol_logging_output_fallback(
    outputs: Dict,
    tgt_coords: torch.Tensor,
    batch: Optional[torch.Tensor],
    smi_name: List[str],
    losses: Dict[str, torch.Tensor],
) -> Dict:
    coord_predict = outputs.get("coord_predict", outputs.get("final_pos"))
    if coord_predict is None:
        raise KeyError("outputs must include 'coord_predict' or 'final_pos'")

    if not isinstance(coord_predict, torch.Tensor):
        raise TypeError("coord_predict/final_pos in outputs must be a torch.Tensor")

    num_nodes = _num_nodes_per_graph(batch, coord_predict.size(0))
    coord_predict_pad = _pad_coords(coord_predict, num_nodes)
    coord_target_pad = _pad_coords(tgt_coords, num_nodes)

    dense_list = []
    for coords in _split_by_batch(coord_predict, batch):
        if coords.size(0) == 0:
            dense_list.append(coords.new_zeros((0, 0)))
        else:
            dense_list.append(torch.cdist(coords, coords, p=2))
    distance_predict = _pad_square(dense_list)

    distance_loss = losses.get("distance_loss", losses.get("dist_loss"))
    if distance_loss is None:
        distance_loss = coord_predict.new_zeros(())

    return {
        "loss": losses["loss"].detach().cpu(),
        "distance_loss": distance_loss.detach().cpu(),
        "coord_loss": losses["coord_loss"].detach().cpu(),
        "bsz": len(num_nodes),
        "sample_size": 1,
        "coord_predict": coord_predict_pad.detach().cpu(),
        "coord_target": coord_target_pad.detach().cpu(),
        "distance_predict": distance_predict.detach().cpu(),
        "smi_name": list(smi_name),
    }


def _build_recycle_cfg_from_ckpt_args(ckpt_args: Dict) -> RecycleFineTuneConfig:
    cfg_fields = set(getattr(RecycleFineTuneConfig, "__dataclass_fields__", {}).keys())
    requested_distance_mode = str(ckpt_args.get("distance_loss_mode", "upper"))
    if "distance_loss_mode" not in cfg_fields and requested_distance_mode != "upper":
        print(
            "[Warn] 当前导入的 RecycleFineTuneConfig 不支持 distance_loss_mode，"
            f"infer 将回退到 upper（checkpoint 请求={requested_distance_mode}）。"
        )
        requested_distance_mode = "upper"

    cfg_kwargs = {
        "num_recycles": int(ckpt_args.get("num_recycles", 4)),
        "pos_recycle": bool(ckpt_args.get("pos_recycle", False)),
        "pos_update_scale": float(ckpt_args.get("pos_update_scale", 1.0)),
        "detach_between_recycles": bool(ckpt_args.get("detach_between_recycles", False)),
        "recenter_each_round": bool(ckpt_args.get("recenter_each_round", False)),
        "lambda_coord": float(ckpt_args.get("coord_loss_weight", 1.0)),
        "lambda_dist": float(ckpt_args.get("dist_loss_weight", 1.0)),
        "coord_loss_type": str(ckpt_args.get("coord_loss_type", "l1")),
        "dist_loss_type": str(ckpt_args.get("dist_loss_type", "l1")),
        "deep_supervision": bool(ckpt_args.get("deep_supervision", False)),
        "deep_supervision_weight": float(ckpt_args.get("deep_supervision_weight", 0.0)),
        "max_grad_norm": float(ckpt_args.get("max_grad_norm", 1.0)),
        "distance_loss_mode": requested_distance_mode,
    }

    unknown = [k for k in cfg_kwargs if k not in cfg_fields]
    if unknown:
        print(f"[Warn] Config fields not supported by current RecycleFineTuneConfig: {unknown}")

    filtered_kwargs = {k: v for k, v in cfg_kwargs.items() if k in cfg_fields}
    return RecycleFineTuneConfig(**filtered_kwargs)


def build_model_from_checkpoint(
    ckpt_path: str, device: torch.device, strict_load: bool, expected_dropout: float | None = None
) -> Tuple[ConformerRecycleFineTuner, Dict]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    ckpt_args = raw.get("args", {}) if isinstance(raw, dict) else {}
    saved_dropout = ckpt_args.get("dropout")
    if expected_dropout is not None and (saved_dropout is None or float(saved_dropout) != expected_dropout):
        raise ValueError(f"{ckpt_path}: training dropout is {saved_dropout!r}, expected {expected_dropout}.")

    train_model = normalize_train_model(ckpt_args.get("train_model", "unified"))
    hidden_dim = int(ckpt_args.get("hidden_dim", 512))
    num_layers = int(ckpt_args.get("num_layers", 6))
    heads = int(ckpt_args.get("heads", 8))
    r_cut = float(ckpt_args.get("r_cut", 6.0))
    max_num_neighbors = int(ckpt_args.get("max_num_neighbors", 32))
    rbf_kernels = int(ckpt_args.get("rbf_kernels", 96))
    rbf_start = float(ckpt_args.get("rbf_start", 0.0))
    rbf_std_width = float(ckpt_args.get("rbf_std_width", 1.5))
    dropout = float(ckpt_args.get("dropout", 0.0))
    use_gradient_checkpointing = bool(ckpt_args.get("use_gradient_checkpointing", False))

    backbone = build_conformer_backbone(
        train_model,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        r_cut=r_cut,
        max_num_neighbors=max_num_neighbors,
        dropout=dropout,
        use_gradient_checkpointing=use_gradient_checkpointing,
        rbf_kernels=rbf_kernels,
        rbf_start=rbf_start,
        rbf_std_width=rbf_std_width,
    )

    cfg = _build_recycle_cfg_from_ckpt_args(ckpt_args)

    model = ConformerRecycleFineTuner(backbone=backbone, cfg=cfg).to(device)

    state_dict = adapt_checkpoint_keys(extract_state_dict(raw))
    load_result = model.load_state_dict(state_dict, strict=strict_load)

    if not strict_load:
        if len(load_result.missing_keys) > 0:
            print(f"[Warn] Missing keys: {len(load_result.missing_keys)} (first 10: {load_result.missing_keys[:10]})")
        if len(load_result.unexpected_keys) > 0:
            print(
                f"[Warn] Unexpected keys: {len(load_result.unexpected_keys)} "
                f"(first 10: {load_result.unexpected_keys[:10]})"
            )

    return model, ckpt_args


def run_inference(args: argparse.Namespace) -> None:
    device = choose_device(args.device)
    model, ckpt_args = build_model_from_checkpoint(
        args.ckpt, device, strict_load=args.strict_load, expected_dropout=getattr(args, "expected_dropout", None)
    )
    model.eval()

    dataset = TestLmdbPyGDataset(args.test_lmdb)
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=False,
    )

    print(
        "[infer] dataset stats: "
        f"raw={dataset.num_raw_samples}, valid={dataset.num_valid_samples}, invalid_dropped={dataset.num_invalid_samples}"
    )

    log_outputs: List[Dict] = []
    with torch.no_grad():
        for step, batch_data in enumerate(loader, start=1):
            batch_data = batch_data.to(device)

            x = batch_data.x
            batch = getattr(batch_data, "batch", None)
            pos_init = ConformerRecycleFineTuner._extract_batch_value(batch_data, "pos_init", "pos")
            tgt_coords = ConformerRecycleFineTuner._extract_batch_value(batch_data, "tgt_coords", "tgt_pos")
            if tgt_coords is None:
                tgt_coords = ConformerRecycleFineTuner._extract_batch_value(batch_data, "y")
            if pos_init is None or tgt_coords is None:
                raise ValueError("Each test sample must include pos/pos_init and tgt_pos/tgt_coords/y")

            outputs = model(
                x=x,
                pos_init=pos_init,
                batch=batch,
                tgt_coords=tgt_coords,
            )
            losses = model.compute_losses(outputs, tgt_coords=tgt_coords, batch=batch)

            bsz = int(batch_data.num_graphs)
            smi_name = _extract_smi_names(batch_data, bsz)
            if hasattr(model, "build_unimol_logging_output"):
                try:
                    log_output = model.build_unimol_logging_output(
                        outputs=outputs,
                        tgt_coords=tgt_coords,
                        batch=batch,
                        smi_name=smi_name,
                        losses=losses,
                    )
                except Exception as exc:
                    print(f"[Warn] model.build_unimol_logging_output failed, fallback is used: {exc}")
                    log_output = _build_unimol_logging_output_fallback(
                        outputs=outputs,
                        tgt_coords=tgt_coords,
                        batch=batch,
                        smi_name=smi_name,
                        losses=losses,
                    )
            else:
                log_output = _build_unimol_logging_output_fallback(
                    outputs=outputs,
                    tgt_coords=tgt_coords,
                    batch=batch,
                    smi_name=smi_name,
                    losses=losses,
                )
            log_outputs.append(log_output)

            if step % 20 == 0:
                print(f"[infer] step={step}, batches_saved={len(log_outputs)}")

            if args.max_steps > 0 and step >= args.max_steps:
                break

    output_path = Path(args.output_pkl)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "wb") as f:
        pickle.dump(log_outputs, f)

    meta = {
        "test_lmdb": args.test_lmdb,
        "checkpoint": args.ckpt,
        "checkpoint_training_dropout": ckpt_args.get("dropout"),
        "train_model": getattr(model.backbone, "train_model", None) or getattr(model, "train_model", None),
        "r_cut": float(getattr(model.backbone, "r_cut", 6.0)),
        "max_num_neighbors": int(getattr(model.backbone, "max_num_neighbors", 32)),
        "raw_samples": dataset.num_raw_samples,
        "valid_samples": dataset.num_valid_samples,
        "invalid_dropped_samples": dataset.num_invalid_samples,
        "invalid_dropped_unique_smis": sorted(set(dataset.invalid_smis)),
    }
    meta_path = Path(str(output_path) + ".meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print("=" * 72)
    print("Inference done")
    print(f"device={device}")
    print(f"r_cut={meta['r_cut']}, max_num_neighbors={meta['max_num_neighbors']}")
    print(f"test_lmdb={args.test_lmdb}")
    print(f"checkpoint={args.ckpt}")
    print(f"saved_batches={len(log_outputs)}")
    print(f"output_pkl={output_path}")
    print(f"meta_json={meta_path}")
    print("=" * 72)


def main() -> None:
    args = parse_args()
    if not os.path.exists(args.test_lmdb):
        raise FileNotFoundError(f"test lmdb not found: {args.test_lmdb}")
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"checkpoint not found: {args.ckpt}")

    run_inference(args)


if __name__ == "__main__":
    main()



"""
# 若开启了pos_recycle,ctrl+h搜索开关并打开
qm9
python infer_conf_gen_model.py \
    --test-lmdb ./conformation_generation/qm9/test.lmdb \
    --ckpt ./qm9_pos_no_recycle_rcut6_cos_4e-5/best.pt \
    --output-pkl ./infer/qm9/qm9_pos_no_recycle_rcut6_cos_4e-5.out.pkl \
    --batch-size 128

drugs
python infer_conf_gen_model.py \
    --test-lmdb ./conformation_generation/drugs/test.lmdb \
    --ckpt ./drugs_pos_recycle_rcut6_4e-5/best.pt \
    --output-pkl ./infer/drugs/drugs_pos_recycle_rcut6_4e-5.out.pkl \
    --batch-size 128
"""
