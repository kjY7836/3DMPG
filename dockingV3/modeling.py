from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import radius_graph
from torch_scatter import scatter_softmax, scatter_sum

from models.molgnet3d import EMolGNet

try:
    from .geometry import (
        apply_rt,
        batch_size_from_batch,
        center_by_graph,
        compose_local_to_world,
        unweighted_kabsch,
    )
except ImportError:  # Allow running as a script from pointcloud/.
    from dockingV3.geometry import (
        apply_rt,
        batch_size_from_batch,
        center_by_graph,
        compose_local_to_world,
        unweighted_kabsch,
    )


RESIDUE_TYPES = [
    "ALA",
    "ARG",
    "ASN",
    "ASP",
    "CYS",
    "GLN",
    "GLU",
    "GLY",
    "HIS",
    "ILE",
    "LEU",
    "LYS",
    "MET",
    "PHE",
    "PRO",
    "SER",
    "THR",
    "TRP",
    "TYR",
    "VAL",
    "SEC",
    "PYL",
    "UNK",
    "MASK",
]
RESIDUE_TYPE_TO_INDEX = {r: i for i, r in enumerate(RESIDUE_TYPES)}
NUM_RESIDUE_TYPES = len(RESIDUE_TYPES)


ATOM_TYPES = [
    "H",
    "C",
    "N",
    "O",
    "F",
    "P",
    "S",
    "Cl",
    "Br",
    "I",
    "B",
    "Si",
    "Se",
    "As",
    "Li",
    "Na",
    "K",
    "Mg",
    "Ca",
    "Zn",
    "Fe",
    "Cu",
    "Mn",
    "Co",
    "Ni",
    "OTHER",
    "virtual_intra_node",
    "virtual_inter_node",
    "MASK",
]
NUM_ATOM_TYPES = len(ATOM_TYPES)


DEFAULT_INIT_WEIGHTS = Path(__file__).resolve().parents[1] / "unified_encoder_init.pt"


@dataclass
class RTInitializerConfig:
    hidden_dim: int = 512
    num_layers: int = 6
    heads: int = 8
    r_cut_lig: float = 6.0
    r_cut_pocket: float = 30.0
    max_lig_neighbors: int = 32
    max_pocket_neighbors: int = 10
    rbf_kernels: int = 96
    dropout: float = 0.1
    keypoint_slots: int = 8
    cross_heads: int = 8
    cross_dropout: float = 0.1
    zero_gate_init: float = 1.0e-4
    update_coords: bool = True
    use_gradient_checkpointing: bool = False
    num_atom_types: int = NUM_ATOM_TYPES
    num_residue_types: int = NUM_RESIDUE_TYPES


def _load_compatible(module: nn.Module, state: Dict[str, Tensor], strict_shape: bool = False) -> Dict[str, Any]:
    own = module.state_dict()
    compatible: Dict[str, Tensor] = {}
    skipped = []
    for k, v in state.items():
        if k not in own:
            skipped.append(k)
            continue
        if own[k].shape != v.shape:
            skipped.append(k)
            continue
        compatible[k] = v
    missing, unexpected = module.load_state_dict(compatible, strict=False)
    if strict_shape and skipped:
        raise RuntimeError(f"skipped incompatible keys: {skipped[:20]}")
    return {
        "loaded": sorted(compatible.keys()),
        "missing": missing,
        "unexpected": unexpected,
        "skipped": skipped,
    }


def _extract_encoder_state_dict(ckpt_path: str | Path) -> Dict[str, Tensor]:
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(raw.get(key), dict):
                raw = raw[key]
                break
    if not isinstance(raw, dict):
        raise ValueError(f"checkpoint does not contain a state dict: {ckpt_path}")

    out: Dict[str, Tensor] = {}
    for key, value in raw.items():
        if not isinstance(value, Tensor):
            continue
        name = str(key)
        if name.startswith("encoder."):
            out[name[len("encoder.") :]] = value
        elif name.startswith("module.encoder."):
            out[name[len("module.encoder.") :]] = value
    if not out:
        raise ValueError(f"No encoder.* parameters found in checkpoint: {ckpt_path}")
    return out


def _load_encoder_init_state(ckpt_path: str | Path) -> Dict[str, Tensor]:
    """Load encoder init weights from unified checkpoints or direct encoder dumps."""
    try:
        return _extract_encoder_state_dict(ckpt_path)
    except Exception:
        raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if isinstance(raw, dict):
            for key in ("encoder", "model_state_dict", "state_dict", "model"):
                if key in raw and isinstance(raw[key], dict):
                    raw = raw[key]
                    break
        if not isinstance(raw, dict):
            raise
        out: Dict[str, Tensor] = {}
        for k, v in raw.items():
            if not isinstance(v, Tensor):
                continue
            kk = str(k)
            if kk.startswith("module.encoder."):
                kk = kk[len("module.encoder.") :]
            elif kk.startswith("encoder."):
                kk = kk[len("encoder.") :]
            elif kk.startswith("module."):
                kk = kk[len("module.") :]
            out[kk] = v
        if not out:
            raise ValueError(f"no tensor state found in {ckpt_path}")
        return out


class ZeroGatedFeatureCrossAttention(nn.Module):
    """Dense per-complex cross-attention that updates features only.

    This intentionally does not use ligand-pocket coordinate vectors as pair
    features, preserving the arbitrary initial relative placement assumption.
    """

    def __init__(self, dim: int, heads: int = 8, dropout: float = 0.1, gate_init: float = 1.0e-4) -> None:
        super().__init__()
        self.lig_to_pocket = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.pocket_to_lig = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_l1 = nn.LayerNorm(dim)
        self.norm_p1 = nn.LayerNorm(dim)
        self.norm_l2 = nn.LayerNorm(dim)
        self.norm_p2 = nn.LayerNorm(dim)
        self.ff_l = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.ff_p = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.gate_l = nn.Parameter(torch.tensor(float(gate_init)))
        self.gate_p = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, h_l: Tensor, b_l: Tensor, h_p: Tensor, b_p: Tensor, bsz: int) -> Tuple[Tensor, Tensor]:
        out_l = h_l
        out_p = h_p
        next_l = h_l.clone()
        next_p = h_p.clone()
        gl = self.gate_l.to(dtype=h_l.dtype)
        gp = self.gate_p.to(dtype=h_p.dtype)
        for b in range(int(bsz)):
            ml = b_l == b
            mp = b_p == b
            if not bool(ml.any()) or not bool(mp.any()):
                continue
            ql = out_l[ml].unsqueeze(0)
            qp = out_p[mp].unsqueeze(0)
            upd_l, _ = self.lig_to_pocket(ql, qp, qp, need_weights=False)
            upd_p, _ = self.pocket_to_lig(qp, ql, ql, need_weights=False)
            hl = self.norm_l1(ql + gl * upd_l)
            hp = self.norm_p1(qp + gp * upd_p)
            next_l[ml] = self.norm_l2(hl + gl * self.ff_l(hl)).squeeze(0).to(dtype=h_l.dtype)
            next_p[mp] = self.norm_p2(hp + gp * self.ff_p(hp)).squeeze(0).to(dtype=h_p.dtype)
        return next_l, next_p


class InterleavedEncoder(nn.Module):
    """Six blocks of intra EMolGNet layer followed by zero-gated cross-attention."""

    def __init__(self, cfg: RTInitializerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.lig_encoder = EMolGNet(
            num_node_types=cfg.num_atom_types,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            rbf_kernels=cfg.rbf_kernels,
            rbf_start=0.0,
            rbf_stop=cfg.r_cut_lig,
            update_coords=cfg.update_coords,
            output_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        )
        self.pocket_encoder = EMolGNet(
            num_node_types=cfg.num_residue_types,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            rbf_kernels=cfg.rbf_kernels,
            rbf_start=0.0,
            rbf_stop=cfg.r_cut_pocket,
            update_coords=cfg.update_coords,
            output_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        )
        self.cross_layers = nn.ModuleList(
            [
                ZeroGatedFeatureCrossAttention(
                    cfg.hidden_dim,
                    heads=cfg.cross_heads,
                    dropout=cfg.cross_dropout,
                    gate_init=cfg.zero_gate_init,
                )
                for _ in range(cfg.num_layers)
            ]
        )

    def load_unified_init(self, ckpt_path: str | Path = DEFAULT_INIT_WEIGHTS) -> Dict[str, Any]:
        state = _load_encoder_init_state(ckpt_path)
        lig_info = _load_compatible(self.lig_encoder, state, strict_shape=False)
        pocket_info = _load_compatible(self.pocket_encoder, state, strict_shape=False)
        return {"ligand": lig_info, "pocket": pocket_info, "path": str(ckpt_path)}

    def _edge_index(self, pos: Tensor, batch: Tensor, r_cut: float, max_neighbors: int) -> Tensor:
        return radius_graph(
            pos,
            r=float(r_cut),
            batch=batch,
            max_num_neighbors=int(max_neighbors),
            loop=False,
        )

    def forward(self, lig_x: Tensor, lig_pos: Tensor, lig_batch: Tensor, pocket_x: Tensor, pocket_pos: Tensor, pocket_batch: Tensor) -> Dict[str, Tensor]:
        e_l = self._edge_index(lig_pos, lig_batch, self.cfg.r_cut_lig, self.cfg.max_lig_neighbors)
        e_p = self._edge_index(
            pocket_pos,
            pocket_batch,
            self.cfg.r_cut_pocket,
            self.cfg.max_pocket_neighbors,
        )
        h_l = self.lig_encoder.node_embedding(lig_x)
        h_p = self.pocket_encoder.node_embedding(pocket_x)
        eij_l = None
        eij_p = None
        x_l = lig_pos
        x_p = pocket_pos
        bsz = max(batch_size_from_batch(lig_batch, lig_pos.size(0)), batch_size_from_batch(pocket_batch, pocket_pos.size(0)))
        for i in range(self.cfg.num_layers):
            h_l, x_l, eij_l = self.lig_encoder.layers[i](h_l, x_l, e_l, None, eij_l, node_types=lig_x)
            h_p, x_p, eij_p = self.pocket_encoder.layers[i](h_p, x_p, e_p, None, eij_p, node_types=pocket_x)
            h_l, h_p = self.cross_layers[i](h_l, lig_batch, h_p, pocket_batch, bsz)
        h_l = self.lig_encoder.output_proj(h_l)
        h_p = self.pocket_encoder.output_proj(h_p)
        return {"h_l": h_l, "h_p": h_p, "pos_l": x_l, "pos_p": x_p}


class KeypointHead(nn.Module):
    def __init__(self, hidden_dim: int, slots: int) -> None:
        super().__init__()
        self.slots = int(slots)
        self.lig_score = nn.Linear(hidden_dim, self.slots)
        self.pocket_score = nn.Linear(hidden_dim, self.slots)

    def _pool_keypoints(self, score: Tensor, pos: Tensor, batch: Tensor, bsz: int) -> Tensor:
        pts = []
        for m in range(self.slots):
            logits = torch.nan_to_num(score[:, m].float(), nan=0.0, posinf=30.0, neginf=-30.0)
            logits = torch.clamp(logits, min=-30.0, max=30.0)
            alpha = scatter_softmax(logits, batch, dim=0).to(dtype=pos.dtype)
            pts.append(scatter_sum(pos * alpha.unsqueeze(-1), batch, dim=0, dim_size=bsz))
        return torch.stack(pts, dim=1)

    def forward(self, h_l: Tensor, pos_l: Tensor, b_l: Tensor, h_p: Tensor, pos_p: Tensor, b_p: Tensor, bsz: int) -> Tuple[Tensor, Tensor]:
        yl = self._pool_keypoints(self.lig_score(h_l), pos_l, b_l, bsz)
        yp = self._pool_keypoints(self.pocket_score(h_p), pos_p, b_p, bsz)
        return yl, yp


class RTInitializerModel(nn.Module):
    """Downstream RT proposal model for one ligand conformer and one pocket."""

    def __init__(self, config: Optional[RTInitializerConfig] = None, *, init_weights: str | Path | None = DEFAULT_INIT_WEIGHTS) -> None:
        super().__init__()
        self.config = config or RTInitializerConfig()
        self.encoder = InterleavedEncoder(self.config)
        self.keypoints = KeypointHead(self.config.hidden_dim, self.config.keypoint_slots)
        self._init_info: Optional[Dict[str, Any]] = None
        if init_weights is not None and Path(init_weights).exists():
            self._init_info = self.encoder.load_unified_init(init_weights)

    @property
    def init_info(self) -> Optional[Dict[str, Any]]:
        return self._init_info

    def forward(self, lig: Batch, pocket: Batch) -> Dict[str, Tensor]:
        b_l = lig.batch if getattr(lig, "batch", None) is not None else torch.zeros(lig.pos.size(0), dtype=torch.long, device=lig.pos.device)
        b_p = pocket.batch if getattr(pocket, "batch", None) is not None else torch.zeros(pocket.pos.size(0), dtype=torch.long, device=pocket.pos.device)
        bsz = max(batch_size_from_batch(b_l, lig.pos.size(0)), batch_size_from_batch(b_p, pocket.pos.size(0)))

        lig_pos_local, lig_center = center_by_graph(lig.pos, b_l, bsz)
        pocket_pos_local, pocket_center = center_by_graph(pocket.pos, b_p, bsz)
        enc = self.encoder(lig.x.long(), lig_pos_local, b_l, pocket.x.long(), pocket_pos_local, b_p)
        y_l, y_p = self.keypoints(enc["h_l"], enc["pos_l"], b_l, enc["h_p"], enc["pos_p"], b_p, bsz)
        r_local, t_local = unweighted_kabsch(y_l, y_p)
        r_world, t_world = compose_local_to_world(r_local, t_local, lig_center, pocket_center)
        pred_pos = apply_rt(lig.pos, b_l, r_world, t_world)
        return {
            "R": r_world,
            "t": t_world,
            "R_local": r_local,
            "t_local": t_local,
            "pred_pos": pred_pos,
            "lig_keypoints": y_l,
            "pocket_keypoints": y_p,
            "lig_center": lig_center,
            "pocket_center": pocket_center,
            "h_l": enc["h_l"],
            "h_p": enc["h_p"],
        }
