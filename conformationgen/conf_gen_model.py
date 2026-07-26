"""Conformer generation fine-tuning framework with switchable recycle strategy.

This module is designed for `dataset_train.py` outputs and `UnifiedPretrainingModel` backbone.
It implements:
- configurable recycle forward policy
- optional position recycle stabilization
- coordinate and distance losses
- optional deep supervision
- a ready-to-use training step with gradient clipping
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import inspect
import sys
from typing import Dict, List, Optional, Tuple

MODULE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODULE_DIR.parent
for path in (MODULE_DIR, PROJECT_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from dataset_train import build_molgnet3d_train_dataset

from models.unified_model import UnifiedPretrainingModel


@dataclass
class RecycleFineTuneConfig:
    num_recycles: int = 4
    pos_recycle: bool = True
    pos_update_scale: float = 0.5
    detach_between_recycles: bool = False
    recenter_each_round: bool = True

    lambda_coord: float = 1.0
    lambda_dist: float = 1.0
    coord_loss_type: str = "huber"  # {"huber", "l1", "mse"}
    dist_loss_type: str = "huber"   # {"huber", "l1", "mse"}
    huber_delta: float = 0.1

    deep_supervision: bool = False
    deep_supervision_weight: float = 0.3

    max_grad_norm: float = 1.0

    # Keep default behavior stable for current EMPG training while exposing
    # UniMol-compatible logging/serialization for evaluation tooling.
    distance_loss_mode: str = "upper"  # {"upper", "full"}


class ConformerRecycleFineTuner(nn.Module):
    """Fine-tuning wrapper around UnifiedPretrainingModel for conformer generation.

    Inputs expected in forward:
    - x: node type ids [N]
    - pos_init: initial coordinates [N, 3]
    - tgt_coords: optional target coordinates [N, 3], used for online labels
    - batch: optional graph ids for PyG mini-batches [N]
    """

    def __init__(self, backbone: UnifiedPretrainingModel, cfg: Optional[RecycleFineTuneConfig] = None):
        super().__init__()
        self.backbone = backbone
        self.cfg = cfg or RecycleFineTuneConfig()

        if self.cfg.num_recycles < 1:
            raise ValueError("num_recycles must be >= 1")
        if self.cfg.pos_update_scale <= 0:
            raise ValueError("pos_update_scale must be > 0")
        if self.cfg.coord_loss_type not in {"huber", "l1", "mse"}:
            raise ValueError("coord_loss_type must be 'huber', 'l1', or 'mse'")
        if self.cfg.dist_loss_type not in {"huber", "l1", "mse"}:
            raise ValueError("dist_loss_type must be 'huber', 'l1', or 'mse'")
        if self.cfg.distance_loss_mode not in {"upper", "full"}:
            raise ValueError("distance_loss_mode must be 'upper' or 'full'")

        if not hasattr(self.backbone, "encoder"):
            raise TypeError("backbone must provide an encoder attribute")
        hidden_dim = self.backbone.encoder.node_embedding.embedding_dim
        out_dim = self.backbone.encoder.output_proj.out_features
        self.h_recycle_proj = nn.Linear(out_dim, hidden_dim) if out_dim != hidden_dim else None
        self._encode_accepts_h_init = self._method_accepts_arg(getattr(self.backbone, "_encode", None), "h_init")
        self._encode_backbone_accepts_h_init = self._method_accepts_arg(
            getattr(self.backbone, "encode_backbone", None),
            "h_init",
        )

    @staticmethod
    def _method_accepts_arg(method, arg_name: str) -> bool:
        if method is None:
            return False
        try:
            return arg_name in inspect.signature(method).parameters
        except (TypeError, ValueError):
            return False

    @staticmethod
    def _extract_batch_value(data, primary: str, fallback: Optional[str] = None):
        if hasattr(data, primary):
            return getattr(data, primary)
        if fallback is not None and hasattr(data, fallback):
            return getattr(data, fallback)
        return None

    @staticmethod
    def _recenter_positions(pos: Tensor, batch: Optional[Tensor]) -> Tensor:
        if batch is None:
            return pos - pos.mean(dim=0, keepdim=True)

        if batch.numel() == 0:
            return pos

        num_graphs = int(batch.max().item()) + 1
        sums = torch.zeros(num_graphs, 3, device=pos.device, dtype=pos.dtype)
        counts = torch.zeros(num_graphs, 1, device=pos.device, dtype=pos.dtype)

        sums.index_add_(0, batch, pos)
        counts.index_add_(0, batch, torch.ones((batch.size(0), 1), device=pos.device, dtype=pos.dtype))

        means = sums / counts.clamp_min(1.0)
        return pos - means[batch]

    @staticmethod
    def _pairwise_upper_dist(pos: Tensor, batch: Optional[Tensor]) -> Tensor:
        def upper_tri_dist(x: Tensor) -> Tensor:
            n = x.size(0)
            if n < 2:
                return x.new_zeros((0,))
            d = torch.cdist(x, x, p=2)
            idx = torch.triu_indices(n, n, offset=1, device=x.device)
            return d[idx[0], idx[1]]

        if batch is None:
            return upper_tri_dist(pos)

        vals: List[Tensor] = []
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        for gid in range(num_graphs):
            graph_pos = pos[batch == gid]
            vals.append(upper_tri_dist(graph_pos))

        if not vals:
            return pos.new_zeros((0,))
        return torch.cat(vals, dim=0)

    @staticmethod
    def _pairwise_full_dist(pos: Tensor, batch: Optional[Tensor]) -> Tensor:
        def full_dist(x: Tensor) -> Tensor:
            if x.size(0) < 2:
                return x.new_zeros((0,))
            d = torch.cdist(x, x, p=2)
            return d.reshape(-1)

        if batch is None:
            return full_dist(pos)

        vals: List[Tensor] = []
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        for gid in range(num_graphs):
            vals.append(full_dist(pos[batch == gid]))
        if not vals:
            return pos.new_zeros((0,))
        return torch.cat(vals, dim=0)

    @staticmethod
    def _num_nodes_per_graph(batch: Optional[Tensor], total_nodes: int) -> List[int]:
        if batch is None:
            return [int(total_nodes)]
        if batch.numel() == 0:
            return []
        num_graphs = int(batch.max().item()) + 1
        counts = torch.bincount(batch, minlength=num_graphs)
        return [int(v.item()) for v in counts]

    @staticmethod
    def _pad_coords(coords: Tensor, num_nodes: List[int]) -> Tensor:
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

    @staticmethod
    def _pad_square(dense_list: List[Tensor]) -> Tensor:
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

    @staticmethod
    def _split_by_batch(values: Tensor, batch: Optional[Tensor]) -> List[Tensor]:
        if batch is None:
            return [values]
        if batch.numel() == 0:
            return []
        num_graphs = int(batch.max().item()) + 1
        return [values[batch == gid] for gid in range(num_graphs)]

    def _distance_vector_for_loss(self, pos: Tensor, batch: Optional[Tensor]) -> Tensor:
        if self.cfg.distance_loss_mode == "full":
            return self._pairwise_full_dist(pos, batch)
        return self._pairwise_upper_dist(pos, batch)

    def _distance_dense_list(self, pos: Tensor, batch: Optional[Tensor]) -> List[Tensor]:
        coords_per_graph = self._split_by_batch(pos, batch)
        mats: List[Tensor] = []
        for coords in coords_per_graph:
            if coords.size(0) == 0:
                mats.append(coords.new_zeros((0, 0)))
            else:
                mats.append(torch.cdist(coords, coords, p=2))
        return mats

    @staticmethod
    def _kabsch_align_single(pred: Tensor, target: Tensor) -> Tensor:
        """Align pred to target with rigid transform (Kabsch)."""
        if pred.size(0) < 2:
            return pred - pred.mean(dim=0, keepdim=True) + target.mean(dim=0, keepdim=True)

        pred_center = pred - pred.mean(dim=0, keepdim=True)
        tgt_center = target - target.mean(dim=0, keepdim=True)

        cov = pred_center.transpose(0, 1) @ tgt_center
        u, _, vh = torch.linalg.svd(cov, full_matrices=False)

        corr = torch.eye(3, device=pred.device, dtype=pred.dtype)
        det_sign = torch.sign(torch.det(vh.transpose(0, 1) @ u.transpose(0, 1)))
        corr[-1, -1] = det_sign

        rot = vh.transpose(0, 1) @ corr @ u.transpose(0, 1)
        aligned = pred_center @ rot + target.mean(dim=0, keepdim=True)
        return aligned

    def _kabsch_align_batch(self, pred: Tensor, target: Tensor, batch: Optional[Tensor]) -> Tensor:
        if batch is None:
            return self._kabsch_align_single(pred, target)

        aligned = torch.empty_like(pred)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 0
        for gid in range(num_graphs):
            mask = batch == gid
            aligned[mask] = self._kabsch_align_single(pred[mask], target[mask])
        return aligned

    def _robust_loss(self, pred: Tensor, target: Tensor, loss_type: str) -> Tensor:
        if pred.numel() == 0:
            return pred.new_zeros(())
        if loss_type == "l1":
            return F.l1_loss(pred, target)
        if loss_type == "mse":
            return F.mse_loss(pred, target)
        return F.huber_loss(pred, target, delta=self.cfg.huber_delta)

    def _encode_backbone(
        self,
        x: Tensor,
        pos: Tensor,
        batch: Optional[Tensor],
        h_init: Optional[Tensor],
    ) -> Tuple[Tensor, Tensor]:
        if hasattr(self.backbone, "encode_backbone"):
            if self._encode_backbone_accepts_h_init:
                return self.backbone.encode_backbone(x=x, pos=pos, batch=batch, h_init=h_init)
            return self.backbone.encode_backbone(x=x, pos=pos, batch=batch)
        if hasattr(self.backbone, "_encode"):
            if self._encode_accepts_h_init:
                return self.backbone._encode(x=x, pos=pos, batch=batch, h_init=h_init)
            return self.backbone._encode(x=x, pos=pos, batch=batch)
        raise TypeError("Unsupported backbone interface: missing encode_backbone/_encode")

    def forward(
        self,
        x: Tensor,
        pos_init: Tensor,
        batch: Optional[Tensor] = None,
        tgt_coords: Optional[Tensor] = None,
        num_recycles: Optional[int] = None,
    ) -> Dict[str, Tensor | List[Tensor]]:
        cycles = num_recycles or self.cfg.num_recycles

        all_h: List[Tensor] = []
        all_pos: List[Tensor] = []

        h_prev: Optional[Tensor] = None
        pos_prev = pos_init

        for t in range(cycles):
            if t == 0:
                pos_input = pos_init
            else:
                pos_input = pos_prev if self.cfg.pos_recycle else pos_init

            h_out, pos_new = self._encode_backbone(
                x=x,
                pos=pos_input,
                batch=batch,
                h_init=h_prev,
            )

            if self.cfg.pos_recycle:
                pos_out = pos_input + self.cfg.pos_update_scale * (pos_new - pos_input)
                if self.cfg.recenter_each_round:
                    pos_out = self._recenter_positions(pos_out, batch)
            else:
                pos_out = pos_new

            all_h.append(h_out)
            all_pos.append(pos_out)

            if t < cycles - 1:
                h_next = self.h_recycle_proj(h_out) if self.h_recycle_proj is not None else h_out
                next_pos = pos_out if self.cfg.pos_recycle else pos_init

                if self.cfg.detach_between_recycles:
                    h_next = h_next.detach()
                    next_pos = next_pos.detach()

                h_prev = h_next
                pos_prev = next_pos

        final_h = all_h[-1]
        final_pos = all_pos[-1]

        out: Dict[str, Tensor | List[Tensor]] = {
            "final_h": final_h,
            "final_pos": final_pos,
            "all_h": all_h,
            "all_pos": all_pos,
            # UniMol-compatible naming for downstream logging/export.
            "coord_predict": final_pos,
        }

        out["distance_predict"] = self._distance_vector_for_loss(final_pos, batch)
        if tgt_coords is not None:
            out["dist_pred"] = out["distance_predict"]
            out["dist_tgt"] = self._distance_vector_for_loss(tgt_coords, batch)

        return out

    def compute_losses(
        self,
        outputs: Dict[str, Tensor | List[Tensor]],
        tgt_coords: Tensor,
        batch: Optional[Tensor] = None,
    ) -> Dict[str, Tensor]:
        final_pos = outputs["final_pos"]
        assert isinstance(final_pos, torch.Tensor)

        aligned_final = self._kabsch_align_batch(final_pos, tgt_coords, batch)
        coord_loss = self._robust_loss(aligned_final, tgt_coords, self.cfg.coord_loss_type)

        dist_pred = self._distance_vector_for_loss(final_pos, batch)
        dist_tgt = self._distance_vector_for_loss(tgt_coords, batch)
        dist_loss = self._robust_loss(dist_pred, dist_tgt, self.cfg.dist_loss_type)

        total_loss = self.cfg.lambda_coord * coord_loss + self.cfg.lambda_dist * dist_loss

        aux_loss = final_pos.new_zeros(())
        if self.cfg.deep_supervision:
            all_pos = outputs["all_pos"]
            assert isinstance(all_pos, list)

            for step, pos_step in enumerate(all_pos[:-1]):
                aligned_step = self._kabsch_align_batch(pos_step, tgt_coords, batch)
                coord_step = self._robust_loss(aligned_step, tgt_coords, self.cfg.coord_loss_type)

                d_pred_step = self._distance_vector_for_loss(pos_step, batch)
                d_tgt_step = self._distance_vector_for_loss(tgt_coords, batch)
                dist_step = self._robust_loss(d_pred_step, d_tgt_step, self.cfg.dist_loss_type)

                weight = self.cfg.deep_supervision_weight * (step + 1) / max(len(all_pos) - 1, 1)
                aux_loss = aux_loss + weight * (
                    self.cfg.lambda_coord * coord_step + self.cfg.lambda_dist * dist_step
                )

            total_loss = total_loss + aux_loss

        return {
            "loss": total_loss,
            "coord_loss": coord_loss,
            "distance_loss": dist_loss,
            "dist_loss": dist_loss,
            "aux_loss": aux_loss,
        }

    @torch.no_grad()
    def build_unimol_logging_output(
        self,
        outputs: Dict[str, Tensor | List[Tensor]],
        tgt_coords: Tensor,
        batch: Optional[Tensor],
        smi_name: List[str],
        losses: Optional[Dict[str, Tensor]] = None,
    ) -> Dict[str, Tensor | List[str] | int]:
        """Build a UniMol-style per-batch logging dict for out.pkl export."""
        final_pos = outputs["final_pos"]
        assert isinstance(final_pos, torch.Tensor)

        if losses is None:
            losses = self.compute_losses(outputs, tgt_coords=tgt_coords, batch=batch)

        num_nodes = self._num_nodes_per_graph(batch, final_pos.size(0))
        coord_predict = self._pad_coords(final_pos, num_nodes)
        coord_target = self._pad_coords(tgt_coords, num_nodes)

        dist_dense_list = self._distance_dense_list(final_pos, batch)
        distance_predict = self._pad_square(dist_dense_list)

        bsz = len(num_nodes)
        logging_output = {
            "loss": losses["loss"].detach().cpu(),
            "distance_loss": losses["distance_loss"].detach().cpu(),
            "coord_loss": losses["coord_loss"].detach().cpu(),
            "bsz": bsz,
            "sample_size": 1,
            "coord_predict": coord_predict.detach().cpu(),
            "coord_target": coord_target.detach().cpu(),
            "distance_predict": distance_predict.detach().cpu(),
            "smi_name": list(smi_name),
        }
        return logging_output


def train_step(
    model: ConformerRecycleFineTuner,
    batch_data,
    optimizer: torch.optim.Optimizer,
) -> Dict[str, float]:
    """Single optimization step with optional recycle stabilization tricks."""
    model.train()
    optimizer.zero_grad(set_to_none=True)

    x = batch_data.x
    batch = getattr(batch_data, "batch", None)

    pos_init = ConformerRecycleFineTuner._extract_batch_value(batch_data, "pos_init", "pos")
    tgt_coords = ConformerRecycleFineTuner._extract_batch_value(batch_data, "tgt_coords", "tgt_pos")
    if tgt_coords is None:
        tgt_coords = ConformerRecycleFineTuner._extract_batch_value(batch_data, "y")

    if pos_init is None or tgt_coords is None:
        raise ValueError("Batch must provide pos/pos_init and tgt_pos/tgt_coords/y")

    outputs = model(
        x=x,
        pos_init=pos_init,
        batch=batch,
        tgt_coords=tgt_coords,
    )
    losses = model.compute_losses(outputs, tgt_coords=tgt_coords, batch=batch)
    losses["loss"].backward()

    grad_norm_val = None
    if model.cfg.pos_recycle and model.cfg.max_grad_norm is not None and model.cfg.max_grad_norm > 0:
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=model.cfg.max_grad_norm)
        grad_norm_val = float(grad_norm.detach().cpu())

    optimizer.step()

    result = {
        "loss": float(losses["loss"].detach().cpu()),
        "coord_loss": float(losses["coord_loss"].detach().cpu()),
        "dist_loss": float(losses["dist_loss"].detach().cpu()),
        "aux_loss": float(losses["aux_loss"].detach().cpu()),
    }
    if grad_norm_val is not None:
        result["grad_norm"] = grad_norm_val
    return result


def build_default_finetune_model(
    hidden_dim: int = 512,
    num_layers: int = 6,
    heads: int = 8,
    num_recycles: int = 4,
    pos_recycle: bool = True,
    r_cut: float = 5.0,
    max_num_neighbors: int = 32,
) -> ConformerRecycleFineTuner:
    """Factory function for a conformer fine-tuning model."""
    backbone = UnifiedPretrainingModel(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        r_cut=r_cut,
        max_num_neighbors=max_num_neighbors,
        dropout=0.0,
    )
    cfg = RecycleFineTuneConfig(
        num_recycles=num_recycles,
        pos_recycle=pos_recycle,
        pos_update_scale=0.5 if pos_recycle else 1.0,
        detach_between_recycles=False,
        recenter_each_round=pos_recycle,
        lambda_coord=1.0,
        lambda_dist=1.0,
        deep_supervision=True,
        deep_supervision_weight=0.2,
        max_grad_norm=1.0,
    )
    return ConformerRecycleFineTuner(backbone=backbone, cfg=cfg)


if __name__ == "__main__":
    from torch_geometric.loader import DataLoader

    torch.manual_seed(42)

    dataset = build_molgnet3d_train_dataset()
    dataset.set_epoch(0)
    loader = DataLoader(dataset, batch_size=4, shuffle=True)
    batch = next(iter(loader))

    model = build_default_finetune_model(hidden_dim=128, num_layers=2, heads=8, num_recycles=4, pos_recycle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-6)

    metrics = train_step(model, batch, optimizer)
    print("Smoke train step metrics:", metrics)




"""

下面为测试启动训练的命令行示例：
pos_recycle: bool = True --- IGNORE --- 是之前测试时的一个设置，后来发现这个设置在训练过程中会导致坐标更新过于剧烈，反而不利于模型收敛。经过多次实验，我发现将 pos_recycle 设置为 False，直接使用 backbone 输出的坐标作为最终预测，反而能获得更稳定的训练过程和更好的性能。因此，我决定将 pos_recycle 的默认值改为 False，并且在训练过程中直接使用
若打开开关需要改变代码中所有pos_recycle为True,可ctrl + h进行搜索来替换

直接跑
/home/wutianxiang/software/miniconda3/envs/mpg_recurrent/bin/python /home/wutianxiang/graphgen/conformer_finetune_framework.py

后台运行
mkdir -p /home/wutianxiang/graphgen/logs
nohup /home/wutianxiang/software/miniconda3/envs/mpg_recurrent/bin/python /home/wutianxiang/graphgen/conf_gen_model.py > /home/wutianxiang/graphgen/logs/conf_gen_model_$(date +%Y%m%d_%H%M%S).log 2>&1 &
echo $!

"""
