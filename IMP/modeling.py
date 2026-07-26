from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import radius_graph
from torch_scatter import scatter_mean, scatter_softmax, scatter_sum

from models.molgnet3d import EMolGNet

from .data import NUM_ATOM_TYPES
from .geometry import batch_size, candidate_apply_rt, center_by_graph, kabsch


@dataclass
class IMPModelConfig:
    hidden_dim: int = 512
    num_layers: int = 6
    heads: int = 8
    rbf_kernels: int = 96
    r_cut: float = 6.0
    rbf_std_width: float = 1.5
    dropout: float = 0.1
    max_num_neighbors: int = 48
    cross_heads: int = 8
    cross_dropout: float = 0.1
    cross_gate_init: float = 1.0e-4
    max_candidates: int = 10
    keypoint_slots: int = 8
    virtual_anchor_max_offset: float = 5.0
    update_encoder_coords: bool = True
    use_gradient_checkpointing: bool = False
    refiner_layers: int = 4
    refiner_recycles: int = 4
    refiner_gate_init: float = -1.5
    mask_prob_a: float = 0.15
    mask_prob_b: float = 0.60
    mask_noise_scale: float = 0.5


def _load_checkpoint_state(path: str | Path) -> dict[str, Tensor]:
    raw = torch.load(str(path), map_location="cpu", weights_only=False)
    if isinstance(raw, dict):
        for key in ("model_state_dict", "state_dict", "model", "encoder"):
            if isinstance(raw.get(key), dict):
                raw = raw[key]
                break
    if not isinstance(raw, dict):
        raise ValueError(f"checkpoint has no state dictionary: {path}")
    state: dict[str, Tensor] = {}
    for key, value in raw.items():
        if not isinstance(value, Tensor):
            continue
        name = str(key)
        for prefix in ("module.encoder.", "backbone.encoder.", "encoder.", "module."):
            if name.startswith(prefix):
                name = name[len(prefix) :]
                break
        state[name] = value
    if not state:
        raise ValueError(f"checkpoint has no tensor parameters: {path}")
    return state


def _load_compatible(module: nn.Module, state: dict[str, Tensor]) -> dict[str, Any]:
    own = module.state_dict()
    compatible = {key: value for key, value in state.items() if key in own and own[key].shape == value.shape}
    incompatible = sorted(key for key, value in state.items() if key not in own or own.get(key, value).shape != value.shape)
    result = module.load_state_dict(compatible, strict=False)
    return {
        "loaded": len(compatible),
        "missing": list(result.missing_keys),
        "unexpected": list(result.unexpected_keys),
        "ignored_checkpoint_keys": len(incompatible),
        "ignored_preview": incompatible[:8],
    }


class ZeroGatedCrossAttention(nn.Module):
    """Dense per-pair feature-only cross attention.

    Relative A/B coordinates are intentionally absent before RT because the two
    isolated XYZ coordinate frames are arbitrary.
    """

    def __init__(self, dim: int, heads: int, dropout: float, gate_init: float) -> None:
        super().__init__()
        self.a_to_b = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.b_to_a = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm_a1 = nn.LayerNorm(dim)
        self.norm_b1 = nn.LayerNorm(dim)
        self.norm_a2 = nn.LayerNorm(dim)
        self.norm_b2 = nn.LayerNorm(dim)
        self.ff_a = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.ff_b = nn.Sequential(nn.Linear(dim, dim * 2), nn.SiLU(), nn.Dropout(dropout), nn.Linear(dim * 2, dim))
        self.gate_a = nn.Parameter(torch.tensor(float(gate_init)))
        self.gate_b = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, h_a: Tensor, batch_a: Tensor, h_b: Tensor, batch_b: Tensor, size: int) -> tuple[Tensor, Tensor]:
        next_a = h_a.clone()
        next_b = h_b.clone()
        gate_a = self.gate_a.to(h_a.dtype)
        gate_b = self.gate_b.to(h_b.dtype)
        for graph_id in range(int(size)):
            mask_a = batch_a == graph_id
            mask_b = batch_b == graph_id
            if not bool(mask_a.any()) or not bool(mask_b.any()):
                continue
            a = h_a[mask_a].unsqueeze(0)
            b = h_b[mask_b].unsqueeze(0)
            update_a, _ = self.a_to_b(a, b, b, need_weights=False)
            update_b, _ = self.b_to_a(b, a, a, need_weights=False)
            a = self.norm_a1(a + gate_a * update_a)
            b = self.norm_b1(b + gate_b * update_b)
            # CUDA autocast may keep the packed tower buffer in fp16 while
            # LayerNorm promotes its result to fp32.  Explicitly cast before
            # indexed assignment; otherwise index_put rejects the mixed dtype.
            next_a[mask_a] = self.norm_a2(a + gate_a * self.ff_a(a)).squeeze(0).to(dtype=next_a.dtype)
            next_b[mask_b] = self.norm_b2(b + gate_b * self.ff_b(b)).squeeze(0).to(dtype=next_b.dtype)
        return next_a, next_b


class SharedPairEncoder(nn.Module):
    """A/B molecular towers with shared EMolGNet weights and interleaved cross attention."""

    def __init__(self, cfg: IMPModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = EMolGNet(
            num_node_types=NUM_ATOM_TYPES,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.num_layers,
            heads=cfg.heads,
            rbf_kernels=cfg.rbf_kernels,
            rbf_start=0.0,
            rbf_stop=cfg.r_cut,
            rbf_std_width=cfg.rbf_std_width,
            update_coords=cfg.update_encoder_coords,
            output_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        )
        self.role_embedding = nn.Embedding(2, cfg.hidden_dim)
        self.cross_layers = nn.ModuleList(
            [
                ZeroGatedCrossAttention(
                    cfg.hidden_dim,
                    cfg.cross_heads,
                    cfg.cross_dropout,
                    cfg.cross_gate_init,
                )
                for _ in range(cfg.num_layers)
            ]
        )

    def _edges(self, pos: Tensor, batch: Tensor) -> Tensor:
        return radius_graph(
            pos,
            r=float(self.cfg.r_cut),
            batch=batch,
            loop=False,
            max_num_neighbors=int(self.cfg.max_num_neighbors),
        )

    def forward(
        self,
        x_a: Tensor,
        pos_a: Tensor,
        batch_a: Tensor,
        x_b: Tensor,
        pos_b: Tensor,
        batch_b: Tensor,
    ) -> dict[str, Tensor]:
        edge_a = self._edges(pos_a, batch_a)
        edge_b = self._edges(pos_b, batch_b)
        h_a = self.encoder.node_embedding(x_a) + self.role_embedding.weight[0]
        h_b = self.encoder.node_embedding(x_b) + self.role_embedding.weight[1]
        current_a = pos_a
        current_b = pos_b
        pair_a = None
        pair_b = None
        size = max(batch_size(batch_a, x_a.numel()), batch_size(batch_b, x_b.numel()))
        for layer, cross in zip(self.encoder.layers, self.cross_layers):
            h_a, current_a, pair_a = layer(h_a, current_a, edge_a, None, pair_a, node_types=x_a)
            h_b, current_b, pair_b = layer(h_b, current_b, edge_b, None, pair_b, node_types=x_b)
            h_a, h_b = cross(h_a, batch_a, h_b, batch_b, size)
        return {
            "h_a": self.encoder.output_proj(h_a),
            "h_b": self.encoder.output_proj(h_b),
            "encoded_pos_a": current_a,
            "encoded_pos_b": current_b,
        }


class ConditionalKeypointHead(nn.Module):
    """Produce K proposal-conditioned sets of M paired soft keypoints."""

    def __init__(self, cfg: IMPModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        hidden = cfg.hidden_dim
        attention_dim = max(32, hidden // 2)
        self.proposal_tokens = nn.Parameter(torch.randn(cfg.max_candidates, hidden) * 0.02)
        self.slot_tokens = nn.Parameter(torch.randn(cfg.keypoint_slots, hidden) * 0.02)
        self.pair_context = nn.Sequential(nn.Linear(hidden * 4, hidden), nn.SiLU(), nn.LayerNorm(hidden))
        self.context_proj = nn.Linear(hidden, attention_dim)
        self.node_a = nn.Linear(hidden, attention_dim)
        self.node_b = nn.Linear(hidden, attention_dim)
        self.score_a = nn.Linear(attention_dim, 1, bias=False)
        self.score_b = nn.Linear(attention_dim, 1, bias=False)
        self.offset_head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1))

    @staticmethod
    def _pool_keypoint(logits: Tensor, pos: Tensor, batch: Tensor, size: int) -> Tensor:
        weights = scatter_softmax(logits.float().clamp(-30, 30), batch, dim=0).to(pos.dtype)
        return scatter_sum(pos * weights[:, None], batch, dim=0, dim_size=size)

    def forward(
        self,
        h_a: Tensor,
        pos_a: Tensor,
        batch_a: Tensor,
        h_b: Tensor,
        pos_b: Tensor,
        batch_b: Tensor,
        num_candidates: int,
    ) -> dict[str, Tensor]:
        if num_candidates < 1 or num_candidates > self.cfg.max_candidates:
            raise ValueError(f"num_candidates must be in [1,{self.cfg.max_candidates}]")
        size = max(batch_size(batch_a, h_a.size(0)), batch_size(batch_b, h_b.size(0)))
        pooled_a = scatter_mean(h_a, batch_a, dim=0, dim_size=size)
        pooled_b = scatter_mean(h_b, batch_b, dim=0, dim_size=size)
        pair = self.pair_context(torch.cat([pooled_a, pooled_b, (pooled_a - pooled_b).abs(), pooled_a * pooled_b], dim=-1))
        proposal = self.proposal_tokens[:num_candidates]
        slot = self.slot_tokens
        context = pair[:, None, None, :] + proposal[None, :, None, :] + slot[None, None, :, :]
        context_attn = self.context_proj(context)
        node_a = self.node_a(h_a)
        node_b = self.node_b(h_b)

        points_a: list[Tensor] = []
        points_b: list[Tensor] = []
        offsets: list[Tensor] = []
        for candidate in range(num_candidates):
            candidate_a: list[Tensor] = []
            candidate_b: list[Tensor] = []
            candidate_offsets: list[Tensor] = []
            for keypoint in range(self.cfg.keypoint_slots):
                context_a = context_attn[batch_a, candidate, keypoint]
                context_b = context_attn[batch_b, candidate, keypoint]
                logits_a = self.score_a(torch.tanh(node_a + context_a)).squeeze(-1)
                logits_b = self.score_b(torch.tanh(node_b + context_b)).squeeze(-1)
                base_a = self._pool_keypoint(logits_a, pos_a, batch_a, size)
                source_b = self._pool_keypoint(logits_b, pos_b, batch_b, size)
                offset = float(self.cfg.virtual_anchor_max_offset) * torch.sigmoid(
                    self.offset_head(context[:, candidate, keypoint]).squeeze(-1)
                )
                direction = base_a / base_a.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
                target_a = base_a + offset[:, None] * direction
                candidate_a.append(target_a)
                candidate_b.append(source_b)
                candidate_offsets.append(offset)
            points_a.append(torch.stack(candidate_a, dim=1))
            points_b.append(torch.stack(candidate_b, dim=1))
            offsets.append(torch.stack(candidate_offsets, dim=1))
        # [B,K,M,3] and [B,K,M]
        return {
            "target_keypoints_a": torch.stack(points_a, dim=1),
            "source_keypoints_b": torch.stack(points_b, dim=1),
            "anchor_offsets": torch.stack(offsets, dim=1),
        }


class JointMaskedRefiner(nn.Module):
    """Coordinate-mask denoiser operating on an RT-initialized joint A/B graph."""

    def __init__(self, cfg: IMPModelConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.encoder = EMolGNet(
            num_node_types=NUM_ATOM_TYPES,
            hidden_dim=cfg.hidden_dim,
            num_layers=cfg.refiner_layers,
            heads=cfg.heads,
            rbf_kernels=cfg.rbf_kernels,
            rbf_start=0.0,
            rbf_stop=cfg.r_cut,
            rbf_std_width=cfg.rbf_std_width,
            update_coords=True,
            output_dim=cfg.hidden_dim,
            dropout=cfg.dropout,
            use_gradient_checkpointing=cfg.use_gradient_checkpointing,
        )
        self.segment_embedding = nn.Embedding(2, cfg.hidden_dim)
        self.mask_embedding = nn.Embedding(2, cfg.hidden_dim)
        self.proposal_embedding = nn.Embedding(cfg.max_candidates, cfg.hidden_dim)
        self.refine_gate_raw = nn.Parameter(torch.tensor(float(cfg.refiner_gate_init)))

    def sample_mask(self, segment: Tensor, graph_batch: Tensor) -> Tensor:
        if not self.training:
            return segment == 1
        probabilities = torch.where(
            segment == 0,
            segment.new_full(segment.shape, float(self.cfg.mask_prob_a), dtype=torch.float32),
            segment.new_full(segment.shape, float(self.cfg.mask_prob_b), dtype=torch.float32),
        )
        mask = torch.rand_like(probabilities) < probabilities
        size = batch_size(graph_batch, segment.numel())
        for graph_id in range(size):
            graph_nodes = torch.nonzero(graph_batch == graph_id, as_tuple=False).view(-1)
            if graph_nodes.numel() and not bool(mask[graph_nodes].any()):
                mask[graph_nodes[0]] = True
        return mask

    def forward(
        self,
        x: Tensor,
        pos: Tensor,
        graph_batch: Tensor,
        segment: Tensor,
        proposal_per_graph: Tensor,
        *,
        coord_mask: Optional[Tensor] = None,
        add_noise: Optional[bool] = None,
        num_recycles: Optional[int] = None,
    ) -> dict[str, Tensor]:
        if coord_mask is None:
            coord_mask = self.sample_mask(segment, graph_batch)
        if add_noise is None:
            add_noise = self.training
        current = pos
        if add_noise and float(self.cfg.mask_noise_scale) > 0:
            noise = torch.randn_like(current) * float(self.cfg.mask_noise_scale)
            current = current + noise * coord_mask[:, None].to(current.dtype)

        proposal_node = proposal_per_graph[graph_batch]
        recycles = int(num_recycles or self.cfg.refiner_recycles)
        gate = torch.sigmoid(self.refine_gate_raw).to(current.dtype)
        all_pos: list[Tensor] = []
        for _ in range(recycles):
            edge_index = radius_graph(
                current,
                r=float(self.cfg.r_cut),
                batch=graph_batch,
                loop=False,
                max_num_neighbors=int(self.cfg.max_num_neighbors),
            )
            h = (
                self.encoder.node_embedding(x)
                + self.segment_embedding(segment)
                + self.mask_embedding(coord_mask.long())
                + self.proposal_embedding(proposal_node)
            )
            pair_state = None
            updated = current
            for layer in self.encoder.layers:
                h, updated, pair_state = layer(h, updated, edge_index, None, pair_state, node_types=x)
            current = current + gate * (updated - current)
            all_pos.append(current)
        return {
            "refined_pos": current,
            "all_refined_pos": all_pos,
            "coord_mask": coord_mask,
            "refine_gate": gate,
        }


class IMPPoseModel(nn.Module):
    """Multi-candidate RT generator followed by coordinate-mask refinement."""

    def __init__(self, cfg: Optional[IMPModelConfig] = None, *, init_weights: str | Path | None = None) -> None:
        super().__init__()
        self.cfg = cfg or IMPModelConfig()
        self.pair_encoder = SharedPairEncoder(self.cfg)
        self.keypoint_head = ConditionalKeypointHead(self.cfg)
        self.refiner = JointMaskedRefiner(self.cfg)
        self.init_info: Optional[dict[str, Any]] = None
        if init_weights is not None:
            self.init_info = self.load_pretrained(init_weights)

    def load_pretrained(self, path: str | Path) -> dict[str, Any]:
        state = _load_checkpoint_state(path)
        return {
            "path": str(path),
            "pair_encoder": _load_compatible(self.pair_encoder.encoder, state),
            "refiner": _load_compatible(self.refiner.encoder, state),
        }

    @staticmethod
    def _batch_vector(batch: Batch) -> Tensor:
        value = getattr(batch, "batch", None)
        if value is None:
            return torch.zeros(batch.pos.size(0), dtype=torch.long, device=batch.pos.device)
        return value

    def forward_rt(self, molecule_a: Batch, molecule_b: Batch, *, num_candidates: Optional[int] = None) -> dict[str, Tensor]:
        candidates = int(num_candidates or min(4, self.cfg.max_candidates))
        batch_a = self._batch_vector(molecule_a)
        batch_b = self._batch_vector(molecule_b)
        size = max(batch_size(batch_a, molecule_a.pos.size(0)), batch_size(batch_b, molecule_b.pos.size(0)))
        local_a, center_a = center_by_graph(molecule_a.pos, batch_a, size)
        local_b, center_b = center_by_graph(molecule_b.pos, batch_b, size)
        encoded = self.pair_encoder(
            molecule_a.x.long(),
            local_a,
            batch_a,
            molecule_b.x.long(),
            local_b,
            batch_b,
        )
        keypoints = self.keypoint_head(
            encoded["h_a"],
            local_a,
            batch_a,
            encoded["h_b"],
            local_b,
            batch_b,
            candidates,
        )
        source = keypoints["source_keypoints_b"]
        target = keypoints["target_keypoints_a"]
        rotation_local, translation_local, singular_values = kabsch(
            source.reshape(size * candidates, self.cfg.keypoint_slots, 3),
            target.reshape(size * candidates, self.cfg.keypoint_slots, 3),
        )
        rotation = rotation_local.reshape(size, candidates, 3, 3)
        translation_local = translation_local.reshape(size, candidates, 3)
        singular_values = singular_values.reshape(size, candidates, 3)
        translation = (
            center_a[:, None, :]
            + translation_local
            - torch.einsum("bkij,bj->bki", rotation, center_b)
        )
        pred_b = candidate_apply_rt(molecule_b.pos, batch_b, rotation, translation)
        return {
            **encoded,
            **keypoints,
            "R": rotation,
            "t": translation,
            "R_local": rotation,
            "t_local": translation_local,
            "kabsch_singular_values": singular_values,
            "pred_b_pos": pred_b,
            "center_a": center_a,
            "center_b": center_b,
        }

    def build_joint_candidates(self, molecule_a: Batch, molecule_b: Batch, rt_output: dict[str, Tensor]) -> dict[str, Tensor]:
        candidates = int(rt_output["R"].size(1))
        size = int(rt_output["R"].size(0))
        if not hasattr(molecule_a, "ptr") or not hasattr(molecule_b, "ptr"):
            raise ValueError("build_joint_candidates expects PyG Batch objects with ptr")
        xs: list[Tensor] = []
        positions: list[Tensor] = []
        segments: list[Tensor] = []
        graph_ids: list[Tensor] = []
        proposal_per_graph: list[int] = []
        sample_per_graph: list[int] = []
        for sample in range(size):
            a_start, a_end = int(molecule_a.ptr[sample]), int(molecule_a.ptr[sample + 1])
            b_start, b_end = int(molecule_b.ptr[sample]), int(molecule_b.ptr[sample + 1])
            for candidate in range(candidates):
                graph_id = sample * candidates + candidate
                x = torch.cat([molecule_a.x[a_start:a_end], molecule_b.x[b_start:b_end]], dim=0)
                pos = torch.cat(
                    [molecule_a.pos[a_start:a_end], rt_output["pred_b_pos"][candidate, b_start:b_end]],
                    dim=0,
                )
                segment = torch.cat(
                    [
                        torch.zeros(a_end - a_start, dtype=torch.long, device=x.device),
                        torch.ones(b_end - b_start, dtype=torch.long, device=x.device),
                    ]
                )
                xs.append(x)
                positions.append(pos)
                segments.append(segment)
                graph_ids.append(torch.full((x.size(0),), graph_id, dtype=torch.long, device=x.device))
                proposal_per_graph.append(candidate)
                sample_per_graph.append(sample)
        return {
            "x": torch.cat(xs, dim=0),
            "pos": torch.cat(positions, dim=0),
            "segment": torch.cat(segments, dim=0),
            "graph_batch": torch.cat(graph_ids, dim=0),
            "proposal_per_graph": torch.tensor(proposal_per_graph, dtype=torch.long, device=molecule_a.pos.device),
            "sample_per_graph": torch.tensor(sample_per_graph, dtype=torch.long, device=molecule_a.pos.device),
        }

    def refine_joint_candidates(self, joint: dict[str, Tensor], **kwargs: Any) -> dict[str, Tensor]:
        return self.refiner(
            joint["x"],
            joint["pos"],
            joint["graph_batch"],
            joint["segment"],
            joint["proposal_per_graph"],
            **kwargs,
        )
