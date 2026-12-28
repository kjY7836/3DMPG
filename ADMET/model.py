from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from torch import Tensor, nn
from torch_geometric.nn import Set2Set, global_add_pool, global_max_pool, global_mean_pool, radius_graph
from torch_geometric.utils import softmax

from models.molgnet3d import EMolGNet
from utils.molecular_utils import NUM_ATOM_TYPES


def _naive_radius_graph(
    pos: Tensor,
    batch: Tensor,
    cutoff: float,
    max_num_neighbors: int,
) -> Tensor:
    """Dependency-free fallback used when torch-cluster is unavailable."""
    edges: list[Tensor] = []
    for graph_id in torch.unique(batch, sorted=True):
        node_ids = torch.nonzero(batch == graph_id, as_tuple=False).view(-1)
        xyz = pos[node_ids]
        if xyz.size(0) < 2:
            continue
        dist = torch.cdist(xyz.float(), xyz.float())
        dist.fill_diagonal_(float("inf"))
        for dst in range(xyz.size(0)):
            src = torch.nonzero(dist[:, dst] < cutoff, as_tuple=False).view(-1)
            if src.numel() > max_num_neighbors:
                order = torch.argsort(dist[src, dst])[:max_num_neighbors]
                src = src[order]
            if src.numel():
                edges.append(torch.stack([node_ids[src], node_ids.new_full((src.numel(),), node_ids[dst])]))
    if not edges:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)
    return torch.cat(edges, dim=1)


class ADMETFineTuner(nn.Module):
    """Project EMolGNet encoder followed by configurable graph pooling and a property head."""

    def __init__(
        self,
        *,
        hidden_dim: int = 512,
        num_layers: int = 6,
        heads: int = 8,
        rbf_kernels: int = 96,
        cutoff: float = 6.0,
        max_num_neighbors: int = 32,
        dropout: float = 0.2,
        set2set_steps: int = 3,
        pooling: str = "set2set",
        coord_update_layers: int = -1,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.sigmoid_output = False
        self.cutoff = float(cutoff)
        self.max_num_neighbors = int(max_num_neighbors)
        self.encoder = EMolGNet(
            num_node_types=NUM_ATOM_TYPES,
            num_edge_types=None,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
            rbf_kernels=rbf_kernels,
            rbf_stop=cutoff,
            update_coords=True,
            output_dim=hidden_dim,
            dropout=dropout,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
        if coord_update_layers < -1 or coord_update_layers > num_layers:
            raise ValueError(
                f"coord_update_layers must be -1..{num_layers}, got {coord_update_layers}"
            )
        self.coord_update_layers = num_layers if coord_update_layers == -1 else coord_update_layers
        for index, layer in enumerate(self.encoder.layers):
            layer.update_coords = index < self.coord_update_layers
        self.encoder.update_coords = self.coord_update_layers > 0
        self.pooling = str(pooling)
        if self.pooling in {"set2set", "set2set_count"}:
            self.pool: nn.Module = Set2Set(hidden_dim, processing_steps=set2set_steps)
            pooled_dim = 2 * hidden_dim + (1 if self.pooling == "set2set_count" else 0)
        elif self.pooling == "attention":
            self.pool = nn.Sequential(
                nn.Linear(hidden_dim, max(1, hidden_dim // 2)),
                nn.SiLU(),
                nn.Linear(max(1, hidden_dim // 2), 1),
            )
            pooled_dim = hidden_dim
        elif self.pooling == "mean":
            self.pool = nn.Identity()
            pooled_dim = hidden_dim
        elif self.pooling == "mean_max":
            self.pool = nn.Identity()
            pooled_dim = 2 * hidden_dim
        elif self.pooling == "mean_max_count":
            self.pool = nn.Identity()
            pooled_dim = 2 * hidden_dim + 1
        elif self.pooling in {"mean_sum_max", "mean_sum_max_count"}:
            self.pool = nn.Identity()
            pooled_dim = 3 * hidden_dim + (1 if self.pooling == "mean_sum_max_count" else 0)
        else:
            raise ValueError(
                f"Unsupported pooling={self.pooling!r}; choose set2set, set2set_count, "
                "mean, mean_max, mean_max_count, mean_sum_max, mean_sum_max_count or attention"
            )
        self.head = nn.Sequential(
            nn.Linear(pooled_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def _radius_graph(self, pos: Tensor, batch: Tensor) -> Tensor:
        try:
            return radius_graph(
                pos,
                r=self.cutoff,
                batch=batch,
                loop=False,
                max_num_neighbors=self.max_num_neighbors,
            )
        except (ImportError, RuntimeError):
            return _naive_radius_graph(pos, batch, self.cutoff, self.max_num_neighbors)

    def forward(self, data: Any) -> Tensor:
        batch = getattr(data, "batch", None)
        if batch is None:
            batch = torch.zeros(data.x.size(0), dtype=torch.long, device=data.x.device)
        edge_index = self._radius_graph(data.pos, batch)
        node_repr, _ = self.encoder(data.x, data.pos, edge_index, edge_attr=None)
        log_atom_count: Tensor | None = None
        if self.pooling in {"set2set_count", "mean_max_count", "mean_sum_max_count"}:
            atom_count = global_add_pool(
                node_repr.new_ones((node_repr.size(0), 1)), batch
            )
            log_atom_count = torch.log1p(atom_count)
        if self.pooling in {"set2set", "set2set_count"}:
            graph_repr = self.pool(node_repr, batch)
            if log_atom_count is not None:
                graph_repr = torch.cat([graph_repr, log_atom_count], dim=-1)
        elif self.pooling == "attention":
            attention = softmax(self.pool(node_repr).view(-1), batch)
            graph_repr = global_add_pool(node_repr * attention.unsqueeze(-1), batch)
        elif self.pooling == "mean":
            graph_repr = global_mean_pool(node_repr, batch)
        elif self.pooling == "mean_max":
            graph_repr = torch.cat(
                [global_mean_pool(node_repr, batch), global_max_pool(node_repr, batch)], dim=-1
            )
        elif self.pooling == "mean_max_count":
            graph_repr = torch.cat(
                [
                    global_mean_pool(node_repr, batch),
                    global_max_pool(node_repr, batch),
                    log_atom_count,
                ],
                dim=-1,
            )
        elif self.pooling in {"mean_sum_max", "mean_sum_max_count"}:
            graph_repr = torch.cat(
                [
                    global_mean_pool(node_repr, batch),
                    global_add_pool(node_repr, batch),
                    global_max_pool(node_repr, batch),
                ],
                dim=-1,
            )
            if log_atom_count is not None:
                graph_repr = torch.cat([graph_repr, log_atom_count], dim=-1)
        else:
            raise RuntimeError(f"Unsupported pooling in forward: {self.pooling}")
        output = self.head(graph_repr).squeeze(-1)
        return output.sigmoid() if self.sigmoid_output else output


def _extract_state_dict(payload: Any) -> dict[str, Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state_dict", "state_dict", "model"):
            if isinstance(payload.get(key), dict):
                return payload[key]
        if payload and any(isinstance(value, Tensor) for value in payload.values()):
            return payload
    raise ValueError("Checkpoint does not contain a recognizable state dict")


def load_pretrained_encoder(
    encoder: EMolGNet,
    checkpoint: str | Path,
    *,
    allow_partial: bool = False,
) -> dict[str, Any]:
    """Load direct EMolGNet weights or encoder-prefixed unified-model weights."""
    path = Path(checkpoint).expanduser()
    # Commands are often launched from ADMET/. If an explicitly supplied relative
    # path is not found there, also resolve it against the pointcloud project root.
    if not path.is_absolute() and not path.is_file():
        project_candidate = Path(__file__).resolve().parent.parent / path
        if project_candidate.is_file():
            path = project_candidate
    if not path.is_file():
        project_root = Path(__file__).resolve().parent.parent
        raise FileNotFoundError(
            f"Pretrained checkpoint not found: {checkpoint}. "
            f"Checked the current directory and project root {project_root}."
        )
    state = _extract_state_dict(torch.load(path, map_location="cpu", weights_only=False))
    encoder_roots = {"node_embedding", "edge_embedding", "layers", "output_proj"}
    adapted: dict[str, Tensor] = {}
    for raw_key, value in state.items():
        if not isinstance(value, Tensor):
            continue
        key = raw_key.removeprefix("module.")
        if key.startswith("backbone.encoder."):
            key = key[len("backbone.encoder.") :]
        elif key.startswith("encoder."):
            key = key[len("encoder.") :]
        if key.split(".", 1)[0] in encoder_roots:
            adapted[key] = value
    if not adapted:
        raise ValueError(f"No EMolGNet encoder parameters found in {path}")

    expected = encoder.state_dict()
    shape_mismatch = {
        key: (tuple(value.shape), tuple(expected[key].shape))
        for key, value in adapted.items()
        if key in expected and value.shape != expected[key].shape
    }
    if shape_mismatch:
        preview = list(shape_mismatch.items())[:5]
        raise ValueError(f"Checkpoint/model shape mismatch (first five): {preview}")
    result = encoder.load_state_dict(adapted, strict=False)
    missing = tuple(result.missing_keys)
    unexpected = tuple(result.unexpected_keys)
    if (missing or unexpected) and not allow_partial:
        raise ValueError(
            "Incomplete encoder checkpoint load: "
            f"missing={missing[:10]}, unexpected={unexpected[:10]}. "
            "Use --allow-partial-load only when this is intentional."
        )
    return {
        "loaded": len(adapted),
        "missing": missing,
        "unexpected": unexpected,
        "checkpoint": str(path),
    }
