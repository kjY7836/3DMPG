"""Backbone factory for conformer-generation training scripts."""

from __future__ import annotations

import re
from typing import Final

import torch
from torch import nn
from torch_geometric.nn import radius_graph
from torch_geometric.typing import WITH_TORCH_CLUSTER

from models.molgnet3d import MPG3D
from models.unified_model import UnifiedPretrainingModel, _radius_graph_from_registered_op
from utils.molecular_utils import NUM_ATOM_TYPES


MODEL_CHOICES: Final[tuple[str, ...]] = ("unified", "3DMPG")


def normalize_train_model(name: str) -> str:
    model_name = str(name or "unified").strip().lower().replace("-", "_")
    aliases = {
        "unified_pretraining": "unified",
        "unified_model": "unified",
        "molgnet": "3DMPG",
        "molgnet3d": "3DMPG",
        "3dmpg": "3DMPG",
    }
    # Normalize legacy names from saved training configurations.
    model_name = re.sub(r"^e_?molgnet$", "molgnet", model_name)
    model_name = aliases.get(model_name, model_name)
    if model_name not in MODEL_CHOICES:
        choices = ", ".join(MODEL_CHOICES)
        raise ValueError(f"Unsupported train model: {name!r}. Expected one of: {choices}")
    return model_name


class MPG3DConformerBackbone(nn.Module):
    """Radius-graph wrapper exposing the same encode interface as Unified."""

    def __init__(
        self,
        hidden_dim: int = 512,
        num_layers: int = 6,
        heads: int = 8,
        r_cut: float = 6.0,
        max_num_neighbors: int = 32,
        dropout: float = 0.0,
        use_gradient_checkpointing: bool = False,
        rbf_kernels: int = 96,
        rbf_start: float = 0.0,
        rbf_std_width: float = 1.5,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.r_cut = r_cut
        self.max_num_neighbors = max_num_neighbors
        self.rbf_kernels = rbf_kernels
        self.rbf_start = rbf_start
        self.rbf_std_width = rbf_std_width
        self.encoder = MPG3D(
            num_node_types=NUM_ATOM_TYPES,
            num_edge_types=None,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
            rbf_kernels=rbf_kernels,
            rbf_start=rbf_start,
            rbf_stop=r_cut,
            rbf_std_width=rbf_std_width,
            update_coords=True,
            dropout=dropout,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )

    def _build_radius_graph(self, pos: torch.Tensor, batch: torch.Tensor | None):
        if batch is None:
            batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
        if not WITH_TORCH_CLUSTER and hasattr(torch.ops, "torch_cluster"):
            return _radius_graph_from_registered_op(
                pos,
                r=self.r_cut,
                batch=batch,
                max_num_neighbors=self.max_num_neighbors,
            )
        return radius_graph(
            pos,
            r=self.r_cut,
            batch=batch,
            max_num_neighbors=self.max_num_neighbors,
            loop=False,
        )

    def _encode(self, x: torch.Tensor, pos: torch.Tensor, batch: torch.Tensor | None):
        edge_index = self._build_radius_graph(pos, batch)
        return self.encoder(x, pos, edge_index, edge_attr=None)


def build_conformer_backbone(
    train_model: str,
    *,
    hidden_dim: int = 512,
    num_layers: int = 6,
    heads: int = 8,
    r_cut: float = 6.0,
    max_num_neighbors: int = 32,
    dropout: float = 0.0,
    use_gradient_checkpointing: bool = False,
    rbf_kernels: int = 96,
    rbf_start: float = 0.0,
    rbf_std_width: float = 1.5,
) -> nn.Module:
    model_name = normalize_train_model(train_model)
    common_kwargs = dict(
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
    if model_name == "unified":
        backbone = UnifiedPretrainingModel(**common_kwargs)
    else:
        backbone = MPG3DConformerBackbone(**common_kwargs)
    backbone.train_model = model_name
    return backbone
