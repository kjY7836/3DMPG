"""QM9 regression wrapper around this repository's unified molecular model."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Iterable, Mapping

import torch
from torch import Tensor, nn
from torch_geometric.nn import global_add_pool


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.unified_model import UnifiedPretrainingModel  # noqa: E402


class QM9UnifiedFineTuner(nn.Module):
    """Full unified-encoder fine-tuning with the EGNN paper's sum readout."""

    def __init__(
        self,
        *,
        hidden_dim: int = 512,
        num_layers: int = 6,
        heads: int = 8,
        r_cut: float = 6.0,
        max_num_neighbors: int = 32,
        rbf_kernels: int = 96,
        rbf_start: float = 0.0,
        rbf_std_width: float = 1.5,
        dropout: float = 0.1,
        update_coords: bool = False,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.backbone = UnifiedPretrainingModel(
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            heads=heads,
            r_cut=r_cut,
            max_num_neighbors=max_num_neighbors,
            rbf_kernels=rbf_kernels,
            rbf_start=rbf_start,
            rbf_std_width=rbf_std_width,
            dropout=dropout,
            use_gradient_checkpointing=use_gradient_checkpointing,
        )
        # EGNN keeps the input geometry static for invariant QM9 scalar
        # regression.  The unified encoder was pretrained with coordinate
        # updates, so disable the update path at runtime without changing or
        # discarding any pretrained weights.
        self.update_coords = bool(update_coords)
        self.backbone.encoder.update_coords = self.update_coords
        for layer in self.backbone.encoder.layers:
            layer.update_coords = self.update_coords

        # Pretraining-only adapters are kept as part of the named unified
        # backbone but do not participate in property fine-tuning.
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False
        for parameter in self.backbone.encoder.parameters():
            parameter.requires_grad = True
        if not self.update_coords:
            # Coordinate MLPs are not in the forward graph in static mode.
            # Freeze them explicitly so they are not misleadingly counted or
            # carried as dormant parameters in the optimizer.
            for layer in self.backbone.encoder.layers:
                if hasattr(layer, "mlp_coord"):
                    for parameter in layer.mlp_coord.parameters():
                        parameter.requires_grad = False

        # EGNN Table 3 readout:
        # node 2-layer MLP -> sum pooling -> graph 2-layer MLP.
        self.node_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.graph_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def forward(
        self,
        atom_types: Tensor,
        positions: Tensor,
        batch: Tensor,
    ) -> Tensor:
        node_features, _ = self.backbone._encode(
            atom_types,
            positions,
            batch,
        )
        node_features = self.node_readout(node_features)
        graph_features = global_add_pool(node_features, batch)
        return self.graph_readout(graph_features).squeeze(-1)

    def trainable_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.encoder_parameters()
        yield from self.readout_parameters()

    def encoder_parameters(self) -> Iterable[nn.Parameter]:
        yield from (
            parameter
            for parameter in self.backbone.encoder.parameters()
            if parameter.requires_grad
        )

    def readout_parameters(self) -> Iterable[nn.Parameter]:
        yield from (
            parameter
            for parameter in self.node_readout.parameters()
            if parameter.requires_grad
        )
        yield from (
            parameter
            for parameter in self.graph_readout.parameters()
            if parameter.requires_grad
        )

    def export_state(self) -> Dict[str, Dict[str, Tensor]]:
        return {
            "encoder_state_dict": self.backbone.encoder.state_dict(),
            "node_readout_state_dict": self.node_readout.state_dict(),
            "graph_readout_state_dict": self.graph_readout.state_dict(),
        }

    def load_exported_state(
        self,
        checkpoint: Mapping[str, Any],
        *,
        strict: bool = True,
    ) -> None:
        self.backbone.encoder.load_state_dict(
            checkpoint["encoder_state_dict"],
            strict=strict,
        )
        self.node_readout.load_state_dict(
            checkpoint["node_readout_state_dict"],
            strict=strict,
        )
        self.graph_readout.load_state_dict(
            checkpoint["graph_readout_state_dict"],
            strict=strict,
        )


def extract_state_dict(raw_checkpoint: Any) -> Mapping[str, Any]:
    if not isinstance(raw_checkpoint, Mapping):
        raise ValueError("checkpoint 不是字典")
    for key in ("model_state_dict", "state_dict", "model"):
        value = raw_checkpoint.get(key)
        if isinstance(value, Mapping):
            return value
    return raw_checkpoint


def extract_encoder_state_dict(
    raw_checkpoint: Any,
) -> Dict[str, Tensor]:
    if isinstance(raw_checkpoint, Mapping) and isinstance(
        raw_checkpoint.get("encoder_state_dict"),
        Mapping,
    ):
        return {
            str(key): value
            for key, value in raw_checkpoint["encoder_state_dict"].items()
            if isinstance(value, Tensor)
        }

    state = extract_state_dict(raw_checkpoint)
    encoder_roots = {
        "node_embedding",
        "edge_embedding",
        "layers",
        "output_proj",
    }
    output: Dict[str, Tensor] = {}
    prefixes = (
        "backbone.encoder.",
        "encoder.",
    )
    for original_key, value in state.items():
        if not isinstance(value, Tensor):
            continue
        key = str(original_key)
        while key.startswith("module."):
            key = key[len("module.") :]
        matched = False
        for prefix in prefixes:
            if key.startswith(prefix):
                output[key[len(prefix) :]] = value
                matched = True
                break
        if not matched and key.split(".", 1)[0] in encoder_roots:
            output[key] = value
    if not output:
        raise ValueError("checkpoint 中没有找到统一模型 encoder 参数")
    return output


def load_pretrained_encoder(
    model: QM9UnifiedFineTuner,
    checkpoint_path: Path,
    *,
    allow_partial: bool = False,
) -> Dict[str, Any]:
    raw = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    state = extract_encoder_state_dict(raw)
    result = model.backbone.encoder.load_state_dict(state, strict=False)
    if result.missing_keys and not allow_partial:
        raise RuntimeError(
            "预训练 encoder 与当前统一模型不完整匹配；"
            f"缺少 {len(result.missing_keys)} 项，"
            f"前 10 项: {result.missing_keys[:10]}"
        )
    loaded = len(model.backbone.encoder.state_dict()) - len(
        result.missing_keys
    )
    return {
        "loaded": loaded,
        "missing": list(result.missing_keys),
        "unexpected": list(result.unexpected_keys),
    }
