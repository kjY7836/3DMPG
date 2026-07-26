from __future__ import annotations

import torch
from torch import Tensor
from torch_scatter import scatter_mean


def quaternion_to_rotation_matrix(q: Tensor) -> Tensor:
    qn = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-8)
    w, x, y, z = qn.unbind(dim=-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], dim=-1),
            torch.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], dim=-1),
            torch.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], dim=-1),
        ],
        dim=-2,
    )


def apply_rigid_to_ligand(pos: Tensor, batch: Tensor, q: Tensor, t: Tensor) -> Tensor:
    n = pos.size(0)
    if n == 0:
        return pos
    r = quaternion_to_rotation_matrix(q)
    c = scatter_mean(pos, batch, dim=0, dim_size=q.size(0))
    rel = pos - c[batch]
    rel_r = torch.bmm(r[batch], rel.unsqueeze(-1)).squeeze(-1)
    return rel_r + c[batch] + t[batch]


def per_graph_rmsd(pred: Tensor, target: Tensor, batch: Tensor, bsz: int) -> Tensor:
    sq = ((pred - target) ** 2).sum(dim=-1)
    mse = scatter_mean(sq, batch, dim=0, dim_size=bsz)
    return torch.sqrt(mse.clamp(min=0.0))

