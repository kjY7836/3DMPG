from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor
from torch_scatter import scatter_mean


def batch_size_from_batch(batch: Optional[Tensor], n: int) -> int:
    if batch is None or batch.numel() == 0:
        return 1 if int(n) > 0 else 0
    return int(batch.max().item()) + 1


def graph_mean(pos: Tensor, batch: Optional[Tensor], dim_size: Optional[int] = None) -> Tensor:
    if batch is None:
        return pos.mean(dim=0, keepdim=True)
    if dim_size is None:
        dim_size = batch_size_from_batch(batch, pos.size(0))
    return scatter_mean(pos, batch, dim=0, dim_size=int(dim_size))


def center_by_graph(pos: Tensor, batch: Optional[Tensor], dim_size: Optional[int] = None) -> Tuple[Tensor, Tensor]:
    center = graph_mean(pos, batch, dim_size=dim_size)
    if batch is None:
        return pos - center[0], center
    return pos - center[batch], center


def unweighted_kabsch(src: Tensor, dst: Tensor, eps: float = 1e-8) -> Tuple[Tensor, Tensor]:
    """Batched Kabsch for column-vector convention ``R @ x + t``.

    Args:
        src: Source points, shape ``[B, M, 3]``.
        dst: Destination points, shape ``[B, M, 3]``.

    Returns:
        ``(R, t)`` where ``R`` is ``[B, 3, 3]`` and ``t`` is ``[B, 3]``.
    """
    if src.ndim != 3 or dst.ndim != 3 or src.shape != dst.shape or src.size(-1) != 3:
        raise ValueError(f"expected src,dst [B,M,3] with same shape, got {tuple(src.shape)} and {tuple(dst.shape)}")
    if src.size(1) < 3:
        raise ValueError("Kabsch needs at least 3 keypoints")

    dtype = src.dtype
    src32 = src.float()
    dst32 = dst.float()
    src_mu = src32.mean(dim=1, keepdim=True)
    dst_mu = dst32.mean(dim=1, keepdim=True)
    x = src32 - src_mu
    y = dst32 - dst_mu
    cov = x.transpose(1, 2).matmul(y)
    u, _, vh = torch.linalg.svd(cov + eps * torch.eye(3, device=src.device).unsqueeze(0))
    v = vh.transpose(1, 2)
    det = torch.det(v.matmul(u.transpose(1, 2)))
    eye = torch.eye(3, device=src.device, dtype=torch.float32).unsqueeze(0).repeat(src.size(0), 1, 1)
    eye[:, 2, 2] = torch.where(det < 0.0, -1.0, 1.0)
    r = v.matmul(eye).matmul(u.transpose(1, 2))
    t = dst_mu.squeeze(1) - r.matmul(src_mu.squeeze(1).unsqueeze(-1)).squeeze(-1)
    return r.to(dtype=dtype), t.to(dtype=dtype)


def apply_rt(pos: Tensor, batch: Optional[Tensor], r: Tensor, t: Tensor) -> Tensor:
    """Apply batched RT to packed coordinates."""
    if batch is None:
        return pos.matmul(r[0].transpose(0, 1)) + t[0]
    return torch.bmm(r[batch], pos.unsqueeze(-1)).squeeze(-1) + t[batch]


def compose_local_to_world(
    r_local: Tensor,
    t_local: Tensor,
    lig_center: Tensor,
    pocket_center: Tensor,
) -> Tuple[Tensor, Tensor]:
    """Convert centered-frame RT to world-frame RT.

    Model predicts ``pocket_centered ~= R @ ligand_centered + t_local``.
    World transform is ``x_world' = R @ x_world + t_world``.
    """
    t_world = pocket_center + t_local - r_local.matmul(lig_center.unsqueeze(-1)).squeeze(-1)
    return r_local, t_world


def project_so3(r: Tensor) -> Tensor:
    """Project a nearly-orthogonal matrix to SO(3)."""
    u, _, vh = torch.linalg.svd(r)
    r_proj = u.matmul(vh)
    det = torch.det(r_proj)
    if r_proj.ndim == 2:
        if det < 0.0:
            u = u.clone()
            u[:, -1] *= -1.0
            r_proj = u.matmul(vh)
        return r_proj
    fix = det < 0.0
    if bool(fix.any()):
        u = u.clone()
        u[fix, :, -1] *= -1.0
        r_proj = u.matmul(vh)
    return r_proj


def rotation_geodesic(r_pred: Tensor, r_true: Tensor, eps: float = 1e-6) -> Tensor:
    # Both rotations in RT training are already produced by Kabsch. Projecting
    # them through another SVD is not only redundant: an exact rotation has
    # three repeated singular values equal to one, for which the SVD backward
    # is undefined and can turn otherwise finite gradients into NaNs.
    rel = r_pred.transpose(-1, -2).matmul(r_true)
    cos = (rel.diagonal(dim1=-2, dim2=-1).sum(dim=-1) - 1.0) * 0.5
    cos = cos.clamp(min=-1.0 + eps, max=1.0 - eps)
    return torch.acos(cos)


def per_graph_rmsd(pred: Tensor, target: Tensor, batch: Optional[Tensor], dim_size: Optional[int] = None) -> Tensor:
    sq = (pred - target).pow(2).sum(dim=-1)
    if batch is None:
        return sq.mean().sqrt().view(1)
    if dim_size is None:
        dim_size = batch_size_from_batch(batch, pred.size(0))
    return scatter_mean(sq, batch, dim=0, dim_size=int(dim_size)).clamp_min(0.0).sqrt()
