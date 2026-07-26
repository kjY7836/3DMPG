from __future__ import annotations

from typing import Optional, Tuple

import torch
from torch import Tensor
from torch_scatter import scatter_mean


def batch_size(batch: Optional[Tensor], num_nodes: int) -> int:
    if batch is None or batch.numel() == 0:
        return int(num_nodes > 0)
    return int(batch.max().item()) + 1


def graph_mean(x: Tensor, batch: Optional[Tensor], dim_size: Optional[int] = None) -> Tensor:
    if batch is None:
        return x.mean(dim=0, keepdim=True)
    if dim_size is None:
        dim_size = batch_size(batch, x.size(0))
    return scatter_mean(x, batch, dim=0, dim_size=int(dim_size))


def center_by_graph(pos: Tensor, batch: Optional[Tensor], dim_size: Optional[int] = None) -> Tuple[Tensor, Tensor]:
    centers = graph_mean(pos, batch, dim_size)
    if batch is None:
        return pos - centers[0], centers
    return pos - centers[batch], centers


def kabsch(src: Tensor, dst: Tensor, eps: float = 1.0e-7) -> Tuple[Tensor, Tensor, Tensor]:
    """Fit ``dst ~= R @ src + t`` using a proper rotation.

    ``src`` and ``dst`` may be ``[N, 3]`` or ``[B, N, 3]``.  The returned
    singular values are useful for detecting linear/symmetric degeneracy.
    """
    squeeze = src.ndim == 2
    if squeeze:
        src = src.unsqueeze(0)
        dst = dst.unsqueeze(0)
    if src.ndim != 3 or src.shape != dst.shape or src.size(-1) != 3:
        raise ValueError(f"Kabsch expects equal [B,N,3] tensors, got {src.shape} and {dst.shape}")
    if src.size(1) == 0:
        raise ValueError("Kabsch cannot align an empty point set")

    dtype = src.dtype
    # SVD/determinant geometry must remain fp32 even when the surrounding
    # training forward uses CUDA AMP.  Merely calling ``float()`` is not
    # sufficient because autocast can cast subsequent matmuls back to fp16.
    with torch.autocast(device_type=src.device.type, enabled=False):
        x = src.to(torch.float32)
        y = dst.to(torch.float32)
        x_mu = x.mean(dim=1, keepdim=True)
        y_mu = y.mean(dim=1, keepdim=True)
        x0 = x - x_mu
        y0 = y - y_mu
        cov = x0.transpose(1, 2).matmul(y0)
        eye = torch.eye(3, device=x.device, dtype=torch.float32).unsqueeze(0)
        u, s, vh = torch.linalg.svd(cov + eps * eye)
        v = vh.transpose(1, 2)
        correction = eye.repeat(src.size(0), 1, 1)
        correction[:, 2, 2] = torch.where(
            torch.det(v.matmul(u.transpose(1, 2))) < 0,
            -1.0,
            1.0,
        )
        rotation = v.matmul(correction).matmul(u.transpose(1, 2))
        translation = y_mu.squeeze(1) - rotation.matmul(x_mu.squeeze(1).unsqueeze(-1)).squeeze(-1)
    rotation = rotation.to(dtype)
    translation = translation.to(dtype)
    s = s.to(dtype)
    if squeeze:
        return rotation[0], translation[0], s[0]
    return rotation, translation, s


def apply_rt(pos: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    """Apply ``R @ x + t`` to ``[N,3]`` or batched ``[B,N,3]`` positions."""
    if pos.ndim == 2 and rotation.ndim == 2:
        return pos.matmul(rotation.transpose(0, 1)) + translation
    if pos.ndim == 3 and rotation.ndim == 3:
        return torch.bmm(rotation, pos.transpose(1, 2)).transpose(1, 2) + translation[:, None, :]
    raise ValueError(f"unsupported RT shapes: pos={pos.shape}, R={rotation.shape}, t={translation.shape}")


def canonicalize_pair_target(
    isolated_a: Tensor,
    isolated_b: Tensor,
    target_a: Tensor,
    target_b: Tensor,
) -> dict[str, Tensor]:
    """Put a target pair in the coordinate frame of isolated molecule A.

    The same target-A -> isolated-A transform is applied to both target
    molecules.  An oracle isolated-B -> canonical-target-B RT is then fitted;
    its residual measures the non-rigid deformation left for the refiner.
    """
    r_frame, t_frame, s_a = kabsch(target_a, isolated_a)
    target_a_canonical = apply_rt(target_a, r_frame, t_frame)
    target_b_canonical = apply_rt(target_b, r_frame, t_frame)
    r_b, t_b, s_b = kabsch(isolated_b, target_b_canonical)
    coarse_b = apply_rt(isolated_b, r_b, t_b)
    residual_a = target_a_canonical - isolated_a
    residual_b = target_b_canonical - coarse_b
    return {
        "target_a": target_a_canonical,
        "target_b": target_b_canonical,
        "oracle_R": r_b,
        "oracle_t": t_b,
        "residual_a": residual_a,
        "residual_b": residual_b,
        "frame_singular_values": s_a,
        "b_singular_values": s_b,
    }


def candidate_apply_rt(pos: Tensor, node_batch: Tensor, rotation: Tensor, translation: Tensor) -> Tensor:
    """Apply ``[B,K,3,3]`` transforms to packed coordinates.

    Returns a candidate-major tensor with shape ``[K,N,3]``.
    """
    if rotation.ndim != 4 or translation.ndim != 3:
        raise ValueError("rotation/translation must be [B,K,3,3] and [B,K,3]")
    r_nodes = rotation[node_batch]
    t_nodes = translation[node_batch]
    out = torch.einsum("nkij,nj->nki", r_nodes, pos) + t_nodes
    return out.permute(1, 0, 2).contiguous()
