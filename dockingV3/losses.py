from __future__ import annotations

import math
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor

try:
    from .geometry import batch_size_from_batch, graph_mean, per_graph_rmsd, rotation_geodesic
except ImportError:
    from dockingV3.geometry import batch_size_from_batch, graph_mean, per_graph_rmsd, rotation_geodesic


def pose_mse_loss(pred_pos: Tensor, target_pos: Tensor, batch: Optional[Tensor] = None) -> Tensor:
    """Average coordinate MSE per complex, then average complexes.

    This keeps large ligands from contributing more loss solely because they
    have more atoms.
    """
    if batch is None:
        return F.mse_loss(pred_pos, target_pos)
    bsz = batch_size_from_batch(batch, pred_pos.size(0))
    if bsz == 0:
        return pred_pos.new_tensor(0.0)
    atom_mse = (pred_pos - target_pos).pow(2).mean(dim=-1)
    return graph_mean(atom_mse.unsqueeze(-1), batch, dim_size=bsz).mean()


def _equibind_g_fn(reference_coords: Tensor, query_coords: Tensor, sigma: float) -> Tensor:
    sq_dist = torch.sum((reference_coords.view(1, -1, 3) - query_coords.view(-1, 1, 3)) ** 2, dim=2)
    return -float(sigma) * torch.log(query_coords.new_tensor(1.0e-3) + torch.exp(-sq_dist / float(sigma)).sum(dim=1))


def intersection_loss(
    pred_pos: Tensor,
    lig_batch: Tensor,
    receptor_pos: Tensor,
    receptor_batch: Tensor,
    *,
    sigma: float = 8.0,
    surface_ct: float = 1.0,
) -> tuple[Tensor, Dict[str, float]]:
    """EquiBind-style soft-body intersection loss on receptor graph nodes.

    EquiBind's default ``use_rec_atoms=False`` configuration evaluates this
    symmetric penalty on receptor C-alpha nodes, not on receptor all-atom
    coordinates.  Contact/OT labels may still use retained receptor atoms.
    """
    bsz = max(
        batch_size_from_batch(lig_batch, pred_pos.size(0)),
        batch_size_from_batch(receptor_batch, receptor_pos.size(0)),
    )
    losses = []
    for b in range(int(bsz)):
        lig_b = pred_pos[lig_batch == b]
        rec_b = receptor_pos[receptor_batch == b].to(device=pred_pos.device, dtype=pred_pos.dtype)
        if lig_b.numel() == 0 or rec_b.numel() == 0:
            continue
        ligand_inside_receptor = torch.clamp(
            float(surface_ct) - _equibind_g_fn(rec_b, lig_b, sigma),
            min=0.0,
        ).mean()
        receptor_inside_ligand = torch.clamp(
            float(surface_ct) - _equibind_g_fn(lig_b, rec_b, sigma),
            min=0.0,
        ).mean()
        losses.append(ligand_inside_receptor + receptor_inside_ligand)
    if not losses:
        zero = pred_pos.new_tensor(0.0)
        return zero, {"intersection_graphs": 0.0}
    return torch.stack(losses).mean(), {"intersection_graphs": float(len(losses))}


def rt_supervision_terms(
    out: Dict[str, Tensor], target_R: Optional[Tensor], target_t: Optional[Tensor]
) -> tuple[Tensor, Tensor, Tensor, Dict[str, Tensor]]:
    zero = out["pred_pos"].new_tensor(0.0)
    pred_R = out.get("R_local", out["R"])
    pred_t = out.get("t_local", out["t"])
    if target_R is None or target_t is None or target_R.numel() == 0 or target_t.numel() == 0:
        nan = out["pred_pos"].new_tensor(float("nan"))
        metrics = {
            "rt_rot_err_deg_mean": nan,
            "rt_rot_err_deg_max": nan,
            "rt_trans_err_mean": nan,
            "rt_trans_err_max": nan,
            "pred_t_norm_mean": pred_t.norm(dim=-1).mean() if pred_t.numel() > 0 else nan,
            "target_t_norm_mean": nan,
        }
        return zero, zero, zero, metrics
    loss_t = F.mse_loss(pred_t, target_t)
    rot_err = rotation_geodesic(pred_R, target_R)
    loss_r = rot_err.pow(2).mean()
    trans_err = (pred_t - target_t).norm(dim=-1)
    metrics = {
        "rt_rot_err_deg_mean": rot_err.mean() * (180.0 / math.pi),
        "rt_rot_err_deg_max": rot_err.max(),
        "rt_trans_err_mean": trans_err.mean(),
        "rt_trans_err_max": trans_err.max(),
        "pred_t_norm_mean": pred_t.norm(dim=-1).mean(),
        "target_t_norm_mean": target_t.norm(dim=-1).mean(),
    }
    metrics["rt_rot_err_deg_max"] = metrics["rt_rot_err_deg_max"] * (180.0 / math.pi)
    return loss_t + loss_r, loss_t, loss_r, metrics


def rt_world_diagnostics(
    out: Dict[str, Tensor], target_R: Optional[Tensor], target_t: Optional[Tensor]
) -> Dict[str, Tensor]:
    nan = out["pred_pos"].new_tensor(float("nan"))
    if target_R is None or target_t is None or target_R.numel() == 0 or target_t.numel() == 0:
        return {
            "rt_world_rot_err_deg_mean": nan,
            "rt_world_trans_err_mean": nan,
            "rt_world_trans_err_max": nan,
            "pred_world_t_norm_mean": out["t"].norm(dim=-1).mean() if out["t"].numel() > 0 else nan,
            "target_world_t_norm_mean": nan,
        }
    rot_err = rotation_geodesic(out["R"], target_R)
    trans_err = (out["t"] - target_t).norm(dim=-1)
    return {
        "rt_world_rot_err_deg_mean": rot_err.mean() * (180.0 / math.pi),
        "rt_world_trans_err_mean": trans_err.mean(),
        "rt_world_trans_err_max": trans_err.max(),
        "pred_world_t_norm_mean": out["t"].norm(dim=-1).mean(),
        "target_world_t_norm_mean": target_t.norm(dim=-1).mean(),
    }


def rt_supervision_loss(out: Dict[str, Tensor], target_R: Optional[Tensor], target_t: Optional[Tensor]) -> Tensor:
    loss, _, _, _ = rt_supervision_terms(out, target_R, target_t)
    return loss


def keypoint_spread_loss(keypoints: Tensor, min_dist: float = 0.5) -> Tensor:
    if keypoints.size(1) < 2:
        return keypoints.new_tensor(0.0)
    d = torch.cdist(keypoints.float(), keypoints.float())
    eye = torch.eye(keypoints.size(1), device=keypoints.device, dtype=torch.bool).unsqueeze(0)
    d = d.masked_fill(eye, float("inf"))
    return F.relu(float(min_dist) - d).pow(2).mean().to(dtype=keypoints.dtype)


def compute_ot_emd(cost_mat: Tensor) -> tuple[Tensor, Tensor]:
    try:
        import ot
    except ImportError as exc:
        raise ImportError("contact/keypoint OT supervision requires POT: install the Python package `pot`.") from exc

    if cost_mat.ndim != 2 or cost_mat.size(0) == 0 or cost_mat.size(1) == 0:
        raise ValueError(f"OT cost matrix must be non-empty and two-dimensional, got {tuple(cost_mat.shape)}")
    if not bool(torch.isfinite(cost_mat).all()):
        raise FloatingPointError("OT cost matrix contains NaN or infinity")

    # POT's network simplex can report an unbounded problem when otherwise
    # valid squared-distance costs have a large numerical range. A positive
    # affine transform of every cost leaves the optimal transport plan
    # unchanged. Solve in normalized float64, then apply the resulting plan to
    # the original differentiable cost matrix below.
    cost_np = cost_mat.detach().double().cpu().numpy()
    cost_min = float(cost_np.min())
    cost_span = float(cost_np.max()) - cost_min
    if not math.isfinite(cost_min) or not math.isfinite(cost_span):
        raise FloatingPointError("OT cost matrix has a non-finite numerical range")
    solver_cost = cost_np - cost_min
    if cost_span > 0.0:
        solver_cost = solver_cost / cost_span
    a = np.ones(cost_mat.shape[0], dtype=np.float64) / float(cost_mat.shape[0])
    b = np.ones(cost_mat.shape[1], dtype=np.float64) / float(cost_mat.shape[1])
    plan_np = ot.emd(a=a, b=b, M=solver_cost, numItermax=10000)
    if not np.isfinite(plan_np).all():
        raise FloatingPointError("POT returned a non-finite transport plan")
    if not np.allclose(plan_np.sum(axis=1), a, rtol=1.0e-5, atol=1.0e-7) or not np.allclose(
        plan_np.sum(axis=0), b, rtol=1.0e-5, atol=1.0e-7
    ):
        raise RuntimeError("POT returned a transport plan with invalid marginals")
    plan = torch.tensor(plan_np, device=cost_mat.device, dtype=cost_mat.dtype, requires_grad=False)
    return (plan * cost_mat).sum(), plan


def contact_keypoint_ot_loss(
    out: Dict[str, Tensor],
    lig_pos: Tensor,
    lig_batch: Tensor,
    pocket_pos: Tensor,
    pocket_batch: Tensor,
    target_pos: Tensor,
    rec_all_atom_pos: list[Tensor],
    *,
    target_R: Optional[Tensor],
    target_t: Optional[Tensor],
    contact_cutoff: float = 4.0,
) -> tuple[Tensor, Dict[str, Tensor]]:
    def _zero_metrics(ref: Tensor) -> Dict[str, Tensor]:
        zero = ref.new_tensor(0.0)
        return {
            "loss_ot_lig": zero,
            "loss_ot_pocket": zero,
            "contact_atoms_mean": zero,
            "contact_graphs": zero,
        }

    if target_R is None or target_t is None or target_R.numel() == 0 or target_t.numel() == 0:
        zero = out["pred_pos"].new_tensor(0.0)
        return zero, _zero_metrics(zero)
    bsz = batch_size_from_batch(lig_batch, lig_pos.size(0))
    if bsz == 0:
        zero = out["pred_pos"].new_tensor(0.0)
        return zero, _zero_metrics(zero)

    pocket_center = out["pocket_center"]
    lig_keypoints = out["lig_keypoints"]
    pocket_keypoints = out["pocket_keypoints"]
    ot_losses = []
    losses_l = []
    losses_p = []
    contact_counts = []
    for b in range(int(bsz)):
        m_l = lig_batch == b
        if int(m_l.sum().item()) == 0 or b >= len(rec_all_atom_pos):
            continue
        rec_pos = rec_all_atom_pos[b].to(device=target_pos.device, dtype=target_pos.dtype)
        if rec_pos.numel() == 0:
            continue
        target_b = target_pos[m_l]
        contact_mask = torch.cdist(target_b.float(), rec_pos.float()).min(dim=1).values < float(contact_cutoff)
        if not bool(contact_mask.any()):
            continue
        anchors_world = target_b[contact_mask]
        anchors_pocket = anchors_world - pocket_center[b]
        anchors_lig = torch.matmul(anchors_pocket - target_t[b], target_R[b])
        cost_l = torch.cdist(anchors_lig.float(), lig_keypoints[b].float()).pow(2).to(dtype=lig_keypoints.dtype)
        cost_p = torch.cdist(anchors_pocket.float(), pocket_keypoints[b].float()).pow(2).to(dtype=pocket_keypoints.dtype)
        ot_loss_b, plan = compute_ot_emd(cost_l + cost_p)
        ot_losses.append(ot_loss_b)
        losses_l.append((plan * cost_l).sum())
        losses_p.append((plan * cost_p).sum())
        contact_counts.append(contact_mask.sum().to(dtype=target_pos.dtype))

    if not ot_losses:
        zero = out["pred_pos"].new_tensor(0.0)
        return zero, _zero_metrics(zero)
    loss = torch.stack(ot_losses).mean()
    l_lig = torch.stack(losses_l).mean()
    l_pocket = torch.stack(losses_p).mean()
    metrics = {
        "loss_ot_lig": l_lig,
        "loss_ot_pocket": l_pocket,
        "contact_atoms_mean": torch.stack(contact_counts).mean(),
        "contact_graphs": loss.new_tensor(float(len(contact_counts))),
    }
    return loss, metrics


def rt_initializer_loss(
    out: Dict[str, Tensor],
    lig_pos: Tensor,
    lig_batch: Tensor,
    pocket_pos: Tensor,
    pocket_batch: Tensor,
    target_pos: Tensor,
    *,
    rec_all_atom_pos: Optional[list[Tensor]] = None,
    target_R: Optional[Tensor] = None,
    target_t: Optional[Tensor] = None,
    target_R_world: Optional[Tensor] = None,
    target_t_world: Optional[Tensor] = None,
    lambda_ot: float = 0.0,
    lambda_pose: float = 1.0,
    lambda_rt: float = 0.0,
    lambda_spread: float = 0.01,
    lambda_intersection: float = 0.0,
    contact_cutoff: float = 4.0,
    spread_min_dist: float = 0.5,
    intersection_sigma: float = 8.0,
    intersection_surface_ct: float = 1.0,
) -> tuple[Tensor, Dict[str, Tensor]]:
    l_pose = pose_mse_loss(out["pred_pos"], target_pos, lig_batch)
    l_rt, l_rt_t, l_rt_r, rt_metrics = rt_supervision_terms(out, target_R, target_t)
    world_metrics = rt_world_diagnostics(out, target_R_world, target_t_world)
    if rec_all_atom_pos is not None and lambda_ot > 0:
        l_ot, ot_metrics = contact_keypoint_ot_loss(
            out,
            lig_pos,
            lig_batch,
            pocket_pos,
            pocket_batch,
            target_pos,
            rec_all_atom_pos,
            target_R=target_R,
            target_t=target_t,
            contact_cutoff=contact_cutoff,
        )
    else:
        l_ot = out["pred_pos"].new_tensor(0.0)
        ot_metrics = {
            "loss_ot_lig": l_ot,
            "loss_ot_pocket": l_ot,
            "contact_atoms_mean": l_ot,
            "contact_graphs": l_ot,
        }
    if lambda_intersection > 0:
        l_intersection, intersection_metrics = intersection_loss(
            out["pred_pos"],
            lig_batch,
            pocket_pos,
            pocket_batch,
            sigma=intersection_sigma,
            surface_ct=intersection_surface_ct,
        )
    else:
        l_intersection = out["pred_pos"].new_tensor(0.0)
        intersection_metrics = {"intersection_graphs": l_intersection}
    l_spread = keypoint_spread_loss(out["lig_keypoints"], spread_min_dist) + keypoint_spread_loss(
        out["pocket_keypoints"], spread_min_dist
    )
    loss = (
        float(lambda_ot) * l_ot
        + float(lambda_pose) * l_pose
        + float(lambda_rt) * l_rt
        + float(lambda_spread) * l_spread
        + float(lambda_intersection) * l_intersection
    )
    with torch.no_grad():
        rmsd = per_graph_rmsd(out["pred_pos"], target_pos, lig_batch)
    metrics = {
        "loss": loss.detach(),
        "loss_pose": l_pose.detach(),
        "loss_ot": l_ot.detach(),
        "loss_rt": l_rt.detach(),
        "loss_rt_t": l_rt_t.detach(),
        "loss_rt_r": l_rt_r.detach(),
        "loss_spread": l_spread.detach(),
        "loss_intersection": l_intersection.detach(),
        "rmsd_mean": rmsd.mean().detach(),
        "rmsd_lt_2_rate": (rmsd < 2.0).float().mean().detach(),
        "rmsd_lt_5_rate": (rmsd < 5.0).float().mean().detach(),
    }
    metrics.update({k: v.detach() for k, v in ot_metrics.items()})
    metrics.update(
        {
            k: v.detach() if isinstance(v, Tensor) else out["pred_pos"].new_tensor(float(v))
            for k, v in intersection_metrics.items()
        }
    )
    metrics.update({k: v.detach() for k, v in rt_metrics.items()})
    metrics.update({k: v.detach() for k, v in world_metrics.items()})
    return loss, metrics


def make_oracle_local_rt(
    lig_pos: Tensor,
    target_pos: Tensor,
    lig_batch: Tensor,
    pocket_pos: Tensor,
    pocket_batch: Tensor,
) -> tuple[Tensor, Tensor]:
    try:
        from .geometry import unweighted_kabsch
    except ImportError:
        from dockingV3.geometry import unweighted_kabsch

    bsz = max(batch_size_from_batch(lig_batch, lig_pos.size(0)), batch_size_from_batch(pocket_batch, pocket_pos.size(0)))
    lig_center = graph_mean(lig_pos, lig_batch, dim_size=bsz)
    pocket_center = graph_mean(pocket_pos, pocket_batch, dim_size=bsz)
    r_list = []
    t_list = []
    for b in range(int(bsz)):
        m = lig_batch == b
        if int(m.sum().item()) < 3:
            return lig_pos.new_empty(0, 3, 3), lig_pos.new_empty(0, 3)
        src = lig_pos[m] - lig_center[b]
        dst = target_pos[m] - pocket_center[b]
        r, t = unweighted_kabsch(src.unsqueeze(0), dst.unsqueeze(0))
        r_list.append(r.squeeze(0))
        t_list.append(t.squeeze(0))
    return torch.stack(r_list, dim=0), torch.stack(t_list, dim=0)


def make_oracle_rt(lig_pos: Tensor, target_pos: Tensor, lig_batch: Tensor) -> tuple[Tensor, Tensor]:
    try:
        from .geometry import unweighted_kabsch
    except ImportError:
        from dockingV3.geometry import unweighted_kabsch

    bsz = int(lig_batch.max().item()) + 1 if lig_batch.numel() > 0 else 1
    r_list = []
    t_list = []
    for b in range(bsz):
        m = lig_batch == b
        if int(m.sum().item()) < 3:
            return lig_pos.new_empty(0, 3, 3), lig_pos.new_empty(0, 3)
        r, t = unweighted_kabsch(lig_pos[m].unsqueeze(0), target_pos[m].unsqueeze(0))
        r_list.append(r.squeeze(0))
        t_list.append(t.squeeze(0))
    return torch.stack(r_list, dim=0), torch.stack(t_list, dim=0)
