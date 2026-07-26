from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor
from torch_scatter import scatter_sum


@dataclass
class CandidateMatch:
    """Permutation-invariant assignment between candidates and target configurations."""

    assignments: list[Tensor]
    selected_target_index: list[Tensor]
    cost_matrices: list[Tensor]
    matched_rmsd: Tensor
    expanded_target_pos: Tensor


def _dp_linear_assignment(cost: Tensor) -> tuple[Tensor, Tensor]:
    """Exact rectangular assignment for the small (<=10) IMP conformer sets.

    Assignment decisions are made on detached values; losses are later gathered
    from the original differentiable cost tensor.
    """
    if cost.ndim != 2 or cost.numel() == 0:
        empty = torch.empty(0, dtype=torch.long, device=cost.device)
        return empty, empty
    transpose = cost.size(0) > cost.size(1)
    work = cost.transpose(0, 1) if transpose else cost
    values = work.detach().float().cpu()
    rows, cols = values.shape
    states: dict[int, tuple[float, list[int]]] = {0: (0.0, [])}
    for row in range(rows):
        next_states: dict[int, tuple[float, list[int]]] = {}
        for mask, (value, path) in states.items():
            for col in range(cols):
                if mask & (1 << col):
                    continue
                next_mask = mask | (1 << col)
                next_value = value + float(values[row, col].item())
                if next_mask not in next_states or next_value < next_states[next_mask][0]:
                    next_states[next_mask] = (next_value, path + [col])
        states = next_states
    _, (_, columns) = min(states.items(), key=lambda item: item[1][0])
    row_index = torch.arange(rows, device=cost.device, dtype=torch.long)
    col_index = torch.tensor(columns, device=cost.device, dtype=torch.long)
    if transpose:
        return col_index, row_index
    return row_index, col_index


def match_rt_candidates(
    pred_b_pos: Tensor,
    molecule_a,
    molecule_b,
    targets: Sequence[Tensor],
) -> CandidateMatch:
    """Hungarian-style matching using B-pose RMSD in canonical A coordinates."""
    candidates = int(pred_b_pos.size(0))
    assignments: list[Tensor] = []
    selected: list[Tensor] = []
    costs: list[Tensor] = []
    matched_values: list[Tensor] = []
    expanded_targets: list[Tensor] = []

    for sample, target_set in enumerate(targets):
        a_start = int(molecule_a.ptr[sample].item())
        a_end = int(molecule_a.ptr[sample + 1].item())
        b_start = int(molecule_b.ptr[sample].item())
        b_end = int(molecule_b.ptr[sample + 1].item())
        n_a = a_end - a_start
        target_set = target_set.to(device=pred_b_pos.device, dtype=pred_b_pos.dtype)
        target_b = target_set[:, n_a:]
        pred_b = pred_b_pos[:, b_start:b_end]
        sq = (pred_b[:, None] - target_b[None]).pow(2).sum(dim=-1).mean(dim=-1)
        cost = sq.clamp_min(1.0e-12).sqrt()
        rows, cols = _dp_linear_assignment(cost)
        assignment = torch.stack([rows, cols], dim=-1)
        assignments.append(assignment)
        costs.append(cost)
        if rows.numel():
            matched_values.append(cost[rows, cols])

        selected_for_candidate = cost.argmin(dim=1)
        if rows.numel():
            selected_for_candidate = selected_for_candidate.clone()
            selected_for_candidate[rows] = cols
        selected.append(selected_for_candidate)
        for candidate in range(candidates):
            expanded_targets.append(target_set[selected_for_candidate[candidate]])

    matched = torch.cat(matched_values) if matched_values else pred_b_pos.new_zeros((0,))
    return CandidateMatch(
        assignments=assignments,
        selected_target_index=selected,
        cost_matrices=costs,
        matched_rmsd=matched,
        expanded_target_pos=torch.cat(expanded_targets, dim=0),
    )


def keypoint_spread_loss(points: Tensor, min_distance: float = 0.75) -> Tensor:
    if points.size(-2) < 2:
        return points.new_zeros(())
    flat = points.reshape(-1, points.size(-2), 3).float()
    distances = torch.cdist(flat, flat)
    eye = torch.eye(flat.size(1), device=flat.device, dtype=torch.bool)[None]
    distances = distances.masked_fill(eye, float("inf"))
    return F.relu(float(min_distance) - distances).pow(2).mean().to(points.dtype)


def candidate_diversity_loss(
    pred_b_pos: Tensor,
    molecule_b,
    sigma: float = 2.0,
) -> Tensor:
    if pred_b_pos.size(0) < 2:
        return pred_b_pos.new_zeros(())
    penalties: list[Tensor] = []
    for sample in range(int(molecule_b.num_graphs)):
        start = int(molecule_b.ptr[sample].item())
        end = int(molecule_b.ptr[sample + 1].item())
        poses = pred_b_pos[:, start:end]
        sq_rmsd = (poses[:, None] - poses[None]).pow(2).sum(dim=-1).mean(dim=-1)
        keep = ~torch.eye(poses.size(0), device=poses.device, dtype=torch.bool)
        penalties.append(torch.exp(-sq_rmsd[keep] / float(sigma * sigma)).mean())
    return torch.stack(penalties).mean() if penalties else pred_b_pos.new_zeros(())


def rt_set_loss(
    rt_output: dict[str, Tensor],
    molecule_a,
    molecule_b,
    targets: Sequence[Tensor],
    *,
    spread_min_distance: float = 0.75,
    diversity_sigma: float = 2.0,
) -> tuple[Tensor, dict[str, Tensor], CandidateMatch]:
    match = match_rt_candidates(rt_output["pred_b_pos"], molecule_a, molecule_b, targets)
    pose = match.matched_rmsd.mean() if match.matched_rmsd.numel() else rt_output["pred_b_pos"].new_zeros(())
    spread_a = keypoint_spread_loss(rt_output["target_keypoints_a"], spread_min_distance)
    spread_b = keypoint_spread_loss(rt_output["source_keypoints_b"], spread_min_distance)
    diversity = candidate_diversity_loss(rt_output["pred_b_pos"], molecule_b, diversity_sigma)
    total = pose + 0.02 * (spread_a + spread_b) + 0.05 * diversity
    return total, {
        "loss_rt_pose": pose,
        "loss_keypoint_spread_a": spread_a,
        "loss_keypoint_spread_b": spread_b,
        "loss_candidate_diversity": diversity,
        "rt_matched_rmsd": pose.detach(),
    }, match


def _detached_uniform_transport(cost: Tensor, iterations: int = 30, epsilon: float = 0.5) -> Tensor:
    """Stable small entropic OT solver with uniform marginals.

    IMP anchor costs can be large at initialization.  The former probability-
    domain Sinkhorn implementation repeatedly divided by kernels close to
    1e-12, which made the scaling vectors overflow and produced a NaN plan.
    Keeping all Sinkhorn updates in the log domain avoids that failure.  The
    final plan remains detached, as in the dockingV3 OT supervision.
    """
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return cost.detach().clone()
    log_kernel = -cost.detach().float() / float(epsilon)
    log_a = log_kernel.new_full((rows,), -torch.log(log_kernel.new_tensor(float(rows))))
    log_b = log_kernel.new_full((cols,), -torch.log(log_kernel.new_tensor(float(cols))))
    log_u = torch.zeros_like(log_a)
    log_v = torch.zeros_like(log_b)
    for _ in range(int(iterations)):
        log_u = log_a - torch.logsumexp(log_kernel + log_v[None, :], dim=1)
        log_v = log_b - torch.logsumexp(log_kernel + log_u[:, None], dim=0)
    log_plan = log_u[:, None] + log_kernel + log_v[None, :]
    return log_plan.exp().to(cost.dtype).detach()


def joint_contact_anchor_loss(
    rt_output: dict[str, Tensor],
    match: CandidateMatch,
    molecule_a,
    molecule_b,
    targets: Sequence[Tensor],
    *,
    contact_cutoff: float = 4.5,
) -> Tensor:
    """Jointly supervise B-source and A-side virtual target keypoints.

    Target anchors are contact B atoms represented once in isolated-B space and
    once at their final canonical target positions around A.
    """
    losses: list[Tensor] = []
    candidates = int(rt_output["R"].size(1))
    for sample, target_set in enumerate(targets):
        a_start = int(molecule_a.ptr[sample].item())
        a_end = int(molecule_a.ptr[sample + 1].item())
        b_start = int(molecule_b.ptr[sample].item())
        b_end = int(molecule_b.ptr[sample + 1].item())
        n_a = a_end - a_start
        # Keypoint heads operate in separately centered local frames.  Contact
        # anchors must use those same frames; comparing them to raw XYZ/world
        # coordinates would silently inject arbitrary file translations.
        source_b = molecule_b.pos[b_start:b_end] - rt_output["center_b"][sample]
        target_set = target_set.to(device=source_b.device, dtype=source_b.dtype)
        for candidate in range(candidates):
            target = target_set[match.selected_target_index[sample][candidate]]
            target_a = target[:n_a]
            target_b = target[n_a:]
            nearest = torch.cdist(target_b.float(), target_a.float()).min(dim=1).values
            contact = nearest < float(contact_cutoff)
            if not bool(contact.any()):
                count = min(int(rt_output["source_keypoints_b"].size(2)), target_b.size(0))
                contact[nearest.topk(count, largest=False).indices] = True
            true_source = source_b[contact]
            true_target = target_b[contact] - rt_output["center_a"][sample]
            pred_source = rt_output["source_keypoints_b"][sample, candidate]
            pred_target = rt_output["target_keypoints_a"][sample, candidate]
            cost_source = torch.cdist(true_source.float(), pred_source.float()).pow(2)
            cost_target = torch.cdist(true_target.float(), pred_target.float()).pow(2)
            cost = (cost_source + cost_target).to(pred_source.dtype)
            plan = _detached_uniform_transport(cost)
            losses.append((plan * cost).sum())
    return torch.stack(losses).mean() if losses else rt_output["pred_b_pos"].new_zeros(())


def refinement_loss(
    refined_output: dict[str, Tensor],
    joint: dict[str, Tensor],
    target_pos: Tensor,
    *,
    unmasked_weight: float = 0.25,
    clash_distance: float = 0.8,
) -> tuple[Tensor, dict[str, Tensor]]:
    pred = refined_output["refined_pos"]
    target_pos = target_pos.to(device=pred.device, dtype=pred.dtype)
    graph_batch = joint["graph_batch"]
    mask = refined_output["coord_mask"]
    size = int(joint["proposal_per_graph"].numel())

    node_error = F.smooth_l1_loss(pred, target_pos, reduction="none").mean(dim=-1)
    weight = torch.where(mask, node_error.new_ones(mask.shape), node_error.new_full(mask.shape, float(unmasked_weight)))
    sums = scatter_sum(node_error * weight, graph_batch, dim=0, dim_size=size)
    counts = scatter_sum(weight, graph_batch, dim=0, dim_size=size).clamp_min(1.0)
    coordinate = (sums / counts).mean()

    intra_losses: list[Tensor] = []
    inter_losses: list[Tensor] = []
    clash_losses: list[Tensor] = []
    segment = joint["segment"]
    for graph_id in range(size):
        graph = graph_batch == graph_id
        a = graph & (segment == 0)
        b = graph & (segment == 1)
        pred_a, pred_b = pred[a], pred[b]
        target_a, target_b = target_pos[a], target_pos[b]
        if pred_a.size(0) > 1:
            intra_losses.append(F.smooth_l1_loss(torch.cdist(pred_a, pred_a), torch.cdist(target_a, target_a)))
        if pred_b.size(0) > 1:
            intra_losses.append(F.smooth_l1_loss(torch.cdist(pred_b, pred_b), torch.cdist(target_b, target_b)))
        if pred_a.numel() and pred_b.numel():
            cross = torch.cdist(pred_a, pred_b)
            target_cross = torch.cdist(target_a, target_b)
            interface_weight = torch.where(target_cross < 6.0, target_cross.new_tensor(2.0), target_cross.new_tensor(0.25))
            inter_losses.append((F.smooth_l1_loss(cross, target_cross, reduction="none") * interface_weight).mean())
            clash_losses.append(F.relu(float(clash_distance) - cross).pow(2).mean())
    intra = torch.stack(intra_losses).mean() if intra_losses else pred.new_zeros(())
    inter = torch.stack(inter_losses).mean() if inter_losses else pred.new_zeros(())
    clash = torch.stack(clash_losses).mean() if clash_losses else pred.new_zeros(())
    total = coordinate + 0.5 * intra + inter + 0.1 * clash

    graph_sq = scatter_sum((pred - target_pos).pow(2).sum(dim=-1), graph_batch, dim=0, dim_size=size)
    graph_n = scatter_sum(torch.ones_like(graph_batch, dtype=pred.dtype), graph_batch, dim=0, dim_size=size)
    rmsd = (graph_sq / graph_n.clamp_min(1.0)).clamp_min(0).sqrt().mean()
    return total, {
        "loss_refine_coord": coordinate,
        "loss_refine_intra_dist": intra,
        "loss_refine_inter_dist": inter,
        "loss_refine_clash": clash,
        "refined_rmsd": rmsd.detach(),
    }
