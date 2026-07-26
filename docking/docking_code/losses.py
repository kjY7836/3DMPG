from __future__ import annotations

from typing import Any, Dict, List, Tuple

import torch
import torch.nn.functional as F
from torch import Tensor

from docking.code.cross_interface import distance_to_bin


def _holo_pair_distance_targets(
    out: Dict[str, Any],
    holo_lig_pos: Tensor,
    holo_pocket_pos: Tensor,
    contact_cutoff: float,
    num_dist_bins: int,
    d_max: float,
) -> Tuple[Tensor, Tensor]:
    li = out["pair_lig_index"]
    pj = out["pair_poc_index"]
    if li.numel() == 0:
        dev = holo_lig_pos.device
        return torch.empty(0, device=dev), torch.empty(0, dtype=torch.long, device=dev)
    d = (holo_lig_pos[li] - holo_pocket_pos[pj]).norm(dim=-1)
    c = (d < float(contact_cutoff)).float()
    bins = distance_to_bin(d, num_bins=int(num_dist_bins), d_max=float(d_max))
    return c, bins


def _holo_distance_matrix_loss_per_graph(pred: Tensor, holo: Tensor, batch: Tensor, bsz: int) -> Tensor:
    ls = []
    for b in range(bsz):
        m = batch == b
        if int(m.sum().item()) < 2:
            ls.append(torch.tensor(0.0, device=pred.device))
            continue
        pd = torch.cdist(pred[m], pred[m], p=2)
        hd = torch.cdist(holo[m], holo[m], p=2)
        ls.append(F.smooth_l1_loss(pd.float(), hd.float(), beta=1.0))
    if not ls:
        return torch.zeros(bsz, device=pred.device)
    return torch.stack(ls)


def _coord_loss_per_graph(pred: Tensor, holo: Tensor, batch: Tensor, bsz: int, beta: float) -> Tensor:
    ls = []
    smooth_beta = max(float(beta), 1e-6)
    for b in range(bsz):
        m = batch == b
        if not m.any():
            ls.append(torch.tensor(0.0, device=pred.device))
            continue
        ls.append(F.smooth_l1_loss(pred[m].float(), holo[m].float(), beta=smooth_beta, reduction="mean"))
    if not ls:
        return torch.zeros(bsz, device=pred.device)
    return torch.stack(ls)


def _cross_distance_matrix_loss_per_graph(
    pred_lig_pos: Tensor,
    holo_lig_pos: Tensor,
    holo_pocket_pos: Tensor,
    lig_batch: Tensor,
    pocket_batch: Tensor,
    bsz: int,
    dist_threshold: float,
) -> Tensor:
    ls = []
    thr = float(dist_threshold)
    for b in range(bsz):
        ml = lig_batch == b
        mp = pocket_batch == b
        if not ml.any() or not mp.any():
            ls.append(torch.tensor(0.0, device=pred_lig_pos.device))
            continue
        target = torch.cdist(holo_lig_pos[ml], holo_pocket_pos[mp], p=2)
        pred = torch.cdist(pred_lig_pos[ml], holo_pocket_pos[mp], p=2)
        mask = target > 1e-6
        if thr > 0.0:
            mask = mask & (target < thr)
        if not mask.any():
            ls.append(torch.tensor(0.0, device=pred_lig_pos.device))
            continue
        ls.append(F.mse_loss(pred[mask].float(), target[mask].float(), reduction="mean"))
    if not ls:
        return torch.zeros(bsz, device=pred_lig_pos.device)
    return torch.stack(ls)


def _aggregate_refine_candidate_losses(
    per_total: Tensor,
    per_cross: Tensor,
    per_holo: Tensor,
    complex_index: Tensor | None,
    is_native: Tensor | None,
    mode: str,
    softmin_tau: float,
) -> Tuple[Tensor, Tensor, Tensor]:
    if per_total.numel() == 0:
        z = per_total.sum()
        return z, z, z
    if complex_index is None or complex_index.numel() != per_total.numel():
        return per_total.mean(), per_cross.mean(), per_holo.mean()
    mname = str(mode).strip().lower()
    if mname not in ("mean", "min", "softmin"):
        raise ValueError(f"unknown refine candidate loss mode={mode!r}")
    native = (
        is_native.to(device=per_total.device, dtype=torch.bool).view(-1)
        if is_native is not None and is_native.numel() == per_total.numel()
        else torch.zeros_like(per_total, dtype=torch.bool)
    )
    gid = complex_index.to(device=per_total.device, dtype=torch.long).view(-1)
    loss_terms = []
    cross_terms = []
    holo_terms = []
    tau = max(float(softmin_tau), 1e-6)
    for u in torch.unique(gid).tolist():
        group = gid == int(u)
        cand = group & (~native)
        if not cand.any():
            cand = group
        lt = per_total[cand]
        lc = per_cross[cand]
        lh = per_holo[cand]
        if lt.numel() == 0:
            continue
        if mname == "mean":
            loss_terms.append(lt.mean())
            cross_terms.append(lc.mean())
            holo_terms.append(lh.mean())
        elif mname == "min":
            idx = torch.argmin(lt.detach())
            loss_terms.append(lt[idx])
            cross_terms.append(lc[idx])
            holo_terms.append(lh[idx])
        else:
            w = torch.softmax((-lt.detach().float()) / tau, dim=0).to(dtype=lt.dtype)
            loss_terms.append((w * lt).sum())
            cross_terms.append((w * lc).sum())
            holo_terms.append((w * lh).sum())
    if not loss_terms:
        return per_total.mean(), per_cross.mean(), per_holo.mean()
    return torch.stack(loss_terms).mean(), torch.stack(cross_terms).mean(), torch.stack(holo_terms).mean()


def _aggregate_masked_refine_values(
    values: Tensor,
    mask: Tensor,
    complex_index: Tensor | None,
    mode: str,
    softmin_tau: float,
) -> Tensor:
    if values.numel() == 0:
        return values.sum()
    mask = mask.to(device=values.device, dtype=torch.bool).view(-1)
    if mask.numel() != values.numel() or not mask.any():
        return values.sum() * 0.0
    mname = str(mode).strip().lower()
    if mname not in ("mean", "min", "softmin"):
        raise ValueError(f"unknown refine candidate loss mode={mode!r}")
    if complex_index is None or complex_index.numel() != values.numel():
        vv = values[mask]
        if mname == "mean":
            return vv.mean()
        if mname == "min":
            return vv[torch.argmin(vv.detach())]
        w = torch.softmax((-vv.detach().float()) / max(float(softmin_tau), 1e-6), dim=0).to(dtype=vv.dtype)
        return (w * vv).sum()
    gid = complex_index.to(device=values.device, dtype=torch.long).view(-1)
    terms = []
    tau = max(float(softmin_tau), 1e-6)
    for u in torch.unique(gid[mask]).tolist():
        mm = mask & (gid == int(u))
        vv = values[mm]
        if vv.numel() == 0:
            continue
        if mname == "mean":
            terms.append(vv.mean())
        elif mname == "min":
            terms.append(vv[torch.argmin(vv.detach())])
        else:
            w = torch.softmax((-vv.detach().float()) / tau, dim=0).to(dtype=vv.dtype)
            terms.append((w * vv).sum())
    if not terms:
        return values.sum() * 0.0
    return torch.stack(terms).mean()


def _soft_cap_loss(values: Tensor, cap: float) -> Tensor:
    cap_v = float(cap)
    if cap_v <= 0.0:
        return values
    return cap_v * torch.log1p(torch.clamp(values, min=0.0) / cap_v)


def _aux_distance_prediction_loss(
    pred: Tensor | None,
    target: Tensor | None,
    norm: float,
    cap: float,
    *,
    mse: bool = False,
    fallback: Tensor | None = None,
) -> Tensor:
    if pred is None or target is None or pred.numel() == 0 or target.numel() != pred.numel():
        if pred is not None:
            return pred.sum() * 0.0
        if target is not None:
            return target.sum() * 0.0
        if fallback is not None:
            return fallback.sum() * 0.0
        return torch.tensor(0.0)
    denom = max(float(norm), 1e-6)
    cap_v = float(cap)
    pp = torch.nan_to_num(pred.float(), nan=cap_v if cap_v > 0.0 else denom, posinf=cap_v if cap_v > 0.0 else denom, neginf=0.0)
    tt = torch.nan_to_num(target.float(), nan=cap_v if cap_v > 0.0 else denom, posinf=cap_v if cap_v > 0.0 else denom, neginf=0.0)
    finite = torch.isfinite(pp) & torch.isfinite(tt)
    if not finite.any():
        return pred.sum() * 0.0
    pp = pp[finite].clamp(min=0.0)
    tt = tt[finite].clamp(min=0.0)
    if cap_v > 0.0:
        pp = pp.clamp(max=cap_v)
        tt = tt.clamp(max=cap_v)
    pp = pp / denom
    tt = tt / denom
    if mse:
        return F.mse_loss(pp, tt, reduction="mean")
    return F.smooth_l1_loss(pp, tt, beta=1.0 / denom, reduction="mean")


def pose_score_loss(
    out: Dict[str, Any],
    labels: Tensor,
    holo_lig_pos: Tensor,
    holo_pocket_pos: Tensor,
    rmsd: Tensor | None = None,
    complex_ids: List[str] | None = None,
    complex_index: Tensor | None = None,
    is_native: Tensor | None = None,
    pos_weight: float = 1.0,
    lambda_bce: float = 0.05,
    lambda_soft: float = 0.3,
    lambda_rank_pair: float = 1.0,
    lambda_rank_list: float = 1.5,
    lambda_native_top1: float = 0.0,
    lambda_best_rmsd_top1: float = 0.0,
    lambda_rmsd_reg: float = 0.0,
    rmsd_reg_max: float = 20.0,
    soft_tau: float = 2.0,
    list_tau: float = 1.5,
    rank_margin: float = 0.2,
    rank_rmsd_gap: float = 0.5,
    rank_pair_focus_rmsd: float = 0.0,
    lambda_contact: float = 0.2,
    lambda_dist: float = 0.2,
    lambda_cross_dist: float = 0.0,
    geom_rmsd_cutoff: float = 0.0,
    geom_rmsd_tau: float = 2.0,
    contact_cutoff: float = 4.5,
    dist_dmax: float = 8.0,
) -> Tuple[Tensor, Dict[str, float]]:
    logits = out["pose_score_logits"]
    pw = torch.tensor(float(max(pos_weight, 1e-6)), device=logits.device)
    l_bce = F.binary_cross_entropy_with_logits(logits, labels, pos_weight=pw)
    l_soft = torch.tensor(0.0, device=logits.device)
    l_rank_pair = torch.tensor(0.0, device=logits.device)
    l_rank_list = torch.tensor(0.0, device=logits.device)
    l_best_rmsd_top1 = torch.tensor(0.0, device=logits.device)
    l_rmsd_reg = torch.tensor(0.0, device=logits.device)
    if rmsd is not None and rmsd.numel() == logits.numel():
        # AMP 下 pose logits 常为 fp16，BCE/排序数值过小或不稳定；统一在 fp32 上算 soft/rank 分支
        logits_sr = logits.float()
        rmsd_sr = rmsd.float()
        tau = max(float(soft_tau), 1e-6)
        q = torch.exp(-torch.clamp(rmsd_sr, min=0.0) / tau)
        q = torch.clamp(q, 0.0, 1.0)
        l_soft = F.binary_cross_entropy_with_logits(logits_sr, q)
        grouped_ids: List[int] | None = None
        if complex_index is not None and complex_index.numel() == logits.numel():
            grouped_ids = [int(x) for x in complex_index.detach().cpu().tolist()]
        elif complex_ids is not None and len(complex_ids) == int(logits.numel()):
            id2idx: Dict[str, int] = {}
            grouped_ids = []
            for x in complex_ids:
                key = str(x)
                if key not in id2idx:
                    id2idx[key] = len(id2idx)
                grouped_ids.append(id2idx[key])
        if grouped_ids is not None:
            pair_losses = []
            s = logits_sr
            gap = float(rank_rmsd_gap)
            m = float(rank_margin)
            focus = float(rank_pair_focus_rmsd)
            for i in range(len(grouped_ids)):
                for j in range(i + 1, len(grouped_ids)):
                    if grouped_ids[i] != grouped_ids[j]:
                        continue
                    ri, rj = rmsd_sr[i], rmsd_sr[j]
                    if focus > 0.0 and float(torch.minimum(ri, rj).item()) > focus:
                        continue
                    # 先要求 RMSD 至少相差 gap，避免噪声对；若组内 spread < gap 则退化为严格 ri<rj 的成对排序
                    if ri + gap <= rj:
                        pair_losses.append(F.relu(m + s[j] - s[i]))
                    elif rj + gap <= ri:
                        pair_losses.append(F.relu(m + s[i] - s[j]))
                    elif ri < rj:
                        pair_losses.append(F.relu(m + s[j] - s[i]))
                    elif rj < ri:
                        pair_losses.append(F.relu(m + s[i] - s[j]))
            if pair_losses:
                l_rank_pair = torch.stack(pair_losses).mean()
            list_losses = []
            ltau = max(float(list_tau), 1e-6)
            uniq = sorted(set(grouped_ids))
            gid = torch.tensor(grouped_ids, device=logits.device, dtype=torch.long)
            for u in uniq:
                mm = gid == int(u)
                if int(mm.sum().item()) < 2:
                    continue
                ls = logits_sr[mm]
                lr = rmsd_sr[mm]
                target = torch.softmax(-torch.clamp(lr, min=0.0) / ltau, dim=0)
                pred = torch.log_softmax(ls, dim=0)
                list_losses.append(F.kl_div(pred, target, reduction="batchmean"))
            if list_losses:
                l_rank_list = torch.stack(list_losses).mean()
            if float(lambda_best_rmsd_top1) > 0.0:
                best_terms: List[Tensor] = []
                for u in uniq:
                    mm = gid == int(u)
                    if int(mm.sum().item()) < 2:
                        continue
                    ls = logits_sr[mm]
                    lr = rmsd_sr[mm]
                    if not torch.isfinite(ls).all() or not torch.isfinite(lr).all():
                        continue
                    rel = int(torch.argmin(lr).item())
                    tgt = torch.tensor([rel], device=logits.device, dtype=torch.long)
                    best_terms.append(F.cross_entropy(ls.unsqueeze(0), tgt))
                if best_terms:
                    l_best_rmsd_top1 = torch.stack(best_terms).mean()
        pred_rmsd = out.get("pose_rmsd_log1p_pred")
        if float(lambda_rmsd_reg) > 0.0 and pred_rmsd is not None and pred_rmsd.numel() == logits.numel():
            target_log = torch.log1p(torch.clamp(rmsd_sr, min=0.0, max=float(max(rmsd_reg_max, 1e-6))))
            l_rmsd_reg = F.smooth_l1_loss(pred_rmsd.float(), target_log)
    l_contact = torch.tensor(0.0, device=logits.device)
    l_dist = torch.tensor(0.0, device=logits.device)
    l_cross_dist = torch.tensor(0.0, device=logits.device)
    l_native_top1 = torch.tensor(0.0, device=logits.device)
    grouped_for_native: List[int] | None = None
    if complex_index is not None and complex_index.numel() == logits.numel():
        grouped_for_native = [int(x) for x in complex_index.detach().cpu().tolist()]
    elif complex_ids is not None and len(complex_ids) == int(logits.numel()):
        id2idx2: Dict[str, int] = {}
        grouped_for_native = []
        for x in complex_ids:
            key = str(x)
            if key not in id2idx2:
                id2idx2[key] = len(id2idx2)
            grouped_for_native.append(id2idx2[key])
    if (
        float(lambda_native_top1) > 0.0
        and is_native is not None
        and is_native.numel() == logits.numel()
        and grouped_for_native is not None
    ):
        logits_n = logits.float()
        nat = is_native.float().view(-1)
        gid_tensor = torch.tensor(grouped_for_native, device=logits.device, dtype=torch.long)
        ce_terms: List[Tensor] = []
        uniq = torch.unique(gid_tensor)
        for u in uniq.tolist():
            mm = gid_tensor == int(u)
            if int(mm.sum().item()) < 2:
                continue
            ls = logits_n[mm]
            nm = nat[mm]
            if float(nm.sum().item()) < 0.5:
                continue
            rel = int(torch.argmax(nm).item())
            tgt = torch.tensor([rel], device=logits.device, dtype=torch.long)
            ce_terms.append(F.cross_entropy(ls.unsqueeze(0), tgt))
        if ce_terms:
            l_native_top1 = torch.stack(ce_terms).mean()

    def _pair_geom_weight() -> Tensor | None:
        if rmsd is None or rmsd.numel() != logits.numel() or out.get("pair_batch") is None:
            return None
        bpair = out["pair_batch"]
        if bpair.numel() == 0:
            return None
        rr = rmsd.float()[bpair.long()].clamp(min=0.0)
        tau_g = max(float(geom_rmsd_tau), 1e-6)
        w = torch.exp(-rr / tau_g)
        if float(geom_rmsd_cutoff) > 0.0:
            w = torch.where(rr <= float(geom_rmsd_cutoff), w, torch.zeros_like(w))
        return torch.clamp(w, 0.0, 1.0)

    geom_w = _pair_geom_weight()

    if out["contact_logits"].numel() > 0:
        tgt_contact, tgt_bin = _holo_pair_distance_targets(
            out,
            holo_lig_pos,
            holo_pocket_pos,
            contact_cutoff=contact_cutoff,
            num_dist_bins=out["dist_logits"].size(-1),
            d_max=dist_dmax,
        )
        lc = F.binary_cross_entropy_with_logits(out["contact_logits"], tgt_contact, reduction="none")
        if geom_w is not None and geom_w.numel() == lc.numel() and float(geom_w.sum().item()) > 1e-8:
            l_contact = (lc * geom_w).sum() / geom_w.sum().clamp(min=1e-8)
        else:
            l_contact = lc.mean()
    if out["dist_logits"].numel() > 0:
        if "tgt_bin" not in locals():
            _, tgt_bin = _holo_pair_distance_targets(
                out,
                holo_lig_pos,
                holo_pocket_pos,
                contact_cutoff=contact_cutoff,
                num_dist_bins=out["dist_logits"].size(-1),
                d_max=dist_dmax,
            )
        ld = F.cross_entropy(out["dist_logits"], tgt_bin, reduction="none")
        if geom_w is not None and geom_w.numel() == ld.numel() and float(geom_w.sum().item()) > 1e-8:
            l_dist = (ld * geom_w).sum() / geom_w.sum().clamp(min=1e-8)
        else:
            l_dist = ld.mean()
    if float(lambda_cross_dist) > 0.0 and out.get("cross_dist_pred") is not None and out["cross_dist_pred"].numel() > 0:
        li = out["pair_lig_index"]
        pj = out["pair_poc_index"]
        tgt_cross_dist = (holo_lig_pos[li] - holo_pocket_pos[pj]).norm(dim=-1).float()
        tgt_cross_dist = torch.clamp(tgt_cross_dist, min=0.0, max=float(dist_dmax))
        pred_cross_dist = torch.clamp(out["cross_dist_pred"].float(), min=0.0, max=float(dist_dmax))
        lcd = F.smooth_l1_loss(pred_cross_dist / float(dist_dmax), tgt_cross_dist / float(dist_dmax), reduction="none")
        if geom_w is not None and geom_w.numel() == lcd.numel() and float(geom_w.sum().item()) > 1e-8:
            l_cross_dist = (lcd * geom_w).sum() / geom_w.sum().clamp(min=1e-8)
        else:
            l_cross_dist = lcd.mean()
    loss = (
        float(lambda_bce) * l_bce
        + float(lambda_soft) * l_soft
        + float(lambda_rank_pair) * l_rank_pair
        + float(lambda_rank_list) * l_rank_list
        + float(lambda_native_top1) * l_native_top1
        + float(lambda_best_rmsd_top1) * l_best_rmsd_top1
        + float(lambda_rmsd_reg) * l_rmsd_reg
        + float(lambda_contact) * l_contact
        + float(lambda_dist) * l_dist
        + float(lambda_cross_dist) * l_cross_dist
    )
    md = {
        "loss_bce": float(l_bce.item()),
        "loss_main": float(l_bce.item()),
        "loss_soft": float(l_soft.item()),
        "loss_rank_pair": float(l_rank_pair.item()),
        "loss_rank_list": float(l_rank_list.item()),
        "loss_native_top1": float(l_native_top1.item()),
        "loss_best_rmsd_top1": float(l_best_rmsd_top1.item()),
        "loss_rmsd_reg": float(l_rmsd_reg.item()),
        "loss_contact": float(l_contact.item()),
        "loss_dist": float(l_dist.item()),
        "loss_cross_dist": float(l_cross_dist.item()),
    }
    return loss, md


def pose_refine_loss(
    out: Dict[str, Any],
    holo_pos: Tensor,
    holo_pocket_pos: Tensor,
    lig_batch: Tensor,
    pocket_batch: Tensor,
    bsz: int,
    complex_index: Tensor | None = None,
    is_native: Tensor | None = None,
    lambda_cross_matrix: float = 1.0,
    lambda_holo_matrix: float = 1.0,
    lambda_coord: float = 0.0,
    lambda_native_keep: float = 0.0,
    coord_loss_beta: float = 1.0,
    input_rmsd: Tensor | None = None,
    near_rmsd_cutoff: float = 6.0,
    lambda_far_refine: float = 0.0,
    far_loss_cap: float = 50.0,
    cross_dist_threshold: float = 8.0,
    candidate_loss_mode: str = "softmin",
    softmin_tau: float = 100.0,
    lambda_aux_cross_dist: float = 0.0,
    lambda_aux_holo_dist: float = 0.0,
    aux_cross_dist_norm: float = 8.0,
    aux_holo_dist_norm: float = 20.0,
    aux_holo_dist_cap: float = 20.0,
) -> Tuple[Tensor, Dict[str, float]]:
    pred = out["lig_pos_refined"]
    per_cross_matrix = _cross_distance_matrix_loss_per_graph(
        pred,
        holo_pos,
        holo_pocket_pos,
        lig_batch,
        pocket_batch,
        bsz,
        dist_threshold=cross_dist_threshold,
    )
    per_holo_matrix = _holo_distance_matrix_loss_per_graph(pred, holo_pos, lig_batch, bsz)
    per_coord = _coord_loss_per_graph(pred, holo_pos, lig_batch, bsz, beta=coord_loss_beta)
    per_total = (
        float(lambda_cross_matrix) * per_cross_matrix
        + float(lambda_holo_matrix) * per_holo_matrix
        + float(lambda_coord) * per_coord
    )
    use_rmsd_bucket = input_rmsd is not None and input_rmsd.numel() == per_total.numel()
    if use_rmsd_bucket:
        native = (
            is_native.to(device=per_total.device, dtype=torch.bool).view(-1)
            if is_native is not None and is_native.numel() == per_total.numel()
            else torch.zeros_like(per_total, dtype=torch.bool)
        )
        inp = input_rmsd.to(device=per_total.device, dtype=per_total.dtype).view(-1)
        decoy = ~native
        near = decoy & (inp <= float(near_rmsd_cutoff))
        far = decoy & (inp > float(near_rmsd_cutoff))
        native_refine = native & (float(lambda_native_keep) > 0.0)
        refine_mask = near | native_refine
        near_loss = _aggregate_masked_refine_values(
            per_total,
            refine_mask,
            complex_index=complex_index,
            mode=candidate_loss_mode,
            softmin_tau=softmin_tau,
        )
        far_loss_raw = _aggregate_masked_refine_values(
            _soft_cap_loss(per_total, float(far_loss_cap)),
            far,
            complex_index=complex_index,
            mode="mean",
            softmin_tau=softmin_tau,
        )
        loss = near_loss + float(lambda_far_refine) * far_loss_raw
        l_cross_matrix = _aggregate_masked_refine_values(
            per_cross_matrix,
            refine_mask,
            complex_index=complex_index,
            mode=candidate_loss_mode,
            softmin_tau=softmin_tau,
        )
        l_holo_matrix = _aggregate_masked_refine_values(
            per_holo_matrix,
            refine_mask,
            complex_index=complex_index,
            mode=candidate_loss_mode,
            softmin_tau=softmin_tau,
        )
        l_coord = _aggregate_masked_refine_values(
            per_coord,
            refine_mask,
            complex_index=complex_index,
            mode=candidate_loss_mode,
            softmin_tau=softmin_tau,
        )
        l_far_raw = _aggregate_masked_refine_values(
            per_total,
            far,
            complex_index=complex_index,
            mode="mean",
            softmin_tau=softmin_tau,
        )
        l_near = near_loss
        n_near = int(near.sum().detach().item())
        n_far = int(far.sum().detach().item())
        n_refine = int(refine_mask.sum().detach().item())
    else:
        loss, l_cross_matrix, l_holo_matrix = _aggregate_refine_candidate_losses(
            per_total,
            per_cross_matrix,
            per_holo_matrix,
            complex_index=complex_index,
            is_native=is_native,
            mode=candidate_loss_mode,
            softmin_tau=softmin_tau,
        )
        _, l_coord, _ = _aggregate_refine_candidate_losses(
            per_total,
            per_coord,
            per_coord,
            complex_index=complex_index,
            is_native=is_native,
            mode=candidate_loss_mode,
            softmin_tau=softmin_tau,
        )
        l_near = loss
        l_far_raw = pred.new_tensor(0.0)
        far_loss_raw = pred.new_tensor(0.0)
        n_near = 0
        n_far = 0
        n_refine = int(per_total.numel())
    l_native_keep = pred.new_tensor(0.0)
    if (
        float(lambda_native_keep) > 0.0
        and is_native is not None
        and is_native.numel() == per_coord.numel()
    ):
        native = is_native.to(device=per_coord.device, dtype=torch.bool).view(-1)
        if native.any():
            l_native_keep = per_coord[native].mean()
            loss = loss + float(lambda_native_keep) * l_native_keep
    l_aux_cross = _aux_distance_prediction_loss(
        out.get("aux_cross_dist_pred"),
        out.get("aux_cross_dist_target"),
        norm=aux_cross_dist_norm,
        cap=aux_cross_dist_norm,
        mse=True,
        fallback=pred,
    )
    l_aux_holo = _aux_distance_prediction_loss(
        out.get("aux_holo_dist_pred"),
        out.get("aux_holo_dist_target"),
        norm=aux_holo_dist_norm,
        cap=aux_holo_dist_cap,
        mse=False,
        fallback=pred,
    )
    loss = loss + float(lambda_aux_cross_dist) * l_aux_cross + float(lambda_aux_holo_dist) * l_aux_holo
    md = {
        "loss_cross_matrix": float(l_cross_matrix.item()),
        "loss_holo_matrix": float(l_holo_matrix.item()),
        "loss_coord": float(l_coord.item()),
        "loss_native_keep": float(l_native_keep.item()),
        "loss_aux_cross_dist": float(l_aux_cross.item()),
        "loss_aux_holo_dist": float(l_aux_holo.item()),
        "n_aux_cross_dist": float(out.get("aux_cross_dist_pred").numel()) if out.get("aux_cross_dist_pred") is not None else 0.0,
        "n_aux_holo_dist": float(out.get("aux_holo_dist_pred").numel()) if out.get("aux_holo_dist_pred") is not None else 0.0,
        "loss_near_refine": float(l_near.item()),
        "loss_far_refine": float(l_far_raw.item()),
        "loss_far_refine_capped": float(far_loss_raw.item()),
        "n_near_refine": float(n_near),
        "n_far_refine": float(n_far),
        "n_direct_refine": float(n_refine),
    }
    return loss, md
