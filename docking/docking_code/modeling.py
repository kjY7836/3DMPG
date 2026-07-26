from __future__ import annotations

from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch import Tensor
from torch_geometric.data import Batch
from torch_geometric.nn import radius_graph
from torch_scatter import scatter_max, scatter_mean, scatter_softmax, scatter_sum

from docking.code.affinity_model import (
    AttnGlobalPool,
    CrossInterfaceAttnLayer,
    load_unified_encoder_state_dict,
)
from docking.code.cross_interface import collect_cross_unified_batched, cross_pair_rbf
from docking.docking_code.geometry import apply_rigid_to_ligand
from models.molgnet3d import EMolGNet
from utils.molecular_utils import NUM_ATOM_TYPES


class AttnStatPool(nn.Module):
    """Attention pooling plus mean/max/count statistics, projected back to hidden_dim."""

    def __init__(self, dim: int, heads: int = 4) -> None:
        super().__init__()
        self.heads = max(1, int(heads))
        self.score = nn.Linear(dim, self.heads)
        self.proj = nn.Sequential(
            nn.Linear(dim * 3 + 1, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(self, x: Tensor, batch: Optional[Tensor], dim_size: int) -> Tensor:
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        if x.numel() == 0:
            return torch.zeros(dim_size, self.proj[-1].out_features, device=x.device, dtype=x.dtype)
        scores = self.score(x)
        attn_heads = []
        for h in range(self.heads):
            logits = torch.nan_to_num(scores[:, h].float(), nan=0.0, posinf=30.0, neginf=-30.0)
            logits = torch.clamp(logits, min=-30.0, max=30.0)
            alpha = scatter_softmax(logits, batch, dim=0).to(dtype=x.dtype)
            attn_heads.append(scatter_sum(x * alpha.unsqueeze(-1), batch, dim=0, dim_size=dim_size))
        attn = torch.stack(attn_heads, dim=0).mean(dim=0)
        mean = scatter_mean(x, batch, dim=0, dim_size=dim_size)
        mx = scatter_max(x, batch, dim=0, dim_size=dim_size)[0]
        n = scatter_sum(torch.ones(x.size(0), device=x.device, dtype=x.dtype), batch, dim=0, dim_size=dim_size)
        has = n > 0
        mean = torch.where(has.unsqueeze(-1), mean, torch.zeros_like(mean))
        mx = torch.where(has.unsqueeze(-1), mx, torch.zeros_like(mx))
        logn = torch.log1p(n).unsqueeze(-1)
        z = torch.cat([attn, mean, mx, logn], dim=-1)
        return self.proj(torch.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0))


def _set_module_grad(m: nn.Module, flag: bool) -> None:
    for p in m.parameters():
        p.requires_grad = flag


def _pair_pool_features(
    pfeat: Tensor,
    bpair: Tensor,
    bsz: int,
    hidden_dim: int,
    topk: int,
    pair_score: Tensor | None = None,
) -> Tensor:
    dev = pfeat.device
    dt = pfeat.dtype
    z = torch.zeros(bsz, hidden_dim, device=dev, dtype=dt)
    l1p = torch.zeros(bsz, 1, device=dev, dtype=dt)
    if pfeat.numel() == 0:
        return torch.cat([z, z, z, z, l1p], dim=-1)
    ones = torch.ones(pfeat.size(0), device=dev, dtype=dt)
    n_raw = scatter_sum(ones, bpair, dim=0, dim_size=bsz)
    has = n_raw > 0
    n_safe = n_raw.clamp(min=1.0)
    pm = scatter_mean(pfeat, bpair, dim=0, dim_size=bsz)
    ps = scatter_sum(pfeat, bpair, dim=0, dim_size=bsz) / torch.sqrt(n_safe).unsqueeze(-1)
    px = scatter_max(pfeat, bpair, dim=0, dim_size=bsz)[0]
    px = torch.where(has.unsqueeze(-1), px, torch.zeros_like(px))
    if pair_score is not None and pair_score.numel() == pfeat.size(0):
        alpha = scatter_softmax(pair_score.float(), bpair, dim=0).to(dtype=dt)
        tk = scatter_sum(pfeat * alpha.unsqueeze(-1), bpair, dim=0, dim_size=bsz)
    else:
        tk = torch.zeros_like(z)
        kk = max(1, int(topk))
        for b in range(bsz):
            m = bpair == b
            if not m.any():
                continue
            pf = pfeat[m]
            take = min(kk, pf.size(0))
            _, idx = torch.topk(pf.norm(dim=-1), k=take)
            tk[b] = pf[idx].mean(dim=0)
    l1p = torch.log1p(n_raw).unsqueeze(-1)
    out = torch.cat([pm, ps, px, tk, l1p], dim=-1)
    return torch.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class DockingBackbone(nn.Module):
    def __init__(
        self,
        hidden_dim: int = 512,
        num_layers: int = 6,
        r_cut: float = 6.0,
        interface_cutoff: float = 8.0,
        pair_rbf_kernels: int = 32,
        num_cross_layers: int = 2,
        cross_attn_heads: int = 8,
        max_pairs_per_graph: int = 4096,
        cross_attn_max_neighbors_lig: int = 32,
        cross_attn_max_neighbors_poc: int = 32,
        num_dist_bins: int = 10,
        interface_topk: int = 8,
        dropout: float = 0.1,
        use_gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.r_cut = float(r_cut)
        self.interface_cutoff = float(interface_cutoff)
        self.pair_rbf_kernels = int(pair_rbf_kernels)
        self.max_pairs_per_graph = int(max_pairs_per_graph)
        self.cross_attn_max_neighbors_lig = int(cross_attn_max_neighbors_lig)
        self.cross_attn_max_neighbors_poc = int(cross_attn_max_neighbors_poc)
        self.num_dist_bins = int(num_dist_bins)
        self.interface_topk = int(interface_topk)

        self.encoder_lig = EMolGNet(
            num_node_types=NUM_ATOM_TYPES,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            rbf_start=0.0,
            rbf_stop=r_cut,
            update_coords=False,
            output_dim=hidden_dim,
            dropout=dropout,
            use_gradient_checkpointing=bool(use_gradient_checkpointing),
        )
        self.encoder_poc = EMolGNet(
            num_node_types=NUM_ATOM_TYPES,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            rbf_start=0.0,
            rbf_stop=r_cut,
            update_coords=False,
            output_dim=hidden_dim,
            dropout=dropout,
            use_gradient_checkpointing=bool(use_gradient_checkpointing),
        )
        self.cross_layers = nn.ModuleList(
            [
                CrossInterfaceAttnLayer(
                    dim=hidden_dim,
                    n_heads=int(cross_attn_heads),
                    pair_rbf_kernels=self.pair_rbf_kernels,
                    cross_cutoff=self.interface_cutoff,
                    dropout=dropout,
                )
                for _ in range(max(0, int(num_cross_layers)))
            ]
        )
        self.pool_l = AttnStatPool(hidden_dim)
        self.pool_p = AttnStatPool(hidden_dim)
        self.pair_mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim + self.pair_rbf_kernels, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.contact_head = nn.Linear(hidden_dim, 1)
        self.dist_head = nn.Linear(hidden_dim, self.num_dist_bins)
        self.cross_dist_head = nn.Linear(hidden_dim, 1)
        self.pair_pool_score = nn.Sequential(
            nn.Linear(hidden_dim, max(32, hidden_dim // 4)),
            nn.SiLU(),
            nn.Linear(max(32, hidden_dim // 4), 1),
        )

    def load_towers_from_unified_checkpoint(self, ckpt_path: str, strict: bool = False) -> None:
        st = load_unified_encoder_state_dict(ckpt_path)
        self.encoder_lig.load_state_dict(st, strict=strict)
        self.encoder_poc.load_state_dict(st, strict=strict)

    def set_refine_stage(self, stage: str) -> None:
        st = stage.upper().strip()
        if st == "A":
            _set_module_grad(self, False)
        elif st == "B":
            _set_module_grad(self, True)
            _set_module_grad(self.encoder_lig, False)
            _set_module_grad(self.encoder_poc, False)
        elif st == "C":
            _set_module_grad(self, True)
        else:
            raise ValueError(f"unknown stage={stage}")

    def _encode(self, x: Tensor, pos: Tensor, batch: Optional[Tensor], which: str) -> Tensor:
        if batch is None:
            batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
        eidx = radius_graph(pos, r=self.r_cut, batch=batch, max_num_neighbors=32, loop=False)
        mod = self.encoder_lig if which == "lig" else self.encoder_poc
        h, _ = mod(x, pos, eidx, None)
        return h

    def forward(self, lig: Batch, pocket: Batch) -> Dict[str, Any]:
        b_l = lig.batch
        b_p = pocket.batch
        h_l = self._encode(lig.x, lig.pos, b_l, "lig")
        h_p = self._encode(pocket.x, pocket.pos, b_p, "poc")
        (idx_l_q, idx_p_kv, dist_lp, idx_p_q, idx_l_kv, dist_pl), iface = collect_cross_unified_batched(
            lig.pos,
            b_l,
            pocket.pos,
            b_p,
            cutoff=self.interface_cutoff,
            max_neighbors_per_lig=self.cross_attn_max_neighbors_lig,
            max_neighbors_per_poc=self.cross_attn_max_neighbors_poc,
            max_pairs_per_graph=self.max_pairs_per_graph,
            training=self.training,
            include_cross_attn=bool(self.cross_layers),
            include_interface=True,
        )
        if self.cross_layers:
            for layer in self.cross_layers:
                h_l, h_p = layer(h_l, h_p, idx_l_q, idx_p_kv, dist_lp, idx_p_q, idx_l_kv, dist_pl)

        bsz = int(b_l.max().item()) + 1 if b_l is not None and b_l.numel() > 0 else 1
        g_l = self.pool_l(h_l, b_l, bsz)
        g_p = self.pool_p(h_p, b_p, bsz)
        gl, gp, dist, bpair = iface
        if gl is not None and gl.numel() > 0:
            pfeat = self.pair_mlp(torch.cat([h_l[gl], h_p[gp], cross_pair_rbf(dist, self.pair_rbf_kernels, self.interface_cutoff)], dim=-1))
            contact_logits = self.contact_head(pfeat).squeeze(-1)
            dist_logits = self.dist_head(pfeat)
            cross_dist_pred = torch.nn.functional.softplus(self.cross_dist_head(pfeat).squeeze(-1))
            pair_pool_score = self.pair_pool_score(pfeat).squeeze(-1)
            pair_repr = _pair_pool_features(
                pfeat,
                bpair,
                bsz,
                self.hidden_dim,
                self.interface_topk,
                pair_score=pair_pool_score,
            )
        else:
            dev = h_l.device
            pfeat = torch.empty(0, self.hidden_dim, device=dev)
            contact_logits = torch.empty(0, device=dev)
            dist_logits = torch.empty(0, self.num_dist_bins, device=dev)
            cross_dist_pred = torch.empty(0, device=dev)
            pair_repr = torch.zeros(bsz, self.hidden_dim * 4 + 1, device=dev)
            bpair = torch.empty(0, dtype=torch.long, device=dev)
            dist = torch.empty(0, device=dev)
            gl = torch.empty(0, dtype=torch.long, device=dev)
            gp = torch.empty(0, dtype=torch.long, device=dev)
        return {
            "h_l": h_l,
            "h_p": h_p,
            "g_l": g_l,
            "g_p": g_p,
            "pair_feat": pfeat,
            "pair_batch": bpair,
            "pair_lig_index": gl,
            "pair_poc_index": gp,
            "pair_dist": dist,
            "pair_repr": pair_repr,
            "contact_logits": contact_logits,
            "dist_logits": dist_logits,
            "cross_dist_pred": cross_dist_pred,
        }


class PoseScoreModel(nn.Module):
    def __init__(self, backbone: DockingBackbone) -> None:
        super().__init__()
        self.backbone = backbone
        h = backbone.hidden_dim
        feat_dim = h * 6 + 1
        self.head = nn.Sequential(nn.Linear(feat_dim, h), nn.SiLU(), nn.Linear(h, 1))
        self.rmsd_head = nn.Sequential(
            nn.Linear(feat_dim, h),
            nn.SiLU(),
            nn.Linear(h, max(32, h // 4)),
            nn.SiLU(),
            nn.Linear(max(32, h // 4), 1),
        )

    def forward(self, lig: Batch, pocket: Batch) -> Dict[str, Any]:
        out = self.backbone(lig, pocket)
        feat = torch.cat([out["g_l"], out["g_p"], out["pair_repr"]], dim=-1)
        score = self.head(feat).squeeze(-1)
        out["pose_score_logits"] = score
        out["pose_rmsd_log1p_pred"] = self.rmsd_head(feat).squeeze(-1)
        return out


def _weighted_kabsch_update(
    pos: Tensor,
    target: Tensor,
    weight: Tensor,
    batch: Tensor,
    bsz: int,
    eps: float = 1e-8,
) -> Tensor:
    """Project atom-wise targets back to one rigid ligand transform per graph."""
    chunks = []
    for b in range(int(bsz)):
        m = batch == b
        if not m.any():
            continue
        x = pos[m]
        y = target[m]
        w = weight[m].float().clamp(min=0.0)
        if int(m.sum().item()) < 3 or float(w.sum().detach().item()) <= eps:
            trans = (y - x).float().mean(dim=0, keepdim=True)
            chunks.append((x.float() + trans).to(dtype=pos.dtype))
            continue
        w = w / w.sum().clamp(min=eps)
        x_c = (x.float() * w.unsqueeze(-1)).sum(dim=0)
        y_c = (y.float() * w.unsqueeze(-1)).sum(dim=0)
        x0 = x.float() - x_c
        y0 = y.float() - y_c
        cov = (x0 * w.unsqueeze(-1)).transpose(0, 1) @ y0
        try:
            u, _, vh = torch.linalg.svd(cov, full_matrices=False)
        except RuntimeError:
            trans = (y.float() - x.float()).mean(dim=0, keepdim=True)
            chunks.append((x.float() + trans).to(dtype=pos.dtype))
            continue
        r = vh.transpose(-2, -1) @ u.transpose(-2, -1)
        if torch.linalg.det(r) < 0:
            vh = vh.clone()
            vh[-1, :] = -vh[-1, :]
            r = vh.transpose(-2, -1) @ u.transpose(-2, -1)
        xb = ((x.float() - x_c) @ r.transpose(0, 1)) + y_c
        chunks.append(xb.to(dtype=pos.dtype))
    if not chunks:
        return pos + (target - pos).mean().to(dtype=pos.dtype) * 0.0
    return torch.cat(chunks, dim=0)


class LigandOnlyEquivariantRigidUpdate(nn.Module):
    """Ligand-only SE(3)-equivariant pose/conformation update from ligand-pocket geometry."""

    def __init__(
        self,
        hidden_dim: int,
        feat_dim: int,
        max_pair_step: float = 1.0,
        coarse_fallback: bool = True,
        flex_residual_scale: float = 0.25,
        max_flex_step: float = 0.3,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.max_pair_step = float(max_pair_step)
        self.coarse_fallback = bool(coarse_fallback)
        self.flex_residual_scale = float(flex_residual_scale)
        self.max_flex_step = float(max_flex_step)
        self.pair_step_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, 2),
        )
        self.atom_weight_head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.coarse_gate_head = nn.Sequential(
            nn.Linear(feat_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self._init_heads()

    def _init_heads(self) -> None:
        last = self.pair_step_head[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        last = self.atom_weight_head[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)
        last = self.coarse_gate_head[-1]
        if isinstance(last, nn.Linear):
            nn.init.zeros_(last.weight)
            nn.init.zeros_(last.bias)

    def forward(
        self,
        lig: Batch,
        pocket: Batch,
        out: Dict[str, Any],
        pose_feat: Tensor,
        allow_flex: bool = False,
    ) -> Dict[str, Tensor]:
        pos = lig.pos
        batch = lig.batch
        bsz = int(batch.max().item()) + 1 if batch is not None and batch.numel() > 0 else int(pose_feat.size(0))
        if batch is None:
            batch = torch.zeros(pos.size(0), dtype=torch.long, device=pos.device)
        pfeat = out.get("pair_feat")
        gl = out.get("pair_lig_index")
        gp = out.get("pair_poc_index")
        dev = pos.device
        dt = pos.dtype
        delta = torch.zeros_like(pos)
        pair_atom_weight = torch.zeros(pos.size(0), device=dev, dtype=dt)
        has_pair_graph = torch.zeros(bsz, device=dev, dtype=torch.bool)

        if pfeat is not None and gl is not None and gp is not None and pfeat.numel() > 0:
            rel = pocket.pos[gp] - pos[gl]
            dist = rel.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            unit = rel / dist
            pair_out = self.pair_step_head(pfeat)
            gate = pair_out[:, 0]
            step = torch.tanh(pair_out[:, 1:2]) * self.max_pair_step
            alpha = scatter_softmax(gate.float(), gl, dim=0).to(dtype=dt).unsqueeze(-1)
            pair_delta = unit * step.to(dtype=dt) * alpha
            delta = scatter_sum(pair_delta, gl, dim=0, dim_size=pos.size(0))
            pair_atom_weight = scatter_sum(
                (alpha.squeeze(-1) * step.squeeze(-1).abs().to(dtype=dt)).clamp(min=0.0),
                gl,
                dim=0,
                dim_size=pos.size(0),
            )
            pair_has = scatter_sum(
                torch.ones(gl.size(0), device=dev, dtype=dt),
                gl,
                dim=0,
                dim_size=pos.size(0),
            ) > 0
            pair_atom_weight = pair_atom_weight + pair_has.to(dtype=dt)
            pair_batch = batch[gl]
            has_pair_graph[torch.unique(pair_batch)] = True

        if self.coarse_fallback:
            lig_center = scatter_mean(pos, batch, dim=0, dim_size=bsz)
            poc_center = scatter_mean(pocket.pos, pocket.batch, dim=0, dim_size=bsz)
            coarse_vec = poc_center - lig_center
            coarse_norm = coarse_vec.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            coarse_unit = coarse_vec / coarse_norm
            coarse_mag = torch.tanh(self.coarse_gate_head(pose_feat)) * self.max_pair_step
            coarse_delta = coarse_unit * coarse_mag.to(dtype=dt)
            no_pair = ~has_pair_graph
            if no_pair.any():
                delta = delta + coarse_delta[batch] * no_pair[batch].to(dtype=dt).unsqueeze(-1)
                pair_atom_weight = pair_atom_weight + no_pair[batch].to(dtype=dt)

        atom_pair_ctx = _lig_atom_pair_context_from_out(out, self.hidden_dim, pos.size(0))
        atom_w_raw = self.atom_weight_head(torch.cat([out["h_l"], atom_pair_ctx], dim=-1)).squeeze(-1)
        atom_weight = torch.sigmoid(atom_w_raw).to(dtype=dt) * (pair_atom_weight > 0).to(dtype=dt)
        atom_weight = atom_weight + 0.05 * (pair_atom_weight > 0).to(dtype=dt)
        target = pos + delta
        pos_rigid = _weighted_kabsch_update(pos, target, atom_weight, batch, bsz)
        flex_delta = torch.zeros_like(pos)
        pos_new = pos_rigid
        if bool(allow_flex) and self.flex_residual_scale > 0.0 and self.max_flex_step > 0.0:
            residual = target - pos_rigid
            rn = residual.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            clipped = residual * torch.clamp(float(self.max_flex_step) / rn, max=1.0)
            flex_delta = float(self.flex_residual_scale) * clipped
            pos_new = pos_rigid + flex_delta
        return {
            "pos": pos_new,
            "pos_rigid": pos_rigid,
            "atom_delta_raw": delta,
            "flex_delta": flex_delta,
            "atom_weight": atom_weight,
            "has_pair_graph": has_pair_graph,
        }


def _lig_atom_pair_context_from_out(out: Dict[str, Any], hidden_dim: int, num_lig_atoms: int) -> Tensor:
    pfeat = out.get("pair_feat")
    lig_idx = out.get("pair_lig_index")
    if pfeat is None or lig_idx is None or pfeat.numel() == 0:
        return torch.zeros(num_lig_atoms, hidden_dim, device=out["h_l"].device, dtype=out["h_l"].dtype)
    mean = scatter_mean(pfeat, lig_idx, dim=0, dim_size=num_lig_atoms)
    mx = scatter_max(pfeat, lig_idx, dim=0, dim_size=num_lig_atoms)[0]
    n = scatter_sum(
        torch.ones(pfeat.size(0), device=pfeat.device, dtype=pfeat.dtype),
        lig_idx,
        dim=0,
        dim_size=num_lig_atoms,
    )
    has = n > 0
    mean = torch.where(has.unsqueeze(-1), mean, torch.zeros_like(mean))
    mx = torch.where(has.unsqueeze(-1), mx, torch.zeros_like(mx))
    return 0.5 * (mean + mx)


class PoseRefineModel(nn.Module):
    def __init__(
        self,
        backbone: DockingBackbone,
        max_step: float = 1.0,
        refine_steps: int = 2,
        refine_update: str = "ligand_rigid_equiv",
        use_rigid_head: bool = False,
        coarse_fallback: bool = True,
        flex_residual_scale: float = 0.25,
        max_flex_step: float = 0.3,
        aux_cross_dist_threshold: float = 8.0,
        aux_max_cross_pairs_per_graph: int = 1024,
        aux_max_holo_pairs_per_graph: int = 1024,
        aux_pair_dist_norm: float = 20.0,
    ) -> None:
        super().__init__()
        self.backbone = backbone
        h = backbone.hidden_dim
        feat_dim = h * 6 + 1
        self.max_step = float(max_step)
        self.refine_steps = max(1, int(refine_steps))
        self.refine_update = str(refine_update)
        self.use_rigid_head = bool(use_rigid_head)
        self.aux_cross_dist_threshold = float(aux_cross_dist_threshold)
        self.aux_max_cross_pairs_per_graph = int(max(0, aux_max_cross_pairs_per_graph))
        self.aux_max_holo_pairs_per_graph = int(max(0, aux_max_holo_pairs_per_graph))
        self.aux_pair_dist_norm = float(max(1.0, aux_pair_dist_norm))
        self.context_proj = nn.Sequential(
            nn.Linear(feat_dim, h),
            nn.SiLU(),
            nn.LayerNorm(h),
        )
        self.rigid_head = nn.Sequential(nn.Linear(feat_dim, h), nn.SiLU(), nn.Linear(h, 7))
        self.atom_pair_proj = nn.Sequential(
            nn.Linear(h * 2, h),
            nn.SiLU(),
            nn.LayerNorm(h),
        )
        self.atom_delta_head = nn.Sequential(
            nn.Linear(h * 3, h),
            nn.SiLU(),
            nn.LayerNorm(h),
            nn.Linear(h, max(32, h // 4)),
            nn.SiLU(),
            nn.Linear(max(32, h // 4), 3),
        )
        aux_pair_in = h * 2 + 1
        self.aux_cross_dist_head = nn.Sequential(
            nn.Linear(aux_pair_in, h),
            nn.SiLU(),
            nn.LayerNorm(h),
            nn.Linear(h, max(32, h // 4)),
            nn.SiLU(),
            nn.Linear(max(32, h // 4), 1),
        )
        self.aux_holo_dist_head = nn.Sequential(
            nn.Linear(aux_pair_in, h),
            nn.SiLU(),
            nn.LayerNorm(h),
            nn.Linear(h, max(32, h // 4)),
            nn.SiLU(),
            nn.Linear(max(32, h // 4), 1),
        )
        self.equiv_rigid_update = LigandOnlyEquivariantRigidUpdate(
            h,
            feat_dim,
            max_pair_step=float(max_step),
            coarse_fallback=bool(coarse_fallback),
            flex_residual_scale=float(flex_residual_scale),
            max_flex_step=float(max_flex_step),
        )
        self.re_score_head = nn.Sequential(nn.Linear(feat_dim, h), nn.SiLU(), nn.Linear(h, 1))
        self.rmsd_head = nn.Sequential(
            nn.Linear(feat_dim, h),
            nn.SiLU(),
            nn.Linear(h, max(32, h // 4)),
            nn.SiLU(),
            nn.Linear(max(32, h // 4), 1),
        )
        self._init_refine_heads()

    @staticmethod
    def _pose_feat(out: Dict[str, Any]) -> Tensor:
        return torch.cat([out["g_l"], out["g_p"], out["pair_repr"]], dim=-1)

    def _lig_atom_pair_context(self, out: Dict[str, Any], num_lig_atoms: int) -> Tensor:
        h = self.backbone.hidden_dim
        pfeat = out.get("pair_feat")
        lig_idx = out.get("pair_lig_index")
        if pfeat is None or lig_idx is None or pfeat.numel() == 0:
            return torch.zeros(num_lig_atoms, h, device=out["h_l"].device, dtype=out["h_l"].dtype)
        mean = scatter_mean(pfeat, lig_idx, dim=0, dim_size=num_lig_atoms)
        mx = scatter_max(pfeat, lig_idx, dim=0, dim_size=num_lig_atoms)[0]
        n = scatter_sum(
            torch.ones(pfeat.size(0), device=pfeat.device, dtype=pfeat.dtype),
            lig_idx,
            dim=0,
            dim_size=num_lig_atoms,
        )
        has = n > 0
        mean = torch.where(has.unsqueeze(-1), mean, torch.zeros_like(mean))
        mx = torch.where(has.unsqueeze(-1), mx, torch.zeros_like(mx))
        return self.atom_pair_proj(torch.cat([mean, mx], dim=-1))

    def _init_refine_heads(self) -> None:
        rigid_last = self.rigid_head[-1]
        if isinstance(rigid_last, nn.Linear):
            nn.init.zeros_(rigid_last.weight)
            nn.init.zeros_(rigid_last.bias)
            rigid_last.bias.data[0] = 1.0
        delta_last = self.atom_delta_head[-1]
        if isinstance(delta_last, nn.Linear):
            nn.init.zeros_(delta_last.weight)
            nn.init.zeros_(delta_last.bias)

    @staticmethod
    def _sample_index_rows(idx: Tensor, max_take: int) -> Tensor:
        if int(max_take) <= 0 or idx.size(0) <= int(max_take):
            return idx
        take = int(max_take)
        perm = torch.randperm(idx.size(0), device=idx.device)[:take]
        return idx[perm]

    def _pair_distance_feature(self, dist: Tensor) -> Tensor:
        cap = float(max(self.aux_pair_dist_norm, 1.0))
        dist_f = torch.nan_to_num(dist.float(), nan=cap, posinf=cap, neginf=0.0)
        feat = torch.log1p(dist_f.clamp(min=0.0, max=cap)) / torch.log1p(
            torch.tensor(cap, device=dist.device, dtype=torch.float32)
        )
        return feat.to(dtype=dist.dtype).unsqueeze(-1)

    @staticmethod
    def _safe_pair_dist(a: Tensor, b: Tensor) -> Tensor:
        d2 = (a.float() - b.float()).pow(2).sum(dim=-1).clamp_min(1e-12)
        return torch.sqrt(d2).to(dtype=a.dtype)

    def _add_aux_distance_constraints(
        self,
        out: Dict[str, Any],
        pos_cur: Tensor,
        pocket: Batch,
        holo_lig_pos: Tensor | None,
        holo_pocket_pos: Tensor | None,
    ) -> None:
        """Sample Uni-Mol-style distance targets while keeping point-cloud features sparse."""
        dev = pos_cur.device
        dt = pos_cur.dtype
        empty = torch.empty(0, device=dev, dtype=dt)
        out["aux_cross_dist_pred"] = empty
        out["aux_cross_dist_target"] = empty
        out["aux_holo_dist_pred"] = empty
        out["aux_holo_dist_target"] = empty
        if holo_lig_pos is None or holo_pocket_pos is None:
            return
        lig_batch = out.get("_lig_batch_for_aux")
        pocket_batch = pocket.batch
        if lig_batch is None or pocket_batch is None:
            return
        bsz = int(lig_batch.max().item()) + 1 if lig_batch.numel() > 0 else 1

        cross_l: list[Tensor] = []
        cross_p: list[Tensor] = []
        cross_t: list[Tensor] = []
        holo_i: list[Tensor] = []
        holo_j: list[Tensor] = []
        holo_t: list[Tensor] = []
        cross_thr = float(self.aux_cross_dist_threshold)
        for b in range(bsz):
            ml = lig_batch == b
            mp = pocket_batch == b
            if ml.any() and mp.any():
                l_global = ml.nonzero(as_tuple=True)[0].long()
                p_global = mp.nonzero(as_tuple=True)[0].long()
                target = torch.cdist(holo_lig_pos[ml].float(), holo_pocket_pos[mp].float(), p=2)
                mask = target > 1e-6
                if cross_thr > 0.0:
                    mask = mask & (target < cross_thr)
                idx = mask.nonzero(as_tuple=False)
                if idx.numel() > 0:
                    idx = self._sample_index_rows(idx, self.aux_max_cross_pairs_per_graph)
                    cross_l.append(l_global[idx[:, 0]])
                    cross_p.append(p_global[idx[:, 1]])
                    cross_t.append(target[idx[:, 0], idx[:, 1]].to(device=dev, dtype=dt))
            if ml.any() and int(ml.sum().item()) >= 2:
                l_global = ml.nonzero(as_tuple=True)[0].long()
                n = int(l_global.numel())
                ii, jj = torch.triu_indices(n, n, offset=1, device=dev)
                pair_idx = torch.stack([ii, jj], dim=-1)
                pair_idx = self._sample_index_rows(pair_idx, self.aux_max_holo_pairs_per_graph)
                target = torch.cdist(holo_lig_pos[ml].float(), holo_lig_pos[ml].float(), p=2)
                holo_i.append(l_global[pair_idx[:, 0]])
                holo_j.append(l_global[pair_idx[:, 1]])
                holo_t.append(target[pair_idx[:, 0], pair_idx[:, 1]].to(device=dev, dtype=dt))

        if cross_l:
            li = torch.cat(cross_l, dim=0)
            pj = torch.cat(cross_p, dim=0)
            tgt = torch.cat(cross_t, dim=0)
            cur_dist = self._safe_pair_dist(pos_cur[li], pocket.pos[pj])
            inp = torch.cat([out["h_l"][li], out["h_p"][pj], self._pair_distance_feature(cur_dist)], dim=-1)
            inp = torch.nan_to_num(inp, nan=0.0, posinf=0.0, neginf=0.0)
            out["aux_cross_dist_pred"] = torch.nan_to_num(
                torch.nn.functional.softplus(self.aux_cross_dist_head(inp).squeeze(-1)),
                nan=0.0,
                posinf=float(self.aux_pair_dist_norm),
                neginf=0.0,
            )
            out["aux_cross_dist_target"] = tgt
        if holo_i:
            ii = torch.cat(holo_i, dim=0)
            jj = torch.cat(holo_j, dim=0)
            tgt = torch.cat(holo_t, dim=0)
            cur_dist = self._safe_pair_dist(pos_cur[ii], pos_cur[jj])
            inp = torch.cat([out["h_l"][ii], out["h_l"][jj], self._pair_distance_feature(cur_dist)], dim=-1)
            inp = torch.nan_to_num(inp, nan=0.0, posinf=0.0, neginf=0.0)
            out["aux_holo_dist_pred"] = torch.nan_to_num(
                torch.nn.functional.softplus(self.aux_holo_dist_head(inp).squeeze(-1)),
                nan=0.0,
                posinf=float(self.aux_pair_dist_norm),
                neginf=0.0,
            )
            out["aux_holo_dist_target"] = tgt

    def forward(
        self,
        lig: Batch,
        pocket: Batch,
        holo_lig_pos: Tensor | None = None,
        holo_pocket_pos: Tensor | None = None,
    ) -> Dict[str, Any]:
        out0 = self.backbone(lig, pocket)
        feat0 = self._pose_feat(out0)
        if self.use_rigid_head:
            rt = self.rigid_head(feat0)
            q = rt[:, :4]
            t = rt[:, 4:]
            pos_cur = apply_rigid_to_ligand(lig.pos, lig.batch, q, t)
        else:
            bsz = int(lig.batch.max().item()) + 1 if lig.batch is not None and lig.batch.numel() > 0 else int(feat0.size(0))
            q = torch.zeros(bsz, 4, device=lig.pos.device, dtype=lig.pos.dtype)
            q[:, 0] = 1.0
            t = torch.zeros(bsz, 3, device=lig.pos.device, dtype=lig.pos.dtype)
            pos_cur = lig.pos
        step_norms = []
        pos_steps = [pos_cur]
        out_last = out0
        lig_cur = lig.clone()
        for _ in range(self.refine_steps):
            lig_cur.pos = pos_cur
            out_last = self.backbone(lig_cur, pocket)
            if self.refine_update in ("ligand_rigid_equiv", "ligand_rigid_flex_equiv"):
                upd = self.equiv_rigid_update(
                    lig_cur,
                    pocket,
                    out_last,
                    self._pose_feat(out_last),
                    allow_flex=self.refine_update == "ligand_rigid_flex_equiv",
                )
                pos_next = upd["pos"]
                delta = pos_next - pos_cur
                out_last["refine_atom_weight"] = upd["atom_weight"]
                out_last["refine_has_pair_graph"] = upd["has_pair_graph"]
                out_last["lig_pos_rigid_step"] = upd["pos_rigid"]
                out_last["refine_flex_delta"] = upd["flex_delta"]
            elif self.refine_update == "atom_mlp":
                ctx = self.context_proj(self._pose_feat(out_last))
                atom_pair_ctx = self._lig_atom_pair_context(out_last, int(out_last["h_l"].size(0)))
                atom_in = torch.cat([out_last["h_l"], ctx[lig_cur.batch], atom_pair_ctx], dim=-1)
                delta = torch.tanh(self.atom_delta_head(atom_in)) * self.max_step
                pos_next = pos_cur + delta
            else:
                raise ValueError(f"unknown refine_update={self.refine_update}")
            pos_cur = pos_next
            pos_steps.append(pos_cur)
            step_norms.append(delta.norm(dim=-1))
        feat_last = self._pose_feat(out_last)
        re_score_logits = self.re_score_head(feat_last).squeeze(-1)
        out_last["_lig_batch_for_aux"] = lig.batch
        self._add_aux_distance_constraints(out_last, pos_cur, pocket, holo_lig_pos, holo_pocket_pos)
        out_last.pop("_lig_batch_for_aux", None)
        out_last["q_pred"] = q
        out_last["t_pred"] = t
        out_last["lig_pos_rigid"] = apply_rigid_to_ligand(lig.pos, lig.batch, q, t)
        out_last["lig_pos_steps"] = pos_steps
        out_last["lig_pos_refined"] = pos_cur
        out_last["step_norm"] = torch.stack(step_norms, dim=0).mean(dim=0) if step_norms else torch.empty(0, device=pos_cur.device)
        out_last["re_score_logits"] = re_score_logits
        out_last["refine_rmsd_log1p_pred"] = self.rmsd_head(feat_last).squeeze(-1)
        return out_last
