"""
Unified pretraining model that implements all three strategies in forward.

Input: Raw PyG Data with only x (atom types) and pos (coordinates)
The strategy (mask, scoring, refinement) is applied inside the model's forward.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from torch_geometric.nn import global_mean_pool, radius_graph
from torch_geometric.data import Data, Batch
from torch_geometric.typing import WITH_TORCH_CLUSTER
from torch_geometric.utils import scatter, to_dense_batch
from models.molgnet3d import EMolGNet
from utils.molecular_utils import NUM_ATOM_TYPES, ATOM_TYPE_DICT


def _radius_graph_from_registered_op(
    pos: torch.Tensor,
    r: float,
    batch: torch.Tensor | None,
    max_num_neighbors: int,
) -> torch.Tensor:
    """Use the loaded torch-cluster radius op when its Python package import fails."""
    if pos.numel() == 0:
        return torch.empty((2, 0), dtype=torch.long, device=pos.device)

    pos = pos.contiguous()
    ptr = None
    if batch is not None and batch.numel() > 0:
        batch_size = int(batch[-1].item()) + 1
        if batch_size > 1:
            arange = torch.arange(batch_size + 1, device=pos.device)
            ptr = torch.bucketize(arange, batch)

    # The op returns query/source ordering; swap to PyG source_to_target flow.
    edge_index = torch.ops.torch_cluster.radius(
        pos,
        pos,
        ptr,
        ptr,
        float(r),
        int(max_num_neighbors),
        1,
        True,
    )
    return torch.stack([edge_index[1], edge_index[0]], dim=0)


def random_rotation_matrix_torch(max_angle_deg, device):
    """Generate random rotation matrix on GPU."""
    max_angle_rad = max_angle_deg * np.pi / 180.0
    
    # Random axis (uniform on sphere)
    axis = torch.randn(3, device=device)
    axis = axis / (torch.norm(axis) + 1e-6)  # 添加epsilon防止除零
    
    # Random angle
    angle = torch.rand(1, device=device) * max_angle_rad
    
    # Rodrigues' rotation formula
    K = torch.tensor([
        [0, -axis[2], axis[1]],
        [axis[2], 0, -axis[0]],
        [-axis[1], axis[0], 0]
    ], device=device, dtype=torch.float32)
    
    R = torch.eye(3, device=device) + torch.sin(angle) * K + (1 - torch.cos(angle)) * (K @ K)
    return R


def random_translation_torch(max_distance, device):
    """Generate random translation vector on GPU."""
    direction = torch.randn(3, device=device)
    direction = direction / (torch.norm(direction) + 1e-6)  # 添加epsilon防止除零
    distance = torch.rand(1, device=device) * max_distance
    return direction * distance


def batch_random_rotation_matrices(batch_size, max_angle_deg, device):
    """Generate batch of random rotation matrices (vectorized)."""
    max_angle_rad = max_angle_deg * np.pi / 180.0
    
    # Random axes (uniform on sphere) for each batch
    axes = torch.randn(batch_size, 3, device=device)
    axes = axes / (torch.norm(axes, dim=-1, keepdim=True) + 1e-6)  # 添加epsilon防止除零
    
    # Random angles for each batch
    angles = torch.rand(batch_size, 1, device=device) * max_angle_rad
    
    # Rodrigues' rotation formula (vectorized)
    # K matrix for each batch: [B, 3, 3]
    K = torch.zeros(batch_size, 3, 3, device=device, dtype=torch.float32)
    K[:, 0, 1] = -axes[:, 2]
    K[:, 0, 2] = axes[:, 1]
    K[:, 1, 0] = axes[:, 2]
    K[:, 1, 2] = -axes[:, 0]
    K[:, 2, 0] = -axes[:, 1]
    K[:, 2, 1] = axes[:, 0]
    
    # Batch identity matrices
    I = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)
    
    # Compute rotation matrices
    sin_a = torch.sin(angles).unsqueeze(-1)  # [B, 1, 1]
    cos_a = torch.cos(angles).unsqueeze(-1)  # [B, 1, 1]
    
    R = I + sin_a * K + (1 - cos_a) * torch.bmm(K, K)
    return R


def batch_random_translations(batch_size, max_distance, device):
    """Generate batch of random translation vectors (vectorized)."""
    # Random directions (uniform on sphere) for each batch
    directions = torch.randn(batch_size, 3, device=device)
    directions = directions / (torch.norm(directions, dim=-1, keepdim=True) + 1e-6)  # 添加epsilon防止除零
    
    # Random distances for each batch
    distances = torch.rand(batch_size, device=device) * max_distance
    
    return directions * distances.unsqueeze(-1)  # [B, 3]


def quaternion_to_rotation_matrix(q):
    """
    将四元数转换为旋转矩阵（可微分）。
    
    Args:
        q: [..., 4] 四元数，格式为 [w, x, y, z]
    
    Returns:
        R: [..., 3, 3] 旋转矩阵
    """
    # 数值稳定性检查：如果输入有NaN或Inf，返回单位矩阵
    if torch.isnan(q).any() or torch.isinf(q).any():
        device = q.device
        shape = q.shape[:-1]  # 除了最后一维的所有维度
        R = torch.eye(3, device=device).expand(*shape, -1, -1)
        return R
    
    # 确保四元数归一化（如果输入全为0，F.normalize会产生NaN）
    q_norm = torch.norm(q, p=2, dim=-1, keepdim=True)
    q_norm = torch.clamp(q_norm, min=1e-8)  # 防止除零
    q = q / q_norm
    
    # 提取四元数分量：格式为 [w, x, y, z]
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    
    # 构建旋转矩阵（使用标准四元数到旋转矩阵的转换公式）
    # 参考：https://en.wikipedia.org/wiki/Quaternions_and_spatial_rotation
    R = torch.stack([
        torch.stack([
            1 - 2*(y**2 + z**2), 
            2*(x*y - w*z), 
            2*(x*z + w*y)
        ], dim=-1),
        torch.stack([
            2*(x*y + w*z), 
            1 - 2*(x**2 + z**2), 
            2*(y*z - w*x)
        ], dim=-1),
        torch.stack([
            2*(x*z - w*y), 
            2*(y*z + w*x), 
            1 - 2*(x**2 + y**2)
        ], dim=-1),
    ], dim=-2)
    
    return R


def build_frame_from_points(p0, p1, p2):
    """
    从3个点构建本体坐标系（Frame）。
    
    Args:
        p0: [B, 3] 原点
        p1: [B, 3] 用于定义Z轴的点
        p2: [B, 3] 用于定义X轴的点
    
    Returns:
        F: [B, 3, 3] 旋转矩阵，列向量为 [X, Y, Z] 轴
    """
    device = p0.device
    batch_size = p0.size(0)
    
    # Z轴：从p0指向p1的方向
    v1 = p1 - p0  # [B, 3]
    v1_norm = torch.norm(v1, p=2, dim=-1, keepdim=True)  # [B, 1]
    
    # 处理 v1 为零向量的情况（p0 == p1）
    v1_norm = torch.clamp(v1_norm, min=1e-6)
    z_axis = v1 / v1_norm  # [B, 3]
    
    # X轴：v2与Z轴的叉乘方向
    v2 = p2 - p0  # [B, 3]
    x_axis = torch.cross(v2, z_axis, dim=-1)  # [B, 3]
    x_axis_norm = torch.norm(x_axis, p=2, dim=-1, keepdim=True)  # [B, 1]
    
    # 【关键修复】处理三点共线的情况
    # 如果 x_axis 的模长太小（接近0），说明 v2 和 z_axis 共线
    # 此时需要选择一个与 z_axis 垂直的替代方向
    collinear_threshold = 1e-4
    is_collinear = x_axis_norm.squeeze(-1) < collinear_threshold  # [B] bool
    
    if is_collinear.any():
        # 对于共线的样本，使用 Gram-Schmidt 过程选择一个与 z_axis 垂直的方向
        # 选择一个默认方向（例如 [1, 0, 0]），然后投影到与 z_axis 垂直的平面
        default_dir = torch.tensor([1.0, 0.0, 0.0], device=device).unsqueeze(0).expand(batch_size, -1)  # [B, 3]
        
        # 计算 default_dir 在 z_axis 上的投影
        proj = torch.sum(default_dir * z_axis, dim=-1, keepdim=True)  # [B, 1]
        default_dir_perp = default_dir - proj * z_axis  # [B, 3] 垂直于 z_axis 的方向
        
        # 归一化
        default_dir_perp_norm = torch.norm(default_dir_perp, p=2, dim=-1, keepdim=True)
        default_dir_perp_norm = torch.clamp(default_dir_perp_norm, min=1e-6)
        default_dir_perp = default_dir_perp / default_dir_perp_norm
        
        # 如果 default_dir 与 z_axis 平行（即 default_dir_perp 为零），使用另一个方向
        default_dir_perp_norm_check = torch.norm(default_dir_perp, p=2, dim=-1, keepdim=True)
        if (default_dir_perp_norm_check.squeeze(-1) < collinear_threshold).any():
            # 使用 [0, 1, 0] 作为备选
            default_dir2 = torch.tensor([0.0, 1.0, 0.0], device=device).unsqueeze(0).expand(batch_size, -1)
            proj2 = torch.sum(default_dir2 * z_axis, dim=-1, keepdim=True)
            default_dir_perp = default_dir2 - proj2 * z_axis
            default_dir_perp_norm = torch.norm(default_dir_perp, p=2, dim=-1, keepdim=True)
            default_dir_perp_norm = torch.clamp(default_dir_perp_norm, min=1e-6)
            default_dir_perp = default_dir_perp / default_dir_perp_norm
        
        # 对于共线的样本，使用替代方向；对于不共线的样本，使用原来的 x_axis
        x_axis = torch.where(
            is_collinear.unsqueeze(-1),
            default_dir_perp,
            x_axis / torch.clamp(x_axis_norm, min=1e-6)
        )  # [B, 3]
    else:
        # 正常情况：归一化 x_axis
        x_axis = x_axis / torch.clamp(x_axis_norm, min=1e-6)  # [B, 3]
    
    # Y轴：Z轴与X轴的叉乘（保证右手坐标系）
    y_axis = torch.cross(z_axis, x_axis, dim=-1)  # [B, 3]
    y_axis_norm = torch.norm(y_axis, p=2, dim=-1, keepdim=True)
    y_axis = y_axis / torch.clamp(y_axis_norm, min=1e-6)  # [B, 3]
    
    # 构建旋转矩阵：列向量为 [X, Y, Z]
    F = torch.stack([x_axis, y_axis, z_axis], dim=-1)  # [B, 3, 3]
    
    return F


def spatial_plane_split(
    pos, batch, min_fragment_ratio, max_fragment_ratio, device
):
    """
    空间切面划分策略：随机生成一个方向向量，将分子在该方向上投影，切一刀。
    
    原理：
    - 为每个图随机生成一个方向向量（单位向量）
    - 计算每个节点在该方向上的投影值
    - 根据投影值排序，选择一侧作为Fragment B
    - 保证Fragment B始终是分子的"一半"或"一端"，保证空间上的绝对连续性
    
    模拟场景：模拟两个大的蛋白亚基或结构域的结合
    
    Args:
        pos: [N, 3] 节点坐标
        batch: [N] 图的batch索引
        min_fragment_ratio: 最小片段比例
        max_fragment_ratio: 最大片段比例
        device: 设备
    
    Returns:
        frag_indicator: [N] 0表示Fragment A，1表示Fragment B
    """
    N = pos.size(0)
    if batch is None:
        batch = torch.zeros(N, dtype=torch.long, device=device)
    
    batch_size = batch.max().item() + 1
    frag_indicator = torch.zeros(N, dtype=torch.long, device=device)
    
    # 为每个图生成随机方向向量（单位向量）
    # 使用球面均匀分布生成方向向量
    directions = torch.randn(batch_size, 3, device=device)  # [B, 3]
    directions = directions / (torch.norm(directions, dim=-1, keepdim=True) + 1e-6)  # 归一化为单位向量，添加epsilon防止除零
    
    # 计算每个图的中心（用于投影的参考点）
    centers = scatter(pos, batch, dim=0, dim_size=batch_size, reduce='mean')  # [B, 3]
    
    # 计算每个节点相对于其图中心的坐标
    pos_centered = pos - centers[batch]  # [N, 3]
    
    # 计算每个节点在方向向量上的投影值
    # 投影值 = (pos_centered @ direction) = sum(pos_centered * direction, dim=-1)
    projections = (pos_centered * directions[batch]).sum(dim=-1)  # [N]
    
    # 为每个图生成随机切分比例
    ratios = (
        min_fragment_ratio + 
        torch.rand(batch_size, device=device) * 
        (max_fragment_ratio - min_fragment_ratio)
    )
    
    # 对每个图进行切分
    ptr = 0
    for b in range(batch_size):
        # 获取当前图的所有节点索引
        graph_mask = (batch == b)
        graph_indices = torch.where(graph_mask)[0]
        n_b = graph_indices.size(0)
        
        if n_b < 2:
            # 如果节点数少于2，跳过（无法切分）
            ptr += n_b
            continue
        
        # 获取当前图的投影值
        graph_projections = projections[graph_indices]  # [n_b]
        
        # 根据投影值排序，获取排序后的索引
        sorted_indices = torch.argsort(graph_projections)  # [n_b]
        
        # 计算Fragment B的大小
        n_B = max(
            2, 
            min(
                int(ratios[b].item() * n_b),
                n_b - 2
            )
        )
        
        # 随机选择切分方向：选择投影值较小的一侧还是较大的一侧
        # 这样可以保证Fragment B是分子的"一端"
        choose_lower = torch.rand(1, device=device).item() < 0.5
        
        if choose_lower:
            # 选择投影值较小的一侧（分子的"一端"）
            frag_B_local_indices = sorted_indices[:n_B]
        else:
            # 选择投影值较大的一侧（分子的另一端）
            frag_B_local_indices = sorted_indices[-n_B:]
        
        # 将选中的节点标记为Fragment B
        frag_B_global_indices = graph_indices[frag_B_local_indices]
        frag_indicator[frag_B_global_indices] = 1
        
        ptr += n_b
    
    return frag_indicator


def _global_mean_max_pool(h, batch, size):
    """Pool packed node features with mean and max, using zeros for empty graphs."""
    if h.size(0) == 0:
        return h.new_zeros(int(size), h.size(-1) * 2)
    mean = global_mean_pool(h, batch, size=size)
    max_pool = scatter(h, batch, dim=0, dim_size=size, reduce='max')
    present = scatter(
        torch.ones(h.size(0), 1, device=h.device, dtype=h.dtype),
        batch,
        dim=0,
        dim_size=size,
        reduce='sum',
    ) > 0
    max_pool = torch.where(present, max_pool, torch.zeros_like(max_pool))
    return torch.cat([mean, max_pool], dim=-1)


def _apply_rt(pos, r, t):
    """Column-vector convention: x' = R @ x + t."""
    return torch.bmm(r, pos.unsqueeze(-1)).squeeze(-1) + t


def _unweighted_kabsch(src, dst, eps=1e-8):
    """Batched Kabsch for column-vector convention R @ x + t."""
    with torch.amp.autocast(src.device.type, enabled=False):
        src32 = src.float()
        dst32 = dst.float()
        src_mu = src32.mean(dim=1, keepdim=True)
        dst_mu = dst32.mean(dim=1, keepdim=True)
        x = src32 - src_mu
        y = dst32 - dst_mu
        eye = torch.eye(3, device=src.device, dtype=torch.float32).unsqueeze(0)
        cov = x.transpose(1, 2).matmul(y)
        u, _, vh = torch.linalg.svd(cov + eps * eye)
        v = vh.transpose(1, 2)
        det = torch.det(v.matmul(u.transpose(1, 2)))
        fix = eye.repeat(src.size(0), 1, 1)
        fix[:, 2, 2] = torch.where(det < 0.0, -1.0, 1.0)
        r = v.matmul(fix).matmul(u.transpose(1, 2))
        t = dst_mu.squeeze(1) - r.matmul(src_mu.squeeze(1).unsqueeze(-1)).squeeze(-1)
    return r.to(src.dtype), t.to(src.dtype)


def _weighted_kabsch(src, dst, weights, eps=1e-8):
    """Batched weighted Kabsch for column-vector convention R @ x + t."""
    with torch.amp.autocast(src.device.type, enabled=False):
        src32 = src.float()
        dst32 = dst.float()
        w = weights.float().clamp(min=0.0)
        w_sum = w.sum(dim=1, keepdim=True).clamp(min=eps)
        w_norm = w / w_sum
        src_mu = (src32 * w_norm.unsqueeze(-1)).sum(dim=1, keepdim=True)
        dst_mu = (dst32 * w_norm.unsqueeze(-1)).sum(dim=1, keepdim=True)
        x = src32 - src_mu
        y = dst32 - dst_mu
        eye = torch.eye(3, device=src.device, dtype=torch.float32).unsqueeze(0)
        cov = (x * w_norm.unsqueeze(-1)).transpose(1, 2).matmul(y)
        u, _, vh = torch.linalg.svd(cov + eps * eye)
        v = vh.transpose(1, 2)
        det = torch.det(v.matmul(u.transpose(1, 2)))
        fix = eye.repeat(src.size(0), 1, 1)
        fix[:, 2, 2] = torch.where(det < 0.0, -1.0, 1.0)
        r = v.matmul(fix).matmul(u.transpose(1, 2))
        t = dst_mu.squeeze(1) - r.matmul(src_mu.squeeze(1).unsqueeze(-1)).squeeze(-1)
    return r.to(src.dtype), t.to(src.dtype)


def _safe_pairwise_spread(points):
    """Penalize keypoint collapse with a smooth inverse-distance term."""
    if points.size(1) < 2:
        return points.sum() * 0.0
    d = torch.cdist(points.float(), points.float())
    eye = torch.eye(points.size(1), device=points.device, dtype=torch.bool).unsqueeze(0)
    d = d.masked_fill(eye, float("inf"))
    return torch.exp(-d).masked_fill(torch.isinf(d), 0.0).mean()


def _downstream_style_ot_loss(cost, anchor_mask, valid_mask, tau=0.1):
    """EMD coverage loss like dockingV3: detached transport plan, grad through cost."""
    valid = valid_mask.to(device=cost.device, dtype=torch.bool)
    losses = []
    try:
        import ot  # type: ignore
    except ImportError:
        ot = None

    for b in torch.where(valid)[0].tolist():
        k = int(anchor_mask[b].sum().item())
        if k <= 0:
            continue
        c = torch.nan_to_num(
            cost[b, :k].float(),
            nan=1.0e4,
            posinf=1.0e4,
            neginf=1.0e4,
        )
        if ot is not None:
            c_np = c.detach().cpu().numpy()
            a = np.ones(k, dtype=np.float64) / float(k)
            bb = np.ones(c.size(1), dtype=np.float64) / float(c.size(1))
            plan_np = ot.emd(a=a, b=bb, M=c_np, numItermax=10000)
            plan = torch.tensor(plan_np, device=cost.device, dtype=c.dtype)
        else:
            plan = torch.softmax(-c / float(tau), dim=1) / float(k)
        losses.append((plan * c).sum())
    if not losses:
        return cost.sum() * 0.0
    return torch.stack(losses).mean().to(dtype=cost.dtype)


def _masked_mean_or_zero(values, mask):
    if values.numel() == 0 or not bool(mask.any()):
        return values.sum() * 0.0
    return values[mask].mean()


class FeatureOnlyCrossBlock(nn.Module):
    """Post-encoder feature-only A/B cross-attention."""

    def __init__(self, hidden_dim, heads, dropout=0.1, gate_init=1e-4):
        super().__init__()
        self.attn_ab = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, batch_first=True
        )
        self.attn_ba = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, batch_first=True
        )
        self.ff_A = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.ff_B = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm_A = nn.LayerNorm(hidden_dim)
        self.norm_B = nn.LayerNorm(hidden_dim)
        self.gate_A = nn.Parameter(torch.tensor(float(gate_init)))
        self.gate_B = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, h_A, batch_A, h_B, batch_B, batch_size):
        A_dense, mask_A = to_dense_batch(h_A, batch_A, batch_size=batch_size)
        B_dense, mask_B = to_dense_batch(h_B, batch_B, batch_size=batch_size)
        attn_A, _ = self.attn_ab(
            A_dense,
            B_dense,
            B_dense,
            key_padding_mask=~mask_B,
            need_weights=False,
        )
        attn_B, _ = self.attn_ba(
            B_dense,
            A_dense,
            A_dense,
            key_padding_mask=~mask_A,
            need_weights=False,
        )
        A_dense = A_dense + self.gate_A * attn_A
        B_dense = B_dense + self.gate_B * attn_B
        A_dense = A_dense + self.gate_A * self.ff_A(self.norm_A(A_dense))
        B_dense = B_dense + self.gate_B * self.ff_B(self.norm_B(B_dense))
        return A_dense[mask_A], B_dense[mask_B]


class UnifiedPretrainingModel(nn.Module):
    """
    Unified model that implements mask, scoring, and refinement in forward.
    
    Input: PyG Batch with x (atom types), pos (coordinates), batch
    Forward applies the specified strategy and returns loss + outputs.
    
    EMolGNet 默认与 ``molgnet3d.EMolGNet`` 对齐：hidden_dim=512, num_layers=6, heads=8,
    r_cut=6（半径图截断且作为 RBF 上界 rbf_stop）, rbf_kernels=96, rbf_start=0, rbf_std_width=1.5。
    """
    
    def __init__(
        self,
        hidden_dim: int = 512,
        num_layers: int = 6,
        heads: int = 8,
        r_cut: float = 6.0,
        rbf_kernels: int = 96,
        rbf_start: float = 0.0,
        rbf_std_width: float = 1.5,
        max_num_neighbors: int = 32,
        dropout: float = 0.0,
        use_gradient_checkpointing: bool = False,
        # Strategy parameters
        mask_prob: float = 0.15,
        noise_scale: float = 1.0,
        min_fragment_ratio: float = 0.3,
        max_fragment_ratio: float = 0.7,
        leave_unmasked_prob: float = 0.1,
        random_token_prob: float = 0.1,
        num_pair_bins: int = 16,
        refine_keypoint_slots: int = 8,
        refine_min_ot_anchors: int = 4,
        refine_post_cross_layers: int = 1,
        refine_post_cross_heads: int | None = None,
        refine_post_cross_dropout: float = 0.1,
        refine_post_cross_gate_init: float = 1e-4,
        refine_rt_gate_init: float = -8.0,
        use_refine_rt_gate: bool = True,
        refine_anchor_dist_min: float = 2.2,
        refine_anchor_dist_max: float = 4.5,
    ):
        super().__init__()
        
        self.hidden_dim = hidden_dim
        self.r_cut = r_cut
        self.rbf_kernels = rbf_kernels
        self.rbf_start = rbf_start
        self.rbf_std_width = rbf_std_width
        self.max_num_neighbors = max_num_neighbors
        
        # Strategy parameters
        self.mask_prob = mask_prob
        self.noise_scale = noise_scale
        self.min_fragment_ratio = min_fragment_ratio
        self.max_fragment_ratio = max_fragment_ratio
        self.leave_unmasked_prob = leave_unmasked_prob
        self.random_token_prob = random_token_prob
        self.num_pair_bins = num_pair_bins
        self.pair_overflow_bin = num_pair_bins
        self.pair_bin_size = r_cut / float(num_pair_bins)
        self.num_pair_classes = num_pair_bins + 1
        self.refine_keypoint_slots = int(refine_keypoint_slots)
        self.refine_min_ot_anchors = int(refine_min_ot_anchors)
        self.refine_min_kabsch_anchors = int(refine_keypoint_slots)
        self.refine_post_cross_layers_count = int(refine_post_cross_layers)
        self.refine_post_cross_heads = int(refine_post_cross_heads or heads)
        self.refine_post_cross_dropout = float(refine_post_cross_dropout)
        self.refine_post_cross_gate_init = float(refine_post_cross_gate_init)
        self.refine_rt_gate_raw = nn.Parameter(torch.tensor(float(refine_rt_gate_init)))
        self.use_refine_rt_gate = bool(use_refine_rt_gate)
        self.refine_anchor_dist_min = float(refine_anchor_dist_min)
        self.refine_anchor_dist_max = float(refine_anchor_dist_max)
        # Auxiliary pooling branches send reduced extra gradient into shared
        # features to limit multi-task negative transfer.
        self.aux_pool_grad_scale = 0.1
        self.scoring_shell_delta_min = -0.5
        self.scoring_shell_delta_max = 2.5
        self.scoring_clash_min_dist = 1.2
        self.scoring_cross_edges_min = 4
        self.scoring_cross_edges_max = 80
        self.scoring_max_resample_attempts = 4
        
        # Validate probabilities
        assert 0.0 <= random_token_prob <= 1.0
        assert 0.0 <= leave_unmasked_prob <= 1.0
        assert random_token_prob + leave_unmasked_prob <= 1.0
        
        num_atom_types = NUM_ATOM_TYPES
        self.num_atom_types = num_atom_types
        self.mask_token_idx = ATOM_TYPE_DICT.get('MASK', NUM_ATOM_TYPES)
        
        # Shared EMolGNet encoder
        self.encoder = EMolGNet(
            num_node_types=num_atom_types,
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
        
        # ========== Task-Specific Adapters (任务专用适配层) ==========
        # 目的：隔离不同任务的梯度影响，防止"牵一发而动全身"
        # 原理：在共享 GNN 输出和任务头之间添加独立的缓冲层，让每个任务有独立的特征空间
        
        # 1. Mask 任务专用缓冲层
        self.mask_buffer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        
        # 2. Scoring 任务专用缓冲层：Mean+Max pooling 后输入 2H
        self.score_buffer = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        
        # 3. Refinement 任务专用缓冲层（用于坐标特征）
        # 注意：Refinement 主要使用 pos_out，但也可以对 h 进行适配
        self.refine_buffer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU()
        )
        
        # ========== Mask task heads ==========
        # 原有的 mask_atom_head 接在 buffer 之后
        self.mask_atom_head = nn.Sequential(
            nn.LayerNorm(hidden_dim),  # 再次归一化，确保输入稳定
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, num_atom_types),
        )
        # Mask 分支几何辅助：基于 final e_ij 的 clean 距离分桶（边与 noisy 图一致，监督用 clean 距离）
        self.pair_buffer = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
        )
        self.pair_dist_bin_head = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.num_pair_classes),
        )
        # 注意：mask_coord_head已删除，直接使用GNN输出的pos_out作为坐标预测
        # 原因：保持旋转等变性，避免将旋转不变的特征h和旋转等变的坐标pos拼接
        
        # ========== Scoring task heads ==========
        # Scoring: PHD-style disconnected A/B concat readout. A/B are encoded
        # independently, then ordinary nodes send feature-only messages into a
        # collection token; no A-B geometry edges are constructed.
        self.score_segment_embedding = nn.Embedding(3, hidden_dim)  # A, B, collection
        self.score_collection_token = nn.Parameter(torch.zeros(hidden_dim))
        self.score_node_message = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.score_node_gate = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        self.score_collection_norm = nn.LayerNorm(hidden_dim)
        self.score_mlp = nn.Sequential(
            nn.Linear(3 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 1),
        )
        
        # ========== Refinement task ==========
        # PC-PKKR: post-encoder feature-only cross + soft pseudo-keypoints + Kabsch.
        self.refine_post_cross_layers = nn.ModuleList(
            [
                FeatureOnlyCrossBlock(
                    hidden_dim,
                    self.refine_post_cross_heads,
                    dropout=refine_post_cross_dropout,
                    gate_init=refine_post_cross_gate_init,
                )
                for _ in range(self.refine_post_cross_layers_count)
            ]
        )
        self.refine_keypoint_head_A = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.refine_keypoint_slots),
        )
        self.refine_keypoint_head_B = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, self.refine_keypoint_slots),
        )
        
        # 【关键】初始化新增的适配层，确保训练稳定性
        self._init_task_adapters()
    
    def _init_task_adapters(self):
        """
        初始化任务专用适配层的权重。
        
        使用 Kaiming 初始化（适合 SiLU 激活函数）：
        - 对于 SiLU，使用 kaiming_uniform 初始化
        - SiLU 在负半轴也有值（不像 ReLU 完全截断），但 Kaiming 初始化仍然有效
        - 初始化范围要适中，避免过大导致梯度爆炸，过小导致梯度消失
        
        注意：只初始化新增的适配层，不影响 encoder 和任务头（它们可能有自己的初始化）
        """
        def init_linear(m):
            """初始化单个 Linear 层"""
            if isinstance(m, nn.Linear):
                # Kaiming uniform 初始化（适合 SiLU/ReLU）
                # mode='fan_in' 表示保持前向传播的方差
                # a=0 更适合 SiLU（因为 SiLU 在负半轴也有值，不像 ReLU 那样完全截断）
                # 但使用 a=math.sqrt(5)（PyTorch 默认）也可以，更保守
                nn.init.kaiming_uniform_(m.weight, a=0, mode='fan_in', nonlinearity='relu')
                # 偏置初始化为 0（或小的均匀分布）
                if m.bias is not None:
                    fan_in, _ = nn.init._calculate_fan_in_and_fan_out(m.weight)
                    bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
                    nn.init.uniform_(m.bias, -bound, bound)
        
        # 初始化所有适配层
        self.mask_buffer.apply(init_linear)
        self.pair_buffer.apply(init_linear)
        self.score_buffer.apply(init_linear)
        self.score_segment_embedding.apply(init_linear)
        self.score_node_message.apply(init_linear)
        self.score_node_gate.apply(init_linear)
        self.refine_buffer.apply(init_linear)
        self.refine_post_cross_layers.apply(init_linear)
        self.refine_keypoint_head_A.apply(init_linear)
        self.refine_keypoint_head_B.apply(init_linear)
        if isinstance(self.score_mlp[0], nn.Linear):
            with torch.no_grad():
                # score_mlp 输入是 [z_collection, |z_A-z_B|, z_A*z_B]。
                # PHD distance-concat 的主信号在 collection 分支，保留其初始尺度；
                # 轻微降低 abs-diff，避免早期只靠片段大小/粗差异取胜。
                # 获取权重矩阵 [Out, In]
                w = self.score_mlp[0].weight
                
                w[:, self.hidden_dim:2*self.hidden_dim] *= 0.5
                print("[Init] Optimized PHD Scoring MLP weights.")
        # 可选：也初始化任务头（如果它们之前没有正确初始化）
        # 但要注意：如果任务头已经有预训练权重，不要重新初始化
        # self.mask_atom_head.apply(init_linear)
        # self.score_mlp.apply(init_linear)

    def _zero_init_refine_keypoint_logits(self):
        """Start refinement like docking refine: no random slot preference."""
        for head in (self.refine_keypoint_head_A, self.refine_keypoint_head_B):
            last = head[-1]
            if isinstance(last, nn.Linear):
                nn.init.zeros_(last.weight)
                nn.init.zeros_(last.bias)

    def repair_degenerate_refine_keypoint_logits(self, std=1.0e-3, threshold=1.0e-12):
        """Break exact slot collapse from older checkpoints before Kabsch."""
        repaired = False
        for head in (self.refine_keypoint_head_A, self.refine_keypoint_head_B):
            last = head[-1]
            if not isinstance(last, nn.Linear):
                continue
            with torch.no_grad():
                is_flat = (
                    last.weight.detach().abs().max() <= threshold
                    and last.bias.detach().abs().max() <= threshold
                )
                if is_flat:
                    nn.init.normal_(last.weight, mean=0.0, std=float(std))
                    nn.init.zeros_(last.bias)
                    repaired = True
        return repaired

    def _scale_auxiliary_gradient(self, h):
        """Keep forward values unchanged while scaling auxiliary gradients."""
        return h.detach() + self.aux_pool_grad_scale * (h - h.detach())

    def _refine_rt_gate_value(self, device, dtype, gate_floor=0.0):
        if self.use_refine_rt_gate:
            gate = torch.sigmoid(self.refine_rt_gate_raw).to(device=device, dtype=dtype)
            floor = torch.as_tensor(gate_floor, device=device, dtype=dtype).clamp(0.0, 1.0)
            return torch.maximum(gate, floor)
        return torch.ones((), device=device, dtype=dtype)

    def _score_phd_logit(self, h_A, batch_A, h_B, batch_B, batch_size):
        """PHD-style feature-only collection-node readout for paired fragments."""
        device = h_A.device if h_A.numel() > 0 else h_B.device
        dtype = h_A.dtype if h_A.numel() > 0 else h_B.dtype
        batch_size = int(batch_size)

        seg_A = self.score_segment_embedding(
            torch.zeros(h_A.size(0), dtype=torch.long, device=device)
        ).to(dtype=dtype)
        seg_B = self.score_segment_embedding(
            torch.ones(h_B.size(0), dtype=torch.long, device=device)
        ).to(dtype=dtype)
        h_A_seg = h_A + seg_A
        h_B_seg = h_B + seg_B

        h_nodes = torch.cat([h_A_seg, h_B_seg], dim=0)
        batch_nodes = torch.cat([batch_A, batch_B], dim=0)

        if h_nodes.numel() == 0:
            collection_msg = h_nodes.new_zeros(batch_size, self.hidden_dim)
            collection_max = h_nodes.new_zeros(batch_size, self.hidden_dim)
        else:
            node_msg = self.score_node_message(h_nodes)
            node_gate = torch.sigmoid(self.score_node_gate(h_nodes))
            weighted_msg = node_msg * node_gate
            msg_sum = scatter(
                weighted_msg,
                batch_nodes,
                dim=0,
                dim_size=batch_size,
                reduce='sum',
            )
            gate_sum = scatter(
                node_gate,
                batch_nodes,
                dim=0,
                dim_size=batch_size,
                reduce='sum',
            ).clamp_min(1.0e-6)
            collection_msg = msg_sum / gate_sum

            collection_max = scatter(
                node_msg,
                batch_nodes,
                dim=0,
                dim_size=batch_size,
                reduce='max',
            )
            present = scatter(
                torch.ones(h_nodes.size(0), 1, device=device, dtype=dtype),
                batch_nodes,
                dim=0,
                dim_size=batch_size,
                reduce='sum',
            ) > 0
            collection_max = torch.where(
                present,
                collection_max,
                torch.zeros_like(collection_max),
            )

        collection_seg = self.score_segment_embedding(
            torch.full((batch_size,), 2, dtype=torch.long, device=device)
        ).to(dtype=dtype)
        collection_token = (
            self.score_collection_token.to(device=device, dtype=dtype)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        collection = self.score_collection_norm(
            collection_token + collection_seg + collection_msg
        )
        z_col = self.score_buffer(torch.cat([collection, collection_max], dim=-1))
        z_A = self.score_buffer(_global_mean_max_pool(h_A_seg, batch_A, batch_size))
        z_B = self.score_buffer(_global_mean_max_pool(h_B_seg, batch_B, batch_size))

        z_col = F.normalize(z_col, p=2, dim=-1)
        z_A = F.normalize(z_A, p=2, dim=-1)
        z_B = F.normalize(z_B, p=2, dim=-1)
        feat = torch.cat(
            [
                z_col,
                torch.abs(z_A - z_B),
                z_A * z_B,
            ],
            dim=-1,
        )
        return self.score_mlp(feat).squeeze(-1)

    def _random_rotation_matrix(self, device, dtype):
        """Uniform SO(3) rotation from a random unit quaternion."""
        u = torch.rand(3, device=device, dtype=dtype)
        two_pi = torch.as_tensor(2.0 * math.pi, device=device, dtype=dtype)
        qx = torch.sqrt(1.0 - u[0]) * torch.sin(two_pi * u[1])
        qy = torch.sqrt(1.0 - u[0]) * torch.cos(two_pi * u[1])
        qz = torch.sqrt(u[0]) * torch.sin(two_pi * u[2])
        qw = torch.sqrt(u[0]) * torch.cos(two_pi * u[2])
        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wx, wy, wz = qw * qx, qw * qy, qw * qz
        return torch.stack(
            [
                torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)]),
                torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)]),
                torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)]),
            ],
            dim=0,
        )

    def _random_rotation_matrices(self, shape, device, dtype):
        """Uniform SO(3) rotations for a batch of candidate shell poses."""
        u = torch.rand(*shape, 3, device=device, dtype=dtype)
        two_pi = torch.as_tensor(2.0 * math.pi, device=device, dtype=dtype)
        qx = torch.sqrt(1.0 - u[..., 0]) * torch.sin(two_pi * u[..., 1])
        qy = torch.sqrt(1.0 - u[..., 0]) * torch.cos(two_pi * u[..., 1])
        qz = torch.sqrt(u[..., 0]) * torch.sin(two_pi * u[..., 2])
        qw = torch.sqrt(u[..., 0]) * torch.cos(two_pi * u[..., 2])
        xx, yy, zz = qx * qx, qy * qy, qz * qz
        xy, xz, yz = qx * qy, qx * qz, qy * qz
        wx, wy, wz = qw * qx, qw * qy, qw * qz
        return torch.stack(
            [
                torch.stack([1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)], dim=-1),
                torch.stack([2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)], dim=-1),
                torch.stack([2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)], dim=-1),
            ],
            dim=-2,
        )

    def _sample_scoring_shell_poses_batched(self, pos_A, mask_A, pos_B, mask_B):
        """Place all B fragments on A shells with vectorized candidate scoring."""
        device, dtype = pos_A.device, pos_A.dtype
        pair_count = pos_A.size(0)
        attempts = max(1, int(self.scoring_max_resample_attempts))
        if pos_A.size(1) == 0 or pos_B.size(1) == 0:
            zeros = pos_A.new_zeros(pair_count)
            infs = pos_A.new_full((pair_count,), float("inf"))
            return pos_B, zeros, infs, zeros, zeros, zeros
        valid_pair = mask_A.any(dim=1) & mask_B.any(dim=1)

        count_A = mask_A.sum(dim=1).clamp(min=1).to(dtype=dtype)
        count_B = mask_B.sum(dim=1).clamp(min=1).to(dtype=dtype)
        c_A = (pos_A * mask_A.unsqueeze(-1).to(dtype)).sum(dim=1) / count_A.unsqueeze(-1)
        c_B = (pos_B * mask_B.unsqueeze(-1).to(dtype)).sum(dim=1) / count_B.unsqueeze(-1)
        B_centered = pos_B - c_B.unsqueeze(1)

        neg_inf = torch.finfo(pos_A.float().dtype).min
        r_A = torch.linalg.vector_norm(pos_A - c_A.unsqueeze(1), dim=-1)
        r_A = r_A.masked_fill(~mask_A, neg_inf).max(dim=1).values.clamp_min(0.0).to(dtype)
        r_B = torch.linalg.vector_norm(B_centered, dim=-1)
        r_B = r_B.masked_fill(~mask_B, neg_inf).max(dim=1).values.clamp_min(0.0).to(dtype)

        R = self._random_rotation_matrices((pair_count, attempts), device, dtype)
        direction = torch.randn(pair_count, attempts, 3, device=device, dtype=dtype)
        direction = direction / direction.norm(dim=-1, keepdim=True).clamp_min(1.0e-6)
        delta = (
            float(self.scoring_shell_delta_min)
            + torch.rand(pair_count, attempts, device=device, dtype=dtype)
            * float(self.scoring_shell_delta_max - self.scoring_shell_delta_min)
        )
        radius = (r_A + r_B).unsqueeze(1).add(delta).clamp_min(0.1)
        rotated_B = torch.matmul(B_centered.unsqueeze(1), R.transpose(-1, -2))
        trial = (
            rotated_B
            + c_A[:, None, None, :]
            + radius[:, :, None, None] * direction[:, :, None, :]
        )

        A_expanded = pos_A[:, None, :, :].expand(-1, attempts, -1, -1)
        D = torch.cdist(A_expanded.float(), trial.float()).to(dtype=dtype)
        distance_mask = mask_A[:, None, :, None] & mask_B[:, None, None, :]
        D_masked = D.masked_fill(~distance_mask, float("inf"))
        d_min = D_masked.amin(dim=(-1, -2))
        cross_edges = ((D < float(self.r_cut)) & distance_mask).to(dtype).sum(dim=(-1, -2))

        min_edges = int(self.scoring_cross_edges_min)
        max_edges = int(self.scoring_cross_edges_max)
        target_edges = pos_A.new_tensor(0.5 * float(min_edges + max_edges))
        clash_ok = d_min > float(self.scoring_clash_min_dist)
        cross_ok = (cross_edges >= float(min_edges)) & (cross_edges <= float(max_edges))
        accepted_candidates = clash_ok & cross_ok & valid_pair.unsqueeze(1)
        edge_penalty = torch.abs(cross_edges - target_edges)
        candidate_score = (
            accepted_candidates.to(dtype) * 10000.0
            + clash_ok.to(dtype) * 1000.0
            + torch.clamp(cross_edges, max=float(max_edges))
            - edge_penalty
            + d_min.clamp(max=10.0)
        )
        candidate_score = candidate_score.masked_fill(~valid_pair.unsqueeze(1), -float("inf"))
        best_idx = candidate_score.argmax(dim=1)
        pair_idx = torch.arange(pair_count, device=device)
        best_pos = trial[pair_idx, best_idx]
        best_pos = torch.where(valid_pair[:, None, None], best_pos, pos_B)
        best_cross = cross_edges[pair_idx, best_idx].detach()
        best_dmin = d_min[pair_idx, best_idx].detach()
        success = accepted_candidates.any(dim=1).to(dtype).detach()
        clash_reject_rate = ((~clash_ok) & valid_pair.unsqueeze(1)).to(dtype).sum(dim=1) / float(attempts)
        cross_ok_final = (
            (best_cross >= float(min_edges))
            & (best_cross <= float(max_edges))
            & (best_dmin > float(self.scoring_clash_min_dist))
            & valid_pair
        ).to(dtype)
        return (
            best_pos,
            best_cross,
            best_dmin,
            success,
            clash_reject_rate.detach(),
            cross_ok_final.detach(),
        )

    def _sample_scoring_shell_pose(self, pos_A, pos_B):
        """Place B on an outer shell of A with clash and cross-edge constraints."""
        device, dtype = pos_A.device, pos_A.dtype
        if pos_A.numel() == 0 or pos_B.numel() == 0:
            return (
                pos_B,
                pos_A.new_tensor(0.0),
                pos_A.new_tensor(float("inf")),
                pos_A.new_tensor(0.0),
                pos_A.new_tensor(0.0),
                pos_A.new_tensor(0.0),
            )

        c_A = pos_A.mean(dim=0)
        c_B = pos_B.mean(dim=0)
        B_centered = pos_B - c_B
        r_A = torch.linalg.vector_norm(pos_A - c_A, dim=-1).max()
        r_B = torch.linalg.vector_norm(B_centered, dim=-1).max()
        min_edges = int(self.scoring_cross_edges_min)
        max_edges = int(self.scoring_cross_edges_max)
        target_edges = 0.5 * float(min_edges + max_edges)

        best_pos = None
        best_score = None
        best_cross = pos_A.new_tensor(0.0)
        best_dmin = pos_A.new_tensor(0.0)
        accepted = pos_A.new_tensor(0.0)
        attempts = max(1, int(self.scoring_max_resample_attempts))
        clash_rejects = 0

        for _ in range(attempts):
            R = self._random_rotation_matrix(device, dtype)
            u = torch.randn(3, device=device, dtype=dtype)
            u = u / u.norm().clamp_min(1.0e-6)
            delta = (
                float(self.scoring_shell_delta_min)
                + torch.rand((), device=device, dtype=dtype)
                * float(self.scoring_shell_delta_max - self.scoring_shell_delta_min)
            )
            d = (r_A + r_B + delta).clamp_min(0.1)
            trial = B_centered.matmul(R.transpose(0, 1)) + c_A + d * u
            D = torch.cdist(pos_A.float(), trial.float()).to(dtype=dtype)
            d_min = D.min()
            cross_edges = (D < float(self.r_cut)).to(dtype=dtype).sum()
            clash_ok = bool((d_min > float(self.scoring_clash_min_dist)).item())
            cross_ok = bool(((cross_edges >= min_edges) & (cross_edges <= max_edges)).item())
            if not clash_ok:
                clash_rejects += 1

            edge_penalty = torch.abs(cross_edges - pos_A.new_tensor(target_edges))
            # Prefer accepted samples; otherwise prefer non-clashing samples with
            # useful cross edges; only then use the least severe clash fallback.
            candidate_score = (
                (10000.0 if (clash_ok and cross_ok) else 0.0)
                + (1000.0 if clash_ok else 0.0)
                + torch.clamp(cross_edges, max=float(max_edges))
                - edge_penalty
                + d_min.clamp(max=10.0)
            )
            if best_score is None or bool((candidate_score > best_score).item()):
                best_pos = trial
                best_score = candidate_score
                best_cross = cross_edges
                best_dmin = d_min

            if clash_ok and cross_ok:
                accepted = pos_A.new_tensor(1.0)
                break

        if best_pos is None:
            best_pos = pos_B
        cross_ok_final = (
            (best_cross >= min_edges) & (best_cross <= max_edges)
        ).to(dtype=dtype)
        clash_ok_final = (best_dmin > float(self.scoring_clash_min_dist)).to(dtype=dtype)
        return (
            best_pos,
            best_cross.detach(),
            best_dmin.detach(),
            accepted.detach(),
            pos_A.new_tensor(float(clash_rejects) / float(attempts)),
            (cross_ok_final * clash_ok_final).detach(),
        )

    def _build_scoring_distance_concat_batch(self, x, pos, batch, mask_A, mask_B, perm_idx):
        """Build 2B shell-resampled concat graphs for positive and negative PHD scoring."""
        device = x.device
        xs_A, xs_B, pos_A_list, pos_B_list = [], [], [], []
        batch_size = int(perm_idx.numel())

        for out_idx in range(batch_size * 2):
            is_neg = out_idx >= batch_size
            anchor_idx = out_idx - batch_size if is_neg else out_idx
            source_idx = int(perm_idx[anchor_idx].item()) if is_neg else anchor_idx

            A_mask = mask_A & (batch == anchor_idx)
            B_mask = mask_B & (batch == source_idx)
            x_A = x[A_mask]
            p_A = pos[A_mask]
            x_B = x[B_mask]
            p_B = pos[B_mask]
            xs_A.append(x_A)
            xs_B.append(x_B)
            pos_A_list.append(p_A)
            pos_B_list.append(p_B)

        pair_count = batch_size * 2
        max_A = max((p.size(0) for p in pos_A_list), default=0)
        max_B = max((p.size(0) for p in pos_B_list), default=0)
        pos_A_dense = pos.new_zeros(pair_count, max_A, 3)
        pos_B_dense = pos.new_zeros(pair_count, max_B, 3)
        mask_A_dense = torch.zeros(pair_count, max_A, dtype=torch.bool, device=device)
        mask_B_dense = torch.zeros(pair_count, max_B, dtype=torch.bool, device=device)
        for out_idx, (p_A, p_B) in enumerate(zip(pos_A_list, pos_B_list)):
            if p_A.numel() > 0:
                pos_A_dense[out_idx, : p_A.size(0)] = p_A
                mask_A_dense[out_idx, : p_A.size(0)] = True
            if p_B.numel() > 0:
                pos_B_dense[out_idx, : p_B.size(0)] = p_B
                mask_B_dense[out_idx, : p_B.size(0)] = True

        (
            pos_B_shell_dense,
            cross_edges,
            clash_mins,
            successes,
            clash_rejects,
            cross_ok,
        ) = self._sample_scoring_shell_poses_batched(
            pos_A_dense,
            mask_A_dense,
            pos_B_dense,
            mask_B_dense,
        )

        xs, poss, batches, segments = [], [], [], []
        for out_idx in range(pair_count):
            x_A = xs_A[out_idx]
            x_B = xs_B[out_idx]
            p_A = pos_A_list[out_idx]
            p_B_shell = pos_B_shell_dense[out_idx, : x_B.size(0)]

            x_pair = torch.cat([x_A, x_B], dim=0)
            p_pair = torch.cat([p_A, p_B_shell], dim=0)
            seg_pair = torch.cat(
                [
                    torch.zeros(x_A.size(0), dtype=torch.long, device=device),
                    torch.ones(x_B.size(0), dtype=torch.long, device=device),
                ],
                dim=0,
            )
            b_pair = torch.full((x_pair.size(0),), out_idx, dtype=torch.long, device=device)
            xs.append(x_pair)
            poss.append(p_pair)
            batches.append(b_pair)
            segments.append(seg_pair)

        return (
            torch.cat(xs, dim=0),
            torch.cat(poss, dim=0),
            torch.cat(batches, dim=0),
            torch.cat(segments, dim=0),
            cross_edges,
            clash_mins,
            successes,
            clash_rejects,
            cross_ok,
        )

    def _build_radius_graph(self, pos, batch):
        """Build radius graph from positions."""
        if not WITH_TORCH_CLUSTER and hasattr(torch.ops.torch_cluster, "radius"):
            return _radius_graph_from_registered_op(
                pos,
                r=self.r_cut,
                batch=batch,
                max_num_neighbors=self.max_num_neighbors,
            )
        return radius_graph(
            pos, r=self.r_cut, batch=batch,
            max_num_neighbors=self.max_num_neighbors, loop=False
        )
    
    def _encode(self, x, pos, batch, return_pair: bool = False):
        """Encode with EMolGNet. Optionally return radius edges and final pair state e_ij."""
        edge_index = self._build_radius_graph(pos, batch)
        if return_pair:
            h, pos_out, e_ij = self.encoder(
                x, pos, edge_index, edge_attr=None, return_pair=True
            )
            return h, pos_out, edge_index, e_ij
        h, pos_out = self.encoder(x, pos, edge_index, edge_attr=None)
        return h, pos_out
    
    # ==================== MASK STRATEGY ====================
    def forward_mask(self, data):
        """
        Apply mask strategy to batch (vectorized implementation).
        
        Args:
            data: PyG Batch with x, pos, batch
        
        Returns:
            dict with atom_logits, coord_pred, mask_indices, targets,
            and optional pair_dist keys when the graph has edges.
        """
        x, pos, batch = data.x, data.pos, data.batch
        device = x.device
        N = x.size(0)
        batch_vec = batch if batch is not None else torch.zeros(N, dtype=torch.long, device=device)
        
        # Batch processing: determine which atoms to mask (simplified using randperm)
        if batch is not None:
            batch_size = batch.max().item() + 1
            
            # Count nodes per graph (vectorized)
            node_counts = torch.bincount(batch, minlength=batch_size)
            
            # Calculate number of masks per graph (vectorized)
            num_mask_per_graph = (
                (self.mask_prob * node_counts.float() + torch.rand(batch_size, device=device))
                .int()
                .clamp(min=1)
            )
            num_mask_per_graph = torch.min(num_mask_per_graph, node_counts)
            
            # Generate mask_indices using randperm for each graph
            mask_indices = torch.zeros(N, dtype=torch.bool, device=device)
            ptr = 0
            for b in range(batch_size):
                n_b = node_counts[b].item()
                num_mask = num_mask_per_graph[b].item()
                
                # Direct selection using randperm
                local_indices = torch.randperm(n_b, device=device)[:num_mask]
                mask_indices[ptr + local_indices] = True
                
                ptr += n_b
        else:
            # Single graph case
            num_mask = max(1, min(N, int(self.mask_prob * N + torch.rand(1, device=device).item())))
            mask_indices = torch.zeros(N, dtype=torch.bool, device=device)
            mask_indices[torch.randperm(N, device=device)[:num_mask]] = True
        
        # Save original atom types as targets (before any modifications)
        atom_targets = x.clone()
        atom_targets[~mask_indices] = -1  # Only masked atoms have valid targets
        
        # Save original coordinates as targets
        coord_targets = pos.clone()
        
        # Decide unmasking and random replacement
        # Note: unmask atoms remain in mask_indices (for prediction and noise) but keep original tokens
        # rand_mask atoms remain in mask_indices (for prediction) but use random tokens
        rand_or_unmask_prob = self.random_token_prob + self.leave_unmasked_prob
        unmask = None
        rand_mask = None
        
        if rand_or_unmask_prob > 0.0:
            rand_or_unmask = mask_indices & (torch.rand(N, device=device) < rand_or_unmask_prob)
            if self.random_token_prob == 0.0:
                unmask = rand_or_unmask
                rand_mask = None
            elif self.leave_unmasked_prob == 0.0:
                unmask = None
                rand_mask = rand_or_unmask
            else:
                unmask_prob = self.leave_unmasked_prob / rand_or_unmask_prob
                decision = torch.rand(N, device=device) < unmask_prob
                unmask = rand_or_unmask & decision
                rand_mask = rand_or_unmask & (~decision)
        
        # Do NOT remove unmask atoms from mask_indices - they still need prediction and noise
        # mask_indices remains unchanged: all initially masked atoms (including unmask) are kept
        
        # Replace masked atoms with MASK token (except unmask and rand_mask atoms)
        x_masked = x.clone()
        # Only replace atoms that are masked but not unmasked and not rand_mask
        mask_for_token = mask_indices.clone()
        if unmask is not None:
            mask_for_token = mask_for_token & (~unmask)
        if rand_mask is not None:
            mask_for_token = mask_for_token & (~rand_mask)
        x_masked[mask_for_token] = self.mask_token_idx
        
        # Random replacement: replace some masked atoms with random tokens
        # rand_mask atoms remain in mask_indices (for prediction) but use random tokens instead of MASK
        if rand_mask is not None:
            num_rand = rand_mask.sum().item()
            if num_rand > 0:
                # Generate random tokens (excluding special tokens like MASK and padding)
                # Use uniform distribution over valid atom types
                random_tokens = torch.randint(
                    0, NUM_ATOM_TYPES-4,  # Exclude MASK and other tokens
                    (num_rand,), 
                    device=device
                )
                x_masked[rand_mask] = random_tokens
        
        # Add noise to ALL masked coordinates (including unmask atoms)
        # All atoms in mask_indices get noise and need prediction
        # Use trunc_normal noise (following UniMol's implementation)
        pos_noisy = pos.clone()
        num_masked = mask_indices.sum()
        if num_masked > 0:
            # Generate truncated normal noise: clip normal distribution to [-2*noise_scale, 2*noise_scale]
            noise = torch.randn(num_masked, 3, device=device) * self.noise_scale
            noise = torch.clamp(noise, min=-self.noise_scale * 2.0, max=self.noise_scale * 2.0)
            pos_noisy[mask_indices] = pos_noisy[mask_indices] + noise
        
        # Encode（noisy 图结构 + final pair state e_ij）
        h, pos_out, edge_index, e_ij = self._encode(
            x_masked, pos_noisy, batch, return_pair=True
        )
        
        # Predict for masked atoms
        h_masked = h[mask_indices]  # 获取被mask的节点的特征
        pos_masked_out = pos_out[mask_indices]
        
        # 【任务隔离】通过 mask_buffer 将 GNN 特征转换为 Mask 任务的专用特征空间
        h_masked_adapted = self.mask_buffer(h_masked)
        
        # 计算原始 logits（使用适配后的特征）
        raw_logits = self.mask_atom_head(h_masked_adapted)
        
        # Logit Soft-Capping: 物理上防止 logits 爆炸
        # 原理：无论权重多大，tanh 都会将 logits 限制在 (-cap_value, cap_value) 范围内
        # cap_value = 30.0 是一个经验值：exp(30) ≈ 1.07e13，在 Float32 范围内不会溢出
        # 同时 30.0 足够大，保证 Softmax 有足够的区分度
        cap_value = 30.0
        atom_logits = cap_value * torch.tanh(raw_logits / cap_value)
        
        # 修复等变性问题：直接使用GNN输出的坐标，不通过MLP head
        # 原因：h是旋转不变的，pos是旋转等变的，拼接后送入Linear层会破坏等变性
        # GNN的pos_out已经是等变的，直接使用即可
        coord_pred = pos_masked_out
        
        out = {
            'atom_logits': atom_logits,
            'coord_pred': coord_pred,
            'mask_indices': mask_indices,
            'atom_targets': atom_targets,
            'coord_targets': coord_targets,
        }
        
        # Pair distance bin（边集与 noisy 半径图一致；监督目标用 clean 距离）
        E = edge_index.size(1)
        if E > 0:
            src, dst = edge_index[0], edge_index[1]
            pair_edge_mask = mask_indices[src] | mask_indices[dst]
            if not pair_edge_mask.any():
                pair_edge_mask = torch.ones(E, dtype=torch.bool, device=device)
            pair_feat = self.pair_buffer(e_ij[pair_edge_mask])
            d_noisy = (
                (pos_noisy[dst] - pos_noisy[src]).norm(dim=-1, keepdim=True)[pair_edge_mask]
            )
            d_clean = (coord_targets[dst] - coord_targets[src]).norm(dim=-1)[pair_edge_mask]
            pair_logits = self.pair_dist_bin_head(torch.cat([pair_feat, d_noisy], dim=-1))
            pair_targets = torch.clamp(
                torch.floor(d_clean / self.pair_bin_size).long(),
                max=self.pair_overflow_bin,
            )
            pair_batch = batch_vec[dst][pair_edge_mask]
            out['pair_logits'] = pair_logits
            out['pair_targets'] = pair_targets
            out['pair_batch'] = pair_batch
        
        return out
    
    # ==================== SCORING STRATEGY ====================
    def forward_scoring(self, data, max_angle_deg=15.0, max_distance=1.0):
        """
        Scoring Strategy: PHD-style same-source binary discrimination.

        设计要点：
        - 使用空间切面 spatial_plane_split 将每个图切分为 Fragment A（环境/口袋）和 Fragment B（填充物/配体）
        - 正负样本都将 B 重采样到 A 外侧 shell 上，再拼成 distance-concat 图
        - radius_graph 会产生 A-A / B-B / A-B 边；正负样本使用同分布人工 pose，避免真实几何 shortcut
        - 普通节点通过 gated messages 汇入 collection token，collection token 不反向更新普通节点
        - 正样本：同一分子的 (A_i, B_i)
        - 语义负样本：同一 Batch 内非零循环错位得到 (A_i, B_j), j != i
        - shell 重采样做 heavy-atom clash rejection，并控制 A-B cross-edge 数量
        
        Args:
            data: PyG Batch with x, pos, batch
            max_angle_deg: 保留原接口以兼容旧代码（在 V2.1 中不再使用）
            max_distance:  保留原接口以兼容旧代码（在 V2.1 中不再使用）
        
        Returns:
            dict:
                - score_pos: [B]，正样本 logit (A_i, B_i)
                - score_neg: [B]，语义负样本 logit (A_i, B_j, j!=i)
                - score_logits / score_labels: BCE 输入
                - has_valid_negative: 当前 batch 是否能形成真实错配
                - negative_self_pair_rate: 负样本自身配对比例，应始终为 0
        """
        x, pos, batch = data.x, data.pos, data.batch
        device = x.device
        N = x.size(0)
        
        if batch is None:
            batch = torch.zeros(N, dtype=torch.long, device=device)
        
        batch_size = int(batch.max().item()) + 1
        
        # ------------------------------------------------------------------
        # 1. 空间切面划分：获得 Fragment A / Fragment B 的节点掩码
        # ------------------------------------------------------------------
        frag_indicator = spatial_plane_split(
            pos, batch, 
            self.min_fragment_ratio, 
            self.max_fragment_ratio, 
            device
        )
        
        mask_A = (frag_indicator == 0)
        mask_B = (frag_indicator == 1)
        
        # 【关键修复】为了兼容 DDP static_graph=True，即使 dummy batch 也要调用所有层
        # 确保所有参数在所有 iteration 中都参与计算
        is_dummy = (not mask_A.any()) or (not mask_B.any())
        
        if batch_size > 1 and not is_dummy:
            # 随机非零循环位移严格保证 pi(i) != i，避免假装成负样本的自身配对。
            shift = torch.randint(1, batch_size, (1,), device=device)
            perm_idx = (
                torch.arange(batch_size, device=device) + shift
            ) % batch_size
            has_valid_negative = pos.new_tensor(1.0)
        else:
            # batch_size=1 时无法构造真实错配，损失函数会将 Scoring loss 置零。
            perm_idx = torch.arange(batch_size, dtype=torch.long, device=device)
            has_valid_negative = pos.new_tensor(0.0)

        negative_self_pair_rate = (
            perm_idx == torch.arange(batch_size, device=device)
        ).to(pos.dtype).mean()

        # ------------------------------------------------------------------
        # 2. PHD distance-concat graphs: positive and negative use the same
        #    shell pose resampling distribution before radius_graph encoding.
        # ------------------------------------------------------------------
        (
            x_pair,
            pos_pair,
            batch_pair,
            segment_pair,
            cross_edges,
            clash_mins,
            resample_success,
            clash_reject_rate,
            cross_edge_ok,
        ) = self._build_scoring_distance_concat_batch(
            x,
            pos,
            batch,
            mask_A,
            mask_B,
            perm_idx,
        )
        h_pair, _ = self._encode(x_pair, pos_pair, batch_pair)
        mask_pair_A = segment_pair == 0
        mask_pair_B = segment_pair == 1
        score_all = self._score_phd_logit(
            h_pair[mask_pair_A],
            batch_pair[mask_pair_A],
            h_pair[mask_pair_B],
            batch_pair[mask_pair_B],
            batch_size * 2,
        )
        score_pos = score_all[:batch_size]
        score_neg = score_all[batch_size:]

        labels = torch.cat(
            [
                torch.ones_like(score_pos),
                torch.zeros_like(score_neg),
            ],
            dim=0,
        )
        logits = torch.cat([score_pos, score_neg], dim=0)
        with torch.no_grad():
            score_pos_prob = torch.sigmoid(score_pos).mean()
            score_neg_prob = torch.sigmoid(score_neg).mean()
            score_acc = ((torch.sigmoid(logits) >= 0.5) == labels.bool()).to(logits.dtype).mean()
        
        return {
            "score_pos": score_pos,
            "score_neg": score_neg,
            "score_logits": logits,
            "score_labels": labels,
            "has_valid_negative": has_valid_negative,
            "negative_self_pair_rate": negative_self_pair_rate.detach(),
            "score_pos_prob": score_pos_prob.detach(),
            "score_neg_prob": score_neg_prob.detach(),
            "score_prob_gap": (score_pos_prob - score_neg_prob).detach(),
            "score_acc": score_acc.detach(),
            "score_cross_edges_mean": cross_edges.float().mean().detach(),
            "score_cross_edges_min": cross_edges.float().min().detach(),
            "score_cross_edges_max": cross_edges.float().max().detach(),
            "score_clash_min_mean": clash_mins.float().mean().detach(),
            "score_resample_success_rate": resample_success.float().mean().detach(),
            "score_clash_reject_rate": clash_reject_rate.float().mean().detach(),
            "score_cross_edge_ok_rate": cross_edge_ok.float().mean().detach(),
        }
    
    # ==================== REFINEMENT STRATEGY ====================
    def forward_refinement(
        self,
        data,
        max_angle_deg=10.0,
        max_distance=0.5,
        detach_encoder=False,
        detach_kabsch=False,
        refine_rt_gate_floor=0.0,
    ):
        """PC-PKKR refinement with column-vector RT convention."""
        x, pos, batch = data.x, data.pos, data.batch
        device = x.device
        N = x.size(0)

        if batch is None:
            batch = torch.zeros(N, dtype=torch.long, device=device)

        batch_size = int(batch.max().item()) + 1
        frag_indicator = spatial_plane_split(
            pos,
            batch,
            self.min_fragment_ratio,
            self.max_fragment_ratio,
            device,
        )
        mask_A_all = frag_indicator == 0
        mask_B_all = frag_indicator == 1
        count_A = scatter(mask_A_all.to(torch.long), batch, dim=0, dim_size=batch_size, reduce='sum')
        count_B = scatter(mask_B_all.to(torch.long), batch, dim=0, dim_size=batch_size, reduce='sum')
        valid_graphs_idx = torch.where((count_A >= 3) & (count_B >= 3))[0]
        valid_count = int(valid_graphs_idx.numel())

        def _dummy_outputs(link):
            dummy_R = torch.eye(3, device=device).unsqueeze(0).expand(batch_size, -1, -1)
            dummy_t = torch.zeros(batch_size, 3, device=device) + link
            return {
                'R_pred': dummy_R,
                't_pred': dummy_t,
                'R_target': dummy_R.detach(),
                't_target': torch.zeros(batch_size, 3, device=device),
                'pos_noisy_B': torch.empty(0, 3, device=device),
                'pos_clean_B': torch.empty(0, 3, device=device),
                'batch_B_valid': torch.empty(0, dtype=torch.long, device=device),
                'num_anchors': torch.zeros(batch_size, dtype=torch.long, device=device),
                'valid_refine_ot_mask': torch.zeros(batch_size, dtype=torch.bool, device=device),
                'valid_refine_kabsch_mask': torch.zeros(batch_size, dtype=torch.bool, device=device),
                'valid_refine_ot_ratio': torch.tensor(0.0, device=device),
                'valid_refine_kabsch_ratio': torch.tensor(0.0, device=device),
                'refine_rt_gate': self._refine_rt_gate_value(
                    device,
                    link.dtype,
                    refine_rt_gate_floor,
                ).detach(),
                'ot_loss': link.sum() * 0.0,
                'spread_loss': link.sum() * 0.0,
                'aligned_anchor_loss': link.sum() * 0.0,
                'slot_anchor_loss': link.sum() * 0.0,
                'slot_pair_loss': link.sum() * 0.0,
                'anchor_residual_ratio': link.detach(),
                'B_RMSD_before': link.detach(),
                'B_RMSD_after': link.detach(),
                'B_RMSD_delta': link.detach(),
                'center_error': link.detach(),
                'tau_recovery_error': link.detach(),
                'R_error_deg': link.detach(),
                't_error': link.detach(),
            }

        if valid_count == 0:
            h, _ = self._encode(x, pos, batch)
            pooled = global_mean_pool(h, batch, size=batch_size)
            h_ref = self.refine_buffer(pooled)
            link = self.refine_keypoint_head_A(h_ref).sum() * 0.0
            link = link + self.refine_keypoint_head_B(h_ref).sum() * 0.0
            if h_ref.size(0) > 0:
                idx = torch.arange(h_ref.size(0), device=device)
                h_A_dummy, h_B_dummy = h_ref, h_ref
                for layer in self.refine_post_cross_layers:
                    h_A_dummy, h_B_dummy = layer(
                        h_A_dummy, idx, h_B_dummy, idx, h_ref.size(0)
                    )
                link = link + h_A_dummy.sum() * 0.0 + h_B_dummy.sum() * 0.0
            return _dummy_outputs(link)

        valid_map = torch.full((batch_size,), -1, dtype=torch.long, device=device)
        valid_map[valid_graphs_idx] = torch.arange(valid_count, device=device)
        valid_node_mask = valid_map[batch] >= 0
        mask_A = mask_A_all & valid_node_mask
        mask_B = mask_B_all & valid_node_mask

        x_A, x_B = x[mask_A], x[mask_B]
        pos_A_clean, pos_B_clean = pos[mask_A], pos[mask_B]
        batch_A = valid_map[batch[mask_A]]
        batch_B = valid_map[batch[mask_B]]

        c_A = scatter(pos_A_clean, batch_A, dim=0, dim_size=valid_count, reduce='mean')
        c_B = scatter(pos_B_clean, batch_B, dim=0, dim_size=valid_count, reduce='mean')
        R0 = batch_random_rotation_matrices(valid_count, max_angle_deg, device).to(pos.dtype)
        t0 = batch_random_translations(valid_count, max_distance, device).to(pos.dtype)
        R_star = R0.transpose(-2, -1)
        center_B_in_A = c_B - c_A
        t_star = center_B_in_A - torch.bmm(
            R_star,
            (center_B_in_A + t0).unsqueeze(-1),
        ).squeeze(-1)

        A_in = pos_A_clean - c_A[batch_A]
        B_centered = pos_B_clean - c_B[batch_B]
        B_target = pos_B_clean - c_A[batch_B]
        B_in = _apply_rt(
            B_centered,
            R0[batch_B],
            center_B_in_A[batch_B] + t0[batch_B],
        )

        x_frag = torch.cat([x_A, x_B], dim=0)
        pos_frag = torch.cat([A_in, B_in], dim=0)
        batch_frag = torch.cat([batch_A * 2, batch_B * 2 + 1], dim=0)
        h_frag, _ = self._encode(x_frag, pos_frag, batch_frag)
        if detach_encoder:
            h_frag = h_frag.detach()
        n_A = x_A.size(0)
        h_A = self.refine_buffer(h_frag[:n_A])
        h_B = self.refine_buffer(h_frag[n_A:])

        for layer in self.refine_post_cross_layers:
            h_A, h_B = layer(h_A, batch_A, h_B, batch_B, valid_count)

        logits_A = torch.nan_to_num(
            self.refine_keypoint_head_A(h_A).float(),
            nan=0.0,
            posinf=30.0,
            neginf=-30.0,
        ).clamp(min=-30.0, max=30.0)
        logits_B = torch.nan_to_num(
            self.refine_keypoint_head_B(h_B).float(),
            nan=0.0,
            posinf=30.0,
            neginf=-30.0,
        ).clamp(min=-30.0, max=30.0)

        def _slot_soft_keypoints(logits, coords, batch_vec):
            max_logits = scatter(logits, batch_vec, dim=0, dim_size=valid_count, reduce='max')
            exp_logits = torch.exp(logits - max_logits[batch_vec])
            denom = scatter(exp_logits, batch_vec, dim=0, dim_size=valid_count, reduce='sum')
            weights = exp_logits / denom[batch_vec].clamp(min=1e-8)
            weighted = weights.unsqueeze(-1) * coords.float().unsqueeze(1)
            return scatter(
                weighted,
                batch_vec,
                dim=0,
                dim_size=valid_count,
                reduce='sum',
            ).to(pos.dtype)

        y_A = _slot_soft_keypoints(logits_A, A_in, batch_A)
        y_B = _slot_soft_keypoints(logits_B, B_in, batch_B)

        M = self.refine_keypoint_slots
        q_A_star = torch.zeros(valid_count, M, 3, device=device, dtype=pos.dtype)
        q_B_star = torch.zeros_like(q_A_star)
        num_anchors = torch.zeros(valid_count, dtype=torch.long, device=device)

        with torch.no_grad():
            for local_idx in range(valid_count):
                a_pts = pos_A_clean[batch_A == local_idx]
                b_pts = pos_B_clean[batch_B == local_idx]
                if a_pts.numel() == 0 or b_pts.numel() == 0:
                    continue
                d = torch.cdist(b_pts.float(), a_pts.float())
                candidate_mask = (
                    (d >= self.refine_anchor_dist_min)
                    & (d <= self.refine_anchor_dist_max)
                )
                if not bool(candidate_mask.any()):
                    continue
                bi, ai = candidate_mask.nonzero(as_tuple=True)
                mids = 0.5 * (b_pts[bi] + a_pts[ai])
                k = min(M, mids.size(0))
                if k < mids.size(0):
                    selected = [0]
                    dist_min = (mids - mids[0]).pow(2).sum(dim=-1)
                    for _ in range(1, k):
                        next_idx = int(torch.argmax(dist_min).item())
                        selected.append(next_idx)
                        d_new = (mids - mids[next_idx]).pow(2).sum(dim=-1)
                        dist_min = torch.minimum(dist_min, d_new)
                    mids = mids[selected]
                else:
                    mids = mids[:k]
                num_anchors[local_idx] = k
                q_A_star[local_idx, :k] = mids - c_A[local_idx]
                q_B_clean = mids - c_B[local_idx]
                q_B_star[local_idx, :k] = _apply_rt(
                    q_B_clean,
                    R0[local_idx].expand(k, -1, -1),
                    (center_B_in_A[local_idx] + t0[local_idx]).expand(k, -1),
                )

        valid_refine_ot_mask = num_anchors >= self.refine_min_ot_anchors
        valid_refine_kabsch_mask = (
            (num_anchors >= self.refine_min_kabsch_anchors)
            & valid_refine_ot_mask
        )
        valid_refine_ot_ratio = valid_refine_ot_mask.float().mean()
        valid_refine_kabsch_ratio = valid_refine_kabsch_mask.float().mean()

        cost = (
            (q_A_star.unsqueeze(2).float() - y_A.unsqueeze(1).float()).pow(2).sum(dim=-1)
            + (q_B_star.unsqueeze(2).float() - y_B.unsqueeze(1).float()).pow(2).sum(dim=-1)
        )
        anchor_mask = torch.arange(M, device=device).unsqueeze(0) < num_anchors.unsqueeze(1)
        tau = 0.1
        ot_loss = _downstream_style_ot_loss(
            cost,
            anchor_mask,
            valid_refine_ot_mask,
            tau=tau,
        )
        anchor_weights = anchor_mask.to(y_A.dtype)
        raw_R_pred, raw_t_pred = _weighted_kabsch(y_B, y_A, anchor_weights)
        rt_gate = self._refine_rt_gate_value(device, pos.dtype, refine_rt_gate_floor)
        eye = torch.eye(3, device=device, dtype=pos.dtype).unsqueeze(0).expand(valid_count, -1, -1)
        finite_rt = (
            torch.isfinite(raw_R_pred).all(dim=(1, 2))
            & torch.isfinite(raw_t_pred).all(dim=1)
        )
        raw_R_pred = torch.where(finite_rt.view(-1, 1, 1), raw_R_pred, eye)
        raw_t_pred = torch.where(
            finite_rt.view(-1, 1),
            raw_t_pred,
            torch.zeros_like(raw_t_pred),
        )
        if detach_kabsch:
            raw_R_pred = raw_R_pred.detach()
            raw_t_pred = raw_t_pred.detach()
        R_pred = eye + rt_gate * (raw_R_pred - eye)
        t_pred = rt_gate * raw_t_pred
        spread_loss = 0.5 * (_safe_pairwise_spread(y_A) + _safe_pairwise_spread(y_B))

        slot_mask_f = anchor_mask.to(y_A.dtype)
        slot_count = slot_mask_f.sum().clamp(min=1.0)
        slot_A_per = F.smooth_l1_loss(
            y_A.float(),
            q_A_star.float(),
            reduction='none',
        ).mean(dim=-1)
        slot_B_per = F.smooth_l1_loss(
            y_B.float(),
            q_B_star.float(),
            reduction='none',
        ).mean(dim=-1)
        if valid_refine_ot_mask.any():
            valid_slot = (anchor_mask & valid_refine_ot_mask.unsqueeze(1)).to(slot_A_per.dtype)
            valid_slot_count = valid_slot.sum().clamp(min=1.0)
            slot_anchor_loss = 0.5 * (
                (slot_A_per * valid_slot).sum()
                + (slot_B_per * valid_slot).sum()
            ) / valid_slot_count
        else:
            slot_anchor_loss = (y_A.sum() + y_B.sum()) * 0.0

        y_B_to_A = torch.bmm(R_star.float(), y_B.float().transpose(1, 2)).transpose(1, 2) + t_star.float().unsqueeze(1)
        slot_pair_per = F.smooth_l1_loss(
            y_B_to_A,
            y_A.float(),
            reduction='none',
        ).mean(dim=-1)
        if valid_refine_ot_mask.any():
            slot_pair_loss = (slot_pair_per * valid_slot).sum() / valid_slot_count
        else:
            slot_pair_loss = (y_A.sum() + y_B.sum()) * 0.0
        aligned_anchor_loss = slot_anchor_loss + slot_pair_loss

        ordered_anchor_residual = (
            (slot_A_per.detach() + slot_B_per.detach())
            * anchor_mask.to(slot_A_per.dtype)
        )
        ordered_anchor_residual = ordered_anchor_residual.sum(dim=1) / num_anchors.clamp(min=1).to(ordered_anchor_residual.dtype)

        with torch.no_grad():
            B_pred = _apply_rt(B_in, R_pred[batch_B], t_pred[batch_B])
            b_sq_before = (B_in.float() - B_target.float()).pow(2).sum(dim=-1)
            b_sq_after = (B_pred.float() - B_target.float()).pow(2).sum(dim=-1)
            b_rmsd_before = torch.sqrt(
                scatter(b_sq_before, batch_B, dim=0, dim_size=valid_count, reduce='mean').clamp(min=0.0)
            )
            b_rmsd_after = torch.sqrt(
                scatter(b_sq_after, batch_B, dim=0, dim_size=valid_count, reduce='mean').clamp(min=0.0)
            )
            center_noisy = scatter(B_in.float(), batch_B, dim=0, dim_size=valid_count, reduce='mean')
            center_target = scatter(B_target.float(), batch_B, dim=0, dim_size=valid_count, reduce='mean')
            center_pred = scatter(B_pred.float(), batch_B, dim=0, dim_size=valid_count, reduce='mean')
            center_error = torch.norm(center_pred - center_target, dim=-1)
            tau_recovery_error = torch.norm((center_pred - center_noisy) + t0.float(), dim=-1)
            t_error = torch.norm(t_pred.float() - t_star.float(), dim=-1)
            r_rel = torch.bmm(R_pred.float().transpose(1, 2), R_star.float())
            cos_angle = ((r_rel.diagonal(dim1=1, dim2=2).sum(dim=-1) - 1.0) * 0.5).clamp(
                min=-1.0 + 1e-6,
                max=1.0 - 1e-6,
            )
            r_error_deg = torch.acos(cos_angle) * (180.0 / math.pi)
            metric_mask = valid_refine_kabsch_mask

        return {
            'R_pred': R_pred,
            't_pred': t_pred,
            'R_target': R_star,
            't_target': t_star,
            'pos_noisy_B': B_in,
            'pos_clean_B': B_target,
            'batch_B_valid': batch_B,
            'num_anchors': num_anchors,
            'valid_refine_ot_mask': valid_refine_ot_mask,
            'valid_refine_kabsch_mask': valid_refine_kabsch_mask,
            'valid_refine_ot_ratio': valid_refine_ot_ratio.detach(),
            'valid_refine_kabsch_ratio': valid_refine_kabsch_ratio.detach(),
            'refine_rt_gate': rt_gate.detach(),
            'ot_loss': ot_loss,
            'spread_loss': spread_loss,
            'aligned_anchor_loss': aligned_anchor_loss,
            'slot_anchor_loss': slot_anchor_loss,
            'slot_pair_loss': slot_pair_loss,
            'anchor_residual_ratio': _masked_mean_or_zero(ordered_anchor_residual, valid_refine_ot_mask).detach(),
            'B_RMSD_before': _masked_mean_or_zero(b_rmsd_before, metric_mask).detach(),
            'B_RMSD_after': _masked_mean_or_zero(b_rmsd_after, metric_mask).detach(),
            'B_RMSD_delta': _masked_mean_or_zero(b_rmsd_before - b_rmsd_after, metric_mask).detach(),
            'center_error': _masked_mean_or_zero(center_error, metric_mask).detach(),
            'tau_recovery_error': _masked_mean_or_zero(tau_recovery_error, metric_mask).detach(),
            'R_error_deg': _masked_mean_or_zero(r_error_deg, metric_mask).detach(),
            't_error': _masked_mean_or_zero(t_error, metric_mask).detach(),
        }
    
    def forward(self, data, task, **kwargs):
        """
        Unified forward that dispatches to the appropriate strategy.
        
        Args:
            data: PyG Batch with x, pos, batch
            task: 'mask', 'scoring', or 'refinement'
            **kwargs: Additional arguments for each strategy
        
        Returns:
            dict with task-specific outputs
        """
        if task == 'mask':
            return self.forward_mask(data)
        elif task == 'scoring':
            return self.forward_scoring(data, **kwargs)
        elif task == 'refinement':
            return self.forward_refinement(data, **kwargs)
        else:
            raise ValueError(f"Unknown task: {task}")


# ==================== LOSS FUNCTIONS ====================

def _compute_pair_loss_from_outputs(outputs, device):
    """按图平均 pair CE 再对 batch 平均；无 pair 键或异常时返回 0。"""
    z = torch.tensor(0.0, device=device)
    if 'pair_logits' not in outputs or outputs['pair_logits'].numel() == 0:
        return z
    pl = outputs['pair_logits']
    pt = outputs['pair_targets']
    pb = outputs['pair_batch']
    if torch.isnan(pl).any() or torch.isinf(pl).any():
        return z
    if torch.isnan(pt).any() or torch.isinf(pt).any():
        return z
    pair_ce = F.cross_entropy(pl, pt, reduction='none')
    if pb.numel() == 0:
        return z
    batch_size = int(pb.max().item()) + 1
    sums = scatter(pair_ce, pb, dim=0, dim_size=batch_size, reduce='sum')
    counts = scatter(torch.ones_like(pair_ce), pb, dim=0, dim_size=batch_size, reduce='sum')
    per_g = sums / counts.clamp(min=1e-8)
    valid = counts > 0
    if valid.any():
        return per_g[valid].mean()
    return z


def compute_mask_loss(outputs, token_weight=1.0, coord_weight=5.0, pair_weight=0.5):
    """Compute mask pretraining loss（含可选 pair 距离分桶）。"""
    atom_logits = outputs['atom_logits']
    coord_pred = outputs['coord_pred']
    mask_indices = outputs['mask_indices']
    atom_targets = outputs['atom_targets']
    coord_targets = outputs['coord_targets']
    device = coord_pred.device

    def _constant_with_zero_grad(ref: torch.Tensor, value: float) -> torch.Tensor:
        ref_safe = torch.nan_to_num(ref, nan=0.0, posinf=0.0, neginf=0.0)
        return ref_safe.sum() * 0.0 + ref.new_tensor(value)
    
    # 数值稳定性检查：检查输入是否有NaN或Inf
    if torch.isnan(coord_pred).any() or torch.isinf(coord_pred).any():
        return _constant_with_zero_grad(coord_pred, 100.0), \
               torch.tensor(0.0, device=device), \
               torch.tensor(20.0, device=device), \
               torch.tensor(0.0, device=device)
    
    if torch.isnan(coord_targets).any() or torch.isinf(coord_targets).any():
        if mask_indices.sum() > 0:
            atom_targets_masked = atom_targets[mask_indices]
            valid_mask = atom_targets_masked != -1
            if valid_mask.sum() > 0:
                token_loss = F.cross_entropy(
                    atom_logits[valid_mask],
                    atom_targets_masked[valid_mask],
                    reduction='mean'
                )
            else:
                token_loss = torch.tensor(0.0, device=device)
        else:
            token_loss = torch.tensor(0.0, device=device)
        coord_loss = torch.tensor(0.0, device=device)
        pair_loss = torch.tensor(0.0, device=device)
        total_loss = token_weight * token_loss + coord_weight * coord_loss + pair_weight * pair_loss
        return total_loss, token_loss, coord_loss, pair_loss
    
    # Get targets for masked atoms
    atom_targets_masked = atom_targets[mask_indices]
    coord_targets_masked = coord_targets[mask_indices]
    
    valid_mask = atom_targets_masked != -1
    if valid_mask.sum() > 0:
        # Token loss
        token_loss = F.cross_entropy(
            atom_logits[valid_mask],
            atom_targets_masked[valid_mask],
            reduction='mean'
        )
        
        # 检查token_loss是否有NaN/Inf
        if torch.isnan(token_loss) or torch.isinf(token_loss):
            token_loss = torch.tensor(0.0, device=atom_logits.device)
        
        # Coord loss with numerical stability
        coord_pred_valid = coord_pred[valid_mask]
        coord_targets_valid = coord_targets_masked[valid_mask]
        
        # 限制坐标值的范围，防止极端值导致loss爆炸
        # 通常分子坐标在-100到100埃范围内是合理的
        coord_pred_valid = torch.clamp(coord_pred_valid, min=-100.0, max=100.0)
        coord_targets_valid = torch.clamp(coord_targets_valid, min=-100.0, max=100.0)
        
        coord_loss = F.smooth_l1_loss(
            coord_pred_valid,
            coord_targets_valid,
            reduction='mean', beta=1.0
        )
        
        # 检查coord_loss是否有NaN/Inf
        if torch.isnan(coord_loss) or torch.isinf(coord_loss):
            coord_loss = torch.tensor(0.0, device=coord_pred.device)
        
        # 限制coord_loss的最大值，防止单个batch导致训练崩溃
        coord_loss = torch.clamp(coord_loss, max=100.0)
    else:
        token_loss = torch.tensor(0.0, device=atom_logits.device)
        coord_loss = torch.tensor(0.0, device=coord_pred.device)
    
    pair_loss = _compute_pair_loss_from_outputs(outputs, device)
    if torch.isnan(pair_loss) or torch.isinf(pair_loss):
        pair_loss = torch.tensor(0.0, device=device)
    pair_loss = torch.clamp(pair_loss, max=100.0)
    
    total_loss = token_weight * token_loss + coord_weight * coord_loss + pair_weight * pair_loss
    
    # 最终检查：如果total_loss有NaN/Inf，返回固定值
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        return _constant_with_zero_grad(coord_pred, 100.0), \
               torch.tensor(0.0, device=device), \
               torch.tensor(20.0, device=device), \
               torch.tensor(0.0, device=device)
    
    return total_loss, token_loss, coord_loss, pair_loss


def compute_scoring_loss(
    outputs,
    margin: float = 0.5,
):
    """
    Compute PHD-style scoring loss (same-source binary classification).

    目标：
        positive (A_i, B_i) -> label 1
        negative (A_i, B_j) -> label 0
    """
    del margin
    score_pos = outputs['score_pos']
    score_neg = outputs['score_neg']
    logits = outputs.get('score_logits', torch.cat([score_pos, score_neg], dim=0))
    labels = outputs.get(
        'score_labels',
        torch.cat([torch.ones_like(score_pos), torch.zeros_like(score_neg)], dim=0),
    ).to(dtype=logits.dtype, device=logits.device)
    has_valid_negative = outputs.get(
        'has_valid_negative',
        score_pos.new_tensor(1.0),
    ).to(score_pos.dtype)

    def _constant_with_zero_grad(value: float) -> torch.Tensor:
        ref = torch.nan_to_num(score_pos, nan=0.0, posinf=0.0, neginf=0.0).sum()
        ref = ref + torch.nan_to_num(score_neg, nan=0.0, posinf=0.0, neginf=0.0).sum()
        ref = ref + torch.nan_to_num(logits, nan=0.0, posinf=0.0, neginf=0.0).sum()
        return ref * 0.0 + score_pos.new_tensor(value)
    
    # 数值稳定性检查：防止NaN或Inf
    if torch.isnan(logits).any() or torch.isinf(logits).any():
        # 如果输入有NaN或Inf，返回一个大的固定损失值，避免训练崩溃
        return _constant_with_zero_grad(10.0)

    loss_bce = F.binary_cross_entropy_with_logits(logits, labels)

    # 稳压正则：约束分数幅度，防止 score_pos → +∞, score_neg → -∞
    loss_reg = 0.001 * logits.pow(2).mean()

    with torch.no_grad():
        probs = torch.sigmoid(logits)
        pred = probs >= 0.5
        label_bool = labels >= 0.5
        outputs['score_bce_loss'] = loss_bce.detach()
        outputs['score_pos_prob'] = torch.sigmoid(score_pos).mean().detach()
        outputs['score_neg_prob'] = torch.sigmoid(score_neg).mean().detach()
        outputs['score_prob_gap'] = (
            outputs['score_pos_prob'] - outputs['score_neg_prob']
        ).detach()
        outputs['score_acc'] = (pred == label_bool).to(logits.dtype).mean().detach()
        outputs['score_pos_acc'] = (torch.sigmoid(score_pos) >= 0.5).to(score_pos.dtype).mean().detach()
        outputs['score_neg_acc'] = (torch.sigmoid(score_neg) < 0.5).to(score_neg.dtype).mean().detach()

    # A single-graph batch cannot form a true mismatched pair. Multiplication
    # by the scalar flag keeps the full DDP graph connected while contributing
    # exactly zero Scoring gradient and loss.
    loss = (loss_bce + loss_reg) * has_valid_negative
    
    # 检查损失是否为NaN或Inf
    if torch.isnan(loss) or torch.isinf(loss):
        return _constant_with_zero_grad(10.0)
    
    return loss


def compute_refinement_loss(
    outputs,
    R_weight=0.1,
    t_weight=0.1,
    coord_weight=1.0,
    area_weight=1.0,
    slot_anchor_weight=1.0,
    slot_pair_weight=1.0,
    spread_weight=0.02,
    min_area=0.01,
):
    """
    Compute PC-PKKR refinement loss.
    
    Supervision:
    1. Weak RT: predicted Kabsch transform against target (R*, t*)
    2. Pose: R_pred @ B_in + t_pred against B_target
    3. Ordered slot anchors: slot i matches paired midpoint anchor i
    4. OT coverage: downstream-style EMD over anchor/keypoint costs
    5. Spread: prevent soft keypoint collapse
    
    Args:
        outputs: Dict containing:
            - R_pred, t_pred, R_target, t_target: 变换预测和目标
            - pos_noisy_B, pos_clean_B, batch_B_valid: B片段坐标恢复监督
            - ot_loss: joint midpoint-anchor OT loss
            - spread_loss: pseudo-keypoint spread loss
        R_weight: Weight for rotation matrix loss
        t_weight: Weight for translation loss
        coord_weight: Weight for coordinate restoration loss
        area_weight: Kept as transitional CLI name; maps to OT coverage loss.
        slot_anchor_weight: Weight for ordered slot-to-anchor supervision.
        slot_pair_weight: Weight for oracle RT consistency between paired slots.
        spread_weight: Weight for keypoint spread loss.
        min_area: Deprecated, kept for old checkpoints/scripts.
    
    Returns:
        total_loss: Combined loss
        R_loss: Rotation matrix loss
        t_loss: Translation loss
        coord_loss: Coordinate restoration loss
        area_loss: OT loss (or old anchor-area fallback)
    """
    R_pred = outputs['R_pred']
    t_pred = outputs['t_pred']
    R_target = outputs['R_target']
    t_target = outputs['t_target']
    
    # 数值稳定性检查
    device = R_pred.device
    
    valid_kabsch_mask = outputs.get("valid_refine_kabsch_mask", None)
    valid_ot_mask = outputs.get("valid_refine_ot_mask", None)
    if valid_kabsch_mask is None:
        valid_kabsch_mask = torch.ones(R_pred.size(0), dtype=torch.bool, device=device)
    else:
        valid_kabsch_mask = valid_kabsch_mask.to(device=device, dtype=torch.bool)
    if valid_ot_mask is None:
        valid_ot_mask = torch.ones(R_pred.size(0), dtype=torch.bool, device=device)
    else:
        valid_ot_mask = valid_ot_mask.to(device=device, dtype=torch.bool)

    def _zero_with_grad(ref: torch.Tensor) -> torch.Tensor:
        return ref.sum() * 0.0

    # ========== 1. 旋转矩阵 Loss（仅 Kabsch-valid 样本） ==========
    if torch.isnan(R_pred).any() or torch.isnan(R_target).any() or \
       torch.isinf(R_pred).any() or torch.isinf(R_target).any():
        R_loss = _zero_with_grad(R_pred)
    else:
        r_err = torch.norm(R_pred - R_target, p='fro', dim=(1, 2))
        if valid_kabsch_mask.any():
            R_loss = r_err[valid_kabsch_mask].mean()
        else:
            R_loss = _zero_with_grad(R_pred)
        if torch.isnan(R_loss) or torch.isinf(R_loss):
            R_loss = _zero_with_grad(R_pred)
    
    # ========== 2. 平移向量 Loss（仅 Kabsch-valid 样本） ==========
    if torch.isnan(t_pred).any() or torch.isnan(t_target).any() or \
       torch.isinf(t_pred).any() or torch.isinf(t_target).any():
        t_loss = _zero_with_grad(t_pred)
    else:
        t_err = torch.norm(t_pred - t_target, dim=-1)
        if valid_kabsch_mask.any():
            t_loss = t_err[valid_kabsch_mask].mean()
        else:
            t_loss = _zero_with_grad(t_pred)
        if torch.isnan(t_loss) or torch.isinf(t_loss):
            t_loss = _zero_with_grad(t_pred)
    
    # ========== 3. 坐标恢复 Loss ==========
    coord_loss = _zero_with_grad(R_pred)
    if all(k in outputs for k in ('pos_noisy_B', 'pos_clean_B', 'batch_B_valid')):
        pos_noisy_B = outputs['pos_noisy_B']
        pos_clean_B = outputs['pos_clean_B']
        batch_B_valid = outputs['batch_B_valid']
        has_coord_targets = (
            pos_noisy_B.numel() > 0
            and pos_clean_B.numel() > 0
            and batch_B_valid.numel() > 0
        )
        if has_coord_targets:
            valid_atom_mask = (
                (batch_B_valid >= 0)
                & (batch_B_valid < R_pred.size(0))
            )
            if valid_atom_mask.any():
                pos_noisy_valid = pos_noisy_B[valid_atom_mask]
                pos_clean_valid = pos_clean_B[valid_atom_mask]
                batch_valid = batch_B_valid[valid_atom_mask]
                graph_kabsch_mask = valid_kabsch_mask[batch_valid]
                if not graph_kabsch_mask.any():
                    batch_valid = None
                else:
                    pos_noisy_valid = pos_noisy_valid[graph_kabsch_mask]
                    pos_clean_valid = pos_clean_valid[graph_kabsch_mask]
                    batch_valid = batch_valid[graph_kabsch_mask]
            else:
                batch_valid = None
            if batch_valid is not None and batch_valid.numel() > 0:
                R_atom = R_pred[batch_valid]
                t_atom = t_pred[batch_valid]
                pos_refined = torch.bmm(
                    R_atom,
                    pos_noisy_valid.unsqueeze(-1),
                ).squeeze(-1) + t_atom
                if not (
                    torch.isnan(pos_refined).any()
                    or torch.isnan(pos_clean_valid).any()
                    or torch.isinf(pos_refined).any()
                    or torch.isinf(pos_clean_valid).any()
                ):
                    coord_loss = F.smooth_l1_loss(pos_refined, pos_clean_valid)
                    if torch.isnan(coord_loss) or torch.isinf(coord_loss):
                        coord_loss = _zero_with_grad(R_pred)

    # ========== 4. Downstream-style OT Coverage Loss ==========
    if 'ot_loss' in outputs:
        area_loss = outputs['ot_loss']
        if torch.isnan(area_loss) or torch.isinf(area_loss):
            area_loss = _zero_with_grad(R_pred)
    elif 'anchor_area' in outputs:
        # Backward-compatible fallback for old checkpoints/scripts.
        anchor_area = outputs['anchor_area']  # [B_valid]
        if torch.isnan(anchor_area).any() or torch.isinf(anchor_area).any():
            area_loss = _zero_with_grad(anchor_area)
        else:
            area_deficit = min_area - anchor_area  # [B_valid]
            area_term = F.relu(area_deficit).pow(2)
            if area_term.numel() == valid_ot_mask.numel() and valid_ot_mask.any():
                area_loss = area_term[valid_ot_mask].mean()
            elif area_term.numel() == valid_ot_mask.numel():
                area_loss = _zero_with_grad(anchor_area)
            else:
                # 掩码维度不匹配时回退到全部均值，保证向后兼容。
                area_loss = area_term.mean()
            if torch.isnan(area_loss) or torch.isinf(area_loss):
                area_loss = _zero_with_grad(anchor_area)
    else:
        area_loss = _zero_with_grad(R_pred)

    spread_loss = outputs.get('spread_loss', _zero_with_grad(R_pred))
    if torch.isnan(spread_loss) or torch.isinf(spread_loss):
        spread_loss = _zero_with_grad(R_pred)

    slot_anchor_loss = outputs.get('slot_anchor_loss', _zero_with_grad(R_pred))
    if torch.isnan(slot_anchor_loss) or torch.isinf(slot_anchor_loss):
        slot_anchor_loss = _zero_with_grad(R_pred)

    slot_pair_loss = outputs.get('slot_pair_loss', _zero_with_grad(R_pred))
    if torch.isnan(slot_pair_loss) or torch.isinf(slot_pair_loss):
        slot_pair_loss = _zero_with_grad(R_pred)
    
    # ========== 5. 总 Loss ==========
    total_loss = (
        R_weight * R_loss
        + t_weight * t_loss
        + coord_weight * coord_loss
        + slot_anchor_weight * slot_anchor_loss
        + slot_pair_weight * slot_pair_loss
        + area_weight * area_loss
        + spread_weight * spread_loss
    )
    
    # 最终检查总损失
    if torch.isnan(total_loss) or torch.isinf(total_loss):
        total_loss = torch.tensor(0.0, device=device, requires_grad=True)
    
    return total_loss, R_loss, t_loss, coord_loss, area_loss
