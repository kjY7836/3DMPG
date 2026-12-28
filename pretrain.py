"""
Training script using UnifiedPretrainingModel.

The model implements all three strategies (mask, scoring, refinement) in forward.
Data pipeline is simplified: only provides raw atom types and coordinates.
Uses PyG DataLoader, and randomly samples a strategy for each batch during training.
"""
import argparse
import os
import random
from contextlib import nullcontext
from itertools import islice

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from tqdm import tqdm
from torch.utils.data import Dataset, Sampler
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not available. Install with 'pip install wandb' to enable logging.")

from models.unified_model import (
    UnifiedPretrainingModel,
    compute_mask_loss,
    compute_scoring_loss,
    compute_refinement_loss,
)
from data.lmdb_dataset import LMDBDataset
from utils.molecular_utils import NUM_ATOM_TYPES, ATOM_TYPE_DICT, ensure_3d_coords, center_coordinates
import csv


REFINEMENT_MONITOR_KEYS = (
    "B_RMSD_before",
    "B_RMSD_after",
    "B_RMSD_delta",
    "center_error",
    "tau_recovery_error",
    "R_error_deg",
    "t_error",
    "refine_rt_gate",
    "ot_loss",
    "slot_anchor_loss",
    "slot_pair_loss",
    "aligned_anchor_loss",
)

def zero_refinement_metrics(ref):
    return {key: ref.new_zeros(()) for key in REFINEMENT_MONITOR_KEYS}


def collect_refinement_metrics(outputs, ref):
    return {
        key: outputs.get(key, ref.new_zeros(())).detach()
        for key in REFINEMENT_MONITOR_KEYS
    }


def refinement_rt_gate_floor_for_step(
    step,
    stage2_end,
    refinement_ramp_mid_step,
    phase1_floor,
    phase2_floor_start,
    phase2_floor_end,
    phase2_ramp_steps,
):
    if stage2_end is None or step < stage2_end:
        return 0.0
    if refinement_ramp_mid_step is None or refinement_ramp_mid_step <= stage2_end:
        return float(phase2_floor_end)
    if step < refinement_ramp_mid_step:
        return float(phase1_floor)
    ramp_steps = max(1, int(phase2_ramp_steps))
    progress = min(1.0, max(0.0, (step - refinement_ramp_mid_step) / ramp_steps))
    return float(phase2_floor_start) + progress * (
        float(phase2_floor_end) - float(phase2_floor_start)
    )


def add_refinement_metrics_to_log(log_dict, prefix, metrics):
    for key, value in metrics.items():
        log_dict[f"{prefix}/{key}"] = float(value.item())


def save_loss_to_csv(loss_log_file, epoch, step, scoring_loss, refinement_loss, mask_loss, total_loss, learning_rate):
    """Save training loss to CSV file.
    
    Args:
        loss_log_file: Path to CSV file
        epoch: Current epoch
        step: Current step
        scoring_loss: Scoring task loss (averaged)
        refinement_loss: Refinement task loss (averaged)
        mask_loss: Mask task loss (averaged)
        total_loss: Total loss
        learning_rate: Current learning rate
    """
    file_exists = os.path.exists(loss_log_file)
    
    with open(loss_log_file, 'a', newline='') as f:
        writer = csv.writer(f)
        
        # Write header if file is new
        if not file_exists:
            writer.writerow(['epoch', 'step', 'scoring_loss', 'refinement_loss', 'mask_loss', 'total_loss', 'learning_rate'])
        
        # Write loss data
        writer.writerow([
            epoch,
            step,
            f"{scoring_loss:.6f}" if scoring_loss is not None else "N/A",
            f"{refinement_loss:.6f}" if refinement_loss is not None else "N/A",
            f"{mask_loss:.6f}" if mask_loss is not None else "N/A",
            f"{total_loss:.6f}",
            f"{learning_rate:.8f}"
        ])


def seed_all(seed: int):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def encoder_checkpoint_path(full_checkpoint_path: str) -> str:
    """Return the paired encoder-only checkpoint path."""
    root, ext = os.path.splitext(full_checkpoint_path)
    return f"{root}_encoder{ext}"


def infer_checkpoint_type(checkpoint_path: str, resume_info: dict) -> str:
    """Infer whether a checkpoint resumes at an epoch boundary or mid-epoch."""
    ckpt_type = resume_info.get("checkpoint_type")
    if ckpt_type in {"step", "epoch"}:
        return ckpt_type

    # Backward compatibility for older checkpoints saved before
    # checkpoint_type was added.
    filename = os.path.basename(checkpoint_path)
    if filename.startswith("epoch_"):
        return "epoch"
    return "step"


class SkippingSampler(Sampler):
    """Wrap a sampler and skip the first N sample indices without loading data."""

    def __init__(self, base_sampler, skip_samples: int):
        self.base_sampler = base_sampler
        self.skip_samples = max(0, int(skip_samples))

    def __iter__(self):
        yield from islice(iter(self.base_sampler), self.skip_samples, None)

    def __len__(self):
        try:
            return max(0, len(self.base_sampler) - self.skip_samples)
        except TypeError:
            return 0


def save_encoder_only_checkpoint(actual_model: nn.Module, full_checkpoint_path: str) -> str:
    """Save only encoder weights, keeping encoder.* prefixes for downstream loaders."""
    encoder_state_dict = {
        f"encoder.{key}": value
        for key, value in actual_model.encoder.state_dict().items()
    }
    encoder_path = encoder_checkpoint_path(full_checkpoint_path)
    torch.save(encoder_state_dict, encoder_path)
    return encoder_path


def setup_distributed(args):
    """Initialize distributed training if requested."""
    args.distributed = getattr(args, "distributed", False)
    if not args.distributed:
        args.rank = 0
        args.world_size = 1
        args.local_rank = 0
        return

    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        args.rank = int(os.environ["RANK"])
        args.world_size = int(os.environ["WORLD_SIZE"])
    else:
        args.rank = 0
        args.world_size = 1
    args.local_rank = int(os.environ.get("LOCAL_RANK", 0))

    torch.cuda.set_device(args.local_rank)
    dist.init_process_group(backend="nccl", rank=args.rank, world_size=args.world_size)


def ddp_sync_context(model, sync_gradients):
    """Accumulate local gradients until the final active task in a joint step."""
    if isinstance(model, DDP) and not sync_gradients:
        return model.no_sync()
    return nullcontext()


# 全局变量，用于子进程持有 LMDB 句柄（避免重复打开/关闭）
_global_lmdb_env = None
_global_lmdb_path = None

def init_lmdb_worker(lmdb_path):
    """初始化 worker 进程的 LMDB 连接（只调用一次）"""
    global _global_lmdb_env, _global_lmdb_path
    import lmdb
    _global_lmdb_path = lmdb_path
    _global_lmdb_env = lmdb.open(
        lmdb_path,
        subdir=False,
        readonly=True,
        lock=False,
        readahead=True,
        meminit=False,
        max_readers=256,
        map_size=1099511627776 * 2,  # 2TB map size
    )

def _process_single_sample_optimized(key):
    """处理单个样本的辅助函数（优化版：使用全局 LMDB 句柄）"""
    global _global_lmdb_env
    import pickle
    import numpy as np
    from utils.molecular_utils import NUM_ATOM_TYPES, ATOM_TYPE_DICT
    
    # 使用全局句柄，不再重复打开
    with _global_lmdb_env.begin() as txn:
        datapoint_pickled = txn.get(key)
        if datapoint_pickled is None:
            return None
        d = pickle.loads(datapoint_pickled)
        
        atoms_raw = d.get("atoms")
        coords_list = d.get("coordinates")
        
        if atoms_raw is None or coords_list is None:
            return None
        
        # Convert atoms to int32 indices
        if isinstance(atoms_raw, np.ndarray):
            if atoms_raw.dtype == np.int32 or atoms_raw.dtype == np.int64:
                atoms = atoms_raw.astype(np.int32)
                atoms = np.where(
                    (atoms >= 0) & (atoms < NUM_ATOM_TYPES),
                    atoms,
                    ATOM_TYPE_DICT['OTHER']
                )
            else:
                atoms = np.array([
                    ATOM_TYPE_DICT.get(str(a), ATOM_TYPE_DICT['OTHER']) 
                    for a in atoms_raw
                ], dtype=np.int32)
        elif isinstance(atoms_raw, (list, tuple)):
            if len(atoms_raw) > 0 and isinstance(atoms_raw[0], str):
                atoms = np.array([
                    ATOM_TYPE_DICT.get(a, ATOM_TYPE_DICT['OTHER']) 
                    for a in atoms_raw
                ], dtype=np.int32)
            else:
                atoms = np.array(atoms_raw, dtype=np.int32)
                atoms = np.where(
                    (atoms >= 0) & (atoms < NUM_ATOM_TYPES),
                    atoms,
                    ATOM_TYPE_DICT['OTHER']
                )
        else:
            return None
        
        # Normalize coordinates
        if not isinstance(coords_list, (list, tuple)) or len(coords_list) == 0:
            return None
        
        coords_norm = []
        for c in coords_list:
            c_arr = np.asarray(c, dtype=np.float32)
            if c_arr.ndim == 1 and len(c_arr) % 3 == 0:
                c_arr = c_arr.reshape(-1, 3)
            if c_arr.ndim == 2 and c_arr.shape[1] == 3 and len(c_arr) == len(atoms):
                coords_norm.append(c_arr)
        
        if len(coords_norm) > 0 and len(atoms) > 0:
            return {
                "atoms": atoms,
                "coordinates": coords_norm,
            }
        return None


def load_lmdb_into_memory(lmdb_path: str, max_samples=None, sample_ratio=1.0, seed=42, num_workers=None):
    """
    Load LMDB data into memory with optional multiprocessing acceleration.
    
    Args:
        lmdb_path: LMDB file path
        max_samples: Maximum number of samples to load
        sample_ratio: Ratio of samples to load (0.0-1.0)
        seed: Random seed for sampling
        num_workers: Number of parallel workers (None = auto, 0 = single-threaded)
    """
    # 先获取 keys（快速操作）
    temp_lmdb = LMDBDataset(lmdb_path, max_samples=max_samples)
    n = len(temp_lmdb)
    keys = temp_lmdb.keys
    temp_lmdb.close()
    
    # 选择要加载的索引
    if sample_ratio >= 1.0:
        chosen_indices = np.arange(n, dtype=np.int64)
    else:
        rng = np.random.RandomState(seed)
        k = max(1, int(n * sample_ratio))
        chosen_indices = np.sort(rng.choice(n, size=k, replace=False))
    
    # 如果样本数较少，使用单线程（避免进程开销）
    # 对于大数据集，多进程 LMDB 访问可能导致锁竞争，反而更慢
    # 建议：大数据集使用单线程 + 批量读取，或减少 workers
    if num_workers is None:
        # 对于超大数据集（>1000万），单线程可能更快（避免 LMDB 锁竞争）
        if len(chosen_indices) > 10000000:
            num_workers = 0
        else:
            num_workers = 0
    
    if num_workers == 0 or len(chosen_indices) < 1000:
        # 单线程模式（原始方法，但优化了 LMDB 访问）
        print(f"Loading {len(chosen_indices)} samples (single-threaded)...")
        import lmdb
        import pickle
        
        env = lmdb.open(
            lmdb_path,
            subdir=False,
            readonly=True,
            lock=False,
            readahead=True,  # 启用预读加速
            meminit=False,
            max_readers=256,
            map_size=1099511627776 * 2,  # 2TB map size for large datasets
        )
        
        out = []
        # 使用单个事务批量读取（更高效）
        with env.begin(buffers=True) as txn:  # buffers=True 启用缓冲
            for i in tqdm(chosen_indices, desc="Loading LMDB"):
                key = keys[i]
                datapoint_pickled = txn.get(key)
                if datapoint_pickled is None:
                    continue
                d = pickle.loads(datapoint_pickled)
                
                atoms_raw = d.get("atoms")
                coords_list = d.get("coordinates")
                
                if atoms_raw is None or coords_list is None:
                    continue
                
                # Convert atoms to int32 indices
                if isinstance(atoms_raw, np.ndarray):
                    if atoms_raw.dtype == np.int32 or atoms_raw.dtype == np.int64:
                        atoms = atoms_raw.astype(np.int32)
                        atoms = np.where(
                            (atoms >= 0) & (atoms < NUM_ATOM_TYPES),
                            atoms,
                            ATOM_TYPE_DICT['OTHER']
                        )
                    else:
                        atoms = np.array([
                            ATOM_TYPE_DICT.get(str(a), ATOM_TYPE_DICT['OTHER']) 
                            for a in atoms_raw
                        ], dtype=np.int32)
                elif isinstance(atoms_raw, (list, tuple)):
                    if len(atoms_raw) > 0 and isinstance(atoms_raw[0], str):
                        atoms = np.array([
                            ATOM_TYPE_DICT.get(a, ATOM_TYPE_DICT['OTHER']) 
                            for a in atoms_raw
                        ], dtype=np.int32)
                    else:
                        atoms = np.array(atoms_raw, dtype=np.int32)
                        atoms = np.where(
                            (atoms >= 0) & (atoms < NUM_ATOM_TYPES),
                            atoms,
                            ATOM_TYPE_DICT['OTHER']
                        )
                else:
                    continue
                
                # Normalize coordinates
                if not isinstance(coords_list, (list, tuple)) or len(coords_list) == 0:
                    continue
                
                coords_norm = []
                for c in coords_list:
                    c_arr = np.asarray(c, dtype=np.float32)
                    if c_arr.ndim == 1 and len(c_arr) % 3 == 0:
                        c_arr = c_arr.reshape(-1, 3)
                    if c_arr.ndim == 2 and c_arr.shape[1] == 3 and len(c_arr) == len(atoms):
                        coords_norm.append(c_arr)
                
                if len(coords_norm) == 0:
                    continue
                
                out.append({
                    "atoms": atoms,
                    "coordinates": coords_norm,
                })
        
        env.close()
    else:
        # 多进程模式（优化版：使用 initializer 和只传递 key）
        print(f"Loading {len(chosen_indices)} samples (multiprocessing with {num_workers} workers)...")
        from multiprocessing import Pool
        
        # 优化：只传递 key 字符串，而不是整个 keys 列表和索引
        key_list = [keys[i] for i in chosen_indices]
        
        # 使用 initializer 在进程启动时打开 LMDB（只打开一次）
        with Pool(processes=num_workers, initializer=init_lmdb_worker, initargs=(lmdb_path,)) as pool:
            results = list(tqdm(
                pool.imap(_process_single_sample_optimized, key_list),
                total=len(key_list),
                desc="Loading LMDB (parallel)"
            ))
        
        # 过滤 None 结果
        out = [r for r in results if r is not None]
    
    print(f"Loaded {len(out)} molecules")
    return out


class LazyLMDBDataset(Dataset):
    """懒加载 Dataset：直接从 LMDB 读取，避免全量加载到内存
    
    优化：
    - 使用 LRU 缓存减少重复处理
    - 优化数据处理逻辑，减少不必要的转换
    """
    
    def __init__(self, lmdb_path, max_samples=None, deterministic=False, seed=42, cache_size=1000):
        """
        Args:
            lmdb_path: LMDB 文件路径
            max_samples: 最大样本数
            deterministic: 是否确定性选择构象（用于验证集）
            seed: 随机种子（仅用于确定性模式）
            cache_size: LRU 缓存大小（0 表示禁用缓存）
        """
        # LMDBDataset 初始化阶段只建立 key 索引并立即关闭临时环境。
        # 主进程建立一次索引，worker 继承该索引，并在首次 __getitem__ 时
        # 各自延迟打开只读 LMDB 环境，避免每个 worker 重复扫描全部 key。
        self.lmdb_path = lmdb_path
        self.max_samples = max_samples
        self.lmdb = LMDBDataset(self.lmdb_path, max_samples=self.max_samples)
        self._dataset_len = len(self.lmdb)
        
        self.deterministic = deterministic
        self.cache_size = cache_size
        
        # 使用 functools.lru_cache 缓存处理结果（仅对确定性模式有效）
        if deterministic and cache_size > 0:
            from functools import lru_cache
            self._getitem_cached = lru_cache(maxsize=cache_size)(self._getitem_impl)
        else:
            self._getitem_cached = None
        
        if deterministic:
            np.random.seed(seed)
    
    def _get_lmdb(self):
        """延迟初始化 LMDBDataset（每个 worker 独立创建）"""
        if self.lmdb is None:
            self.lmdb = LMDBDataset(self.lmdb_path, max_samples=self.max_samples)
        return self.lmdb
    
    def __len__(self):
        return self._dataset_len
    
    def __getitem__(self, idx):
        """获取单个样本（带缓存优化）"""
        # 对于确定性模式，使用缓存
        if self._getitem_cached is not None:
            return self._getitem_cached(idx)
        else:
            return self._getitem_impl(idx)
    
    def _getitem_impl(self, idx):
        """实际的数据处理逻辑"""
        # 【修复】延迟初始化 LMDB，确保每个 worker 独立创建句柄
        lmdb = self._get_lmdb()
        # 从 LMDB 懒加载
        data = lmdb[idx]
        atoms_raw = data.get("atoms", [])
        coords_list = data.get("coordinates", [])
        
        if len(coords_list) == 0:
            # 如果没有坐标，返回空数据（会被跳过）
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        
        # 优化：原子类型转换（减少不必要的数组创建）
        if isinstance(atoms_raw, np.ndarray):
            if atoms_raw.dtype in (np.int32, np.int64):
                # 直接使用，避免复制
                atoms = atoms_raw.astype(np.int32, copy=False)
                # 使用 in-place 操作优化范围检查
                mask = (atoms < 0) | (atoms >= NUM_ATOM_TYPES)
                if mask.any():
                    atoms = np.where(mask, ATOM_TYPE_DICT['OTHER'], atoms)
            else:
                # 字符串或其他类型，需要转换
                atoms = np.array([
                    ATOM_TYPE_DICT.get(str(a), ATOM_TYPE_DICT['OTHER']) 
                    for a in atoms_raw
                ], dtype=np.int32)
        elif isinstance(atoms_raw, (list, tuple)):
            if len(atoms_raw) > 0 and isinstance(atoms_raw[0], str):
                atoms = np.array([
                    ATOM_TYPE_DICT.get(a, ATOM_TYPE_DICT['OTHER']) 
                    for a in atoms_raw
                ], dtype=np.int32)
            else:
                atoms = np.array(atoms_raw, dtype=np.int32)
                mask = (atoms < 0) | (atoms >= NUM_ATOM_TYPES)
                if mask.any():
                    atoms = np.where(mask, ATOM_TYPE_DICT['OTHER'], atoms)
        else:
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        
        # 优化：坐标处理（提前选择构象，减少处理）
        # 先选择构象索引，再处理选中的构象
        if self.deterministic:
            coords_idx = 0
        else:
            coords_idx = torch.randint(0, len(coords_list), (1,)).item()
        
        # 只处理选中的构象
        coords = ensure_3d_coords(coords_list[coords_idx])
        if coords is None or len(coords) == 0:
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        if not np.isfinite(coords).all():
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        
        coords = center_coordinates(coords)  # 使用统一的去中心化函数
        if not np.isfinite(coords).all():
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        
        # torch.from_numpy is unavailable in some Torch/NumPy ABI combinations.
        # torch.tensor performs a small copy but remains compatible in workers.
        return Data(
            x=torch.tensor(atoms, dtype=torch.long),
            pos=torch.tensor(coords, dtype=torch.float32),
        )


class SimpleDataset(Dataset):
    """Dataset that returns raw PyG Data with x and pos (for in-memory loading)."""
    
    def __init__(self, data_list, deterministic=False):
        """
        Args:
            data_list: List of dicts with 'atoms' and 'coordinates'
            deterministic: If True, always select first conformer; If False, randomly select a conformer
        """
        self.data_list = data_list
        self.deterministic = deterministic
    
    def __len__(self):
        return len(self.data_list)
    
    def __getitem__(self, idx):
        d = self.data_list[idx]
        atoms = d["atoms"]
        coords_list = d["coordinates"]
        
        if len(coords_list) == 0:
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        
        # 选择构象：deterministic=True时选择第一个，False时随机选择
        if self.deterministic:
            coords = coords_list[0]
        else:
            # 使用 torch.randint 随机选择一个构象
            coords = coords_list[torch.randint(0, len(coords_list), (1,)).item()]
        
        # === 必须进行去中心化，与 LazyLMDBDataset 保持一致 ===
        coords = center_coordinates(coords)  # 使用统一的去中心化函数
        # ========================================================
        if not np.isfinite(coords).all():
            return Data(x=torch.empty(0, dtype=torch.long), pos=torch.empty(0, 3))
        
        # Return PyG Data object directly
        return Data(
            x=torch.tensor(atoms, dtype=torch.long),
            pos=torch.tensor(coords, dtype=torch.float32),
        )


def train_epoch(
    model, 
    train_loader, 
    optimizer, 
    device,
    task_mode,
    task_list,
    max_angle_deg_scoring,
    max_distance_scoring,
    max_angle_deg_refinement,
    max_distance_refinement,
    scoring_weight,
    refinement_weight,
    mask_weight,
    token_loss_weight,
    coord_loss_weight,
    pair_loss_weight,
    refine_R_weight=0.1,
    refine_t_weight=0.1,
    refine_coord_weight=1.0,
    refine_area_weight=1.0,
    refine_slot_anchor_weight=1.0,
    refine_slot_pair_weight=1.0,
    refine_spread_weight=0.02,
    use_amp=False,
    scaler=None,
    scheduler=None,
    global_step=0,
    resume_step=0,
    epoch=0,  # 添加epoch参数
    log_wandb=False,
    wandb_log_interval=10,
    valid_loader=None,
    val_interval_steps=3000,
    best_loss=float('inf'),
    save_dir=None,
    ckpt_keep=3,
    rank=0,
    run_all_tasks_in_joint=True,
    train_print_interval=200,
    loss_log_interval=5000,
    loss_log_file=None,
    recent_ckpts=None,  # CSV文件路径，用于保存loss
    stage1_end=None,  # joint：第 1 个 epoch 结束步（不含）：此前仅 Mask
    stage2_end=None,  # joint：第 2 个 epoch 前半结束步（不含）：此前 Mask+Scoring；此后全任务
    refinement_ramp_mid_step=None,  # joint：step < 此值时用 Stage3 refinement 倍率，否则 Stage4 倍率
    refinement_phase1_scale=1.0,
    refinement_phase2_scale=1.15,
    refinement_phase1_freeze_encoder=True,
    refine_rt_gate_phase1_floor=0.0,
    refine_rt_gate_phase2_floor_start=0.001,
    refine_rt_gate_phase2_floor_end=0.05,
    refine_rt_gate_phase2_ramp_steps=20000,
    refine_ratio_ema_decay=0.95,
    refine_ratio_gate_low=0.2,
    refine_ratio_gate_high=0.4,
    refine_weight_cap_low=0.03,
    refine_weight_cap_mid=0.08,
):
    """Train for one epoch.
    
    Args:
        task_mode: 'mask', 'scoring', 'refinement', or 'joint'
        - If 'joint' and run_all_tasks_in_joint=True: run all three tasks for each batch, sum losses
        - If 'joint' and run_all_tasks_in_joint=False: randomly sample one task from task_list per batch (default)
        - Otherwise, use the specified task for all batches
        run_all_tasks_in_joint: If True, in joint mode run all tasks per batch.
                                If False (default), randomly sample one task per batch (faster, less memory).
        scheduler: Learning rate scheduler
        global_step: Global step counter for wandb logging
        log_wandb: Whether to log to wandb
        
        joint 分阶段（由 main 传入 stage1_end / stage2_end）：
        - Stage1: step < stage1_end → 仅 Mask
        - Stage2: stage1_end <= step < stage2_end → Mask + Scoring
        - Stage3: stage2_end <= step < refinement_ramp_mid_step → 全任务，refinement 用 phase1 倍率
        - Stage4: step >= refinement_ramp_mid_step → 全任务，refinement 用 phase2 倍率
    """
    model.train()
    
    total_scoring = torch.zeros((), device=device)
    total_refine = torch.zeros((), device=device)
    total_mask = torch.zeros((), device=device)
    n_scoring = n_refine = n_mask = 0
    step = global_step
    if recent_ckpts is None:
        recent_ckpts = []
    
    # 【滑动窗口】用于保存最近 1000 步的 loss 值（用于 CSV 记录）
    from collections import deque
    recent_scoring_losses = deque(maxlen=1000)
    recent_refine_losses = deque(maxlen=1000)
    recent_mask_losses = deque(maxlen=1000)
    ema_valid_refine_kabsch_ratio = None
    skip_counts = {
        "empty_data": 0,
        "all_zero_coords": 0,
        "nonfinite_coords": 0,
        "nonfinite_grad": 0,
    }
    consecutive_nonfinite_grad = 0

    def summarize_nonfinite_grads(limit=8):
        bad = []
        for name, param in model.named_parameters():
            if param.grad is None:
                continue
            has_nan = bool(torch.isnan(param.grad).any().item())
            has_inf = bool(torch.isinf(param.grad).any().item())
            if has_nan or has_inf:
                bad.append(f"{name}({'NaN' if has_nan else ''}{'+Inf' if has_inf else ''})")
                if len(bad) >= limit:
                    break
        return ", ".join(bad)

    def clip_and_check_gradients():
        """Clip once per step; inspect individual parameters only on failure."""
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
        is_finite = bool(torch.isfinite(grad_norm).item())
        if not is_finite and rank == 0:
            print(
                f"[Warning] Step {step}: Gradient norm is NaN/Inf. "
                "Zeroing all grads to maintain DDP sync."
            )
            print(f"  First non-finite grads: {summarize_nonfinite_grads()}")
        return is_finite

    def zero_nonfinite_gradients():
        for param in model.parameters():
            if param.grad is not None:
                param.grad.zero_()
    
    # 【断点续训】如果 resume_step > 0，说明需要跳过已训练的批次
    if resume_step > 0 and rank == 0:
        print(f"[Resume] Starting from step {global_step}, will skip batches until step >= {resume_step}")
    
    # ========== 分阶段冻结/解冻策略 ==========
    # 如果 stage1_end 和 stage2_end 未提供，使用默认值（向后兼容）
    if stage1_end is None:
        stage1_end = 10  # 默认值：向后兼容
    if stage2_end is None:
        stage2_end = 30  # 默认值：向后兼容
    
    for data in tqdm(train_loader, desc="Training", disable=rank != 0):
        # Skip invalid batches
        #if data is None or data.x.size(0) == 0:
           # continue
        
        # 【断点续训】跳过已训练的批次（仅在恢复训练且当前 epoch 是恢复的 epoch 时）
        if step < resume_step:
            step += 1  # 步数计数器依然要走，保持与 DataLoader 同步
            if step % 1000 == 0 and rank == 0:
                print(f"[Resume] Skipping batch... current step {step} / target {resume_step} (remaining: {resume_step - step})")
            continue
        elif resume_step > 0 and step == resume_step and rank == 0:
            # 到达恢复点，开始正常训练
            print(f"[Resume] Reached resume point at step {step}, starting normal training")
        # 【修复】数据有效性校验：检测损坏的数据（全零、全掩码等）
        if rank == 0 and step % 1000 == 0:
            # 定期检查数据有效性（避免性能开销）
            if hasattr(data, 'x') and hasattr(data, 'pos'):
                if data.x.numel() > 0:
                    x_sum = data.x.sum().item()
                    pos_sum = data.pos.abs().sum().item()
                    if x_sum == 0 or pos_sum == 0:
                        print(f"[Warning] Step {step}: Detected suspicious data - x_sum={x_sum}, pos_sum={pos_sum}")
        
        # 快速检查：如果数据明显异常，跳过这个 batch
        if hasattr(data, 'x') and hasattr(data, 'pos'):
            if data.x.numel() == 0 or data.pos.numel() == 0:
                skip_counts["empty_data"] += 1
                if rank == 0:
                    print(
                        f"[Warning] Step {step}: Empty data detected, skipping batch "
                        f"(empty_data_skips={skip_counts['empty_data']})"
                    )
                continue
            # 检查坐标是否全为零（可能是损坏的数据）
            if data.pos.abs().sum().item() < 1e-6:
                skip_counts["all_zero_coords"] += 1
                if rank == 0:
                    print(
                        f"[Warning] Step {step}: All-zero coordinates detected, skipping batch "
                        f"(all_zero_coord_skips={skip_counts['all_zero_coords']})"
                    )
                continue
            if not bool(torch.isfinite(data.pos).all().item()):
                skip_counts["nonfinite_coords"] += 1
                if rank == 0:
                    print(
                        f"[Warning] Step {step}: Non-finite coordinates detected, skipping batch "
                        f"(nonfinite_coord_skips={skip_counts['nonfinite_coords']})"
                    )
                continue
        
        data = data.to(device, non_blocking=True)
        
        optimizer.zero_grad(set_to_none=True)
        skip_unified_backward = False
        refinement_detach_encoder = False
        current_refine_rt_gate_floor = 0.0
        
        # ========== 分阶段训练策略：根据 step 动态调整任务权重 ==========
        # 仅在 joint 多任务模式下使用分阶段权重；单任务模式下不做阶段裁剪
        if task_mode == 'joint':
            # Stage1 [0, stage1_end)：第 1 个 epoch，仅 Mask
            # Stage2 [stage1_end, stage2_end)：第 2 个 epoch 前半，Mask + Scoring
            # Stage3/4 [stage2_end, +inf)：全任务；Refinement 分两档倍率
            if step < stage1_end:
                current_mask_weight = mask_weight
                current_scoring_weight = 0.0
                current_refinement_weight = 0.0
                training_stage = "Stage 1: Mask Only"
            elif step < stage2_end:
                current_mask_weight = mask_weight
                current_scoring_weight = scoring_weight
                current_refinement_weight = 0.0
                training_stage = "Stage 2: Mask + Scoring"
            else:
                current_mask_weight = mask_weight
                current_scoring_weight = scoring_weight
                if (
                    refinement_ramp_mid_step is None
                    or refinement_ramp_mid_step <= stage2_end
                ):
                    current_refinement_weight = refinement_weight
                    current_refine_rt_gate_floor = refinement_rt_gate_floor_for_step(
                        step,
                        stage2_end,
                        refinement_ramp_mid_step,
                        refine_rt_gate_phase1_floor,
                        refine_rt_gate_phase2_floor_start,
                        refine_rt_gate_phase2_floor_end,
                        refine_rt_gate_phase2_ramp_steps,
                    )
                    training_stage = "Stage 3: All Tasks"
                elif step < refinement_ramp_mid_step:
                    current_refinement_weight = refinement_weight * refinement_phase1_scale
                    refinement_detach_encoder = bool(refinement_phase1_freeze_encoder)
                    current_refine_rt_gate_floor = refinement_rt_gate_floor_for_step(
                        step,
                        stage2_end,
                        refinement_ramp_mid_step,
                        refine_rt_gate_phase1_floor,
                        refine_rt_gate_phase2_floor_start,
                        refine_rt_gate_phase2_floor_end,
                        refine_rt_gate_phase2_ramp_steps,
                    )
                    training_stage = (
                        f"Stage 3: All Tasks — refinement weight scale ×{refinement_phase1_scale:.3g}"
                    )
                else:
                    current_refinement_weight = refinement_weight * refinement_phase2_scale
                    current_refine_rt_gate_floor = refinement_rt_gate_floor_for_step(
                        step,
                        stage2_end,
                        refinement_ramp_mid_step,
                        refine_rt_gate_phase1_floor,
                        refine_rt_gate_phase2_floor_start,
                        refine_rt_gate_phase2_floor_end,
                        refine_rt_gate_phase2_ramp_steps,
                    )
                    training_stage = (
                        f"Stage 4: All Tasks — refinement weight scale ×{refinement_phase2_scale:.3g}"
                    )
                if ema_valid_refine_kabsch_ratio is not None:
                    if ema_valid_refine_kabsch_ratio < refine_ratio_gate_low:
                        current_refinement_weight = min(
                            current_refinement_weight, refine_weight_cap_low
                        )
                    elif ema_valid_refine_kabsch_ratio < refine_ratio_gate_high:
                        current_refinement_weight = min(
                            current_refinement_weight, refine_weight_cap_mid
                        )
        else:
            # 单任务模式：不做阶段裁剪，始终启用当前任务
            if task_mode == 'mask':
                current_mask_weight = mask_weight
                current_scoring_weight = 0.0
                current_refinement_weight = 0.0
                training_stage = "Single Task: Mask"
            elif task_mode == 'scoring':
                current_mask_weight = 0.0
                current_scoring_weight = scoring_weight
                current_refinement_weight = 0.0
                training_stage = "Single Task: Scoring"
            elif task_mode == 'refinement':
                current_mask_weight = 0.0
                current_scoring_weight = 0.0
                current_refinement_weight = refinement_weight
                training_stage = "Single Task: Refinement"
            else:
                # 安全兜底
                current_mask_weight = mask_weight
                current_scoring_weight = scoring_weight
                current_refinement_weight = refinement_weight
                training_stage = f"Single Task: {task_mode}"
        
        # 每 1000 步打印一次当前训练阶段（避免日志过多）
        if step % 1000 == 0 and rank == 0:
            print(f"[Training Stage] Step {step}: {training_stage} "
                  f"(Mask={current_mask_weight:.2f}, Scoring={current_scoring_weight:.2f}, "
                  f"Refinement={current_refinement_weight:.2f})")

        if task_mode == 'joint' and run_all_tasks_in_joint:
            # Backward immediately after each task to bound activation memory.
            # In DDP, accumulate the earlier task gradients locally and let only
            # the final active task synchronize the complete accumulated grads.
            mask_sync_gradients = (
                current_scoring_weight <= 0 and current_refinement_weight <= 0
            )
            with ddp_sync_context(model, mask_sync_gradients):
                with torch.amp.autocast('cuda', enabled=use_amp):
                    out_mask = model(data, task='mask')
                    loss_mask, token_loss, coord_loss, pair_loss = compute_mask_loss(
                        out_mask,
                        token_weight=token_loss_weight,
                        coord_weight=coord_loss_weight,
                        pair_weight=pair_loss_weight,
                    )
                
                    # Detailed scalar diagnostics synchronize the GPU, so run them
                    # periodically. Non-finite gradients are still checked every step.
                    if step % 1000 == 0 and (
                        not bool(torch.isfinite(loss_mask).item())
                        or loss_mask.item() > 100.0
                    ):
                        if rank == 0:
                            print(f"[Warning] Step {step}: Mask loss is abnormal (value: {loss_mask.item() if not torch.isnan(loss_mask) and not torch.isinf(loss_mask) else 'NaN/Inf'}), "
                                  f"token_loss: {token_loss.item()}, coord_loss: {coord_loss.item()}")
                            # 检查坐标预测和目标
                            if 'coord_pred' in out_mask and 'coord_targets' in out_mask:
                                coord_pred = out_mask['coord_pred']
                                coord_targets = out_mask['coord_targets']
                                print(f"  coord_pred stats: min={coord_pred.min().item():.2f}, max={coord_pred.max().item():.2f}, "
                                      f"mean={coord_pred.mean().item():.2f}, has_nan={torch.isnan(coord_pred).any()}, "
                                      f"has_inf={torch.isinf(coord_pred).any()}")
                                print(f"  coord_targets stats: min={coord_targets.min().item():.2f}, max={coord_targets.max().item():.2f}, "
                                      f"mean={coord_targets.mean().item():.2f}, has_nan={torch.isnan(coord_targets).any()}, "
                                      f"has_inf={torch.isinf(coord_targets).any()}")
                        # 如果loss异常，将其限制在一个合理范围内
                        loss_mask = (
                            torch.clamp(loss_mask, max=100.0)
                            if not torch.isnan(loss_mask) and not torch.isinf(loss_mask)
                            else torch.nan_to_num(loss_mask, nan=0.0, posinf=0.0, neginf=0.0) * 0.0
                            + loss_mask.new_tensor(10.0)
                        )
                
                    loss_mask = loss_mask * current_mask_weight
                if use_amp and scaler is not None:
                    scaler.scale(loss_mask).backward()
                else:
                    loss_mask.backward()
            loss_mask = loss_mask.detach()
            del token_loss, coord_loss, pair_loss
            del out_mask

            loss_score = loss_mask.new_zeros(())
            negative_self_pair_rate = loss_mask.new_zeros(())
            score_acc = loss_mask.new_zeros(())
            score_pos_prob = loss_mask.new_zeros(())
            score_neg_prob = loss_mask.new_zeros(())
            score_prob_gap = loss_mask.new_zeros(())
            score_cross_edges_mean = loss_mask.new_zeros(())
            score_clash_min_mean = loss_mask.new_zeros(())
            score_resample_success_rate = loss_mask.new_zeros(())
            score_cross_edge_ok_rate = loss_mask.new_zeros(())
            if current_scoring_weight > 0:
                score_sync_gradients = current_refinement_weight <= 0
                with ddp_sync_context(model, score_sync_gradients):
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        out_score = model(
                            data, task='scoring',
                            max_angle_deg=max_angle_deg_scoring,
                            max_distance=max_distance_scoring
                        )
                        loss_score_raw = compute_scoring_loss(out_score)
                        loss_score = loss_score_raw * current_scoring_weight
                    if use_amp and scaler is not None:
                        scaler.scale(loss_score).backward()
                    else:
                        loss_score.backward()
                loss_score = loss_score.detach()
                del loss_score_raw
                negative_self_pair_rate = out_score.get(
                    "negative_self_pair_rate",
                    loss_score.new_zeros(()),
                ).detach()
                score_acc = out_score.get(
                    "score_acc",
                    loss_score.new_zeros(()),
                ).detach()
                score_pos_prob = out_score.get(
                    "score_pos_prob",
                    loss_score.new_zeros(()),
                ).detach()
                score_neg_prob = out_score.get(
                    "score_neg_prob",
                    loss_score.new_zeros(()),
                ).detach()
                score_prob_gap = out_score.get(
                    "score_prob_gap",
                    loss_score.new_zeros(()),
                ).detach()
                score_cross_edges_mean = out_score.get(
                    "score_cross_edges_mean",
                    loss_score.new_zeros(()),
                ).detach()
                score_clash_min_mean = out_score.get(
                    "score_clash_min_mean",
                    loss_score.new_zeros(()),
                ).detach()
                score_resample_success_rate = out_score.get(
                    "score_resample_success_rate",
                    loss_score.new_zeros(()),
                ).detach()
                score_cross_edge_ok_rate = out_score.get(
                    "score_cross_edge_ok_rate",
                    loss_score.new_zeros(()),
                ).detach()
                del out_score

            loss_refine = loss_mask.new_zeros(())
            anchor_residual_ratio = loss_mask.new_zeros(())
            valid_refine_ot_ratio = loss_mask.new_zeros(())
            valid_refine_kabsch_ratio = loss_mask.new_zeros(())
            refinement_metrics = zero_refinement_metrics(loss_mask)
            if current_refinement_weight > 0:
                with ddp_sync_context(model, True):
                    # Keep refinement geometry in FP32 for numerical stability.
                    with torch.amp.autocast('cuda', enabled=False):
                        out_refine = model(
                            data, task='refinement',
                            max_angle_deg=max_angle_deg_refinement,
                            max_distance=max_distance_refinement,
                            detach_encoder=refinement_detach_encoder,
                            detach_kabsch=refinement_detach_encoder,
                            refine_rt_gate_floor=current_refine_rt_gate_floor,
                        )
                        loss_refine_raw, R_loss, t_loss, coord_refine_loss, area_loss = compute_refinement_loss(
                            out_refine,
                            R_weight=refine_R_weight,
                            t_weight=refine_t_weight,
                            coord_weight=refine_coord_weight,
                            area_weight=refine_area_weight,
                            slot_anchor_weight=refine_slot_anchor_weight,
                            slot_pair_weight=refine_slot_pair_weight,
                            spread_weight=refine_spread_weight,
                        )
                        loss_refine = loss_refine_raw * current_refinement_weight
                    if use_amp and scaler is not None:
                        scaler.scale(loss_refine).backward()
                    else:
                        loss_refine.backward()
                loss_refine = loss_refine.detach()
                del loss_refine_raw, R_loss, t_loss, coord_refine_loss, area_loss
                anchor_residual_ratio = out_refine.get(
                    "anchor_residual_ratio",
                    loss_refine.new_zeros(()),
                ).detach()
                valid_refine_ot_ratio = out_refine.get(
                    "valid_refine_ot_ratio",
                    loss_refine.new_zeros(()),
                ).detach()
                valid_refine_kabsch_ratio = out_refine.get(
                    "valid_refine_kabsch_ratio",
                    loss_refine.new_zeros(()),
                ).detach()
                refinement_metrics = collect_refinement_metrics(out_refine, loss_refine)
                valid_ratio_scalar = float(valid_refine_kabsch_ratio.item())
                if ema_valid_refine_kabsch_ratio is None:
                    ema_valid_refine_kabsch_ratio = valid_ratio_scalar
                else:
                    ema_valid_refine_kabsch_ratio = (
                        refine_ratio_ema_decay * ema_valid_refine_kabsch_ratio
                        + (1.0 - refine_ratio_ema_decay) * valid_ratio_scalar
                    )
                del out_refine

            if current_mask_weight > 0:
                mask_stat = loss_mask.detach() / current_mask_weight
                total_mask += mask_stat
            n_mask += 1
            if current_scoring_weight > 0:
                has_valid_negative = int(getattr(data, "num_graphs", 1)) > 1
                if has_valid_negative:
                    scoring_stat = loss_score.detach() / current_scoring_weight
                    total_scoring += scoring_stat
                    n_scoring += 1
            if current_refinement_weight > 0:
                refine_stat = loss_refine.detach() / current_refinement_weight
                total_refine += refine_stat
                n_refine += 1

            loss = loss_mask.detach() + loss_score.detach() + loss_refine.detach()
            
            # 【滑动窗口】记录当前 step 的 loss 值（用于 CSV 记录）
            if current_mask_weight > 0:
                recent_mask_losses.append(mask_stat)
            if current_scoring_weight > 0:
                if has_valid_negative:
                    recent_scoring_losses.append(scoring_stat)
            if current_refinement_weight > 0:
                recent_refine_losses.append(refine_stat)
            
            # Task-level backwards are complete; only unscale/clip/step remains.
            skip_unified_backward = True
            # 保存任务名称用于打印
            current_task = "joint_all"
            # 跳过后续的单任务处理，直接进行反向传播
            task = "joint_all"

        else:
            # 单任务模式或确定性抽取 joint（避免DDP多卡选择不同任务）
            if task_mode == 'joint':
                # 根据分阶段策略，限制可选任务
                if step < stage1_end:
                    # 第一阶段：只允许 mask 任务
                    available_tasks = [t for t in task_list if t == "mask"]
                    # 【FIX】使用确定性选择，确保所有卡选择相同任务
                    task_idx = step % len(available_tasks) if available_tasks else 0
                    task = available_tasks[task_idx] if available_tasks else "mask"
                elif step < stage2_end:
                    # 第二阶段：允许 mask 和 scoring
                    available_tasks = [t for t in task_list if t in ["mask", "scoring"]]
                    # 【FIX】使用确定性选择，确保所有卡选择相同任务
                    task_idx = step % len(available_tasks) if available_tasks else 0
                    task = available_tasks[task_idx] if available_tasks else "mask"
                else:
                    # 第三阶段：允许所有任务
                    task_idx = step % len(task_list)
                    task = task_list[task_idx]
            else:
                task = task_mode
            
            # 检查任务是否在当前阶段允许（不要continue，避免DDP死锁）
            # 注意：只有在 joint 多任务模式下才根据阶段跳过任务；
            # 单任务模式（task_mode != 'joint'）不做阶段裁剪。
            if task_mode == 'joint':
                if step < stage1_end and task != "mask":
                    # 第一阶段：跳过非 mask 任务
                    if rank == 0 and step % 1000 == 0:
                        print(f"[Warning] Step {step}: Task '{task}' skipped in Stage 1 (Mask Only). Setting loss=0 to maintain DDP sync.")
                    # 【FIX】不要continue，而是设置零loss并保留梯度图
                    loss = torch.tensor(0.0, device=device, requires_grad=True)
                    # 跳过后续任务计算，直接进入backward
                    task = "skip"
                elif step < stage2_end and task == "refinement":
                    # 第二阶段：跳过 refinement 任务
                    if rank == 0 and step % 1000 == 0:
                        print(f"[Warning] Step {step}: Task 'refinement' skipped in Stage 2 (Mask + Scoring). Setting loss=0 to maintain DDP sync.")
                    # 【FIX】不要continue，而是设置零loss并保留梯度图
                    loss = torch.tensor(0.0, device=device, requires_grad=True)
                    # 跳过后续任务计算，直接进入backward
                    task = "skip"
        
        if task == "mask":
            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(data, task='mask')
                loss, token_loss, coord_loss, pair_loss = compute_mask_loss(
                    outputs,
                    token_weight=token_loss_weight,
                    coord_weight=coord_loss_weight,
                    pair_weight=pair_loss_weight,
                )
                loss = loss * current_mask_weight
            
            mask_stat = loss.detach() / current_mask_weight
            total_mask += mask_stat
            n_mask += 1
            # 【滑动窗口】记录当前 step 的 loss 值
            if current_mask_weight > 0:
                recent_mask_losses.append(mask_stat)
            
        elif task == "scoring":
            # 检查是否在允许的阶段
            if current_scoring_weight == 0:
                if rank == 0 and step % 1000 == 0:
                    print(f"[Warning] Step {step}: Scoring task skipped (not enabled in current stage). Setting loss=0 to maintain DDP sync.")
                # 【FIX】不要continue，而是设置零loss并保留梯度图
                loss = torch.tensor(0.0, device=device, requires_grad=True)
                task = "skip"
            with torch.amp.autocast('cuda', enabled=use_amp):
                outputs = model(
                    data, task='scoring',
                    max_angle_deg=max_angle_deg_scoring,
                    max_distance=max_distance_scoring
                )
                loss = compute_scoring_loss(outputs) * current_scoring_weight
            
            has_valid_negative = int(getattr(data, "num_graphs", 1)) > 1
            if current_scoring_weight > 0 and has_valid_negative:
                scoring_stat = loss.detach() / current_scoring_weight
                total_scoring += scoring_stat
                n_scoring += 1
                # 【滑动窗口】记录当前 step 的 loss 值
                recent_scoring_losses.append(scoring_stat)
            
        elif task == "refinement":
            # 检查是否在允许的阶段
            if current_refinement_weight == 0:
                if rank == 0 and step % 1000 == 0:
                    print(f"[Warning] Step {step}: Refinement task skipped (not enabled in current stage). Setting loss=0 to maintain DDP sync.")
                # 【FIX】不要continue，而是设置零loss并保留梯度图
                loss = torch.tensor(0.0, device=device, requires_grad=True)
                task = "skip"
            # Refinement geometry remains FP32 even when AMP is enabled.
            with torch.amp.autocast('cuda', enabled=False):
                outputs = model(
                    data, task='refinement',
                    max_angle_deg=max_angle_deg_refinement,
                    max_distance=max_distance_refinement,
                    detach_encoder=refinement_detach_encoder,
                    detach_kabsch=refinement_detach_encoder,
                    refine_rt_gate_floor=current_refine_rt_gate_floor,
                )
                # 1. 先解包获取原始 loss
                loss, R_loss, t_loss, coord_refine_loss, area_loss = compute_refinement_loss(
                    outputs,
                    R_weight=refine_R_weight,
                    t_weight=refine_t_weight,
                    coord_weight=refine_coord_weight,
                    area_weight=refine_area_weight,
                    slot_anchor_weight=refine_slot_anchor_weight,
                    slot_pair_weight=refine_slot_pair_weight,
                    spread_weight=refine_spread_weight,
                )
                # 2. 再单独乘以权重
                loss = loss * current_refinement_weight
            
            refine_stat = loss.detach() / current_refinement_weight
            total_refine += refine_stat
            n_refine += 1
            # 【滑动窗口】记录当前 step 的 loss 值
            recent_refine_losses.append(refine_stat)
        elif task == "joint_all":  # <--- 【添加这两行代码】
            pass
        elif task == "skip":
            # 任务被跳过，loss已经设置为0，直接进入backward
            pass
        else:
            # 未知任务，设置零loss并保留梯度图
            if rank == 0:
                print(f"[Warning] Step {step}: Unknown task '{task}'. Setting loss=0 to maintain DDP sync.")
            loss = torch.tensor(0.0, device=device, requires_grad=True)
        
        # 检查loss是否为NaN或Inf，如果是则跳过这个batch
        if not bool(torch.isfinite(loss).item()):
            if rank == 0:
                print(f"[Warning] Step {step}: Loss is NaN/Inf. Setting loss to 0 to maintain DDP sync.")
            # 将 loss 置为 0，并保留梯度计算图（requires_grad=True），确保 DDP 钩子被触发
            loss = torch.tensor(0.0, device=device, requires_grad=True)
            # 或者对于 joint 模式，确保所有参与计算的 loss 都归零
        
        # Backward
        if skip_unified_backward:
            # Joint mode already performed one synchronized backward per task.
            if use_amp and scaler is not None:
                scaler.unscale_(optimizer)
                
                if not clip_and_check_gradients():
                    skip_counts["nonfinite_grad"] += 1
                    consecutive_nonfinite_grad += 1
                    if rank == 0 and (consecutive_nonfinite_grad <= 5 or consecutive_nonfinite_grad % 20 == 0):
                        print(
                            f"  Non-finite grad skips: total={skip_counts['nonfinite_grad']}, "
                            f"consecutive={consecutive_nonfinite_grad}. "
                            "If this keeps increasing, resume from an earlier clean checkpoint and lower LR/refinement weight."
                        )
                    zero_nonfinite_gradients()
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    skip_unified_backward = False
                    step += 1
                    continue
                
                scaler.step(optimizer)
                scaler.update()
                consecutive_nonfinite_grad = 0
            else:
                if not clip_and_check_gradients():
                    skip_counts["nonfinite_grad"] += 1
                    consecutive_nonfinite_grad += 1
                    if rank == 0 and (consecutive_nonfinite_grad <= 5 or consecutive_nonfinite_grad % 20 == 0):
                        print(
                            f"  Non-finite grad skips: total={skip_counts['nonfinite_grad']}, "
                            f"consecutive={consecutive_nonfinite_grad}. "
                            "If this keeps increasing, resume from an earlier clean checkpoint and lower LR/refinement weight."
                        )
                    zero_nonfinite_gradients()
                    optimizer.zero_grad(set_to_none=True)
                    skip_unified_backward = False
                    step += 1
                    continue
                
                optimizer.step()
                consecutive_nonfinite_grad = 0
        elif use_amp and scaler is not None:
            scaler.scale(loss).backward()
            
            # 梯度裁剪（在scaler.scale之后）
            scaler.unscale_(optimizer)
            
            if not clip_and_check_gradients():
                skip_counts["nonfinite_grad"] += 1
                consecutive_nonfinite_grad += 1
                if rank == 0 and (consecutive_nonfinite_grad <= 5 or consecutive_nonfinite_grad % 20 == 0):
                    print(
                        f"  Non-finite grad skips: total={skip_counts['nonfinite_grad']}, "
                        f"consecutive={consecutive_nonfinite_grad}. "
                        "If this keeps increasing, resume from an earlier clean checkpoint and lower LR/refinement weight."
                    )
                zero_nonfinite_gradients()
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue
            
            scaler.step(optimizer)
            scaler.update()
            consecutive_nonfinite_grad = 0
        else:
            loss.backward()
            
            if not clip_and_check_gradients():
                skip_counts["nonfinite_grad"] += 1
                consecutive_nonfinite_grad += 1
                if rank == 0 and (consecutive_nonfinite_grad <= 5 or consecutive_nonfinite_grad % 20 == 0):
                    print(
                        f"  Non-finite grad skips: total={skip_counts['nonfinite_grad']}, "
                        f"consecutive={consecutive_nonfinite_grad}. "
                        "If this keeps increasing, resume from an earlier clean checkpoint and lower LR/refinement weight."
                    )
                zero_nonfinite_gradients()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                continue
            
            optimizer.step()
            consecutive_nonfinite_grad = 0
        
        # Update learning rate (scheduler step after optimizer step)
        # 注意：不要在这里手动修改 optimizer.param_groups 中的 lr，
        # 否则会被 scheduler.step() 覆盖。所有 LR 变化都通过 scheduler 控制。
        if scheduler is not None:
            scheduler.step()
        
        # Periodic console logging.
        if step % train_print_interval == 0 and rank == 0:
            if task_mode == 'joint' and run_all_tasks_in_joint:
                mask_loss_display = loss_mask.item() / current_mask_weight if current_mask_weight > 0 else 0.0
                scoring_loss_display = loss_score.item() / current_scoring_weight if current_scoring_weight > 0 else 0.0
                refinement_loss_display = loss_refine.item() / current_refinement_weight if current_refinement_weight > 0 else 0.0
                negative_self_pair_rate_value = float(negative_self_pair_rate.item())
                score_acc_value = float(score_acc.item())
                score_pos_prob_value = float(score_pos_prob.item())
                score_neg_prob_value = float(score_neg_prob.item())
                score_prob_gap_value = float(score_prob_gap.item())
                score_cross_edges_value = float(score_cross_edges_mean.item())
                score_clash_min_value = float(score_clash_min_mean.item())
                score_resample_success_value = float(score_resample_success_rate.item())
                score_cross_edge_ok_value = float(score_cross_edge_ok_rate.item())
                anchor_ratio = float(anchor_residual_ratio.item())
                valid_ot_ratio_value = float(valid_refine_ot_ratio.item())
                valid_kabsch_ratio_value = float(valid_refine_kabsch_ratio.item())
                ema_ratio_value = (
                    float(ema_valid_refine_kabsch_ratio)
                    if ema_valid_refine_kabsch_ratio is not None
                    else 0.0
                )
                rmsd_before = float(refinement_metrics["B_RMSD_before"].item())
                rmsd_after = float(refinement_metrics["B_RMSD_after"].item())
                center_error = float(refinement_metrics["center_error"].item())
                r_error_deg = float(refinement_metrics["R_error_deg"].item())
                rt_gate = float(refinement_metrics["refine_rt_gate"].item())
                ot_loss = float(refinement_metrics["ot_loss"].item())
                slot_loss = float(refinement_metrics["slot_anchor_loss"].item())
                pair_slot_loss = float(refinement_metrics["slot_pair_loss"].item())
                align_loss = float(refinement_metrics["aligned_anchor_loss"].item())
                print(f"[Step {step}] {training_stage} - Total: {loss.item():.4f}, "
                      f"Mask: {mask_loss_display:.4f}, "
                      f"Scoring: {scoring_loss_display:.4f}, "
                      f"Refinement: {refinement_loss_display:.4f}, "
                      f"NegSelfPair: {negative_self_pair_rate_value:.4f}, "
                      f"SAcc: {score_acc_value:.3f}, "
                      f"SProb: {score_pos_prob_value:.3f}/{score_neg_prob_value:.3f}, "
                      f"SΔp: {score_prob_gap_value:.3f}, "
                      f"SCross: {score_cross_edges_value:.1f}, "
                      f"SClash: {score_clash_min_value:.2f}, "
                      f"SResamp: {score_resample_success_value:.2f}/{score_cross_edge_ok_value:.2f}, "
                      f"AnchorRes: {anchor_ratio:.4f}, "
                      f"RefOT: {valid_ot_ratio_value:.3f}, "
                      f"RefKabsch: {valid_kabsch_ratio_value:.3f}, "
                      f"EMARefKabsch: {ema_ratio_value:.3f}, "
                      f"BRMSD: {rmsd_before:.3f}->{rmsd_after:.3f}, "
                      f"CenterErr: {center_error:.3f}, "
                      f"RErrDeg: {r_error_deg:.2f}, "
                      f"RTGate: {rt_gate:.4f}, "
                      f"Slot: {slot_loss:.4f}, "
                      f"Pair: {pair_slot_loss:.4f}, "
                      f"OT: {ot_loss:.4f}, "
                      f"Align: {align_loss:.4f}, "
                      f"LR: {optimizer.param_groups[0]['lr']:.3e}")
            else:
                # 获取当前任务名称（在else分支中，task变量已经定义）
                task_name = task if task_mode == 'joint' else task_mode
                residual_text = ""
                if task_name == "scoring":
                    negative_self_pair_rate = float(outputs.get(
                        "negative_self_pair_rate",
                        loss.new_tensor(0.0),
                    ).item())
                    residual_text = (
                        f", NegSelfPair: {negative_self_pair_rate:.4f}, "
                        f"SAcc: {float(outputs.get('score_acc', loss.new_tensor(0.0)).item()):.3f}, "
                        f"SProb: {float(outputs.get('score_pos_prob', loss.new_tensor(0.0)).item()):.3f}/"
                        f"{float(outputs.get('score_neg_prob', loss.new_tensor(0.0)).item()):.3f}, "
                        f"SΔp: {float(outputs.get('score_prob_gap', loss.new_tensor(0.0)).item()):.3f}, "
                        f"SCross: {float(outputs.get('score_cross_edges_mean', loss.new_tensor(0.0)).item()):.1f}, "
                        f"SClash: {float(outputs.get('score_clash_min_mean', loss.new_tensor(0.0)).item()):.2f}"
                    )
                elif task_name == "refinement":
                    anchor_ratio = float(outputs.get(
                        "anchor_residual_ratio",
                        loss.new_tensor(0.0),
                    ).item())
                    refinement_metrics_single = collect_refinement_metrics(outputs, loss)
                    rmsd_before = float(refinement_metrics_single["B_RMSD_before"].item())
                    rmsd_after = float(refinement_metrics_single["B_RMSD_after"].item())
                    center_error = float(refinement_metrics_single["center_error"].item())
                    r_error_deg = float(refinement_metrics_single["R_error_deg"].item())
                    residual_text = (
                        f", AnchorRes: {anchor_ratio:.4f}, "
                        f"BRMSD: {rmsd_before:.3f}->{rmsd_after:.3f}, "
                        f"CenterErr: {center_error:.3f}, "
                        f"RErrDeg: {r_error_deg:.2f}"
                    )
                print(f"[Step {step}] Train Loss ({task_name}): {loss.item():.4f}"
                      f"{residual_text}, LR: {optimizer.param_groups[0]['lr']:.3e}")
        
        # Log to wandb
        if log_wandb and WANDB_AVAILABLE and (step % wandb_log_interval == 0):
            log_dict = {"step": step}
            # 对 joint 运行全部任务的情况，记录各子任务
            if task_mode == 'joint' and run_all_tasks_in_joint:
                log_dict["train/mask_loss"] = loss_mask.item() / mask_weight
                log_dict["train/scoring_loss"] = loss_score.item() / scoring_weight
                log_dict["train/scoring_negative_self_pair_rate"] = float(negative_self_pair_rate.item())
                log_dict["train/scoring_acc"] = float(score_acc.item())
                log_dict["train/scoring_pos_prob"] = float(score_pos_prob.item())
                log_dict["train/scoring_neg_prob"] = float(score_neg_prob.item())
                log_dict["train/scoring_prob_gap"] = float(score_prob_gap.item())
                log_dict["train/scoring_cross_edges_mean"] = float(score_cross_edges_mean.item())
                log_dict["train/scoring_clash_min_mean"] = float(score_clash_min_mean.item())
                log_dict["train/scoring_resample_success_rate"] = float(score_resample_success_rate.item())
                log_dict["train/scoring_cross_edge_ok_rate"] = float(score_cross_edge_ok_rate.item())
                if current_refinement_weight > 0:
                    log_dict["train/refinement_loss"] = loss_refine.item() / current_refinement_weight
                else:
                    log_dict["train/refinement_loss"] = loss_refine.item() / max(refinement_weight, 1e-8)
                log_dict["train/refinement_anchor_residual_ratio"] = float(anchor_residual_ratio.item())
                log_dict["train/refinement_valid_refine_ot_ratio"] = float(valid_refine_ot_ratio.item())
                log_dict["train/refinement_valid_refine_kabsch_ratio"] = float(valid_refine_kabsch_ratio.item())
                log_dict["train/refinement_valid_refine_kabsch_ratio_ema"] = (
                    float(ema_valid_refine_kabsch_ratio)
                    if ema_valid_refine_kabsch_ratio is not None
                    else 0.0
                )
                add_refinement_metrics_to_log(
                    log_dict,
                    "train/refinement",
                    refinement_metrics,
                )
                log_dict["train/total_loss"] = loss.item()
            else:
                if task == "mask":
                    log_dict["train/mask_loss"] = loss.item() / mask_weight
                elif task == "scoring":
                    log_dict["train/scoring_loss"] = loss.item() / scoring_weight
                    log_dict["train/scoring_negative_self_pair_rate"] = float(
                        outputs.get(
                            "negative_self_pair_rate",
                            loss.new_tensor(0.0),
                        ).item()
                    )
                    log_dict["train/scoring_acc"] = float(outputs.get("score_acc", loss.new_tensor(0.0)).item())
                    log_dict["train/scoring_pos_prob"] = float(outputs.get("score_pos_prob", loss.new_tensor(0.0)).item())
                    log_dict["train/scoring_neg_prob"] = float(outputs.get("score_neg_prob", loss.new_tensor(0.0)).item())
                    log_dict["train/scoring_prob_gap"] = float(outputs.get("score_prob_gap", loss.new_tensor(0.0)).item())
                    log_dict["train/scoring_cross_edges_mean"] = float(outputs.get("score_cross_edges_mean", loss.new_tensor(0.0)).item())
                    log_dict["train/scoring_clash_min_mean"] = float(outputs.get("score_clash_min_mean", loss.new_tensor(0.0)).item())
                    log_dict["train/scoring_resample_success_rate"] = float(outputs.get("score_resample_success_rate", loss.new_tensor(0.0)).item())
                    log_dict["train/scoring_cross_edge_ok_rate"] = float(outputs.get("score_cross_edge_ok_rate", loss.new_tensor(0.0)).item())
                elif task == "refinement":
                    log_dict["train/refinement_loss"] = loss.item() / refinement_weight
                    log_dict["train/refinement_anchor_residual_ratio"] = float(
                        outputs.get(
                            "anchor_residual_ratio",
                            loss.new_tensor(0.0),
                        ).item()
                    )
                    log_dict["train/refinement_valid_refine_ot_ratio"] = float(
                        outputs.get(
                            "valid_refine_ot_ratio",
                            loss.new_tensor(0.0),
                        ).item()
                    )
                    log_dict["train/refinement_valid_refine_kabsch_ratio"] = float(
                        outputs.get(
                            "valid_refine_kabsch_ratio",
                            loss.new_tensor(0.0),
                        ).item()
                    )
                    add_refinement_metrics_to_log(
                        log_dict,
                        "train/refinement",
                        collect_refinement_metrics(outputs, loss),
                    )
            log_dict["train/learning_rate"] = optimizer.param_groups[0]['lr']
            wandb.log(log_dict, step=step)
        
        # 重置 skip_unified_backward 标志，为下一个 iteration 做准备
        skip_unified_backward = False
        
        step += 1
        
        # Save rolling loss statistics less frequently to avoid synchronization.
        if loss_log_file is not None and step % loss_log_interval == 0 and rank == 0:
            # 【修改】使用滑动窗口计算最近 1000 步的平均 loss，而不是整个 epoch 的平均值
            # 这样 CSV 记录反映的是最近的训练状态，而不是整个 epoch 的累积平均值
            avg_scoring = torch.stack(list(recent_scoring_losses)).mean().item() if recent_scoring_losses else None
            avg_refine = torch.stack(list(recent_refine_losses)).mean().item() if recent_refine_losses else None
            avg_mask = torch.stack(list(recent_mask_losses)).mean().item() if recent_mask_losses else None
            
            # 计算总loss（根据task_mode）
            if task_mode == 'joint' and run_all_tasks_in_joint:
                # 如果运行了所有任务，使用三个任务的平均loss之和
                total_avg_loss = (avg_scoring or 0.0) + (avg_refine or 0.0) + (avg_mask or 0.0)
            elif task_mode == 'joint':
                # 随机任务模式：使用滑动窗口的平均loss
                # 如果某个任务没有运行，对应的loss为None
                total_avg_loss = loss.item()  # 使用当前batch的loss作为总loss
            elif task_mode == 'mask':
                total_avg_loss = avg_mask if avg_mask is not None else loss.item()
                avg_scoring = None
                avg_refine = None
            elif task_mode == 'scoring':
                total_avg_loss = avg_scoring if avg_scoring is not None else loss.item()
                avg_mask = None
                avg_refine = None
            elif task_mode == 'refinement':
                total_avg_loss = avg_refine if avg_refine is not None else loss.item()
                avg_scoring = None
                avg_mask = None
            else:
                total_avg_loss = loss.item()
            
            # 保存到CSV
            save_loss_to_csv(
                loss_log_file=loss_log_file,
                epoch=epoch,
                step=step,
                scoring_loss=avg_scoring,
                refinement_loss=avg_refine,
                mask_loss=avg_mask,
                total_loss=total_avg_loss,
                learning_rate=optimizer.param_groups[0]['lr']
            )
        
        # Zero gradients for next iteration
        optimizer.zero_grad(set_to_none=True)

        # Step validation & checkpointing
        if (
            valid_loader is not None
            and (step % val_interval_steps == 0)
            
        ):
            val_loss = validate_epoch(
                model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model,
                valid_loader,
                device,
                task_mode,
                task_list,
                max_angle_deg_scoring,
                max_distance_scoring,
                max_angle_deg_refinement,
                max_distance_refinement,
                scoring_weight,
                refinement_weight,
                mask_weight,
                token_loss_weight,
                coord_loss_weight,
                pair_loss_weight,
                refine_R_weight=refine_R_weight,
                refine_t_weight=refine_t_weight,
                refine_coord_weight=refine_coord_weight,
                refine_area_weight=refine_area_weight,
                refine_slot_anchor_weight=refine_slot_anchor_weight,
                refine_slot_pair_weight=refine_slot_pair_weight,
                use_amp=use_amp,
                log_wandb=log_wandb,
                step=step,
                # At an exact boundary, validate the stage whose final update
                # just completed while preserving the real step in logs/files.
                stage_step=max(step - 1, 0),
                rank=rank,
                distributed=isinstance(model, torch.nn.parallel.DistributedDataParallel),
                stage1_end=stage1_end,
                stage2_end=stage2_end,
                refinement_ramp_mid_step=refinement_ramp_mid_step,
                refinement_phase1_scale=refinement_phase1_scale,
                refinement_phase2_scale=refinement_phase2_scale,
                refine_rt_gate_phase1_floor=refine_rt_gate_phase1_floor,
                refine_rt_gate_phase2_floor_start=refine_rt_gate_phase2_floor_start,
                refine_rt_gate_phase2_floor_end=refine_rt_gate_phase2_floor_end,
                refine_rt_gate_phase2_ramp_steps=refine_rt_gate_phase2_ramp_steps,
            )
            if rank == 0:
                is_best = val_loss < best_loss
                if is_best:
                    best_loss = val_loss
                if save_dir is not None:
                    ckpt_name = f"step_{step}.pt"
                    ckpt_path = os.path.join(save_dir, ckpt_name)
                    # 获取实际模型（如果是DDP，需要model.module）
                    actual_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
                    torch.save(
                        {
                            "step": step,
                            "epoch": epoch,  # 添加epoch信息用于恢复
                            "checkpoint_type": "step",
                            "model_state_dict": actual_model.state_dict(),
                            "optimizer_state_dict": optimizer.state_dict(),
                            "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                            "scaler_state_dict": scaler.state_dict() if scaler else None,
                            "val_loss": val_loss,
                            "best_loss": best_loss,  # 添加best_loss用于恢复
                            "best": is_best,
                        },
                        ckpt_path,
                    )
                    save_encoder_only_checkpoint(actual_model, ckpt_path)
                    recent_ckpts.append(ckpt_path)
                    # Keep at most ckpt_keep-1 recent (best kept separately)
                    while len(recent_ckpts) > max(ckpt_keep - 1, 0):
                        to_remove = recent_ckpts.pop(0)
                        if os.path.exists(to_remove):
                            os.remove(to_remove)
                        encoder_to_remove = encoder_checkpoint_path(to_remove)
                        if os.path.exists(encoder_to_remove):
                            os.remove(encoder_to_remove)
                    if is_best:
                        best_path = os.path.join(save_dir, "best_unified_model_step.pt")
                        # 获取实际模型（如果是DDP，需要model.module）
                        actual_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
                        torch.save(
                            {
                                "step": step,
                                "epoch": epoch,  # 添加epoch信息
                                "checkpoint_type": "step",
                                "model_state_dict": actual_model.state_dict(),
                                "optimizer_state_dict": optimizer.state_dict(),
                                "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                                "scaler_state_dict": scaler.state_dict() if scaler else None,
                                "val_loss": val_loss,
                                "best_loss": best_loss,
                            },
                            best_path,
                        )
                        save_encoder_only_checkpoint(actual_model, best_path)
    
    return (
        total_scoring.item() / max(n_scoring, 1),
        total_refine.item() / max(n_refine, 1),
        total_mask.item() / max(n_mask, 1),
        step,  # Return updated step counter
        best_loss,
    )


def load_checkpoint(checkpoint_path, model, optimizer=None, scheduler=None, scaler=None, device=None, distributed=False):
    """
    加载checkpoint并恢复训练状态
    
    Args:
        checkpoint_path: checkpoint文件路径
        model: 模型（可能是DDP包装的）
        optimizer: 优化器
        scheduler: 学习率调度器
        scaler: GradScaler（如果使用AMP）
        device: 设备
        distributed: 是否使用分布式训练
    
    Returns:
        dict: 包含恢复的训练状态信息（step, epoch, best_loss等）
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint file not found: {checkpoint_path}")
    
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    print(f"Loading checkpoint from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    state_dict = checkpoint["model_state_dict"]

    # Only skip checkpoint tensors whose shapes no longer match the current
    # model. Matching task heads should be restored normally when resuming.
    model_state = (
        model.module.state_dict()
        if distributed and isinstance(model, torch.nn.parallel.DistributedDataParallel)
        else model.state_dict()
    )
    keys_to_remove = [
        k
        for k, v in list(state_dict.items())
        if k in model_state and model_state[k].shape != v.shape
    ]
    if len(keys_to_remove) > 0:
        print(f"[Info] Removing {len(keys_to_remove)} shape-mismatched checkpoint keys:")
        for k in keys_to_remove:
            print(
                f"  - {k}: checkpoint {tuple(state_dict[k].shape)} "
                f"-> model {tuple(model_state[k].shape)}"
            )
            del state_dict[k]

    # 加载模型状态
    # 如果是DDP，需要加载到model.module
    if distributed and isinstance(model, torch.nn.parallel.DistributedDataParallel):
        missing, unexpected = model.module.load_state_dict(checkpoint["model_state_dict"], strict=False)
        model_to_check = model.module  # <--- 把这行加回去！
    else:
        missing, unexpected = model.load_state_dict(checkpoint["model_state_dict"], strict=False)
        model_to_check = model         # <--- 把这行加回去！

    # 可以打印一下看看，确认缺失的只是 mask_atom_head
    if len(missing) > 0:
        print(f"[Info] Successfully skipped loading missing keys (initialized randomly): {missing}")

    repair_fn = getattr(model_to_check, "repair_degenerate_refine_keypoint_logits", None)
    if callable(repair_fn) and repair_fn():
        print("[Info] Reinitialized degenerate refinement keypoint logits from an older checkpoint.")

    # 检查加载后的模型参数是否有NaN或Inf
    has_nan = False
    has_inf = False
    for name, param in model_to_check.named_parameters():
        if torch.isnan(param).any():
            print(f"[Warning] Parameter {name} contains NaN after loading checkpoint!")
            has_nan = True
        if torch.isinf(param).any():
            print(f"[Warning] Parameter {name} contains Inf after loading checkpoint!")
            has_inf = True
    
    if has_nan or has_inf:
        print("[Error] Checkpoint contains corrupted parameters (NaN/Inf). Cannot resume training.")
        print("Please use an earlier checkpoint or restart training from scratch.")
        raise ValueError("Checkpoint contains NaN/Inf parameters")
    
    # 加载优化器状态
    #if optimizer is not None and "optimizer_state_dict" in checkpoint:
      #  optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    
    # 加载scheduler状态
    #if scheduler is not None and "scheduler_state_dict" in checkpoint and checkpoint["scheduler_state_dict"] is not None:
       # scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    
    # 加载scaler状态
    #if scaler is not None and "scaler_state_dict" in checkpoint and checkpoint["scaler_state_dict"] is not None:
      #  scaler.load_state_dict(checkpoint["scaler_state_dict"])
    
    # 提取训练状态
    # 尝试从checkpoint中恢复step、epoch等信息
    # 如果checkpoint中没有这些信息，则从0开始
    resume_info = {
        "step": checkpoint.get("step", checkpoint.get("global_step", 0)),
        "epoch": checkpoint.get("epoch", checkpoint.get("start_epoch", 0)),
        "checkpoint_type": checkpoint.get("checkpoint_type"),
        "best_loss": checkpoint.get("best_loss", checkpoint.get("best_val_loss", float('inf'))),
        "val_loss": checkpoint.get("val_loss", checkpoint.get("best_val_loss", float('inf'))),
    }
    
    print(f"Checkpoint loaded successfully!")
    print(f"  - Step: {resume_info['step']}")
    print(f"  - Epoch: {resume_info['epoch']}")
    print(f"  - Best loss: {resume_info['best_loss']:.4f}")
    print(f"  - Val loss: {resume_info['val_loss']:.4f}")
    
    # 如果checkpoint中有优化器状态，尝试加载
    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            print("  - Optimizer state loaded")
        except Exception as e:
            print(f"  - Warning: Failed to load optimizer state: {e}")
    
    # 如果checkpoint中有scheduler状态，尝试加载
    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            print("  - Scheduler state loaded")
        except Exception as e:
            print(f"  - Warning: Failed to load scheduler state: {e}")
    
    # 如果checkpoint中有scaler状态，尝试加载
    if scaler is not None and "scaler_state_dict" in checkpoint:
        try:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
            print("  - Scaler state loaded")
        except Exception as e:
            print(f"  - Warning: Failed to load scaler state: {e}")
    
    return resume_info


def validate_epoch(
    model,
    valid_loader,
    device,
    task_mode,
    task_list,
    max_angle_deg_scoring,
    max_distance_scoring,
    max_angle_deg_refinement,
    max_distance_refinement,
    scoring_weight,
    refinement_weight,
    mask_weight,
    token_loss_weight,
    coord_loss_weight,
    pair_loss_weight,
    refine_R_weight=0.1,
    refine_t_weight=0.1,
    refine_coord_weight=1.0,
    refine_area_weight=1.0,
    refine_slot_anchor_weight=1.0,
    refine_slot_pair_weight=1.0,
    refine_spread_weight=0.02,
    use_amp=False,
    log_wandb=False,
    step=0,
    stage_step=None,
    rank=0,
    distributed=False,
    stage1_end=None,  # joint：第 1 个 epoch 结束（不含）
    stage2_end=None,  # joint：第 2 个 epoch 前半结束（不含）
    refinement_ramp_mid_step=None,
    refinement_phase1_scale=1.0,
    refinement_phase2_scale=1.15,
    refine_rt_gate_phase1_floor=0.0,
    refine_rt_gate_phase2_floor_start=0.001,
    refine_rt_gate_phase2_floor_end=0.05,
    refine_rt_gate_phase2_ramp_steps=20000,
):
    """Validate for one epoch.
    
    【修复】支持分阶段验证：根据step动态调整验证任务，与训练阶段保持一致。
    - Stage 1 (step < stage1_end): 只验证 Mask
    - Stage 2 (stage1_end <= step < stage2_end): 验证 Mask + Scoring
    - Stage 3 (stage2_end <= step < refinement_ramp_mid_step): 验证所有任务，refinement 用 phase1 倍率
    - Stage 4 (step >= refinement_ramp_mid_step): 验证所有任务，refinement 用 phase2 倍率
    
    支持分布式验证：每个 rank 验证部分数据，最后通过 all_reduce 汇总。
    """
    model.eval()
    if stage_step is None:
        stage_step = step
    
    # 如果 stage1_end 和 stage2_end 未提供，使用默认值（向后兼容）
    if stage1_end is None:
        stage1_end = 10  # 默认值：向后兼容
    if stage2_end is None:
        stage2_end = 30  # 默认值：向后兼容
    
    # 【修复1】根据step确定当前训练阶段，只验证激活的任务
    if stage_step < stage1_end:
        # Stage 1: 只验证 Mask
        current_mask_weight = mask_weight
        current_scoring_weight = 0.0
        current_refinement_weight = 0.0
        validation_stage = "Stage 1: Mask Only"
        current_refine_rt_gate_floor = 0.0
    elif stage_step < stage2_end:
        # Stage 2: 验证 Mask + Scoring
        current_mask_weight = mask_weight
        current_scoring_weight = scoring_weight
        current_refinement_weight = 0.0
        validation_stage = "Stage 2: Mask + Scoring"
        current_refine_rt_gate_floor = 0.0
    else:
        current_mask_weight = mask_weight
        current_scoring_weight = scoring_weight
        current_refine_rt_gate_floor = refinement_rt_gate_floor_for_step(
            stage_step,
            stage2_end,
            refinement_ramp_mid_step,
            refine_rt_gate_phase1_floor,
            refine_rt_gate_phase2_floor_start,
            refine_rt_gate_phase2_floor_end,
            refine_rt_gate_phase2_ramp_steps,
        )
        if refinement_ramp_mid_step is None or refinement_ramp_mid_step <= stage2_end:
            current_refinement_weight = refinement_weight
            validation_stage = "Stage 3: All Tasks"
        elif stage_step < refinement_ramp_mid_step:
            current_refinement_weight = refinement_weight * refinement_phase1_scale
            validation_stage = f"Stage 3: All Tasks — refinement weight scale ×{refinement_phase1_scale:.3g}"
        else:
            current_refinement_weight = refinement_weight * refinement_phase2_scale
            validation_stage = f"Stage 4: All Tasks — refinement weight scale ×{refinement_phase2_scale:.3g}"
    
    if rank == 0:
        print(f"[Validation] Step {step}: {validation_stage}")
    
    total_scoring = total_refine = total_mask = 0.0
    n_scoring = n_refine = n_mask = 0
    total_refine_metrics = {key: 0.0 for key in REFINEMENT_MONITOR_KEYS}
    n_refine_metrics = 0
    
    with torch.no_grad():
        for data in tqdm(valid_loader, desc="Validation", disable=rank != 0):
            is_dummy = False
            if data is None or data.x.size(0) == 0:
                is_dummy = True
                # 构造一个最小合法的 Dummy Data (1个原子，坐标为0)
                # 这样模型能跑通 forward，DDP 就能同步了
                from torch_geometric.data import Data
                data = Data(
                    x=torch.zeros(1, dtype=torch.long), 
                    pos=torch.zeros((1, 3), dtype=torch.float)
                )
            data = data.to(device, non_blocking=True)
            
            # 【修复1】根据当前阶段，只运行激活的任务
            if task_mode == 'joint':
                tasks_to_run = []
                if current_mask_weight > 0:
                    tasks_to_run.append("mask")
                if current_scoring_weight > 0:
                    tasks_to_run.append("scoring")
                if current_refinement_weight > 0:
                    tasks_to_run.append("refinement")
            else:
                tasks_to_run = [task_mode]
            
            # 对每个 batch 运行所有需要的任务
            for task in tasks_to_run:
                if task == "mask":
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        outputs = model(data, task='mask')
                        loss, token_loss, coord_loss, pair_loss = compute_mask_loss(
                            outputs,
                            token_weight=token_loss_weight,
                            coord_weight=coord_loss_weight,
                            pair_weight=pair_loss_weight,
                        )
                        loss = loss * mask_weight
                
                    if not is_dummy:
                        total_mask += loss.item() / mask_weight
                        n_mask += 1
                elif task == "scoring":
                    with torch.amp.autocast('cuda', enabled=use_amp):
                        outputs = model(
                            data, task='scoring',
                            max_angle_deg=max_angle_deg_scoring,
                            max_distance=max_distance_scoring
                        )
                        loss = compute_scoring_loss(outputs) * scoring_weight
                    has_valid_negative = bool(outputs.get(
                        "has_valid_negative",
                        loss.new_tensor(1.0),
                    ).item())
                    if not is_dummy and has_valid_negative:
                        total_scoring += loss.item() / scoring_weight
                        n_scoring += 1
                elif task == "refinement":
                    # Kabsch/SVD/det are not safe in FP16; match train path and
                    # keep the full refinement validation branch in FP32.
                    with torch.amp.autocast('cuda', enabled=False):
                        outputs = model(
                            data, task='refinement',
                            max_angle_deg=max_angle_deg_refinement,
                            max_distance=max_distance_refinement,
                            refine_rt_gate_floor=current_refine_rt_gate_floor,
                        )
                        # 1. 先接收返回的元组
                        loss, R_loss, t_loss, coord_refine_loss, area_loss = compute_refinement_loss(
                            outputs,
                            R_weight=refine_R_weight,
                            t_weight=refine_t_weight,
                            coord_weight=refine_coord_weight,
                            area_weight=refine_area_weight,
                            slot_anchor_weight=refine_slot_anchor_weight,
                            slot_pair_weight=refine_slot_pair_weight,
                            spread_weight=refine_spread_weight,
                        )
                        loss = loss * current_refinement_weight
                    if not is_dummy and current_refinement_weight > 0:
                        total_refine += loss.item() / current_refinement_weight
                        n_refine += 1
                        batch_metrics = collect_refinement_metrics(outputs, loss)
                        for key, value in batch_metrics.items():
                            total_refine_metrics[key] += float(value.item())
                        n_refine_metrics += 1
    
    # Calculate average losses
    avg_scoring = total_scoring / max(n_scoring, 1) if n_scoring > 0 else 0.0
    avg_refine = total_refine / max(n_refine, 1) if n_refine > 0 else 0.0
    avg_mask = total_mask / max(n_mask, 1) if n_mask > 0 else 0.0
    avg_refine_metrics = {
        key: (value / max(n_refine_metrics, 1) if n_refine_metrics > 0 else 0.0)
        for key, value in total_refine_metrics.items()
    }
    
    # 【修复1】只根据激活的任务计算total_loss
    if task_mode == 'joint':
        # 只累加当前阶段激活的任务的Loss
        total_loss = avg_mask  # Mask总是激活的
        if current_scoring_weight > 0:
            total_loss += avg_scoring
        if current_refinement_weight > 0:
            total_loss += avg_refine
    elif task_mode == 'mask':
        total_loss = avg_mask
    elif task_mode == 'scoring':
        total_loss = avg_scoring
    elif task_mode == 'refinement':
        total_loss = avg_refine
    else:
        total_loss = float('inf')
    
    # 分布式验证：汇总所有 rank 的结果
    if distributed:
        
        # 将 loss 和计数转换为 tensor 以便 all_reduce
        total_loss_tensor = torch.tensor(total_loss, device=device)
        avg_scoring_tensor = torch.tensor(avg_scoring, device=device)
        avg_refine_tensor = torch.tensor(avg_refine, device=device)
        avg_mask_tensor = torch.tensor(avg_mask, device=device)
        total_count = n_scoring + n_refine + n_mask
        count_tensor = torch.tensor(float(total_count), device=device)
        refine_metric_sum_tensor = torch.tensor(
            [total_refine_metrics[key] for key in REFINEMENT_MONITOR_KEYS],
            device=device,
            dtype=torch.float32,
        )
        refine_metric_count_tensor = torch.tensor(float(n_refine_metrics), device=device)
        
        # 汇总所有 rank 的 loss 和样本数
        dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(avg_scoring_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(avg_refine_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(avg_mask_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(count_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(refine_metric_sum_tensor, op=dist.ReduceOp.SUM)
        dist.all_reduce(refine_metric_count_tensor, op=dist.ReduceOp.SUM)
        
        # 计算全局平均（注意：这里简化处理，实际应该分别汇总各任务的 loss）
        world_size = dist.get_world_size()
        if count_tensor.item() > 0:
            total_loss = total_loss_tensor.item() / world_size
            avg_scoring = avg_scoring_tensor.item() / world_size
            avg_refine = avg_refine_tensor.item() / world_size
            avg_mask = avg_mask_tensor.item() / world_size
            metric_count = max(float(refine_metric_count_tensor.item()), 1.0)
            avg_refine_metrics = {
                key: float(refine_metric_sum_tensor[idx].item()) / metric_count
                for idx, key in enumerate(REFINEMENT_MONITOR_KEYS)
            }
            n_refine_metrics = int(refine_metric_count_tensor.item())
        else:
            total_loss = float('inf')
    
    # 打印验证结果（只在 rank 0 打印）
    if rank == 0:
        if task_mode == 'joint':
            print(f"\n[Step {step}] Validation Loss - Total: {total_loss:.4f}, "
                  f"Mask: {avg_mask:.4f}, Scoring: {avg_scoring:.4f}, Refinement: {avg_refine:.4f}")
        else:
            print(f"\n[Step {step}] Validation Loss ({task_mode}): {total_loss:.4f}")
        if n_refine_metrics > 0:
            print(
                f"[Step {step}] Validation Refinement - "
                f"BRMSD: {avg_refine_metrics['B_RMSD_before']:.3f}->{avg_refine_metrics['B_RMSD_after']:.3f}, "
                f"CenterErr: {avg_refine_metrics['center_error']:.3f}, "
                f"RErrDeg: {avg_refine_metrics['R_error_deg']:.2f}"
            )
    
    # 记录验证loss到wandb
    if log_wandb and WANDB_AVAILABLE and rank == 0:
        val_log_dict = {"step": step}
        if task_mode == 'joint':
            val_log_dict["val/total_loss"] = total_loss
            val_log_dict["val/mask_loss"] = avg_mask
            val_log_dict["val/scoring_loss"] = avg_scoring
            val_log_dict["val/refinement_loss"] = avg_refine
            for key, value in avg_refine_metrics.items():
                val_log_dict[f"val/refinement/{key}"] = value
        else:
            val_log_dict[f"val/{task_mode}_loss"] = total_loss
            if task_mode == "refinement":
                for key, value in avg_refine_metrics.items():
                    val_log_dict[f"val/refinement/{key}"] = value
        wandb.log(val_log_dict, step=step)
    
    return total_loss


def main():
    parser = argparse.ArgumentParser("Unified pretraining with strategies in model forward")
    parser.add_argument("--train_lmdb", type=str, default="../pretraining_dataset/ligands/train.lmdb")
    parser.add_argument("--valid_lmdb", type=str, default="../pretraining_dataset/ligands/valid.lmdb")
    parser.add_argument("--batch_size", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--lr", type=float, default=1.5e-4)        #学习率
    parser.add_argument("--seed", type=int, default=42)        #随机种子
    parser.add_argument("--sample_ratio", type=float, default=1.0)
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_valid_samples", type=int, default=None)
    
    # Model (EMolGNet parameters)
    parser.add_argument("--hidden_dim", type=int, default=512)        # 与 molgnet3d.EMolGNet 默认一致
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--r_cut", type=float, default=6.0)        # 截断距离，同时作为 RBF rbf_stop
    parser.add_argument("--rbf_kernels", type=int, default=96)
    parser.add_argument("--rbf_start", type=float, default=0.0)
    parser.add_argument("--rbf_std_width", type=float, default=1.5)
    parser.add_argument("--dropout", type=float, default=0.05)          #dropout率
    parser.add_argument(
        "--gradient_checkpointing",
        action="store_true",
        help="对 EMolGNet 各层使用 activation checkpoint（省显存、增算力）；仅在 self.training 且存在需 autograd 的张量时生效",
    )
    
    # Strategy parameters
    parser.add_argument("--mask_prob", type=float, default=0.15)        #mask 概率
    parser.add_argument("--noise_scale", type=float, default=1.0)        #mask 坐标噪声尺度
    parser.add_argument("--min_fragment_ratio", type=float, default=0.3)        #最小片段比例
    parser.add_argument("--max_fragment_ratio", type=float, default=0.7)        #最大片段比例
    
    # Task mode: 'mask', 'scoring', 'refinement', or 'joint'
    parser.add_argument("--task_mode", type=str, default="joint", 
                       choices=["mask", "scoring", "refinement", "joint"],
                       help="Training mode: 'mask' (mask only), 'scoring' (scoring only), "
                            "'refinement' (refinement only), or 'joint' (all three tasks)")
    
    # Tasks (used when task_mode is 'joint')
    parser.add_argument("--task_order", type=str, nargs="+", default=["mask", "refinement", "scoring"],
                       help="Task order for joint training (only used when task_mode='joint')")
    parser.add_argument("--max_angle_deg_scoring", type=float, default=15.0)        #scoring角度
    parser.add_argument("--max_distance_scoring", type=float, default=1.0)        #scoring距离
    parser.add_argument("--max_angle_deg_refinement", type=float, default=15.0)        #refinement角度
    parser.add_argument("--max_distance_refinement", type=float, default=1.0)        #refinement距离    
    
    
    # Loss weights
    parser.add_argument("--scoring_weight", type=float, default=1.0)        #scoring损失权重
    parser.add_argument("--refinement_weight", type=float, default=1.0)        #refinement损失权重
    parser.add_argument(
        "--refinement_phase1_scale",
        type=float,
        default=1.0,
        help="joint 全任务阶段：前半段 refinement 相对 --refinement_weight 的倍率",
    )
    parser.add_argument(
        "--refinement_phase2_scale",
        type=float,
        default=1.15,
        help="joint 全任务阶段：后半段 refinement 倍率（略大于 phase1）",
    )
    parser.add_argument(
        "--refinement_phase1_freeze_encoder",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="During joint Stage3 phase1, detach refinement encoder features so only refinement heads learn from refinement loss.",
    )
    parser.add_argument("--mask_weight", type=float, default=1.0)        #mask损失权重
    parser.add_argument("--token_loss_weight", type=float, default=1.0)        #mask token损失权重
    parser.add_argument("--coord_loss_weight", type=float, default=5.0)        #mask 坐标损失权重
    parser.add_argument("--pair_loss_weight", type=float, default=0.5,
                        help="Weight for mask-branch pair distance bin CE (inside mask task).")
    parser.add_argument("--refine_R_weight", type=float, default=0.1,
                        help="Weight for refinement rotation loss.")
    parser.add_argument("--refine_t_weight", type=float, default=0.1,
                        help="Weight for refinement translation loss.")
    parser.add_argument("--refine_coord_weight", type=float, default=1.0,
                        help="Weight for refinement coordinate restoration loss.")
    parser.add_argument("--refine_area_weight", type=float, default=1.0,
                        help="Weight for downstream-style refinement OT loss (lambda_ot).")
    parser.add_argument("--refine_slot_anchor_weight", type=float, default=1.0,
                        help="Weight for ordered refinement slot-to-anchor supervision.")
    parser.add_argument("--refine_slot_pair_weight", type=float, default=1.0,
                        help="Weight for oracle-RT consistency between paired refinement slots.")
    parser.add_argument("--refine_rt_gate_init", type=float, default=-4.0,
                        help="Initial raw gate for identity-safe refinement RT blending; sigmoid(-8) is near zero.")
    parser.add_argument("--refine_rt_gate_phase1_floor", type=float, default=0.0,
                        help="Minimum effective refinement RT gate during Stage3 phase1.")
    parser.add_argument("--refine_rt_gate_phase2_floor_start", type=float, default=0.001,
                        help="Initial minimum effective refinement RT gate at Stage3 phase2 start.")
    parser.add_argument("--refine_rt_gate_phase2_floor_end", type=float, default=0.05,
                        help="Final minimum effective refinement RT gate after the phase2 ramp.")
    parser.add_argument("--refine_rt_gate_phase2_ramp_steps", type=int, default=20000,
                        help="Number of Stage3 phase2 steps used to ramp the refinement RT gate floor.")
    parser.add_argument("--disable_refine_rt_gate", action="store_true",
                        help="Disable refinement RT gate and apply raw Kabsch transform with gate fixed to 1.0.")
    parser.add_argument("--num_pair_bins", type=int, default=16,
                        help="Number of distance bins for pair head (overflow bucket is +1).")
    parser.add_argument("--weight_decay", type=float, default=1e-5, help="Weight decay for optimizer")        #权重衰减
    # Training
    parser.add_argument("--use_amp", action="store_true")
    parser.add_argument("--save_dir", type=str, default="./checkpoints512")
    parser.add_argument("--num_workers", type=int, default=0, 
                       help="Number of workers for DataLoader. Set to 0 to avoid memory explosion with in-memory loading")
    parser.add_argument("--persistent_workers", action="store_true", default=None,
                       help="Keep worker processes alive across epochs. If None, auto-enable when num_workers > 0. "
                            "Set to False to test LMDB handle lifecycle issues.")
    parser.add_argument("--load_workers", type=int, default=None,
                       help="Number of parallel workers for loading LMDB into memory (None=auto, 0=single-threaded). "
                            "Only used when --use_lazy_loading is False.")
    parser.add_argument("--pin_memory", action="store_true", 
                       help="Pin memory for faster GPU transfer (recommended for GPU training)")
    parser.add_argument("--use_lazy_loading", action="store_true", 
                       help="Use lazy loading from LMDB instead of loading all data into memory")
    parser.add_argument("--prefetch_factor", type=int, default=None,
                       help="Number of batches prefetched by each worker (default: 4 for lazy loading, 2 otherwise). "
                            "Increase to speed up data loading, but uses more memory.")             
    parser.add_argument(
        "--warmup_steps",
        type=int,
        default=None,
        help="Explicit warmup steps for each active training stage. "
             "If omitted, stage-specific proportional defaults are used.",
    )
    
    parser.add_argument("--use_wandb", action="store_true", help="Use wandb for logging")        #使用wandb记录训练过程
    parser.add_argument("--wandb_project", type=str, default="cutmol_pretraining", help="Wandb project name")        #wandb项目名称
    parser.add_argument("--wandb_name", type=str, default=None, help="Wandb run name")        #wandb运行名称
    parser.add_argument("--wandb_entity", type=str, default=None, help="Wandb entity (username or team name). If None, uses default from wandb login")        #wandb账号/组织名称
    parser.add_argument("--distributed", action="store_true", help="Use DistributedDataParallel for multi-GPU")        #使用分布式训练（多GPU训练）
    parser.add_argument("--wandb_log_interval", type=int, default=200, help="Log to wandb every N steps (train)")        #wandb记录间隔 
    parser.add_argument("--train_print_interval", type=int, default=200,
                        help="Print training losses every N steps.")
    parser.add_argument("--loss_log_interval", type=int, default=5000,
                        help="Write rolling training losses to CSV every N steps.")
    parser.add_argument("--val_interval_steps", type=int, default=6000, help="Validate and save every N steps")        #验证和保存间隔
    parser.add_argument("--ckpt_keep", type=int, default=3, help="Max number of checkpoints to keep (including best)")        #最大检查点数量（包括最佳）
    parser.add_argument("--run_all_tasks_in_joint", action="store_true", default=True,
                       help="In joint mode, run all three tasks (mask, scoring, refinement) for each batch. "
                            "Default: True (run all tasks per batch).")
    parser.add_argument(
        "--joint_all_tasks_from_start",
        action="store_true",
        help="In joint mode, skip the Mask-only and Mask+Scoring curriculum stages "
             "and enable all three tasks from step 0.",
    )
    parser.add_argument(
        "--stage1_steps",
        type=int,
        default=None,
        help="Explicit number of joint Stage-1 (Mask-only) steps. "
             "Must be used together with --stage2_steps.",
    )
    parser.add_argument(
        "--stage2_steps",
        type=int,
        default=None,
        help="Explicit number of joint Stage-2 (Mask+Scoring) steps. "
             "Must be used together with --stage1_steps.",
    )
    parser.add_argument(
        "--stage3_epochs",
        type=float,
        default=None,
        help="Joint Stage-3 duration in epochs after Stage-2. "
             "During this interval all tasks are enabled with refinement phase1 scale; "
             "afterward training enters Stage-4 with refinement phase2 scale. "
             "If omitted, Stage-3 keeps the previous behavior: half of the remaining training.",
    )
    parser.add_argument("--no_run_all_tasks_in_joint", action="store_false", dest="run_all_tasks_in_joint",
                       help="Disable running all tasks per batch in joint mode (randomly sample one task per batch).")
    parser.add_argument("--random_task_per_batch", action="store_true",
                       help="Deprecated alias for default behavior (randomly sample one task per batch). "
                            "Has no effect if --run_all_tasks_in_joint is set.")
    parser.add_argument("--resume", type=str, default=None,
                       help="Path to checkpoint file to resume training from. "
                            "If specified, training will resume from this checkpoint.")
    parser.add_argument(
        "--resume_skip_mode",
        type=str,
        default="fast",
        choices=["fast", "slow"],
        help="How to reach the batch inside a resumed step checkpoint. "
             "fast skips sampler indices without LMDB reads; slow reads and discards batches.",
    )
    parser.add_argument("--loss_log_file", type=str, default="training_losses.csv",
                       help="Path to CSV file for rolling training losses. "
                            "Columns: epoch, step, scoring_loss, refinement_loss, mask_loss, total_loss, learning_rate")
    
    args = parser.parse_args()
    if args.joint_all_tasks_from_start and args.task_mode != "joint":
        parser.error("--joint_all_tasks_from_start requires --task_mode joint")
    if (args.stage1_steps is None) != (args.stage2_steps is None):
        parser.error("--stage1_steps and --stage2_steps must be provided together")
    if args.stage1_steps is not None:
        if args.task_mode != "joint":
            parser.error("--stage1_steps/--stage2_steps require --task_mode joint")
        if args.joint_all_tasks_from_start:
            parser.error("--stage1_steps/--stage2_steps conflict with --joint_all_tasks_from_start")
        if args.stage1_steps <= 0 or args.stage2_steps <= 0:
            parser.error("--stage1_steps and --stage2_steps must be positive")
    if args.warmup_steps is not None and args.warmup_steps <= 0:
        parser.error("--warmup_steps must be positive")
    if args.stage3_epochs is not None and args.stage3_epochs <= 0:
        parser.error("--stage3_epochs must be positive")
    if args.train_print_interval <= 0:
        parser.error("--train_print_interval must be positive")
    if args.loss_log_interval <= 0:
        parser.error("--loss_log_interval must be positive")
    
    # Default is run_all_tasks_in_joint=True (all tasks per batch)
    # This is now handled by argparse default=True and --no_run_all_tasks_in_joint flag
    setup_distributed(args)
    seed_all(args.seed)

    # RTX-class GPUs benefit substantially from TF32 for FP32 matrix products.
    # Refinement geometry operations remain FP32; only eligible matmuls use TF32.
    torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.distributed:
        # local_rank device already set in setup_distributed
        device = torch.device("cuda", args.local_rank)
    if args.rank == 0:
        print(f"Device: {device}, distributed={args.distributed}, world_size={getattr(args,'world_size',1)}")
    
    # Load data
    print("Loading training data...")
    if args.use_lazy_loading:
        print("Using lazy loading from LMDB (recommended for large datasets)")
        train_dataset = LazyLMDBDataset(
            args.train_lmdb,
            max_samples=args.max_train_samples,
            deterministic=False,
            seed=args.seed,
            cache_size=0,  # 训练集不使用缓存（每次随机选择构象）
        )
    else:
        print("Loading all data into memory (may cause OOM for large datasets)")
        if args.num_workers > 0:
            print(f"Warning: num_workers={args.num_workers} with in-memory loading may cause memory explosion.")
            print("Consider setting --num_workers=0 or using --use_lazy_loading")
        train_data = load_lmdb_into_memory(
            args.train_lmdb, 
            max_samples=args.max_train_samples,
            sample_ratio=args.sample_ratio,
                seed=args.seed,
                num_workers=args.load_workers
        )
        train_dataset = SimpleDataset(train_data)
    # Distributed sampler if needed
    train_sampler = None
    if args.distributed:
        from torch.utils.data.distributed import DistributedSampler
        train_sampler = DistributedSampler(train_dataset, shuffle=True)
    
    # Worker 初始化函数：确保每个 worker 的随机种子独立
    # 【修复】无论 num_workers 是否 > 0，都定义这个函数（用于单进程模式下的随机种子设置）
    def worker_init_fn(worker_id):
        import random
        import numpy as np
        worker_seed = args.seed + worker_id
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)
        # 【修复】确保每个 worker 的 LMDB 连接是独立的
        # 这对于 LazyLMDBDataset 的延迟初始化很重要
        if args.use_lazy_loading:
            # 在 worker 初始化时，确保 LMDB 句柄是新鲜的
            # LazyLMDBDataset 会在 __getitem__ 中延迟创建，这里只是确保随机种子正确
            pass
    
    # Use PyG DataLoader (automatically handles batching PyG Data objects)
    # 优化懒加载速度：
    # - persistent_workers=True: 保持 worker 进程存活，避免重复创建
    # - prefetch_factor: 增加预取批次数量（默认2，增加到4-8可以加速）
    # - pin_memory: 如果使用GPU，启用pin_memory加速数据传输
    # 注意：当 num_workers=0 时，prefetch_factor 必须为 None
    if args.num_workers > 0:
        prefetch_factor = args.prefetch_factor
        if prefetch_factor is None:
            prefetch_factor = 4 if args.use_lazy_loading else 2
    else:
        prefetch_factor = None
    
    # 【修复】persistent_workers 控制：允许用户关闭以测试 LMDB 句柄问题
    if args.persistent_workers is None:
        # 默认行为：当 num_workers > 0 时启用 persistent_workers
        use_persistent_workers = args.num_workers > 0
    else:
        # 用户显式指定
        use_persistent_workers = args.persistent_workers and args.num_workers > 0
    
    if args.rank == 0:
        print(
            f"DataLoader config: num_workers={args.num_workers}, "
            f"persistent_workers={use_persistent_workers}, prefetch_factor={prefetch_factor}"
        )
    
    def make_train_loader(sampler=None, shuffle=None):
        if shuffle is None:
            shuffle = sampler is None
        return DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=shuffle,
            drop_last=True,
            num_workers=args.num_workers,
            pin_memory=args.pin_memory if args.pin_memory else (torch.cuda.is_available() and args.num_workers > 0),
            persistent_workers=use_persistent_workers,  # 【修复】可配置的 persistent_workers
            prefetch_factor=prefetch_factor,  # 增加预取批次
            sampler=sampler,
            worker_init_fn=worker_init_fn if args.num_workers > 0 else None,
        )

    train_loader = make_train_loader(sampler=train_sampler, shuffle=(train_sampler is None))
    
    # Validation loader
    valid_loader = None
    if args.valid_lmdb and os.path.exists(args.valid_lmdb):
        print("Loading validation data...")
        if args.use_lazy_loading:
            valid_dataset = LazyLMDBDataset(
                args.valid_lmdb,
                max_samples=args.max_valid_samples,
                deterministic=False,  # 验证集随机选择构象
                seed=args.seed,
                cache_size=0,  # 随机选择时不使用缓存
            )
        else:
            valid_data = load_lmdb_into_memory(
                args.valid_lmdb,
                max_samples=args.max_valid_samples,
                sample_ratio=1.0,
                seed=args.seed
            )
            valid_dataset = SimpleDataset(valid_data, deterministic=False)  # 验证集随机选择构象
        
        # 验证集优化：使用分布式采样，所有 rank 并行验证，最后汇总
        # 这样避免 Rank 0 成为瓶颈，其他 GPU 空转等待
        valid_sampler = None
        if args.distributed:
            from torch.utils.data.distributed import DistributedSampler
            valid_sampler = DistributedSampler(valid_dataset, shuffle=False)
        
        # 验证集也使用多进程加载（如果训练集用了的话），避免 GPU 等待 CPU
        #valid_num_workers = args.num_workers if not args.use_lazy_loading else 0
        #if valid_num_workers > 0:
         #   valid_prefetch_factor = 4 if args.use_lazy_loading else 2
        #else:
         #
         #    valid_prefetch_factor = None

        valid_num_workers = min(args.num_workers, 2)
        valid_prefetch_factor = prefetch_factor if valid_num_workers > 0 else None
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            drop_last=False,
            num_workers=valid_num_workers,
            pin_memory=args.pin_memory,
            persistent_workers=valid_num_workers > 0,
            prefetch_factor=valid_prefetch_factor,
            sampler=valid_sampler,
            worker_init_fn=worker_init_fn if (valid_num_workers > 0) else None,
        )
        if args.rank == 0:
            print(f"Validation dataset size: {len(valid_dataset)}")
    else:
        if args.rank == 0:
            print("No validation dataset provided or file not found")
    
    if args.rank == 0:
        print(f"Training dataset size: {len(train_dataset)}")
    print(f"DataLoader: num_workers={args.num_workers}, pin_memory={args.pin_memory}")
    
    # Model
    model = UnifiedPretrainingModel(
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        r_cut=args.r_cut,
        rbf_kernels=args.rbf_kernels,
        rbf_start=args.rbf_start,
        rbf_std_width=args.rbf_std_width,
        dropout=args.dropout,
        use_gradient_checkpointing=args.gradient_checkpointing,
        mask_prob=args.mask_prob,
        noise_scale=args.noise_scale,
        min_fragment_ratio=args.min_fragment_ratio,
        max_fragment_ratio=args.max_fragment_ratio,
        num_pair_bins=args.num_pair_bins,
        refine_rt_gate_init=args.refine_rt_gate_init,
        use_refine_rt_gate=not args.disable_refine_rt_gate,
    ).to(device)
    if args.distributed:
        # Joint sequential backward uses a different parameter subset per task.
        # Unused-parameter discovery is required for the final synchronized
        # backward because earlier active tasks accumulate under no_sync().
        need_unused = True
        model = DDP(
            model,
            device_ids=[args.local_rank],
            output_device=args.local_rank,
            find_unused_parameters=need_unused,
        )
        if args.rank == 0 and args.run_all_tasks_in_joint and args.task_mode == 'joint':
            print("[DDP] Sequential task backward enabled; synchronizing once per joint step")
    
    # Print model info
    if args.rank == 0:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Task mode: {args.task_mode}")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
    
    optimizer_kwargs = {
        "lr": args.lr,
        "weight_decay": args.weight_decay,
    }
    if device.type == "cuda":
        optimizer_kwargs["fused"] = True
    try:
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
        if args.rank == 0 and optimizer_kwargs.get("fused"):
            print("[Optimizer] Using fused AdamW")
    except (TypeError, RuntimeError):
        optimizer_kwargs.pop("fused", None)
        optimizer = torch.optim.AdamW(model.parameters(), **optimizer_kwargs)
        if args.rank == 0:
            print("[Optimizer] Fused AdamW unavailable; using standard AdamW")
    # The joint objective sums three backward paths. The PyTorch default
    # init_scale=65536 frequently overflows during the first batches, so start
    # conservatively and let GradScaler grow after sustained finite updates.
    scaler = (
        torch.amp.GradScaler('cuda', init_scale=1024.0, growth_interval=2000)
        if args.use_amp
        else None
    )
    
    # ========= 分阶段学习率调度 =========
    # 目标：
    # 1）每个任务接入阶段（Mask 仅 / Mask+Scoring / All）都有自己的 warmup，避免新任务一上来就用大 LR 冲击 Encoder
    # 2）进入全任务阶段后开始真正的衰减（cosine decay），前两个阶段主要用于稳定收敛
    #
    # 阶段边界与 train_epoch 的 joint 策略一致：
    #   Stage 1: [0, steps_per_epoch)                     -> 第 1 个 epoch，仅 Mask
    #   Stage 2: [steps_per_epoch, steps_per_epoch + spe//2) -> 第 2 个 epoch 前半，Mask + Scoring
    #   Stage 3: [stage2_end, refinement_ramp_mid_step)   -> 全任务，refinement 高权重接入
    #   Stage 4: [refinement_ramp_mid_step, total)        -> 全任务，refinement 低权重长期联合
    #
    # 注意：LambdaLR 里传入的 step 与 train_epoch 中的 step 同步（通过 scheduler.step() 逐步增加），
    # 因此我们可以直接用绝对 step 作为阶段判断。
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * args.epochs
    if args.joint_all_tasks_from_start:
        stage1_end = 0
        stage2_end = 0
    elif args.stage1_steps is not None:
        stage1_end = args.stage1_steps
        stage2_end = args.stage1_steps + args.stage2_steps
    else:
        stage1_end = steps_per_epoch  # 第 1 个 epoch 整段：仅 Mask
        stage2_end = steps_per_epoch + max(1, steps_per_epoch // 2)  # 再接第 2 个 epoch 的前半（至少 1 step）
    stage3_start = stage2_end  # 全任务阶段起点（通常为第 2 个 epoch 后半起）
    remaining_after_stage2 = max(1, total_steps - stage2_end)
    if args.stage3_epochs is not None:
        stage3_transition_len = max(1, int(round(steps_per_epoch * args.stage3_epochs)))
        stage3_transition_len = min(remaining_after_stage2, stage3_transition_len)
    else:
        stage3_transition_len = max(1, remaining_after_stage2 // 2)
    refinement_ramp_mid_step = stage2_end + stage3_transition_len
    
    # 为每个阶段分配 warmup。显式 --warmup_steps 优先，避免大数据集
    # 按比例计算出十几万步、导致模型长期接近冻结。
    stage1_len = max(1, stage1_end)
    stage2_len = max(1, stage2_end - stage1_end)
    stage3_len = max(1, total_steps - stage3_start)
    if args.warmup_steps is not None:
        stage1_warmup = min(stage1_len, args.warmup_steps)
        stage2_warmup = min(stage2_len, args.warmup_steps)
        stage3_warmup = min(stage3_len, args.warmup_steps)
    else:
        stage1_warmup = max(1, int(stage1_len * 0.2))
        stage2_warmup = max(1, int(stage2_len * 0.2))
        stage3_warmup = max(1, int(stage3_len * 0.05))
    
    def lr_lambda(step: int):
        # Stage 1: 仅 Mask，线性 warmup 到 base lr，不做衰减
        if step < stage1_end:
            # step 从 0 开始，这里让 step=0 时 lr ~ 0，step=stage1_warmup 时达到 base lr
            return min(1.0, (step + 1) / stage1_warmup)
        
        # Stage 2: Mask + Scoring，重新 warmup，到达同一个 base lr
        if step < stage2_end:
            local_step = step - stage1_end
            return min(0.5, (local_step + 1) / stage2_warmup)
        
        # Stage 3/4: All Tasks，先 warmup，再 cosine 衰减
        local_step = step - stage3_start
        if local_step < stage3_warmup:
            # 从 step 0 直接联合训练时连续 warmup 到 base lr；原 curriculum
            # 模式仍保留较保守的 0.5 倍上限，避免 Refinement 刚加入时冲击 encoder。
            stage3_warmup_cap = 1.0 if args.joint_all_tasks_from_start else 0.5
            return min(stage3_warmup_cap, (local_step + 1) / stage3_warmup)
        
        # 进入真正的衰减区间：在 [stage3_warmup, stage3_len] 上做 cosine decay
        decay_step = local_step - stage3_warmup
        decay_total = max(1, stage3_len - stage3_warmup)
        progress = min(1.0, decay_step / decay_total)
        return 0.5 * (1.0 + np.cos(np.pi * progress))
    
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    
    # 打印学习率调度信息（不同模式下含义略有不同）
    if args.task_mode == "joint":
        if args.rank == 0:
            if args.joint_all_tasks_from_start:
                print(
                    f"Total steps: {total_steps}, all three tasks enabled from step 0; "
                    f"All-task warmup={stage3_warmup}; "
                    f"Stage4_start={refinement_ramp_mid_step} "
                    f"(Stage3 scale×{args.refinement_phase1_scale}, Stage4 scale×{args.refinement_phase2_scale}); "
                    f"RTGateFloor phase1={args.refine_rt_gate_phase1_floor:g}, "
                    f"phase2={args.refine_rt_gate_phase2_floor_start:g}->{args.refine_rt_gate_phase2_floor_end:g} "
                    f"over {args.refine_rt_gate_phase2_ramp_steps} steps"
                )
            else:
                stage_description = (
                    f"Stage1={args.stage1_steps} steps Mask only; "
                    f"Stage2={args.stage2_steps} steps Mask+Scoring"
                    if args.stage1_steps is not None
                    else "Stage1=epoch1 Mask only; Stage2=epoch2 first half Mask+Scoring"
                )
                print(
                    f"Total steps: {total_steps}, "
                    f"{stage_description}; "
                    f"Stage1_end={stage1_end}, Stage1_warmup={stage1_warmup}; "
                    f"Stage2_end={stage2_end}, Stage2_warmup={stage2_warmup}; "
                    f"Stage3_start={stage3_start}, Stage3_steps={stage3_transition_len}, "
                    f"Stage3_warmup={stage3_warmup}; "
                    f"Stage4_start={refinement_ramp_mid_step} "
                    f"(Stage3 scale×{args.refinement_phase1_scale}, Stage4 scale×{args.refinement_phase2_scale}); "
                    f"RTGateFloor phase1={args.refine_rt_gate_phase1_floor:g}, "
                    f"phase2={args.refine_rt_gate_phase2_floor_start:g}->{args.refine_rt_gate_phase2_floor_end:g} "
                    f"over {args.refine_rt_gate_phase2_ramp_steps} steps"
                )
    else:
        if args.rank == 0:
            print(f"Total steps: {total_steps}")
    
    # Initialize wandb
    if args.use_wandb and WANDB_AVAILABLE and args.rank == 0:
        try:
            wandb_kwargs = {
                "project": args.wandb_project,
                "name": args.wandb_name or f"{args.task_mode}_{args.hidden_dim}d_{args.num_layers}l",
                "config": vars(args)
            }
            # 如果指定了entity，添加到初始化参数中
            if args.wandb_entity:
                wandb_kwargs["entity"] = args.wandb_entity
            wandb.init(**wandb_kwargs)
            print("Wandb initialized")
            if args.wandb_entity:
                print(f"  - Entity: {args.wandb_entity}")
            print(f"  - Project: {args.wandb_project}")
            print(f"  - Run name: {wandb_kwargs['name']}")
        except Exception as e:
            print(f"Warning: Failed to initialize wandb: {e}")
            print("Training will continue without wandb logging.")
            args.use_wandb = False  # 禁用 wandb 以避免后续错误
    elif args.use_wandb and not WANDB_AVAILABLE and args.rank == 0:
        print("Warning: --use_wandb specified but wandb not installed. Install with 'pip install wandb'")
    
    os.makedirs(args.save_dir, exist_ok=True)
    
    best_loss = float('inf')
    save_dir = args.save_dir
    
    global_step = 0
    start_epoch = 0
    
    def configure_resume_position(resume_info):
        ckpt_type = infer_checkpoint_type(args.resume, resume_info)
        ckpt_step = int(resume_info["step"])
        ckpt_epoch = int(resume_info["epoch"])
        if ckpt_type == "epoch":
            # Epoch checkpoints store the number of completed epochs. For
            # epoch_1.pt this means the next loop epoch is index 1.
            return ckpt_step, ckpt_epoch, 0, ckpt_type

        # Step checkpoints store an absolute global step inside an epoch.
        # Re-enter that epoch from its beginning, then let train_epoch skip
        # already-seen batches until it reaches ckpt_step.
        resume_epoch = ckpt_step // steps_per_epoch
        epoch_start_step = resume_epoch * steps_per_epoch
        return epoch_start_step, resume_epoch, ckpt_step, ckpt_type

    # 如果指定了resume，加载checkpoint
    resume_step = 0  # 用于跳过已训练的步数
    if args.resume:
        if args.rank == 0:
            resume_info = load_checkpoint(
                checkpoint_path=args.resume,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                device=device,
                distributed=args.distributed,
            )
            global_step, start_epoch, resume_step, ckpt_type = configure_resume_position(resume_info)
            best_loss = resume_info["best_loss"]
            if ckpt_type == "epoch":
                print(
                    f"Resuming from completed epoch checkpoint: "
                    f"next epoch index {start_epoch}, step {global_step} (global)"
                )
                print(f"  -> Will start from beginning of epoch {start_epoch}")
            else:
                print(
                    f"Resuming from step checkpoint: target step {resume_step}, "
                    f"epoch index {start_epoch}, epoch-start step {global_step}"
                )
                print(f"  -> Will skip batches until global step {resume_step}")
        else:
            # 非rank 0进程也需要加载checkpoint（DDP要求所有rank都加载）
            if args.distributed:
                resume_info = load_checkpoint(
                    checkpoint_path=args.resume,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    scaler=scaler,
                    device=device,
                    distributed=args.distributed,
                )
                global_step, start_epoch, resume_step, _ = configure_resume_position(resume_info)
                best_loss = resume_info["best_loss"]
        
        # 分布式训练时，确保所有rank同步
        if args.distributed:
            # 同步恢复的状态
            step_tensor = torch.tensor(global_step, device=device)
            epoch_tensor = torch.tensor(start_epoch, device=device)
            best_loss_tensor = torch.tensor(best_loss, device=device)
            resume_step_tensor = torch.tensor(resume_step, device=device)
            dist.broadcast(step_tensor, src=0)
            dist.broadcast(epoch_tensor, src=0)
            dist.broadcast(best_loss_tensor, src=0)
            dist.broadcast(resume_step_tensor, src=0)
            global_step = step_tensor.item()
            start_epoch = epoch_tensor.item()
            best_loss = best_loss_tensor.item()
            resume_step = resume_step_tensor.item()
            
            if args.rank == 0:
                print(f"All ranks synchronized: step={global_step}, epoch={start_epoch}, best_loss={best_loss:.4f}, resume_step={resume_step}")
    recent_ckpts = []
    for epoch in range(start_epoch, args.epochs):
        if args.distributed and train_sampler is not None and hasattr(train_sampler, "set_epoch"):
            train_sampler.set_epoch(epoch)
        # 【断点续训】只在第一个 epoch（start_epoch）且是恢复训练时传递 resume_step
        # 后续 epoch 不需要跳过，因为会从新 epoch 的开始处理
        current_resume_step = resume_step if (epoch == start_epoch and args.resume) else 0
        current_train_loader = train_loader
        current_global_step = global_step

        if current_resume_step > 0 and args.resume_skip_mode == "fast":
            skip_batches = int(current_resume_step - global_step)
            if skip_batches > 0 and train_sampler is not None:
                skip_samples = skip_batches * int(args.batch_size)
                fast_sampler = SkippingSampler(train_sampler, skip_samples)
                current_train_loader = make_train_loader(sampler=fast_sampler, shuffle=False)
                current_global_step = current_resume_step
                current_resume_step = 0
                if args.rank == 0:
                    print(
                        f"[Resume] Fast skip enabled: skipped {skip_batches} batches "
                        f"({skip_samples} samples per rank) without LMDB reads; "
                        f"starting training at step {current_global_step}"
                    )
            elif skip_batches > 0 and args.rank == 0:
                print(
                    "[Resume] Fast skip requested, but no explicit train sampler is available; "
                    "falling back to slow DataLoader skipping."
                )
        
        scoring_l, refine_l, mask_l, global_step, best_loss = train_epoch(
            model=model,
            train_loader=current_train_loader,
            optimizer=optimizer,
            device=device,
            task_mode=args.task_mode,
            task_list=args.task_order,
            max_angle_deg_scoring=args.max_angle_deg_scoring,
            max_distance_scoring=args.max_distance_scoring,
            max_angle_deg_refinement=args.max_angle_deg_refinement,
            max_distance_refinement=args.max_distance_refinement,
            scoring_weight=args.scoring_weight,
            refinement_weight=args.refinement_weight,
            mask_weight=args.mask_weight,
            token_loss_weight=args.token_loss_weight,
            coord_loss_weight=args.coord_loss_weight,
            pair_loss_weight=args.pair_loss_weight,
            refine_R_weight=args.refine_R_weight,
            refine_t_weight=args.refine_t_weight,
            refine_coord_weight=args.refine_coord_weight,
            refine_area_weight=args.refine_area_weight,
            refine_slot_anchor_weight=args.refine_slot_anchor_weight,
            refine_slot_pair_weight=args.refine_slot_pair_weight,
            use_amp=args.use_amp,
            scaler=scaler,
            scheduler=scheduler,
            global_step=current_global_step,
            resume_step=current_resume_step,  # 传递 resume_step，用于跳过已训练的批次
            epoch=epoch,  # 传递epoch参数
            log_wandb=(args.use_wandb and args.rank == 0),
            wandb_log_interval=args.wandb_log_interval,
            valid_loader=valid_loader,
            val_interval_steps=args.val_interval_steps,
            best_loss=best_loss,
            save_dir=save_dir if args.rank == 0 else None,
            ckpt_keep=args.ckpt_keep,
            rank=args.rank,
            run_all_tasks_in_joint=args.run_all_tasks_in_joint,
            train_print_interval=args.train_print_interval,
            loss_log_interval=args.loss_log_interval,
            loss_log_file=args.loss_log_file if args.rank == 0 else None,  # 只在rank 0保存
            recent_ckpts=recent_ckpts,
            stage1_end=stage1_end,
            stage2_end=stage2_end,
            refinement_ramp_mid_step=refinement_ramp_mid_step,
            refinement_phase1_scale=args.refinement_phase1_scale,
            refinement_phase2_scale=args.refinement_phase2_scale,
            refinement_phase1_freeze_encoder=args.refinement_phase1_freeze_encoder,
            refine_rt_gate_phase1_floor=args.refine_rt_gate_phase1_floor,
            refine_rt_gate_phase2_floor_start=args.refine_rt_gate_phase2_floor_start,
            refine_rt_gate_phase2_floor_end=args.refine_rt_gate_phase2_floor_end,
            refine_rt_gate_phase2_ramp_steps=args.refine_rt_gate_phase2_ramp_steps,
        )
        
        # Epoch-end summary and checkpoint saving
        if args.rank == 0:
            if args.task_mode == 'joint':
                total = scoring_l + refine_l + mask_l
                print(f"Epoch {epoch+1}: scoring={scoring_l:.4f}, refinement={refine_l:.4f}, mask={mask_l:.4f}, total={total:.4f}")
            elif args.task_mode == 'mask':
                print(f"Epoch {epoch+1}: mask_loss={mask_l:.4f}")
            elif args.task_mode == 'scoring':
                print(f"Epoch {epoch+1}: scoring_loss={scoring_l:.4f}")
            elif args.task_mode == 'refinement':
                print(f"Epoch {epoch+1}: refinement_loss={refine_l:.4f}")
            
            # Save epoch checkpoint (no limit on number of epoch checkpoints)
            if save_dir is not None:
                epoch_ckpt_name = f"epoch_{epoch+1}.pt"
                epoch_ckpt_path = os.path.join(save_dir, epoch_ckpt_name)
                # 获取实际模型（如果是DDP，需要model.module）
                actual_model = model.module if isinstance(model, torch.nn.parallel.DistributedDataParallel) else model
                torch.save(
                    {
                        "step": global_step,
                        "epoch": epoch + 1,
                        "checkpoint_type": "epoch",
                        "model_state_dict": actual_model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "scheduler_state_dict": scheduler.state_dict() if scheduler else None,
                        "scaler_state_dict": scaler.state_dict() if scaler else None,
                        "best_loss": best_loss,
                        "scoring_loss": scoring_l,
                        "refinement_loss": refine_l,
                        "mask_loss": mask_l,
                    },
                    epoch_ckpt_path,
                )
                epoch_encoder_path = save_encoder_only_checkpoint(actual_model, epoch_ckpt_path)
                print(
                    f"Epoch checkpoints saved: full={epoch_ckpt_path}, "
                    f"encoder={epoch_encoder_path}"
                )
    
    if args.rank == 0:
        print("Training completed!")
    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
