"""
评估训练好的模型在三种任务（Mask, Scoring, Refinement）上的表现。

用法:
    python evaluate_model.py --checkpoint checkpoints256new-2/epoch_10.pt \
                             --valid_lmdb ../pretraining_dataset/ligands/valid.lmdb \
                             --batch_size 512 \
                             --num_samples 100000
"""
import argparse
import os
import torch
import numpy as np
from tqdm import tqdm
from torch_geometric.loader import DataLoader
from collections import defaultdict

from models.unified_model import (
    UnifiedPretrainingModel,
    compute_mask_loss,
    compute_scoring_loss,
    compute_refinement_loss,
)
from data.lmdb_dataset import LMDBDataset
from train_unified import LazyLMDBDataset, SimpleDataset, load_lmdb_into_memory
# 在文件头部添加导入
from utils.molecular_utils import ATOM_TYPE_DICT 



def load_model_from_checkpoint(checkpoint_path, device, hidden_dim=512, num_layers=6,
                                heads=8, r_cut=6.0, rbf_kernels=96, rbf_start=0.0,
                                rbf_std_width=1.5, dropout=0.05, mask_prob=0.15,
                                noise_scale=1.0, min_fragment_ratio=0.3, max_fragment_ratio=0.7,
                                leave_unmasked_prob=0.1, random_token_prob=0.1,
                                num_pair_bins=16):
    """从checkpoint加载模型"""
    print(f"Loading model from {checkpoint_path}...")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # 创建模型
    model = UnifiedPretrainingModel(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        r_cut=r_cut,
        rbf_kernels=rbf_kernels,
        rbf_start=rbf_start,
        rbf_std_width=rbf_std_width,
        dropout=dropout,
        mask_prob=mask_prob,
        noise_scale=noise_scale,
        min_fragment_ratio=min_fragment_ratio,
        max_fragment_ratio=max_fragment_ratio,
        leave_unmasked_prob=leave_unmasked_prob,
        random_token_prob=random_token_prob,
        num_pair_bins=num_pair_bins,
    ).to(device)
    
    # 加载权重
    if "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        # 如果没有model_state_dict，尝试直接加载
        state_dict = checkpoint
    
    # 处理DDP保存的checkpoint（键名带有module.前缀）
    if any(key.startswith("module.") for key in state_dict.keys()):
        print("  Detected DDP checkpoint (keys have 'module.' prefix), removing prefix...")
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("module."):
                new_key = key[7:]  # 去掉 "module." 前缀
                new_state_dict[new_key] = value
            else:
                new_state_dict[key] = value
        state_dict = new_state_dict
    
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Missing keys initialized from model defaults: {missing}")
    if unexpected:
        print(f"  Unexpected checkpoint keys ignored: {unexpected}")
    
    model.eval()
    print("Model loaded successfully!")
    
    # 打印checkpoint信息
    if "epoch" in checkpoint:
        print(f"  - Epoch: {checkpoint['epoch']}")
    if "step" in checkpoint:
        print(f"  - Step: {checkpoint['step']}")
    if "val_loss" in checkpoint:
        print(f"  - Val loss: {checkpoint['val_loss']:.4f}")
    
    return model


def evaluate_mask_task(
    model,
    data_loader,
    device,
    max_samples=None,
    token_weight=1.0,
    coord_weight=5.0,
    pair_weight=0.5,
):
    """评估Mask任务（增加不含H的准确率）"""
    print("\n" + "="*60)
    print("Evaluating Mask Task")
    print("="*60)
    
    model.eval()
    all_token_acc = []
    all_token_acc_no_h = []  # <--- 新增：存储不含H的准确率
    all_coord_mae = []
    all_coord_rmse = []
    all_coord_euclidean = []
    all_losses = []
    all_pair_losses = []
    n_samples = 0
    
    # 获取氢原子的ID（通常为0）
    h_type_id = ATOM_TYPE_DICT.get('H', 0)
    print(f"Info: Hydrogen atom ID is {h_type_id}")
    
    with torch.no_grad():
        for batch_idx, data in enumerate(tqdm(data_loader, desc="Mask evaluation")):
            if max_samples and n_samples >= max_samples:
                break
            if data is None or data.x.size(0) == 0:
                continue
            data = data.to(device)
            
            try:
                outputs = model.forward_mask(data)
                
                # 计算损失
                loss, token_loss, coord_loss, pair_loss = compute_mask_loss(
                    outputs,
                    token_weight=token_weight,
                    coord_weight=coord_weight,
                    pair_weight=pair_weight,
                )
                all_losses.append(loss.item())
                all_pair_losses.append(pair_loss.item())
                
                # --- 准确率计算部分修改 ---
                atom_logits = outputs['atom_logits']
                atom_targets = outputs['atom_targets']
                mask_indices = outputs['mask_indices']
                
                # 筛选出被 mask 的有效原子
                valid_mask = (atom_targets[mask_indices] != -1)
                
                if valid_mask.sum() > 0:
                    # 获取预测值和真实值
                    atom_pred = atom_logits[valid_mask].argmax(dim=-1)
                    atom_true = atom_targets[mask_indices][valid_mask]
                    
                    # 1. 计算整体准确率 (包含 H)
                    token_acc = (atom_pred == atom_true).float().mean().item()
                    all_token_acc.append(token_acc)
                    
                    # 2. 计算不含 H 的准确率 (New!)
                    # 创建非氢掩码
                    non_h_mask = (atom_true != h_type_id)
                    
                    if non_h_mask.sum() > 0:
                        token_acc_no_h = (atom_pred[non_h_mask] == atom_true[non_h_mask]).float().mean().item()
                        all_token_acc_no_h.append(token_acc_no_h)
                
                # --- 坐标误差部分 (保持不变) ---
                coord_pred = outputs['coord_pred']
                coord_targets = outputs['coord_targets']
                coord_targets_masked = coord_targets[mask_indices]
                
                if valid_mask.sum() > 0:
                    coord_pred_valid = coord_pred[valid_mask]
                    coord_targets_valid = coord_targets_masked[valid_mask]
                    
                    coord_mae = torch.abs(coord_pred_valid - coord_targets_valid).mean().item()
                    all_coord_mae.append(coord_mae)
                    
                    coord_rmse = torch.sqrt(((coord_pred_valid - coord_targets_valid) ** 2).mean()).item()
                    all_coord_rmse.append(coord_rmse)
                    
                    coord_euclidean = torch.norm(coord_pred_valid - coord_targets_valid, dim=1).mean().item()
                    all_coord_euclidean.append(coord_euclidean)
                
                if data.batch is not None and data.batch.numel() > 0:
                    n_samples += data.batch.max().item() + 1
                else:
                    n_samples += 1
                
            except Exception as e:
                print(f"Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # 计算统计量
    results = {
        'n_samples': n_samples,
        'avg_loss': np.mean(all_losses) if all_losses else 0.0,
        'avg_pair_loss': np.mean(all_pair_losses) if all_pair_losses else 0.0,
        'token_accuracy': np.mean(all_token_acc) if all_token_acc else 0.0,
        'token_accuracy_no_h': np.mean(all_token_acc_no_h) if all_token_acc_no_h else 0.0, # <--- 新增结果
        'coord_mae': np.mean(all_coord_mae) if all_coord_mae else 0.0,
        'coord_rmse': np.mean(all_coord_rmse) if all_coord_rmse else 0.0,
        'coord_euclidean': np.mean(all_coord_euclidean) if all_coord_euclidean else 0.0,
    }
    
    print(f"\nResults:")
    print(f"  - Number of samples: {results['n_samples']}")
    print(f"  - Average loss: {results['avg_loss']:.6f}")
    print(f"  - Average pair bin CE (unweighted): {results['avg_pair_loss']:.6f}")
    print(f"  - Token Accuracy (Overall): {results['token_accuracy']:.4%}")
    print(f"  - Token Accuracy (No H)   : {results['token_accuracy_no_h']:.4%}") # <--- 新增打印
    print(f"  - Coordinate MAE: {results['coord_mae']:.4f} Å")
    print(f"  - Coordinate RMSE: {results['coord_rmse']:.4f} Å")
    print(f"  - Coordinate Euclidean Distance: {results['coord_euclidean']:.4f} Å")
    
    return results


def evaluate_scoring_task(model, data_loader, device, max_angle_deg=15.0, 
                          max_distance=1.0, max_samples=None, margin=0.5):
    """评估Scoring任务"""
    print("\n" + "="*60)
    print("Evaluating Scoring Task")
    print("="*60)
    
    model.eval()
    all_losses = []
    all_score_diffs = []
    correct_predictions = 0
    total_predictions = 0
    n_samples = 0
    
    with torch.no_grad():
        for batch_idx, data in enumerate(tqdm(data_loader, desc="Scoring evaluation")):
            if max_samples and n_samples >= max_samples:
                break
            if data is None or data.x.size(0) == 0:
                continue
            data = data.to(device)
            
            try:
                outputs = model.forward_scoring(
                    data, 
                    max_angle_deg=max_angle_deg,
                    max_distance=max_distance
                )
                
                # 计算损失
                loss = compute_scoring_loss(outputs, margin=margin)
                has_valid_negative = bool(
                    outputs.get(
                        "has_valid_negative",
                        loss.new_tensor(1.0),
                    ).item()
                )
                if not has_valid_negative:
                    continue
                all_losses.append(loss.item())
                
                # 得分差异
                score_pos = outputs['score_pos']
                score_neg = outputs['score_neg']
                score_diff = (score_pos - score_neg).cpu().numpy()
                all_score_diffs.extend(score_diff.tolist())
                
                # 准确率（正样本得分 > 负样本得分）
                correct = (score_pos > score_neg).sum().item()
                correct_predictions += correct
                total_predictions += len(score_pos)
                
                if data.batch is not None and data.batch.numel() > 0:
                    n_samples += data.batch.max().item() + 1
                else:
                    n_samples += 1
                
            except Exception as e:
                print(f"Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # 计算统计量
    accuracy = correct_predictions / total_predictions if total_predictions > 0 else 0.0
    avg_score_diff = np.mean(all_score_diffs) if all_score_diffs else 0.0
    
    results = {
        'n_samples': n_samples,
        'avg_loss': np.mean(all_losses) if all_losses else 0.0,
        'accuracy': accuracy,
        'avg_score_diff': avg_score_diff,
        'score_diff_std': np.std(all_score_diffs) if all_score_diffs else 0.0,
    }
    
    print(f"\nResults:")
    print(f"  - Number of samples: {results['n_samples']}")
    print(f"  - Average loss: {results['avg_loss']:.6f}")
    print(f"  - Accuracy (score_pos > score_neg): {results['accuracy']:.4%}")
    print(f"  - Average score difference: {results['avg_score_diff']:.4f}")
    print(f"  - Score difference std: {results['score_diff_std']:.4f}")
    
    return results


def evaluate_refinement_task(model, data_loader, device, max_angle_deg=10.0,
                              max_distance=0.5, max_samples=None, 
                              rotation_threshold=0.1, translation_threshold=0.5,
                              R_weight=0.5, t_weight=0.5, coord_weight=1.0, area_weight=1.0):
    """评估Refinement任务"""
    print("\n" + "="*60)
    print("Evaluating Refinement Task")
    print("="*60)
    
    model.eval()
    all_losses = []
    all_R_errors = []
    all_t_errors = []
    all_coord_losses = []
    successful_rotations = 0
    successful_translations = 0
    total_predictions = 0
    n_samples = 0
    
    with torch.no_grad():
        for batch_idx, data in enumerate(tqdm(data_loader, desc="Refinement evaluation")):
            if max_samples and n_samples >= max_samples:
                break
            if data is None or data.x.size(0) == 0:
                continue
            data = data.to(device)
            
            try:
                outputs = model.forward_refinement(
                    data,
                    max_angle_deg=max_angle_deg,
                    max_distance=max_distance
                )
                
                # 计算损失
                loss, R_loss, t_loss, coord_loss, area_loss = compute_refinement_loss(
                    outputs,
                    R_weight=R_weight,
                    t_weight=t_weight,
                    coord_weight=coord_weight,
                    area_weight=area_weight,
                )
                all_losses.append(loss.item())
                all_coord_losses.append(coord_loss.item())
                
                # 旋转矩阵误差（Frobenius norm）
                R_pred = outputs['R_pred']
                R_target = outputs['R_target']
                R_error = torch.norm(R_pred - R_target, p='fro', dim=(1, 2)).cpu().numpy()
                all_R_errors.extend(R_error.tolist())
                
                # 平移向量误差（L2 norm）
                t_pred = outputs['t_pred']
                t_target = outputs['t_target']
                t_error = torch.norm(t_pred - t_target, dim=-1).cpu().numpy()
                all_t_errors.extend(t_error.tolist())
                
                # 成功率（误差小于阈值）
                batch_size = len(R_error)
                successful_rotations += (R_error < rotation_threshold).sum()
                successful_translations += (t_error < translation_threshold).sum()
                total_predictions += batch_size
                
                if data.batch is not None and data.batch.numel() > 0:
                    n_samples += data.batch.max().item() + 1
                else:
                    n_samples += 1
                
            except Exception as e:
                print(f"Error processing batch {batch_idx}: {e}")
                import traceback
                traceback.print_exc()
                continue
    
    # 计算统计量
    rotation_success_rate = successful_rotations / total_predictions if total_predictions > 0 else 0.0
    translation_success_rate = successful_translations / total_predictions if total_predictions > 0 else 0.0
    
    results = {
        'n_samples': n_samples,
        'avg_loss': np.mean(all_losses) if all_losses else 0.0,
        'rotation_error_mean': np.mean(all_R_errors) if all_R_errors else 0.0,
        'rotation_error_std': np.std(all_R_errors) if all_R_errors else 0.0,
        'translation_error_mean': np.mean(all_t_errors) if all_t_errors else 0.0,
        'translation_error_std': np.std(all_t_errors) if all_t_errors else 0.0,
        'coord_loss_mean': np.mean(all_coord_losses) if all_coord_losses else 0.0,
        'rotation_success_rate': rotation_success_rate,
        'translation_success_rate': translation_success_rate,
    }
    
    print(f"\nResults:")
    print(f"  - Number of samples: {results['n_samples']}")
    print(f"  - Average loss: {results['avg_loss']:.6f}")
    print(f"  - Rotation error (mean): {results['rotation_error_mean']:.6f}")
    print(f"  - Rotation error (std): {results['rotation_error_std']:.6f}")
    print(f"  - Translation error (mean): {results['translation_error_mean']:.4f} Å")
    print(f"  - Translation error (std): {results['translation_error_std']:.4f} Å")
    print(f"  - Coordinate restoration loss (mean): {results['coord_loss_mean']:.6f}")
    print(f"  - Rotation success rate (error < {rotation_threshold}): {results['rotation_success_rate']:.4%}")
    print(f"  - Translation success rate (error < {translation_threshold} Å): {results['translation_success_rate']:.4%}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained model on three tasks")
    
    # Checkpoint and data
    parser.add_argument("--checkpoint", type=str, required=True,
                       help="Path to model checkpoint (.pt file)")
    parser.add_argument("--valid_lmdb", type=str, required=True,
                       help="Path to validation LMDB file")
    parser.add_argument("--use_lazy_loading", action="store_true",
                       help="Use lazy loading from LMDB")
    parser.add_argument("--num_samples", type=int, default=None,
                       help="Maximum number of samples to evaluate (None = all)")
    parser.add_argument("--batch_size", type=int, default=64,
                       help="Batch size for evaluation")
    parser.add_argument("--num_workers", type=int, default=0,
                       help="Number of workers for DataLoader")
    
    # Model parameters (should match training config)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_layers", type=int, default=6)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--r_cut", type=float, default=6.0)
    parser.add_argument("--rbf_kernels", type=int, default=96)
    parser.add_argument("--rbf_start", type=float, default=0.0)
    parser.add_argument("--rbf_std_width", type=float, default=1.5)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--mask_prob", type=float, default=0.15)
    parser.add_argument("--noise_scale", type=float, default=1.0)
    parser.add_argument("--min_fragment_ratio", type=float, default=0.3)
    parser.add_argument("--max_fragment_ratio", type=float, default=0.7)
    parser.add_argument("--leave_unmasked_prob", type=float, default=0.1)
    parser.add_argument("--random_token_prob", type=float, default=0.1)
    
    # Task parameters (should match training defaults)
    parser.add_argument("--max_angle_deg_scoring", type=float, default=15.0,
                       help="Max rotation angle for scoring task (not used in V2.1, kept for compatibility)")
    parser.add_argument("--max_distance_scoring", type=float, default=1.0,
                       help="Max translation distance for scoring task (not used in V2.1, kept for compatibility)")
    parser.add_argument("--max_angle_deg_refinement", type=float, default=10.0,
                       help="Max rotation angle for refinement task (should match training)")
    parser.add_argument("--max_distance_refinement", type=float, default=0.5,
                       help="Max translation distance for refinement task (should match training)")
    
    # Refinement success thresholds
    parser.add_argument("--rotation_threshold", type=float, default=0.1,
                       help="Rotation error threshold for success (Frobenius norm)")
    parser.add_argument("--translation_threshold", type=float, default=0.5,
                       help="Translation error threshold for success (Å)")
    
    # Loss weights
    parser.add_argument("--token_loss_weight", type=float, default=1.0,
                       help="Weight for token loss in mask task")
    parser.add_argument("--coord_loss_weight", type=float, default=5.0,
                       help="Weight for coordinate loss in mask task")
    parser.add_argument("--pair_loss_weight", type=float, default=0.5,
                       help="Weight for mask-branch pair distance bin CE")
    parser.add_argument("--num_pair_bins", type=int, default=16,
                       help="Must match training (pair head output size)")
    parser.add_argument("--scoring_margin", type=float, default=0.5,
                       help="Margin for scoring loss")
    parser.add_argument("--R_weight", type=float, default=0.5,
                       help="Weight for rotation loss in refinement task")
    parser.add_argument("--t_weight", type=float, default=0.5,
                       help="Weight for translation loss in refinement task")
    parser.add_argument("--refine_coord_weight", type=float, default=1.0,
                       help="Weight for coordinate restoration loss in refinement task")
    parser.add_argument("--area_weight", type=float, default=1.0,
                       help="Weight for area loss in refinement task")
    
    # Device
    parser.add_argument("--device", type=str, default=None,
                       help="Device to use (cuda/cpu). Default: auto")
    
    # Tasks to evaluate
    parser.add_argument("--tasks", type=str, nargs="+", 
                       default=["mask", "scoring", "refinement"],
                       choices=["mask", "scoring", "refinement"],
                       help="Tasks to evaluate")
    
    args = parser.parse_args()
    
    # Set device
    if args.device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")
    
    # Load model
    model = load_model_from_checkpoint(
        args.checkpoint,
        device,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        heads=args.heads,
        r_cut=args.r_cut,
        rbf_kernels=args.rbf_kernels,
        rbf_start=args.rbf_start,
        rbf_std_width=args.rbf_std_width,
        dropout=args.dropout,
        mask_prob=args.mask_prob,
        noise_scale=args.noise_scale,
        min_fragment_ratio=args.min_fragment_ratio,
        max_fragment_ratio=args.max_fragment_ratio,
        leave_unmasked_prob=args.leave_unmasked_prob,
        random_token_prob=args.random_token_prob,
        num_pair_bins=args.num_pair_bins,
    )
    
    # Load dataset
    print(f"\nLoading validation dataset from {args.valid_lmdb}...")
    if args.use_lazy_loading:
        dataset = LazyLMDBDataset(
            args.valid_lmdb,
            max_samples=args.num_samples,
            deterministic=False,
            seed=42,
            cache_size=0,
        )
    else:
        valid_data = load_lmdb_into_memory(
            args.valid_lmdb,
            max_samples=args.num_samples,
            sample_ratio=1.0,
            seed=42,
            num_workers=0,
        )
        dataset = SimpleDataset(valid_data, deterministic=False)
    
    print(f"Dataset size: {len(dataset)}")
    
    # Create data loader
    data_loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )
    
    # Evaluate tasks
    all_results = {}
    
    if "mask" in args.tasks:
        mask_results = evaluate_mask_task(
            model, data_loader, device,
            max_samples=args.num_samples,
            token_weight=args.token_loss_weight,
            coord_weight=args.coord_loss_weight,
            pair_weight=args.pair_loss_weight,
        )
        all_results['mask'] = mask_results
    
    if "scoring" in args.tasks:
        scoring_results = evaluate_scoring_task(
            model, data_loader, device,
            max_angle_deg=args.max_angle_deg_scoring,
            max_distance=args.max_distance_scoring,
            max_samples=args.num_samples,
            margin=args.scoring_margin
        )
        all_results['scoring'] = scoring_results
    
    if "refinement" in args.tasks:
        refinement_results = evaluate_refinement_task(
            model, data_loader, device,
            max_angle_deg=args.max_angle_deg_refinement,
            max_distance=args.max_distance_refinement,
            max_samples=args.num_samples,
            rotation_threshold=args.rotation_threshold,
            translation_threshold=args.translation_threshold,
            R_weight=args.R_weight,
            t_weight=args.t_weight,
            coord_weight=args.refine_coord_weight,
            area_weight=args.area_weight
        )
        all_results['refinement'] = refinement_results
    
    # Print summary
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    for task, results in all_results.items():
        print(f"\n{task.upper()} Task:")
        for key, value in results.items():
            if isinstance(value, float):
                print(f"  - {key}: {value:.6f}")
            else:
                print(f"  - {key}: {value}")
    
    print("\nEvaluation completed!")


if __name__ == "__main__":
    main()
