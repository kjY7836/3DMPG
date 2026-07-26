#!/usr/bin/env bash
set -euo pipefail

# 降低多线程 BLAS 与 DataLoader/PyG 子进程冲突导致段错误的概率
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GPU_ID="${GPU_ID:-1}"

# Pose-only refine:
# - pocket 固定，只作为 ligand-pose 修正的参照。
# - ligand 先由 cross-pair 等变 vector field 产生目标位移，再用 Kabsch 投影成刚体 R/t。
# - 为适配 RDKit conformer/CASF，也允许一个受限 flexible residual 修 ligand 内部 conformation。
# - holo_matrix loss 开小权重约束内部距离，避免 flexible residual 变成不受控形变。
# - CASF/Uni-Mol-style 测试输入是 LMDB 中已有的 RDKit conformer；训练只使用 stored RDKit 候选。
# - 每个 complex 会展开成 stored 中的 10 个 RDKit 构象；显存主要由这些图的 pocket 半径图边数决定。
#
# 训练监控（与 debug_pose_refine_100_batches.py CSV 列一致时可对照）：
# - refined RMSD 是否持续下降；best-of-10 评估与 test.lmdb 中 10 个 stored conformers 对齐。
# - 若 near/far 长期几乎不动，优先考虑改进 LMDB candidate pool 或先 dock 到 pocket 附近再 refine，
#   而不是重新混入自造扰动样本。
python train_pose_refine.py \
  --gpu "${GPU_ID}" \
  --amp \
  --gradient_checkpointing \
  --max_grad_norm 1.0 \
  --grad_accum_steps 16 \
  --save_path ../../checkpoints/pose_refine_ligand_rigid.pt \
  --train_log_csv ../../checkpoints/pose_refine_ligand_rigid_train_log.csv \
  --data_root ../data/protein_ligand_binding_pose_prediction \
  --train_log_every 100 \
  --epochs 60 \
  --lr 3e-5 \
  --lr_warmup_ratio 0.05 \
  --lr_decay cosine \
  --lr_min_ratio 0.2 \
  --weight_decay 5e-3 \
  --max_step 1.5 \
  --refine_steps 4 \
  --refine_update ligand_rigid_flex_equiv \
  --no-use_rigid_head \
  --coarse_fallback \
  --flex_residual_scale 0.3 \
  --max_flex_step 0.5 \
  --num_cross_layers 3 \
  --candidate_source stored \
  --val_candidate_source stored \
  --shuffle_within_complex \
  --random_sample_decoys_per_epoch \
  --no-native_pose_train \
  --no-native_pose_valid \
  --complex_batching \
  --complexes_per_batch 2 \
  --max_decoys_per_complex 6 \
  --near_decoys_per_complex 2 \
  --hard_decoys_per_complex 3 \
  --far_decoys_per_complex 1 \
  --min_stored_direct_decoys_per_complex 2 \
  --stored_direct_rmsd_cutoff 15.0 \
  --dist_dmax 8.0 \
  --cross_dist_threshold 8.0 \
  --refine_candidate_loss_mode softmin \
  --refine_softmin_tau 30.0 \
  --near_rmsd_cutoff 15.0 \
  --lambda_far_refine 0.0 \
  --far_loss_cap 20.0 \
  --stage_a_epochs 0 \
  --stage_b_epochs 0 \
  --lambda_cross_matrix_start 0.05 \
  --lambda_cross_matrix_end 0.05 \
  --lambda_holo_matrix_start 0.3 \
  --lambda_holo_matrix_end 0.3 \
  --lambda_coord_start 1.0 \
  --lambda_coord_end 1.0 \
  --lambda_native_keep_start 0.0 \
  --lambda_native_keep_end 0.0 \
  --coord_loss_beta 1.0 \
  --pose_preview_n 0

# 数据排查：把最后一行改成 --pose_preview_n 10
