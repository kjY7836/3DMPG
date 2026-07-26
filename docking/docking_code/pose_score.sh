#!/usr/bin/env bash
set -euo pipefail

# 降低多线程 BLAS 与 DataLoader/PyG 子进程冲突导致段错误的概率
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

GPU_ID="${GPU_ID:-1}"

# CASF docking-power 对齐训练：holo + stored decoys，同组内按 RMSD 质量排序
python train_pose_score.py \
  --gpu "${GPU_ID}" \
  --amp \
  --gradient_checkpointing \
  --max_grad_norm 1.0 \
  --grad_accum_steps 4 \
  --random_decoy_prob 0.0 \
  --rmsd_positive_thr 1.0 \
  --data_root ../data/pdbbind_vina_pose_decoys \
  --save_path ../../checkpoints/pose_score_aggressive.pt \
  --train_log_csv ../../checkpoints/pose_score_train_log.csv \
  --train_log_every 100 \
  --epochs 40 \
  --lr 3e-5 \
  --weight_decay 5e-3 \
  --candidate_source stored_plus_native \
  --val_candidate_source stored_plus_native \
  --shuffle_within_complex \
  --pose_label_mode rmsd \
  --selection_metric native_top1 \
  --selection_spearman_weight 0.05 \
  --casf_valid_root ../data/CASF-2016 \
  --casf_valid_every 1 \
  --casf_valid_max_decoys_per_complex 10 \
  --max_decoys_per_complex 20 \
  --complex_batching \
  --complexes_per_batch 1 \
  --auto_pos_weight \
  --pos_weight_estimate_samples 50000 \
  --lambda_bce 0.1 \
  --lambda_native_top1 0.2 \
  --lambda_best_rmsd_top1 0.5 \
  --lambda_rmsd_reg 0.2 \
  --lambda_soft 0.7 \
  --lambda_rank_pair 1.0 \
  --lambda_rank_list 0.8 \
  --soft_tau 1.25 \
  --list_tau 0.9 \
  --rank_margin 0.35 \
  --rank_rmsd_gap 0.25 \
  --rank_pair_focus_rmsd 6.0 \
  --geom_rmsd_cutoff 6.0 \
  --geom_rmsd_tau 2.0 \
  --lambda_contact_start 0.05 \
  --lambda_contact_end 0.02 \
  --lambda_dist_start 0.05 \
  --lambda_dist_end 0.02 \
  --lambda_cross_dist_start 0.05 \
  --lambda_cross_dist_end 0.02 \
  --eval_topk 5 \
  --pose_preview_n 0
  # 数据排查：--pose_preview_n 10
  # 管线自检（泄漏 holo 到 val，勿作正式指标）：--val_native_sanity
  # CASF 打分评测（含 native_top1 / mean_native_rank / spearman）：
  # bash eval_score.sh
