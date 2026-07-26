#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

python train_pose_score.py \
  --gpu 1 \
  --amp \
  --gradient_checkpointing \
  --rmsd_positive_thr 1.0 \
  --random_decoy_prob 0.2 \
  --data_root ../data/protein_ligand_binding_pose_prediction \
  --save_path ../../checkpoints/pose_score_aggressive.pt \
  --epochs 40 \
  --lr 6e-5 \
  --weight_decay 5e-3 \
  --candidates_per_complex 4 \
  --complex_batching \
  --complexes_per_batch 4 \
  --auto_pos_weight \
  --pos_weight_estimate_samples 50000 \
  --lambda_native_top1 0.5 \
  --lambda_soft 0.7 \
  --lambda_rank_pair 1.0 \
  --lambda_rank_list 1.2 \
  --soft_tau 1.25 \
  --list_tau 0.9 \
  --rank_margin 0.35 \
  --rank_rmsd_gap 0.25 \
  --lambda_contact_start 0.25 \
  --lambda_contact_end 0.02 \
  --lambda_dist_start 0.25 \
  --lambda_dist_end 0.02 \
  --eval_topk 4 \
  --pose_preview_n 0
  # 数据排查：--pose_preview_n 10
  # 管线自检（勿作正式指标）：--val_native_sanity
