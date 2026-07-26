#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# PDBbind/P-L + Vina/QVina docking decoys.
# 训练形式仍是 group reranking: native + stored docking decoys，同一 complex 内排序。
# CASF 只作外部监控打印，不参与 checkpoint selection。
python train_pose_score.py \
  --gpu 1 \
  --amp \
  --gradient_checkpointing \
  --max_grad_norm 1.0 \
  --grad_accum_steps 4 \
  --random_decoy_prob 0.0 \
  --train_lmdb ../data/pdbbind_vina_pose_decoys/train.lmdb \
  --valid_lmdb ../data/pdbbind_vina_pose_decoys/valid.lmdb \
  --save_path ../../checkpoints/pose_score_pdbbind_vina.pt \
  --train_log_csv ../../checkpoints/pose_score_pdbbind_vina_train_log.csv \
  --train_log_every 100 \
  --epochs 40 \
  --lr 3e-5 \
  --weight_decay 5e-3 \
  --candidate_source stored_plus_native \
  --val_candidate_source stored_plus_native \
  --shuffle_within_complex \
  --pose_label_mode rmsd \
  --rmsd_positive_thr 2.0 \
  --selection_metric native_top1 \
  --selection_spearman_weight 0.05 \
  --casf_valid_root ../data/CASF-2016 \
  --casf_valid_every 1 \
  --casf_valid_max_decoys_per_complex 0 \
  --max_decoys_per_complex 0 \
  --complex_batching \
  --complexes_per_batch 1 \
  --auto_pos_weight \
  --pos_weight_estimate_samples 50000 \
  --lambda_bce 0.05 \
  --lambda_native_top1 0.2 \
  --lambda_best_rmsd_top1 0.6 \
  --lambda_rmsd_reg 0.2 \
  --lambda_soft 0.7 \
  --lambda_rank_pair 1.2 \
  --lambda_rank_list 1.0 \
  --soft_tau 2.0 \
  --list_tau 1.5 \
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
