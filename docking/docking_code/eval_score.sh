#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

# 直接使用 CASF-2016 原始目录：coreset + decoys_docking。
python eval_casf_pose_score.py \
  --score_ckpt ../../checkpoints/pose_score_aggressive_epoch003.pt \
  --casf_root ../data/CASF-2016 \
  --batch_size 2 \
  --gpu 1 \
  --amp \
  --eval_topk 5 \
  --output_json ../../checkpoints/casf_pose_score_eval.json
