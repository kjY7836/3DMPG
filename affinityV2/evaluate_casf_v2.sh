#!/usr/bin/env bash
set -euo pipefail

# CASF-2016 scoring-power evaluation for AffinityScorerModel V2.
# Default checkpoint matches train_affinity_v2.sh (--save_path).
# Usage:
#   bash evaluate_casf_v2.sh
#   bash evaluate_casf_v2.sh checkpoint/model.pt checkpoint/model_casf

CKPT="${1:-checkpoint/affinity_v2_semantic_epoch3encoder_e90_rerun.pt}"
OUT_PREFIX="${2:-checkpoint/affinity_v2_semantic_epoch3encoder_e90_rerun_casf}"



python evaluate_casf.py \
  --checkpoint "${CKPT}" \
  --casf_root ../docking/data/CASF-2016 \
  --out_prefix "${OUT_PREFIX}" \
  --batch_size 8 \
  --num_workers 4 \
  --amp \
  --precision bf16 \
  --bootstrap 1000 \
  --device cuda:1
