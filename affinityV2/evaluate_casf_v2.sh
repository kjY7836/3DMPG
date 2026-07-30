#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# CASF-2016 scoring-power evaluation for AffinityScorerModel V2.
# Default checkpoint matches train_affinity_v2.sh (--save_path).
# Usage:
#   bash evaluate_casf_v2.sh

python evaluate_casf.py \
  --checkpoint checkpoint/affinity_v2_r2020_semantic_epoch3encoder_e90_rerun.pt \
  --casf_root ../docking/data/CASF-2016 \
  --out_prefix checkpoint/affinity_v2_semantic_epoch3encoder_e90_rerun_casf \
  --batch_size 8 \
  --num_workers 4 \
  --amp \
  --precision bf16 \
  --bootstrap 1000 \
  --device cuda:1
