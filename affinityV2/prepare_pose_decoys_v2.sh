#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python prepare_pose_decoys_v2.py \
  --pl_root ../docking/data/r2020 \
  --pl_index ../docking/data/r2020/index/INDEX_general_PL.2020 \
  --casf_root ../docking/data/CASF-2016 \
  --seed 42 \
  --val_fraction 0.1 \
  --internal_test_fraction 0.0 \
  --all_workers 64 \
  --kikd_workers 32 \
  --num_modes 40 \
  --exhaustiveness 8 \
  --energy_range 8 \
  --cpu 1 \
  --command_timeout 1800 \
  --min_decoys_per_complex 8 \
  --max_decoys_per_complex 24 \
  --near_per_complex 4 \
  --hard_per_complex 8 \
  --mid_per_complex 8 \
  --far_per_complex 4 \
  --max_best_rmsd 6.0 \
  --min_near_hard_decoys 1
