#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# End-to-end PDBbind/P-L -> Vina/QVina docking decoys -> train/valid LMDB.
# CASF codes are excluded by default through --exclude_casf_root.
python build_pdbbind_vina_train_valid_lmdb.py \
  --pdbbind_root ../../data/P-L \
  --output_dir ../../data/pdbbind_vina_pose_decoys \
  --work_dir ../../data/pdbbind_vina_pose_decoys_work \
  --valid_fraction 0.1 \
  --seed 2026 \
  --exclude_casf_root ../../data/CASF-2016 \
  --num_modes 40 \
  --exhaustiveness 8 \
  --energy_range 8 \
  --workers 4 \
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
