#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Offline preparation for Ki/Kd-only Affinity V2 training.
# Run once before train_affinity_v2_kikd.sh:
#   bash prepare_pose_decoys_v2_kikd.sh

echo "Ki/Kd-only decoy build: workers=32, vina_cpu=1, total_vina_cpu=32"
echo "Vina search: num_modes=40, exhaustiveness=8, energy_range=8"

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.. \
python -m affinityV2.export_pose_split_codes \
  --output_dir ../docking/data/affinity_v2_r2020_kikd_pose_splits \
  --affinity_label_types Ki,Kd \
  --seed 42 \
  --val_fraction 0.1 \
  --internal_test_fraction 0.0

OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
python ../docking/docking_code/docking_decoy_builder/build_pdbbind_vina_train_valid_lmdb.py \
  --pdbbind_root ../docking/data/r2020 \
  --output_dir ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd \
  --work_dir ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd_work \
  --train_codes ../docking/data/affinity_v2_r2020_kikd_pose_splits/train_codes.txt \
  --valid_codes ../docking/data/affinity_v2_r2020_kikd_pose_splits/val_codes.txt \
  --exclude_casf_root ../docking/data/CASF-2016 \
  --num_modes 40 \
  --exhaustiveness 8 \
  --energy_range 8 \
  --workers 32 \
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
