#!/usr/bin/env bash
set -euo pipefail

# Offline preparation for Ki/Kd-only Affinity V2 training.
# Run once before train_affinity_v2_kikd.sh:
#   bash prepare_pose_decoys_v2_kikd.sh

SPLIT_DIR="${SPLIT_DIR:-../docking/data/affinity_v2_r2020_kikd_pose_splits}"
OUTPUT_DIR="${OUTPUT_DIR:-../docking/data/pdbbind_vina_pose_decoys_r2020_kikd}"
WORK_DIR="${WORK_DIR:-../docking/data/pdbbind_vina_pose_decoys_r2020_kikd_work}"
WORKERS="${WORKERS:-32}"
VINA_CPU="${VINA_CPU:-1}"
NUM_MODES="${NUM_MODES:-40}"
EXHAUSTIVENESS="${EXHAUSTIVENESS:-8}"
ENERGY_RANGE="${ENERGY_RANGE:-8}"
COMMAND_TIMEOUT="${COMMAND_TIMEOUT:-1800}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

echo "Ki/Kd-only decoy build: workers=${WORKERS}, vina_cpu=${VINA_CPU}, total_vina_cpu=$((WORKERS * VINA_CPU))"
echo "Vina search: num_modes=${NUM_MODES}, exhaustiveness=${EXHAUSTIVENESS}, energy_range=${ENERGY_RANGE}"

PYTHONPATH=.. python -m affinityV2.export_pose_split_codes \
  --output_dir "${SPLIT_DIR}" \
  --affinity_label_types Ki,Kd \
  --seed 42 \
  --val_fraction 0.1 \
  --internal_test_fraction 0.0

python ../docking/docking_code/docking_decoy_builder/build_pdbbind_vina_train_valid_lmdb.py \
  --pdbbind_root ../docking/data/r2020 \
  --output_dir "${OUTPUT_DIR}" \
  --work_dir "${WORK_DIR}" \
  --train_codes "${SPLIT_DIR}/train_codes.txt" \
  --valid_codes "${SPLIT_DIR}/val_codes.txt" \
  --exclude_casf_root ../docking/data/CASF-2016 \
  --num_modes "${NUM_MODES}" \
  --exhaustiveness "${EXHAUSTIVENESS}" \
  --energy_range "${ENERGY_RANGE}" \
  --workers "${WORKERS}" \
  --cpu "${VINA_CPU}" \
  --command_timeout "${COMMAND_TIMEOUT}" \
  --min_decoys_per_complex 8 \
  --max_decoys_per_complex 24 \
  --near_per_complex 4 \
  --hard_per_complex 8 \
  --mid_per_complex 8 \
  --far_per_complex 4 \
  --max_best_rmsd 6.0 \
  --min_near_hard_decoys 1
