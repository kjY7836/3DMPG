#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Prevent numerical libraries inside each worker from silently creating extra
# threads on top of the explicit process/Vina parallelism.
export_split() {
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=.. \
  python -m affinityV2.export_pose_split_codes \
    "$@" \
    --seed 42 \
    --val_fraction 0.1 \
    --internal_test_fraction 0.0
}

build_decoys() {
  OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  python build_pdbbind_vina_train_valid_lmdb.py \
    --pdbbind_root ../docking/data/r2020 \
    "$@" \
    --exclude_casf_root ../docking/data/CASF-2016 \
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
}

usage() {
  echo "Usage: bash prepare_pose_decoys_v2.sh [--kikd]"
  echo "  no option  Build all-label (Ki/Kd/IC50) pose decoys."
  echo "  --kikd     Build Ki/Kd-only pose decoys."
}

if [[ "$#" -gt 1 ]]; then
  usage >&2
  exit 2
fi

case "${1:-all}" in
  all|--all)
    export_split \
      --output_dir ../docking/data/affinity_v2_r2020_pose_splits
    build_decoys \
      --output_dir ../docking/data/pdbbind_vina_pose_decoys_r2020 \
      --work_dir ../docking/data/pdbbind_vina_pose_decoys_r2020_work \
      --train_codes ../docking/data/affinity_v2_r2020_pose_splits/train_codes.txt \
      --valid_codes ../docking/data/affinity_v2_r2020_pose_splits/val_codes.txt \
      --workers 64
    ;;
  kikd|--kikd)
    export_split \
      --output_dir ../docking/data/affinity_v2_r2020_kikd_pose_splits \
      --affinity_label_types Ki,Kd
    build_decoys \
      --output_dir ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd \
      --work_dir ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd_work \
      --train_codes ../docking/data/affinity_v2_r2020_kikd_pose_splits/train_codes.txt \
      --valid_codes ../docking/data/affinity_v2_r2020_kikd_pose_splits/val_codes.txt \
      --workers 32
    ;;
  -h|--help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
