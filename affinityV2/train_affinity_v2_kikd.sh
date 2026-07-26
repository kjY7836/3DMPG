#!/usr/bin/env bash
set -euo pipefail

# AffinityScorerModel V2 trained on R2020 Ki/Kd labels with lower regularization,
# pure MSE affinity loss, and a longer final calibration stage.
# Run prepare_pose_decoys_v2_kikd.sh once to build the R2020 pose LMDBs.
# Run from the pointcloud/affinityV2 directory:
#   bash train_affinity_v2_kikd.sh

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

BATCH_SIZE="${BATCH_SIZE:-16}"
GRAD_ACCUM_STEPS="${GRAD_ACCUM_STEPS:-4}"
NUM_WORKERS="${NUM_WORKERS:-8}"
POSE_COMPLEX_BATCH_SIZE="${POSE_COMPLEX_BATCH_SIZE:-4}"
POSE_GRAD_ACCUM_STEPS="${POSE_GRAD_ACCUM_STEPS:-$((BATCH_SIZE * GRAD_ACCUM_STEPS / POSE_COMPLEX_BATCH_SIZE))}"
MAX_PAIRS_PER_GRAPH="${MAX_PAIRS_PER_GRAPH:-4096}"
DROPOUT="${DROPOUT:-0.1}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-3}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
AFFINITY_LOSS="${AFFINITY_LOSS:-mse}"
AFFINITY_MSE_WEIGHT="${AFFINITY_MSE_WEIGHT:-0.0}"
AFFINITY_TAIL_WEIGHT_ALPHA="${AFFINITY_TAIL_WEIGHT_ALPHA:-0.0}"
AFFINITY_TAIL_WEIGHT_THRESHOLD="${AFFINITY_TAIL_WEIGHT_THRESHOLD:-0.75}"
EPOCHS="${EPOCHS:-90}"
CALIBRATION_EPOCHS="${CALIBRATION_EPOCHS:-30}"

python train.py \
  --pl_root ../docking/data/r2020 \
  --pl_index ../docking/data/r2020/index/INDEX_general_PL.2020 \
  --affinity_label_types Ki,Kd \
  --casf_root ../docking/data/CASF-2016 \
  --pose_train_lmdb ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd/train.lmdb \
  --pose_valid_lmdb ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd/valid.lmdb \
  --pose_complex_batch_size "${POSE_COMPLEX_BATCH_SIZE}" \
  --pose_grad_accum_steps "${POSE_GRAD_ACCUM_STEPS}" \
  --pose_rankable_fraction 0.5 \
  --pose_hard_decoys 1 \
  --pose_mid_decoys 1 \
  --hard_rmsd_min 2.0 \
  --hard_rmsd_max 4.0 \
  --mid_rmsd_min 4.0 \
  --mid_rmsd_max 8.0 \
  --contrastive_margin 0.2 \
  --pose_rank_margin 0.2 \
  --lambda_stage2_infonce 0.02 \
  --lambda_stage2b_conditional 0.10 \
  --infonce_temperature 0.1 \
  --conditional_temperature 0.1 \
  --stage2a_contrastive_warmup_epochs 3 \
  --stage2b_contrastive_warmup_epochs 5 \
  --reload_best_before_stage3 \
  --stage2b_rmse_tolerance 0.05 \
  --stage2b_pearson_tolerance 0.01 \
  --unified_init ../epoch_3_encoder.pt \
  --save_path checkpoint/affinity_v2_r2020_kikd_epoch3encoder_mse_calib.pt \
  --stage2_pair_save_path checkpoint/affinity_v2_r2020_kikd_epoch3encoder_mse_calib_stage2_pair.pt \
  --epoch_csv checkpoint/affinity_v2_r2020_kikd_epoch3encoder_mse_calib_epochs.csv \
  --epoch_checkpoint_dir checkpoint/r2020_kikd_epoch3encoder_epochs \
  --epochs "${EPOCHS}" \
  --stage1_epochs 15 \
  --stage2a_epochs 8 \
  --stage2b_epochs 22 \
  --calibration_epochs "${CALIBRATION_EPOCHS}" \
  --batch_size "${BATCH_SIZE}" \
  --grad_accum_steps "${GRAD_ACCUM_STEPS}" \
  --num_workers "${NUM_WORKERS}" \
  --hidden_dim 512 \
  --num_layers 6 \
  --heads 8 \
  --ligand_r_cut 6.0 \
  --pocket_r_cut 4.5 \
  --interface_cutoff 8.0 \
  --max_neighbors_per_lig 32 \
  --max_pairs_per_graph "${MAX_PAIRS_PER_GRAPH}" \
  --pair_dim 256 \
  --dropout "${DROPOUT}" \
  --semantic_hidden_dim 256 \
  --semantic_layers 3 \
  --semantic_residue_cutoff 10.0 \
  --semantic_residue_max_neighbors 32 \
  --lr_main 1e-4 \
  --lr_semantic 1e-4 \
  --lr_encoder_last 1e-5 \
  --lr_encoder_base 3e-6 \
  --lr_stage3_main 3e-5 \
  --lr_stage3_encoder_last 3e-6 \
  --lr_calibration_main 3e-5 \
  --lr_calibration_encoder_last 3e-6 \
  --weight_decay "${WEIGHT_DECAY}" \
  --warmup_epochs 3 \
  --warmup_start_factor 0.05 \
  --decay cosine \
  --grad_clip "${GRAD_CLIP}" \
  --affinity_loss "${AFFINITY_LOSS}" \
  --affinity_mse_weight "${AFFINITY_MSE_WEIGHT}" \
  --affinity_tail_weight_alpha "${AFFINITY_TAIL_WEIGHT_ALPHA}" \
  --affinity_tail_weight_threshold "${AFFINITY_TAIL_WEIGHT_THRESHOLD}" \
  --amp \
  --precision bf16 \
  --device cuda:0 2>&1 | tee checkpoint/affinity_v2_r2020_kikd_epoch3encoder_train.log
