#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

run_training() {
  CUDA_VISIBLE_DEVICES=1 \
  PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  python train.py \
    --pl_root ../docking/data/r2020 \
    --pl_index ../docking/data/r2020/index/INDEX_general_PL.2020 \
    --casf_root ../docking/data/CASF-2016 \
    "$@" \
    --pose_complex_batch_size 4 \
    --pose_grad_accum_steps 16 \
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
    --epochs 90 \
    --stage1_epochs 15 \
    --stage2a_epochs 8 \
    --stage2b_epochs 22 \
    --calibration_epochs 30 \
    --batch_size 16 \
    --grad_accum_steps 4 \
    --num_workers 8 \
    --hidden_dim 512 \
    --num_layers 6 \
    --heads 8 \
    --ligand_r_cut 6.0 \
    --pocket_r_cut 4.5 \
    --interface_cutoff 8.0 \
    --max_neighbors_per_lig 32 \
    --max_pairs_per_graph 4096 \
    --pair_dim 256 \
    --dropout 0.1 \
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
    --weight_decay 1e-3 \
    --warmup_epochs 3 \
    --warmup_start_factor 0.05 \
    --decay cosine \
    --grad_clip 5.0 \
    --affinity_loss mse \
    --affinity_mse_weight 0.0 \
    --affinity_tail_weight_threshold 0.75 \
    --amp \
    --precision bf16 \
    --device cuda:0
}

usage() {
  echo "Usage: bash train_affinity_v2.sh [--kikd]"
  echo "  no option  Train on all labels (Ki/Kd/IC50)."
  echo "  --kikd     Train on Ki/Kd labels only."
}

if [[ "$#" -gt 1 ]]; then
  usage >&2
  exit 2
fi

case "${1:-all}" in
  all|--all)
    run_training \
      --pose_train_lmdb ../docking/data/pdbbind_vina_pose_decoys_r2020/train.lmdb \
      --pose_valid_lmdb ../docking/data/pdbbind_vina_pose_decoys_r2020/valid.lmdb \
      --pose_rankable_fraction -1 \
      --save_path checkpoint/affinity_v2_r2020_semantic_epoch3encoder_e90_rerun.pt \
      --stage2_pair_save_path checkpoint/affinity_v2_r2020_semantic_epoch3encoder_e90_rerun_stage2_pair.pt \
      --epoch_csv checkpoint/affinity_v2_r2020_semantic_epoch3encoder_e90_rerun_epochs.csv \
      --epoch_checkpoint_dir checkpoint/r2020_epoch3encoder_e90_rerun_epochs \
      --affinity_tail_weight_alpha 0.5 \
      --ic50_loss_weight 0.5 \
      --calibration_label_types Ki,Kd \
      --best_metric kikd_rmse \
      --tail_sample_weight 1.0 \
      --tail_sample_low_pk 4.0 \
      --tail_sample_high_pk 8.0 \
      2>&1 | tee checkpoint/affinity_v2_r2020_semantic_epoch3encoder_e90_rerun_train.log
    ;;
  kikd|--kikd)
    run_training \
      --affinity_label_types Ki,Kd \
      --pose_train_lmdb ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd/train.lmdb \
      --pose_valid_lmdb ../docking/data/pdbbind_vina_pose_decoys_r2020_kikd/valid.lmdb \
      --pose_rankable_fraction 0.5 \
      --save_path checkpoint/affinity_v2_r2020_kikd_epoch3encoder_mse_calib.pt \
      --stage2_pair_save_path checkpoint/affinity_v2_r2020_kikd_epoch3encoder_mse_calib_stage2_pair.pt \
      --epoch_csv checkpoint/affinity_v2_r2020_kikd_epoch3encoder_mse_calib_epochs.csv \
      --epoch_checkpoint_dir checkpoint/r2020_kikd_epoch3encoder_epochs \
      --affinity_tail_weight_alpha 0.0 \
      2>&1 | tee checkpoint/affinity_v2_r2020_kikd_epoch3encoder_train.log
    ;;
  -h|--help)
    usage
    ;;
  *)
    usage >&2
    exit 2
    ;;
esac
