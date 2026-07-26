#!/usr/bin/env bash
# Dual-GPU unified pretraining (Mask + Scoring + PC-PKKR Refinement).
# Four-stage curriculum:
#   Stage 1: Mask only
#   Stage 2: Mask + Scoring
#   Stage 3: all tasks, refinement weight 0.5 for 1 epoch
#   Stage 4: all tasks, refinement weight 0.1 for the remaining training
# Refinement loss mapping (transitional API until full PC-PKKR loss CLI lands):
#   refine_coord_weight -> pose / coordinate restoration (1.0)
#   refine_area_weight  -> downstream-style OT loss (1.0, same as lambda_ot)
#   refine_R/t_weight   -> oracle RT auxiliary supervision (0.1 each)
set -euo pipefail

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1}"

NPROC_PER_NODE="${NPROC_PER_NODE:-2}"
MASTER_PORT="${MASTER_PORT:-29502}"

python -m torch.distributed.run \
  --nproc_per_node="${NPROC_PER_NODE}" \
  --master_port="${MASTER_PORT}" \
  train_unified.py \
  --distributed \
  --num_workers 8 \
  --prefetch_factor 4 \
  --batch_size 192 \
  --epochs 8 \
  --lr 1e-4 \
  --weight_decay 1e-5 \
  --hidden_dim 512 \
  --num_layers 6 \
  --heads 8 \
  --r_cut 6.0 \
  --rbf_kernels 96 \
  --rbf_start 0.0 \
  --rbf_std_width 1.5 \
  --use_lazy_loading \
  --task_mode joint \
  --run_all_tasks_in_joint \
  --stage3_epochs 1.0 \
  --scoring_weight 1.0 \
  --mask_weight 1.0 \
  --refinement_weight 0.5 \
  --refinement_phase1_scale 0.5 \
  --refinement_phase2_scale 0.2 \
  --refine_coord_weight 1.0 \
  --refine_area_weight 1.0 \
  --refine_R_weight 0.1 \
  --refine_t_weight 0.1 \
  --refine_slot_anchor_weight 1.0 \
  --refine_slot_pair_weight 1.0 \
  --refine_rt_gate_phase1_floor 0.0 \
  --refine_rt_gate_phase2_floor_start 0.001 \
  --refine_rt_gate_phase2_floor_end 0.05 \
  --refine_rt_gate_phase2_ramp_steps 20000 \
  --max_angle_deg_refinement 15.0 \
  --max_distance_refinement 1.0 \
  --use_amp \
  --pin_memory \
  --train_print_interval 200 \
  --loss_log_interval 5000 \
  --val_interval_steps 6000 \
  --loss_log_file training_losses512.csv \
  --use_wandb
