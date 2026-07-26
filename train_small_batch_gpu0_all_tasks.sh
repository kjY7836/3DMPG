#!/usr/bin/env bash
# Small-sample smoke test for three-stage joint training (Mask / Scoring / PC-PKKR Refinement).
# Uses explicit stage1/stage2 step counts for fast curriculum validation on a single GPU.
set -euo pipefail

export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

LOSS_LOG_FILE="${LOSS_LOG_FILE:-training_losses_small_gpu01_all_tasks_from0.csv}"

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" \
python -m torch.distributed.run \
  --standalone \
  --nproc_per_node=1 \
  train_unified.py \
  --distributed \
  --train_lmdb ../pretraining_dataset/ligands/train.lmdb \
  --valid_lmdb ../pretraining_dataset/ligands/valid.lmdb \
  --batch_size 32 \
  --epochs 1 \
  --refine_rt_gate_init 0.0 \
  --max_valid_samples 4096 \
  --lr 1e-4 \
  --weight_decay 1e-5 \
  --hidden_dim 512 \
  --num_layers 6 \
  --heads 8 \
  --r_cut 6.0 \
  --rbf_kernels 96 \
  --rbf_start 0.0 \
  --rbf_std_width 1.5 \
  --num_workers 4 \
  --prefetch_factor 4 \
  --use_lazy_loading \
  --pin_memory \
  --use_amp \
  --task_mode joint \
  --run_all_tasks_in_joint \
  --stage1_steps 100 \
  --stage2_steps 100 \
  --train_print_interval 200 \
  --loss_log_interval 5000 \
  --scoring_weight 1.0 \
  --mask_weight 1.0 \
  --refinement_weight 0.5 \
  --refinement_phase1_scale 0.2 \
  --refinement_phase2_scale 1.0 \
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
  --val_interval_steps 1000 \
  --save_dir ./checkpoints_small_gpu01_all_tasks \
  --loss_log_file "${LOSS_LOG_FILE}"
