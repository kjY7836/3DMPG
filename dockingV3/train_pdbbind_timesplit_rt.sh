#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

CUDA_VISIBLE_DEVICES=0 exec python \
  train_rt.py \
  --data_root ../docking/data/r2020 \
  --init_weights ../unified_encoder_init.pt \
  --train_split_file data_splits/timesplit_no_lig_overlap_train.txt \
  --val_split_file data_splits/timesplit_no_lig_overlap_val.txt \
  --out_dir checkpoints/pdbbind_timesplit_rt_protein_chains \
  --receptor_kind protein \
  --chain_selection equibind \
  --chain_radius 10 \
  --r_cut_receptor 30 \
  --max_receptor_neighbors 10 \
  --contact_cutoff 4 \
  --intersection_sigma 8 \
  --intersection_surface_ct 1 \
  --batch_size_per_device 4 \
  --gradient_checkpointing \
  --epochs 100 \
  --warmup_ratio 0.05 \
  --effective_batch_size_per_device 64 \
  --max_translate 5.0 \
  --device cuda:0
