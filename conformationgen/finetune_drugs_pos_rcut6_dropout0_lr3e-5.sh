#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mkdir -p drugs_pos_recycle_rcut6_dropout0_lr3e-5 logs

python train_conf_gen_model.py \
  --device cuda:0 \
  --train-lmdb data/conformation_generation/drugs/train.lmdb \
  --valid-lmdb data/conformation_generation/drugs/valid.lmdb \
  --ckpt weight/epoch_3_encoder.pt \
  --save-dir drugs_pos_recycle_rcut6_dropout0_lr3e-5 \
  --train-model unified \
  --save-every-epochs 5 \
  --epochs 50 \
  --batch-size 64 \
  --valid-batch-size 64 \
  --num-workers 4 \
  --log-interval 20 \
  --lr 3e-5 \
  --lr-decay-type cosine \
  --weight-decay 1e-6 \
  --num-recycles 4 \
  --pos-recycle \
  --pos-update-scale 1.0 \
  --coord-loss-type l1 \
  --coord-loss-weight 1.0 \
  --dist-loss-type l1 \
  --dist-loss-weight 1.0 \
  --distance-loss-mode full \
  --hidden-dim 512 \
  --num-layers 6 \
  --heads 8 \
  --dropout 0.0 \
  --r-cut 6.0 \
  --max-num-neighbors 32 \
  --rbf-kernels 96 \
  --rbf-start 0.0 \
  --rbf-std-width 1.5
