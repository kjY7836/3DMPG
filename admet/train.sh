#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python train.py \
  --task ames \
  --data-3d-root 3Ddata \
  --pretrained ../epoch_3_encoder.pt \
  --output-dir outputs \
  --device cuda:0 \
  --seed 42 \
  --split-seed 42 \
  --num-workers 4 \
  --epochs 110 \
  --batch-size 32 \
  --eval-batch-size 64 \
  --lr 7.5e-5 \
  --lr-decay 0.995 \
  --lr-schedule exponential \
  --warmup-ratio 0.05 \
  --weight-decay 5e-5 \
  --adam-beta1 0.9 \
  --adam-beta2 0.999 \
  --adam-eps 1e-8 \
  --grad-clip 5.0 \
  --dropout 0.3 \
  --patience 40 \
  --val-fraction 0.1 \
  --val-conformer-mode mean \
  --test-conformer-mode mean \
  --selection-metric roc_auc \
  --classification-weighting none \
  --classification-threshold-mode val_f1 \
  --classification-average logit \
  --ranking-weight 0.03 \
  --ema-decay 0.99 \
  --trainable-encoder-layers -1 \
  --coord-update-layers 6 \
  --pooling set2set \
  --set2set-steps 3 \
  --hidden-dim 512 \
  --num-layers 6 \
  --heads 8 \
  --rbf-kernels 96 \
  --cutoff 6.0 \
  --max-num-neighbors 32 \
  --gradient-checkpointing
