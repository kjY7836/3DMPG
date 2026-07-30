#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -d "processed/drug_drug/individual" || ! -d "processed/drug_drug/pairs" ]]; then
  if [[ ! -f "data/3_drug-drug pairs.zip" ]]; then
    echo "Missing source archive: data/3_drug-drug pairs.zip" >&2
    exit 1
  fi
  echo "Prepared IMP data not found; extracting category 3 into processed/drug_drug ..."
  PYTHONPATH=.. python -m IMP.prepare_data \
    --archive "data/3_drug-drug pairs.zip" \
    --category 3 \
    --output processed/drug_drug
fi

PYTHONPATH=.. python -m IMP.train_staged \
  --data-root processed/drug_drug \
  --output-dir checkpoints/drug_drug_staged_v1_batch64_e120 \
  --init-weights ../epoch_3_encoder.pt \
  --device cuda:0 \
  --batch-size 2 \
  --effective-batch-size 64 \
  --num-workers 4 \
  --num-candidates 4 \
  --max-candidates 10 \
  --keypoint-slots 8 \
  --dropout 0.10 \
  --warmup-ratio 0.08 \
  --weight-decay 1e-5 \
  --grad-clip 2.0 \
  --stage1-epochs 16 \
  --stage2-epochs 24 \
  --stage3-epochs 32 \
  --stage4-epochs 48 \
  --stage1-lr 1e-4 \
  --stage2-head-lr 5e-5 \
  --stage2-encoder-lr 1e-5 \
  --stage3-head-lr 3e-5 \
  --stage3-encoder-lr 1e-5 \
  --stage4-head-lr 1.5e-5 \
  --stage4-encoder-lr 5e-6 \
  --stage3-decoy-ratio 0.50 \
  --stage4-decoy-ratio 0.25
