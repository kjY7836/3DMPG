#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

python test.py \
  --task ames \
  --checkpoint outputs/ames/best.pt \
  --data-3d-root 3Ddata \
  --split test \
  --conformer-mode mean \
  --batch-size 64 \
  --num-workers 4 \
  --device cuda:0 \
  --output outputs/ames/test_predictions_standalone.csv
