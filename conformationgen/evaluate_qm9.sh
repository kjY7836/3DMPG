#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mkdir -p infer/qm9

python conf_gen_cal_metrics.py \
  --mode gen_data \
  --reference-file data/conformation_generation/qm9/test_data_200.pkl \
  --output-dir data/conformation_generation/qm9 \
  --nthreads 16

python infer_conf_gen_model.py \
  --device cuda:0 \
  --test-lmdb data/conformation_generation/qm9/test.lmdb \
  --ckpt runs/geom_qm9/best.pt \
  --output-pkl infer/qm9/predictions.pkl \
  --batch-size 128 \
  --num-workers 4

python conf_gen_cal_metrics.py \
  --mode cal_metrics \
  --predict-file infer/qm9/predictions.pkl \
  --reference-file data/conformation_generation/qm9/test_data_200.pkl \
  --threshold 0.50 \
  --nthreads 16
