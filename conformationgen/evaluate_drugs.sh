#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mkdir -p infer/drugs

python conf_gen_cal_metrics.py \
  --mode gen_data \
  --reference-file data/conformation_generation/drugs/test_data_200.pkl \
  --output-dir data/conformation_generation/drugs \
  --nthreads 16

python infer_conf_gen_model.py \
  --device cuda:0 \
  --test-lmdb data/conformation_generation/drugs/test.lmdb \
  --ckpt runs/geom_drugs/best.pt \
  --output-pkl infer/drugs/predictions.pkl \
  --batch-size 128 \
  --num-workers 4

python conf_gen_cal_metrics.py \
  --mode cal_metrics \
  --predict-file infer/drugs/predictions.pkl \
  --reference-file data/conformation_generation/drugs/test_data_200.pkl \
  --threshold 1.25 \
  --nthreads 16
