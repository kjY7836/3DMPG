#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

mkdir -p infer/drugs logs

python conf_gen_cal_metrics.py \
  --mode gen_data \
  --reference-file data/conformation_generation/drugs/test_data_200.pkl \
  --output-dir data/conformation_generation/drugs \
  --nthreads 16

python infer_conf_gen_model.py \
  --device cuda:1 \
  --test-lmdb data/conformation_generation/drugs/test.lmdb \
  --ckpt drugs_pos_recycle_rcut6_dropout0_lr3e-5/best.pt \
  --output-pkl infer/drugs/drugs_pos_recycle_rcut6_dropout0_lr3e-5.out.pkl \
  --batch-size 128 \
  --num-workers 4

python conf_gen_cal_metrics.py \
  --mode cal_metrics \
  --predict-file infer/drugs/drugs_pos_recycle_rcut6_dropout0_lr3e-5.out.pkl \
  --reference-file data/conformation_generation/drugs/test_data_200.pkl \
  --threshold 1.25 \
  --nthreads 16
