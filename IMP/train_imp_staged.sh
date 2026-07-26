#!/usr/bin/env bash
set -euo pipefail

IMP_DEFAULT_DATA_ROOT="processed/drug_drug"
IMP_DATA_ROOT="${IMP_DATA_ROOT:-${IMP_DEFAULT_DATA_ROOT}}"
IMP_OUTPUT_DIR="${IMP_OUTPUT_DIR:-checkpoints/drug_drug_staged_v1_batch64_e120}"
IMP_INIT_WEIGHTS="${IMP_INIT_WEIGHTS:-../epoch_3_encoder.pt}"
IMP_DEVICE="${IMP_DEVICE:-cuda:0}"
IMP_BATCH_SIZE="${IMP_BATCH_SIZE:-2}"
IMP_EFFECTIVE_BATCH_SIZE="${IMP_EFFECTIVE_BATCH_SIZE:-64}"

if [[ ! -d "${IMP_DATA_ROOT}/individual" || ! -d "${IMP_DATA_ROOT}/pairs" ]]; then
  if [[ "${IMP_DATA_ROOT}" == "${IMP_DEFAULT_DATA_ROOT}" ]]; then
    IMP_SOURCE_ARCHIVE="data/3_drug-drug pairs.zip"
    if [[ ! -f "${IMP_SOURCE_ARCHIVE}" ]]; then
      echo "Missing source archive: ${IMP_SOURCE_ARCHIVE}" >&2
      exit 1
    fi
    echo "Prepared IMP data not found; extracting category 3 into ${IMP_DATA_ROOT} ..."
    PYTHONPATH=.. python -m IMP.prepare_data \
      --archive "${IMP_SOURCE_ARCHIVE}" \
      --category 3 \
      --output "${IMP_DATA_ROOT}"
  else
    echo "Custom IMP_DATA_ROOT is not prepared: ${IMP_DATA_ROOT}" >&2
    echo "Expected subdirectories: individual/ and pairs/" >&2
    exit 1
  fi
fi

PYTHONPATH=.. python -m IMP.train_staged \
  --data-root "${IMP_DATA_ROOT}" \
  --output-dir "${IMP_OUTPUT_DIR}" \
  --init-weights "${IMP_INIT_WEIGHTS}" \
  --device "${IMP_DEVICE}" \
  --batch-size "${IMP_BATCH_SIZE}" \
  --effective-batch-size "${IMP_EFFECTIVE_BATCH_SIZE}" \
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
