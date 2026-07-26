#!/usr/bin/env bash
set -euo pipefail

PRETRAINED="${PRETRAINED:-../epoch_3_encoder.pt}"
# Keep the diagnosed legacy runs intact.  Set OUTPUTS_DIR explicitly to use
# another location or add --overwrite-output via EXTRA_ARGS deliberately.
OUTPUTS_DIR="${OUTPUTS_DIR:-outputs_stable}"
CUDA_DEVICE="${CUDA_DEVICE:-cuda}"
DROPOUT="${DROPOUT:-0.1}"
ENCODER_LR="${ENCODER_LR:-2e-5}"
WEIGHT_DECAY="${WEIGHT_DECAY:-1e-5}"
GRAD_CLIP="${GRAD_CLIP:-5.0}"
NUM_WORKERS="${NUM_WORKERS:-4}"
EXTRA_ARGS="${EXTRA_ARGS:-}"

TARGETS=(alpha gap homo lumo mu Cv G H r2 U U0 zpve)

for target in "${TARGETS[@]}"; do
  echo "========== QM9 target: ${target} =========="
  # EXTRA_ARGS is intentionally shell-expanded so a caller can add flags such
  # as --amp or --gradient-checkpointing without modifying this file.
  # shellcheck disable=SC2086
  python train_qm9.py \
    --target "${target}" \
    --pretrained "${PRETRAINED}" \
    --output-dir "${OUTPUTS_DIR}/${target}" \
    --device "${CUDA_DEVICE}" \
    --epochs 200 \
    --batch-size 96 \
    --encoder-lr "${ENCODER_LR}" \
    --weight-decay "${WEIGHT_DECAY}" \
    --grad-clip "${GRAD_CLIP}" \
    --early-stopping-patience 35 \
    --warmup-ratio 0.05 \
    --decay cosine \
    --dropout "${DROPOUT}" \
    --no-update-coords \
    --num-workers "${NUM_WORKERS}" \
    ${EXTRA_ARGS}
done

python summarize_results.py \
  --outputs-dir "${OUTPUTS_DIR}"
