#!/usr/bin/env bash
set -euo pipefail

EQUIBIND_DEVICE="${EQUIBIND_DEVICE:-0}"
EQUIBIND_BATCH_SIZE="${EQUIBIND_BATCH_SIZE:-8}"

if [[ ! -f "compare/runs/flexible_self_docking/best_checkpoint.pt" ]]; then
  echo "missing official EquiBind checkpoint" >&2
  exit 1
fi
if [[ ! -d "pdbbind_timesplit_rt_rdkit_all3_work/equibind_receptors" ]]; then
  echo "missing DockingV3-generated EquiBind receptors" >&2
  exit 1
fi

cd compare
DGLBACKEND=pytorch CUDA_VISIBLE_DEVICES="${EQUIBIND_DEVICE}" exec python \
  inference.py \
  --config=configs_clean/inference_dockingv3_timesplit.yml \
  --device cuda \
  --batch_size "${EQUIBIND_BATCH_SIZE}"
