#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -f "compare/runs/flexible_self_docking/best_checkpoint.pt" ]]; then
  echo "missing official EquiBind checkpoint" >&2
  exit 1
fi
if [[ ! -d "pdbbind_timesplit_rt_rdkit_all3_work/equibind_receptors" ]]; then
  echo "missing DockingV3-generated EquiBind receptors" >&2
  exit 1
fi

cd compare
DGLBACKEND=pytorch CUDA_VISIBLE_DEVICES=0 exec python \
  inference.py \
  --config=configs_clean/inference_dockingv3_timesplit.yml \
  --device cuda \
  --batch_size 8
