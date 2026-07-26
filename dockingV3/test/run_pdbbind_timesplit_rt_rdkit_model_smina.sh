#!/usr/bin/env bash
set -euo pipefail

PREPARE_EQUIBIND_RECEPTORS="${PREPARE_EQUIBIND_RECEPTORS:-1}"
PROCESSED_PDBBIND_ROOT="${PROCESSED_PDBBIND_ROOT:-compare/data/PDBBind}"

if [[ "${PREPARE_EQUIBIND_RECEPTORS}" == "1" ]]; then
  bash prepare_equibind_official_test.sh
fi

CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" python \
  test_rt_initializer.py \
  --data_root "${PROCESSED_PDBBIND_ROOT}" \
  --pdbbind_timesplit_file ../data_splits/timesplit_test.txt \
  --checkpoint ../checkpoints/rt_initializer_best.pt \
  --max_samples "${MAX_SAMPLES:-0}" \
  --rdkit_mode equibind \
  --rdkit_opt_steps 200 \
  --num_conformers 1 \
  --conformer_cache_dir ../checkpoints/pdbbind_timesplit_rdkit_conformers \
  --model_receptor_kind protein \
  --model_protein_receptor_variant raw \
  --smina_protein_receptor_variant processed \
  --model_chain_selection equibind \
  --model_chain_radius 10 \
  --device cuda:0 \
  --smina_only \
  --run_model_smina \
  --smina_bin gnina \
  --smina_protocol diffdock \
  --smina_rmsd_method obrms \
  --obrms_bin /usr/bin/obrms \
  --diffdock_data_root "${PROCESSED_PDBBIND_ROOT}" \
  --smina_receptor_kind equibind \
  --smina_model_box predicted \
  --smina_model_box_padding 5 \
  --smina_work_dir pdbbind_timesplit_rt_rdkit_model_smina_work \
  --smina_jobs "${SMINA_JOBS:-16}" \
  --smina_cpu "${SMINA_CPU:-4}" \
  --smina_exhaustiveness 8 \
  --smina_num_modes 10 \
  --smina_timeout "${SMINA_TIMEOUT:-900}" \
  --smina_seed -1 \
  --output_csv pdbbind_timesplit_rt_rdkit_model_smina_predictions.csv \
  --summary_json pdbbind_timesplit_rt_rdkit_model_smina_summary.json
