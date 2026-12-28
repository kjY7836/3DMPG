#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

# Default to 128 SMINA CPU threads in total: 16 concurrent jobs x 8 threads/job.
# A zero SMINA timeout is interpreted by test_rt_initializer.py as no timeout.

python prepare_equibind_official_test.py \
  --source ../data/r2020 \
  --split ../data_splits/timesplit_test.txt \
  --output compare/data/PDBBind

CUDA_VISIBLE_DEVICES=0 python test_rt_initializer.py \
  --data_root compare/data/PDBBind \
  --pdbbind_timesplit_file ../data_splits/timesplit_test.txt \
  --checkpoint ../checkpoints/rt_initializer_best.pt \
  --max_samples 0 \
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
  --run_smina \
  --run_model_smina \
  --smina_bin ./gnina \
  --smina_protocol diffdock \
  --smina_rmsd_method obrms \
  --obrms_bin obrms \
  --diffdock_data_root compare/data/PDBBind \
  --smina_receptor_kind equibind \
  --smina_model_box predicted \
  --smina_model_box_padding 5 \
  --smina_work_dir pdbbind_timesplit_rt_rdkit_all3_work \
  --smina_jobs 16 \
  --smina_cpu 8 \
  --smina_exhaustiveness 8 \
  --smina_num_modes 10 \
  --smina_timeout 0 \
  --smina_seed -1 \
  --output_csv pdbbind_timesplit_rt_rdkit_all3_predictions.csv \
  --summary_json pdbbind_timesplit_rt_rdkit_all3_summary.json
