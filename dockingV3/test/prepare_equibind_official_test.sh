#!/usr/bin/env bash
set -euo pipefail

SOURCE_ROOT="${PDBBIND_ROOT:-../../docking/data/r2020}"
TARGET_ROOT="compare/data/PDBBind"
SPLIT_FILE="${EQUIBIND_SPLIT_FILE:-../data_splits/timesplit_test.txt}"
OBABEL_BIN="${OBABEL_BIN:-/usr/bin/obabel}"
REDUCE_BIN="${REDUCE_BIN:-/home/lipengyong/ADFRsuite-1.0/bin/reduce}"
FORCE_PREP="${FORCE_PREP:-0}"

run_reduce_to_file() {
  local mode="$1"
  local input="$2"
  local output="$3"
  local log_file="$4"
  local status

  set +e
  "${REDUCE_BIN}" "${mode}" "${input}" > "${output}" 2>> "${log_file}"
  status=$?
  set -e
  if [[ "${status}" -eq 0 ]]; then
    return 0
  fi
  if [[ -s "${output}" ]] && tail -n 50 "${output}" | grep -q '^END'; then
    echo "warning: Reduce ${mode} returned ${status} after writing a complete PDB: ${output}" >&2
    return 0
  fi
  echo "Reduce ${mode} failed with status ${status}: ${input}; see ${log_file}" >&2
  return "${status}"
}

for path in "compare/inference.py" "${SPLIT_FILE}" "${OBABEL_BIN}" "${REDUCE_BIN}"; do
  if [[ ! -e "${path}" ]]; then
    echo "missing required path: ${path}" >&2
    exit 1
  fi
done

declare -A COMPLEX_DIRS=()
while IFS= read -r source_dir; do
  COMPLEX_DIRS["$(basename "${source_dir}")"]="${source_dir}"
done < <(find "${SOURCE_ROOT}" -mindepth 2 -maxdepth 2 -type d -print)

mkdir -p "${TARGET_ROOT}"
prepared=0
while IFS= read -r complex_id; do
  [[ -z "${complex_id}" ]] && continue
  source_dir="${COMPLEX_DIRS[${complex_id}]:-}"
  if [[ -z "${source_dir}" ]]; then
    echo "missing PDBBind complex directory: ${complex_id}" >&2
    exit 1
  fi

  target_dir="${TARGET_ROOT}/${complex_id}"
  raw_protein="${source_dir}/${complex_id}_protein.pdb"
  processed_protein="${target_dir}/${complex_id}_protein_processed.pdb"
  obabel_protein="${target_dir}/${complex_id}_protein_obabel.pdb"
  reduce_tmp="${target_dir}/${complex_id}_protein_reduce_tmp.pdb"
  reduce_log="${target_dir}/${complex_id}_reduce.log"
  mkdir -p "${target_dir}"

  if [[ ! -f "${raw_protein}" ]]; then
    echo "missing protein PDB: ${raw_protein}" >&2
    exit 1
  fi
  ln -sfn "${raw_protein}" "${target_dir}/${complex_id}_protein.pdb"

  ligand_found=0
  for suffix in sdf mol2; do
    ligand="${source_dir}/${complex_id}_ligand.${suffix}"
    if [[ -f "${ligand}" ]]; then
      ln -sfn "${ligand}" "${target_dir}/${complex_id}_ligand.${suffix}"
      ligand_found=1
    fi
  done
  if [[ "${ligand_found}" -ne 1 ]]; then
    echo "missing ligand SDF/MOL2 for ${complex_id}" >&2
    exit 1
  fi

  if [[ "${FORCE_PREP}" == "1" || ! -s "${processed_protein}" ]]; then
    "${OBABEL_BIN}" "${raw_protein}" -O "${obabel_protein}"
    : > "${reduce_log}"
    run_reduce_to_file -Trim "${obabel_protein}" "${reduce_tmp}" "${reduce_log}"
    run_reduce_to_file -HIS "${reduce_tmp}" "${processed_protein}" "${reduce_log}"
  fi
  rm -f -- "${reduce_tmp}"
  prepared=$((prepared + 1))
done < "${SPLIT_FILE}"

echo "prepared ${prepared} EquiBind test complexes under ${TARGET_ROOT}"
