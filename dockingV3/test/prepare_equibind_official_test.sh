#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

if [[ ! -d "../../docking/data/r2020" ]]; then
  echo "missing PDBBind source root: ../../docking/data/r2020" >&2
  exit 1
fi
# Symlinks are created several directories below the current working directory.
# Canonicalize the source root so links remain valid in the target tree.
SOURCE_ROOT="$(realpath -e -- "../../docking/data/r2020")"

run_reduce_to_file() {
  local mode="$1"
  local input="$2"
  local output="$3"
  local log_file="$4"
  local status

  set +e
  reduce "${mode}" "${input}" > "${output}" 2>> "${log_file}"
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

for path in "compare/inference.py" "../data_splits/timesplit_test.txt"; do
  if [[ ! -e "${path}" ]]; then
    echo "missing required path: ${path}" >&2
    exit 1
  fi
done
for command_name in obabel reduce; do
  if ! command -v "${command_name}" >/dev/null 2>&1; then
    echo "missing required command: ${command_name}" >&2
    exit 1
  fi
done

declare -A COMPLEX_DIRS=()
while IFS= read -r source_dir; do
  COMPLEX_DIRS["$(basename "${source_dir}")"]="${source_dir}"
done < <(find "${SOURCE_ROOT}" -mindepth 2 -maxdepth 2 -type d -print)

mkdir -p "compare/data/PDBBind"
prepared=0
while IFS= read -r complex_id; do
  [[ -z "${complex_id}" ]] && continue
  source_dir=""
  if [[ -v "COMPLEX_DIRS[${complex_id}]" ]]; then
    source_dir="${COMPLEX_DIRS[${complex_id}]}"
  fi
  if [[ -z "${source_dir}" ]]; then
    echo "missing PDBBind complex directory: ${complex_id}" >&2
    exit 1
  fi

  target_dir="compare/data/PDBBind/${complex_id}"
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
  protein_link="${target_dir}/${complex_id}_protein.pdb"
  ln -sfn "${raw_protein}" "${protein_link}"
  if [[ ! -e "${protein_link}" ]]; then
    echo "failed to create a valid protein symlink: ${protein_link} -> ${raw_protein}" >&2
    exit 1
  fi

  ligand_found=0
  for suffix in sdf mol2; do
    ligand="${source_dir}/${complex_id}_ligand.${suffix}"
    if [[ -f "${ligand}" ]]; then
      ligand_link="${target_dir}/${complex_id}_ligand.${suffix}"
      ln -sfn "${ligand}" "${ligand_link}"
      if [[ ! -e "${ligand_link}" ]]; then
        echo "failed to create a valid ligand symlink: ${ligand_link} -> ${ligand}" >&2
        exit 1
      fi
      ligand_found=1
    fi
  done
  if [[ "${ligand_found}" -ne 1 ]]; then
    echo "missing ligand SDF/MOL2 for ${complex_id}" >&2
    exit 1
  fi

  if [[ ! -s "${processed_protein}" ]]; then
    obabel "${raw_protein}" -O "${obabel_protein}"
    : > "${reduce_log}"
    run_reduce_to_file -Trim "${obabel_protein}" "${reduce_tmp}" "${reduce_log}"
    run_reduce_to_file -HIS "${reduce_tmp}" "${processed_protein}" "${reduce_log}"
  fi
  rm -f -- "${reduce_tmp}"
  prepared=$((prepared + 1))
done < "../data_splits/timesplit_test.txt"

echo "prepared ${prepared} EquiBind test complexes under compare/data/PDBBind"
