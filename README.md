# 3DMPG

3DMPG learns molecular representations from atom types and 3D coordinates.
It pretrains a shared E(3)-equivariant **EMolGNet** encoder on isolated
molecules. Only the affinity and docking tasks use protein–ligand supervision.

| Task | Output | Training entry point |
|---|---|---|
| [Pretraining](#pretraining) | Shared encoder weights | [pretrain.sh](pretrain.sh) |
| [ADMET](#admet) | Molecular property predictions | [train.py](admet/train.py) |
| [Conformer generation](#conformer-generation) | 3D molecular conformers | [train.py](conformer/train.py) |
| [Binding affinity](#binding-affinity) | Predicted pK | [train.py](affinity/train.py) |
| [Docking](#docking) | Initial ligand rotation and translation | [train.py](docking/train.py) |

## Framework

EMolGNet builds a radius graph from the atomic coordinates. Each layer updates
atom features, pair representations and coordinates. Three objectives train
the same encoder.

1. **Masked recovery** reconstructs masked atom types, clean coordinates and
   pairwise distances from a perturbed molecule.
2. **Fragment scoring** predicts whether two fragments came from the
   same molecule.
3. **Pose refinement** restores a displaced fragment using predicted keypoints
   and a differentiable Kabsch transform.

```mermaid
flowchart LR
    D["Molecular LMDB<br/>atoms + conformers"] --> G["Dynamic radius graph"]
    G --> E["Shared E(3)-equivariant<br/>EMolGNet encoder"]
    E --> M["Mask recovery"]
    E --> S["Fragment scoring"]
    E --> R["Pose refinement"]
    E --> C["Transferable encoder checkpoint"]
    C --> A["ADMET"]
    C --> F["Conformer generation"]
    C --> B["Binding affinity"]
    C --> K["Docking"]
```

## Installation

The reference environment uses Linux, Python 3.10, PyTorch 2.8.0 and CUDA 12.8.
The pinned PyTorch Geometric extensions require matching PyTorch and CUDA versions.

```bash
conda create -n 3dmpg python=3.10 -y
conda activate 3dmpg
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For Vina decoy generation and docking evaluation, see the
[external tools and environment checks](REPRODUCING.md#environment-checks).

## Datasets

Download the data separately. This repository excludes datasets, split files
and checkpoints. See [data preparation](REPRODUCING.md#data-preparation)
for input formats and preprocessing scripts.

| Workflow | Dataset and role | Source |
|---|---|---|
| Unified pretraining | RDKit conformers for approximately 19 million Uni-Mol molecules | [Uni-Mol data release](https://github.com/deepmodeling/Uni-Mol/blob/main/unimol/README.md#uni-mols-3d-conformation-data) |
| ADMET | PharmaBench with eleven classification/regression tasks using its supplied scaffold split labels | [PharmaBench dataset](https://doi.org/10.6084/m9.figshare.25559469.v1) |
| Conformer generation | GEOM-QM9 and GEOM-Drugs conformer ensembles | [GEOM dataset](https://doi.org/10.7910/DVN/JNGTDF) |
| Binding affinity and RT Docking | PDBbind general set v2020 | [PDBbind website](https://www.pdbbind-plus.org.cn/) |
| Binding-affinity evaluation | CASF-2016 core set | [CASF-2016 website](https://www.pdbbind-plus.org.cn/) |
| RT Docking split | Time split and no-ligand-overlap training subset introduced by EquiBind | [EquiBind split source](https://github.com/HannesStark/EquiBind/tree/main/data) |

## Pretraining

Run all commands from the repository root. Place `train.lmdb` and `valid.lmdb`
in `../pretraining_dataset/ligands/` or set `--train_lmdb` and `--valid_lmdb`
in [pretrain.sh](pretrain.sh). Each [LMDB record](REPRODUCING.md#pretraining)
must contain atom types and conformer coordinates.

```bash
bash pretrain.sh
```

The launcher uses GPUs 0 and 1 and enables Weights & Biases logging.
Remove `--use_wandb` to disable it. Training saves full checkpoints and
encoder weights in `checkpoints512/`.

## Downstream tasks

The ADMET, conformer and affinity launchers read `epoch_3_encoder.pt` from
the repository root. Copy it from `checkpoints512/` after epoch 3 or update
the launcher paths. Docking expects `unified_encoder_init.pt` in the root.

### ADMET

Generate PharmaBench conformers with [smiles_to_3d.py](admet/smiles_to_3d.py),
then train and evaluate the Ames classifier.

```bash
bash admet/train.sh
bash admet/evaluate.sh
```

For other properties, select a [task preset](admet/presets.py) with a command
such as `python admet/train.py --task cyp_2c9`.

### Conformer generation

Place the GEOM splits under `conformer/data/conformation_generation/`
in the `qm9/` and `drugs/` subdirectories. Each evaluation uses the checkpoint
with the lowest validation loss. See [GEOM settings](REPRODUCING.md#conformer-generation)
for differences between the launchers and archived checkpoints.

```bash
bash conformer/finetune_qm9.sh
bash conformer/evaluate_qm9.sh
bash conformer/finetune_drugs.sh
bash conformer/evaluate_drugs.sh
```

### Binding affinity

Generate Vina decoys for the [PDBbind training and validation splits](REPRODUCING.md#affinity-prediction).
Reserve CASF-2016 for evaluation after model selection.

```bash
bash affinity/prepare_decoys.sh
bash affinity/train.sh
bash affinity/evaluate_casf.sh
```

### Docking

Train the rigid-transform initializer on the EquiBind time split.
Before evaluation, [configure the checkpoint and GNINA paths](REPRODUCING.md#docking).

```bash
bash docking/train.sh
bash docking/evaluation/evaluate.sh
```

These research predictions require independent validation before use.

## Citation

If you use 3DMPG in a publication, please cite the accompanying paper
and the datasets and baseline methods used in your experiments.
