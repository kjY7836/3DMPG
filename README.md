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

EMolGNet builds a radius graph from atomic coordinates and updates atom
features, pair representations and coordinates at each layer.

1. **Masked recovery** reconstructs masked atom types, clean coordinates and
   pairwise distances.
2. **Fragment scoring** predicts whether two fragments came from the same molecule.
3. **Pose refinement** uses predicted keypoints and a differentiable Kabsch
   transform to restore a displaced fragment's pose.

The default [pretraining schedule](pretrain.sh) introduces these objectives
one at a time in the order shown. In the fourth stage, the encoder continues
training on all three objectives with a lower weight on pose refinement.

## Installation

The reference environment uses Linux, Python 3.10, PyTorch 2.8.0 and CUDA 12.8.
The pinned PyTorch Geometric extensions require matching PyTorch and CUDA versions.

```bash
conda create -n 3dmpg python=3.10 -y
conda activate 3dmpg
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Install AutoDock Vina and MGLTools separately for affinity decoy generation.
Docking evaluation requires GNINA, Open Babel (`obabel`, `obrms`) and Reduce.

## Datasets

Download the data separately. This repository excludes datasets, split files
and checkpoints. Follow the dataset licenses for both source and derived data.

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
in [pretrain.sh](pretrain.sh). Each LMDB record needs an `atoms` sequence and
a `coordinates` list with one N × 3 array per conformer, where N is the atom count.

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
then train and evaluate the Ames classifier. Keep the supplied test set fixed
and select validation scaffolds from the training set.

```bash
bash admet/train.sh
bash admet/evaluate.sh
```

For other properties, select a [task preset](admet/presets.py) with a command
such as `python admet/train.py --task cyp_2c9`.

### Conformer generation

Place the GEOM splits under `conformer/data/conformation_generation/`
in the `qm9/` and `drugs/` subdirectories. Each evaluation uses the checkpoint
with the lowest validation loss.

**Archived checkpoints.** The QM9 run used a learning rate of `3e-5` and
the Drugs run disabled dropout. To reproduce those runs, adjust the
corresponding settings in the fine-tuning scripts below.

```bash
bash conformer/finetune_qm9.sh
bash conformer/evaluate_qm9.sh
bash conformer/finetune_drugs.sh
bash conformer/evaluate_drugs.sh
```

### Binding affinity

Place PDBbind in `docking/data/r2020/` and CASF-2016 in
`docking/data/CASF-2016/`. Exclude CASF complexes from training and validation
by PDB code. Generate decoys using the same split as training. After model
selection, check the checkpoint path in [evaluate_casf.sh](affinity/evaluate_casf.sh).

```bash
bash affinity/prepare_decoys.sh
bash affinity/train.sh
bash affinity/evaluate_casf.sh
```

### Docking

Use PDBbind under `docking/data/r2020/` and place the EquiBind time split
files in `docking/data_splits/`. After training, copy the selected checkpoint
to `docking/checkpoints/rt_initializer_best.pt` and place the GNINA executable
at `docking/evaluation/gnina`, or update [evaluate.sh](docking/evaluation/evaluate.sh).

```bash
bash docking/train.sh
bash docking/evaluation/evaluate.sh
```

These research predictions require independent validation before use.

## Citation

If you use 3DMPG in a publication, please cite the accompanying paper
and the datasets and baseline methods used in your experiments.
