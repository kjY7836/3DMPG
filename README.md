# 3DMPG

3DMPG learns molecular representations from atom types and 3D coordinates.

| Task                                          | Objective                                                                   | Training entry point           |
| --------------------------------------------- | --------------------------------------------------------------------------- | ------------------------------ |
| [Pretraining](#pretraining)                   | Learn a shared encoder for 3D molecular structures                          | [pretrain.sh](pretrain.sh)     |
| [ADMET](#admet)                               | Predict ADMET properties by classification or regression                    | [train.py](admet/train.py)     |
| [Conformer generation](#conformer-generation) | Generate 3D molecular conformers                                            | [train.py](conformer/train.py) |
| [Binding affinity](#binding-affinity)         | Predict protein–ligand binding affinity                                     | [train.py](affinity/train.py)  |
| [Docking](#docking)                           | Predict the initial ligand rotation and translation relative to the protein | [train.py](docking/train.py)   |

## Framework

The E(3)-equivariant encoder builds a radius graph from atomic coordinates and updates atom
features, pair representations and coordinates at each layer.

1. **Masked recovery** reconstructs masked atom types, clean coordinates and
   pairwise distances.
2. **Fragment scoring** predicts whether two fragments came from the same molecule.
3. **Pose refinement** uses predicted keypoints and a differentiable Kabsch
   transform to restore a displaced fragment's pose.


## Installation

The reference environment uses Linux, Python 3.10, PyTorch 2.8.0 and CUDA 12.8.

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

| Workflow                     | Dataset and role                                                                                 | Source                                                                                                                   |
| ---------------------------- | ------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------ |
| Pretraining                  | RDKit conformers for approximately 19 million Uni-Mol molecules                                  | [Uni-Mol data release](https://github.com/deepmodeling/Uni-Mol/blob/main/unimol/README.md#uni-mols-3d-conformation-data) |
| ADMET                        | PharmaBench with eleven classification/regression tasks using its supplied scaffold split labels | [PharmaBench dataset](https://doi.org/10.6084/m9.figshare.25559469.v1)                                                   |
| Conformer generation         | GEOM-QM9 and GEOM-Drugs conformer ensembles                                                      | [GEOM dataset](https://doi.org/10.7910/DVN/JNGTDF)                                                                       |
| Binding affinity and docking | PDBbind general set v2020                                                                        | [PDBbind website](https://www.pdbbind-plus.org.cn/)                                                                      |
| Binding-affinity evaluation  | CASF-2016 core set                                                                               | [CASF-2016 website](https://www.pdbbind-plus.org.cn/)                                                                    |
| Docking split                | Time split and no-ligand-overlap training and validation splits introduced by EquiBind           | [EquiBind split source](https://github.com/HannesStark/EquiBind/tree/main/data)                                          |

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

Place the PharmaBench CSV files in `admet/data/`. The Ames example uses the
supplied test split and selects validation scaffolds from the training split.

```bash
python admet/smiles_to_3d.py
bash admet/train.sh
bash admet/evaluate.sh
```

For other properties, select a [task preset](admet/presets.py) with a command
such as `python admet/train.py --task cyp_2c9`.

### Conformer generation

Place `train.lmdb`, `valid.lmdb` and `test_data_200.pkl` in each dataset directory
under `conformer/data/conformation_generation/` (`qm9/` and `drugs/`).
The evaluation scripts build `test.lmdb` from the reference file and use the
checkpoint with the lowest validation loss.

To match the archived runs, set `--lr 3e-5` in `finetune_qm9.sh` and
`--dropout 0` in `finetune_drugs.sh`.

```bash
bash conformer/finetune_qm9.sh
bash conformer/evaluate_qm9.sh
bash conformer/finetune_drugs.sh
bash conformer/evaluate_drugs.sh
```

### Binding affinity

The default training targets are pKi, pKd and pIC₅₀, computed as −log₁₀ of
the reported concentration in molar units.

Place PDBbind in `docking/data/r2020/` and CASF-2016 in `docking/data/CASF-2016/`.
Use the same split for decoy generation and training, excluding CASF complexes
by PDB code from both training and validation.

```bash
bash affinity/prepare_decoys.sh
bash affinity/train.sh
bash affinity/evaluate_casf.sh
```

### Docking

Place PDBbind in `docking/data/r2020/` and the EquiBind split files in
`docking/data_splits/`. The model predicts a rotation and translation to
initialize the ligand pose. Evaluation uses GNINA at `docking/evaluation/gnina`.

Before evaluation, set `--checkpoint` in [evaluate.sh](docking/evaluation/evaluate.sh)
to `../checkpoints/pdbbind_timesplit_rt_protein_chains/rt_initializer_best.pt`
to use the best checkpoint saved by [train.sh](docking/train.sh).

```bash
bash docking/train.sh
bash docking/evaluation/evaluate.sh
```

These research predictions require independent validation before use.

## Citation

If you use 3DMPG in a publication, please cite the accompanying paper
and the datasets and baseline methods used in your experiments.
