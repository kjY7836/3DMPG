# Reproducing 3DMPG experiments

Use the [README](README.md) for installation, dataset links and launch commands.
Run commands from the repository root. Each Bash launcher changes to its own
directory, so paths inside a launcher are relative to that directory.

Record the dataset release, download date, checksum, split identifiers,
encoder checkpoint and Git commit for each experiment. Follow the source
licenses for datasets and derived artifacts.

## Environment checks

```bash
python -c "import torch, torch_geometric, torch_scatter; print(torch.__version__, torch.version.cuda, torch_geometric.__version__)"
python pretrain.py --help
python admet/train.py --help
python conformer/train.py --help
python affinity/train.py --help
python docking/train.py --help
```

The Python requirements do not install external docking programs. Depending on
the selected workflow, install the following separately and expose their
commands on `PATH`.

| Program | Used for |
|---|---|
| AutoDock Vina | Offline pose-decoy generation |
| MGLTools | PDBQT preparation |
| GNINA or smina | Docking baselines and model-initialized local search |
| Open Babel (`obabel`, `obrms`) | Structure conversion and optional RMSD evaluation |
| Reduce | Optional receptor protonation/preparation |

These external tools are not required for unified pretraining, ADMET, or
native-only affinity data loading.

## Data preparation

| Input | Reproduction entry point |
|---|---|
| PharmaBench 3D conformers | `python admet/smiles_to_3d.py --help` |
| Leakage-controlled affinity identifiers | `python affinity/export_pose_split_codes.py --help` |
| Split-matched Vina pose decoys | `bash affinity/prepare_decoys.sh` |
| Optional native-complex cache | `python affinity/prepare_native_cache.py --help` |

The affinity preparation scripts dock only the fixed PDBbind
training/validation identifiers and exclude CASF codes. RT Docking reads the
licensed PDBbind structures directly and uses the public EquiBind split
identifiers. Dataset licenses also govern locally derived artifacts.

## Pretraining

Each LMDB record must contain at least the following fields.

```python
{
    "atoms": ["C", "N", "O"],
    "coordinates": [array_like_num_atoms_by_3, ...],
}
```

Integer atom types are also accepted. Training selects a conformer, verifies
the coordinate shape, centers the molecule, and constructs the radius graph at
runtime. `pretrain.py --help` documents the training and validation LMDB
arguments and the small-run controls.

The downstream launchers expect 512 hidden dimensions, six layers, eight
attention heads and 96 radial basis functions. For the epoch 3 transfer
experiments, copy `checkpoints512/epoch_3_encoder.pt` to the repository root
or update the encoder path in each launcher.

## ADMET

The ADMET loader consumes conformer records with molecule identifiers, unified
SMILES, labels, scaffold identifiers, supplied train/test membership, and
conformer references. The supplied test partition is kept fixed. Validation
scaffolds are held out from the training partition.

Generate conformers with `admet/smiles_to_3d.py`. It adds explicit hydrogens
and the SDF loader retains them. Each training invocation fits one property.
Ames uses logit averaging, EMA and a ranking loss. PPB freezes the first two
encoder blocks and uses a sigmoid head. The reported best epochs are outcomes
of validation selection, not fixed stopping points.

Command-line options override the defaults in [presets.py](admet/presets.py).
The Ames evaluation script reads `admet/outputs/ames/best.pt`. Use
`python admet/test.py --help` to evaluate a different checkpoint.

Report ROC-AUC, PR-AUC, F1 and accuracy for classification. For regression,
report RMSE, MAE, R², Pearson correlation and Spearman correlation.

## Conformer generation

| Dataset | Initial learning rate | Decay | Dropout | RMSD threshold | Archived checkpoint difference |
|---|---|---|---|---|---|
| QM9 | `2e-5` | Linear | 0.25 | 0.50 Å | Learning rate of `3e-5` |
| Drugs | `3e-5` | Cosine | 0.25 | 1.25 Å | Dropout of 0.0 |

The evaluation scripts load `conformer/runs/geom_qm9/best.pt` and
`conformer/runs/geom_drugs/best.pt`, respectively.

## Affinity prediction

Affinity and docking use PDBbind-style complex directories. CASF-2016 is an
external evaluation set and is excluded from affinity train/validation splits
by PDB code. Pose-decoy LMDBs must be generated from the exact affinity split.
The affinity loader audits train/validation overlap and CASF contamination
before training.

The launchers expect PDBbind under `docking/data/r2020` and CASF under
`docking/data/CASF-2016`. After model selection, check the checkpoint path
in [the CASF launcher](affinity/evaluate_casf.sh).

```bash
bash affinity/evaluate_casf.sh
```

The evaluator writes per-complex predictions and reports RMSE, MAE, Pearson
correlation, Spearman correlation, and CASF-style linear-fit standard
deviation. Report the exact affinity-label definition used for training.

## Docking

Place PDBbind structures under `docking/data/r2020` and the EquiBind split
files under `docking/data_splits`. The training launcher saves its best model
under `docking/checkpoints/pdbbind_timesplit_rt_protein_chains/`.

For the three-way docking evaluation, place the selected checkpoint at
`docking/checkpoints/rt_initializer_best.pt` and the GNINA executable at
`docking/evaluation/gnina`. The launcher prepares the test complexes with Open Babel
and Reduce, then runs evaluation with `obrms` on PATH.

```bash
bash docking/evaluation/evaluate.sh
```

The RT initializer predicts one rigid transform from a ligand conformer and a
receptor representation. When reporting results, specify the following choices.

- Was the task cognate redocking or blind docking?
- Did a search engine refine the model's initial pose?
- Was RMSD computed directly or corrected for symmetry?
- Was the score based on the top-ranked pose or the best of N poses?
- Did supervision include native poses or only decoys?
