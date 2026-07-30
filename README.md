# PointCloud: Unified 3D Molecular Representation Learning

PointCloud is a research codebase for learning transferable molecular
representations from atom types and three-dimensional coordinates. A shared
E(3)-equivariant `EMolGNet` encoder is pretrained with complementary denoising,
compatibility scoring, and rigid-pose refinement objectives, then transferred
to molecular property prediction, conformer generation, protein–ligand
affinity prediction, and docking.

This repository is source-only. Datasets, model parameters, generated
structures, logs, paper files, and exploratory projects are intentionally
excluded from version control. The commands below use paths relative to the
repository or to the script that launches them; no machine-specific absolute
path is required.

## Scope

The maintained workflows are:

| Workflow | Input | Primary output | Entry point |
|---|---|---|---|
| Unified pretraining | Molecular LMDB with atom types and conformers | Shared 3D encoder checkpoint | `train.sh`, `train_unified.py` |
| ADMET | Molecular conformers and scaffold splits | Property-specific predictor | `ADMET/train.py` |
| Conformer generation | Train/validation/test conformer LMDBs | Recycled coordinate generator | `conformationgen/train_conf_gen_model.py` |
| Binding affinity | PDBbind complexes and pose decoys | Predicted pK and pose-aware representation | `affinityV2/train.py` |
| Docking RT initialization | Ligand and receptor structures | Ligand rigid transform | `docking/train_rt.py` |
| Docking pose learning | Native and decoy complex poses | Pose scorer or pose refiner | `docking/docking_code/` |

`IMP/` and `QM9/` are local experimental workspaces and are not part of the
Git project. The maintained docking implementation is consolidated under
`docking/`.

## Method overview

The shared encoder operates on a radius graph constructed from 3D coordinates.
Each layer jointly updates node representations, persistent pair states, and
equivariant coordinates. Pretraining combines three tasks:

1. **Masked atom and geometry recovery** masks atom identities, perturbs
   coordinates, and reconstructs atom types, coordinates, and pairwise
   distances.
2. **Fragment compatibility scoring** separates a molecule into two spatial
   fragments and distinguishes compatible same-source pairs from mismatched
   pairs.
3. **Pose refinement** perturbs a movable fragment, predicts soft
   correspondence keypoints, and recovers its clean pose through a
   differentiable Kabsch transform.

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

The pretraining data contain isolated molecules rather than protein–ligand
complexes. Protein–ligand interaction supervision is introduced only in the
affinity and docking workflows. This distinction should be preserved when
describing pretraining results or transfer claims.

## Repository layout

```text
pointcloud/
├── models/                  # Shared EMolGNet and unified pretraining model
├── data/                    # LMDB reader
├── utils/                   # Molecular feature and coordinate utilities
├── train_unified.py         # Pretraining loop and task curriculum
├── train.sh                 # Reproducible two-GPU pretraining launcher
├── ADMET/                   # Eleven molecular-property tasks
├── conformationgen/         # Conformer fine-tuning, inference, and metrics
├── affinityV2/              # Pose-aware affinity training and CASF evaluation
├── docking/                 # RT initialization, pose scoring, and refinement
└── requirements_pretrain.txt
```

Generated checkpoints, data, predictions, and logs are ignored by Git. Keep
them in the locations documented below or pass an explicit relative path to
the corresponding Python command.

## Environment

The reference environment uses Linux, Python 3.10, PyTorch 2.8.0, and CUDA
12.8. The pinned PyTorch Geometric extensions in
`requirements_pretrain.txt` use the same PyTorch/CUDA ABI.

```bash
conda create -n pointcloud python=3.10 -y
conda activate pointcloud
python -m pip install --upgrade pip
python -m pip install -r requirements_pretrain.txt
```

Verify the compiled stack before starting a long run:

```bash
python -c "import torch, torch_geometric, torch_scatter; print(torch.__version__, torch.version.cuda, torch_geometric.__version__)"
python train_unified.py --help
python ADMET/train.py --help
python conformationgen/train_conf_gen_model.py --help
python affinityV2/train.py --help
python docking/train_rt.py --help
```

The Python requirements do not install external docking programs. Depending on
the selected workflow, install the following separately and expose their
commands on `PATH`:

| Program | Used for |
|---|---|
| AutoDock Vina | Offline pose-decoy generation |
| MGLTools (`pythonsh`, `prepare_ligand4.py`, `prepare_receptor4.py`) | PDBQT preparation |
| GNINA or smina | Docking baselines and model-initialized local search |
| Open Babel (`obabel`, `obrms`) | Structure conversion and optional RMSD evaluation |
| Reduce | Optional receptor protonation/preparation |

These external tools are not required for unified pretraining, ADMET, or
native-only affinity data loading.

## Data organization

No benchmark data are distributed in this repository. Obtain each dataset
under its original license and record its version, download date, and checksum.
The launchers expect the following layout:

```text
pointcloud/
├── ADMET/
│   └── 3Ddata/
│       └── <task>/manifest.csv
├── conformationgen/
│   └── data/conformation_generation/drugs/
│       ├── train.lmdb
│       ├── valid.lmdb
│       └── test.lmdb
└── docking/
    └── data/
        ├── r2020/
        ├── CASF-2016/
        ├── affinity_v2_r2020_pose_splits/
        └── pdbbind_vina_pose_decoys_r2020/

../pretraining_dataset/ligands/
├── train.lmdb
└── valid.lmdb
```

### Unified pretraining LMDB

Each LMDB record must contain at least:

```python
{
    "atoms": ["C", "N", "O"],
    "coordinates": [array_like_num_atoms_by_3, ...],
}
```

Integer atom types are also accepted. Training selects a conformer, verifies
the coordinate shape, centers the molecule, and constructs the radius graph at
runtime. Use explicit paths when the dataset is stored elsewhere:

```bash
python train_unified.py \
  --train_lmdb ../pretraining_dataset/ligands/train.lmdb \
  --valid_lmdb ../pretraining_dataset/ligands/valid.lmdb \
  --max_train_samples 1024 \
  --max_valid_samples 256 \
  --epochs 1 \
  --batch_size 8 \
  --num_workers 0 \
  --use_lazy_loading
```

### ADMET

Each task directory contains `manifest.csv` and its conformer files. The
manifest must provide `mol_idx`, `Smiles_unify`, `value`, `scaffold_id`,
`scaffold_train_test_label`, and `conf_files`. The supplied test partition is
kept fixed; validation scaffolds are held out from the training partition.

### PDBbind and CASF

Affinity and docking use PDBbind-style complex directories. CASF-2016 is an
external evaluation set and is excluded from affinity train/validation splits
by PDB code. Pose-decoy LMDBs must be generated from the exact affinity split;
the affinity loader audits train/validation overlap and CASF contamination
before training.

## Reproducing the workflows

All shell launchers change into their own directory before resolving relative
paths. They can therefore be invoked from any working directory.

### 1. Unified pretraining

The maintained launcher uses two visible GPUs and a four-stage curriculum:

```bash
bash train.sh
```

For a small functional run, call the Python entry point directly as shown in
the LMDB section. Checkpoints and loss records are written under the selected
`--save_dir`; Weights & Biases logging is enabled only when `--use_wandb` is
passed.

For downstream transfer, use an encoder state whose architecture matches the
downstream configuration: hidden dimension 512, six layers, eight attention
heads, and 96 radial basis functions in the provided launchers. Record the
source pretraining checkpoint and its Git commit with every downstream result.

### 2. ADMET fine-tuning

Train one property:

```bash
python ADMET/train.py \
  --task ames \
  --device cuda:0 \
  --epochs 100 \
  --batch-size 16 \
  --pretrained epoch_3_encoder.pt
```

Train the maintained set of eleven tasks:

```bash
python ADMET/run_all_tasks.py \
  --device cuda:0 \
  --pretrained epoch_3_encoder.pt \
  --continue-on-error
```

Evaluate a selected checkpoint without retraining:

```bash
python ADMET/test.py \
  --task ames \
  --checkpoint ADMET/outputs/ames/best.pt \
  --conformer-mode mean \
  --device cuda:0
```

Report ROC-AUC, PR-AUC, F1, and accuracy for classification tasks; report RMSE,
MAE, R², Pearson correlation, and Spearman correlation for regression tasks.
Model selection must use validation metrics. Repeated test-set tuning should
not be presented as a single held-out evaluation.

### 3. Conformer generation

The maintained Drugs launcher fine-tunes a recycled coordinate generator:

```bash
bash conformationgen/finetune_drugs_pos_rcut6_dropout0_lr3e-5.sh
```

Run inference and calculate coverage/matching metrics:

```bash
bash conformationgen/test_drugs_pos_rcut6_dropout0_lr3e-5.sh
```

Before reporting results, state the RMSD threshold, number of generated
conformers, test-set version, and whether hydrogen atoms are included in RMSD.

### 4. Affinity prediction

Generate split-matched Vina decoys once:

```bash
bash affinityV2/prepare_pose_decoys_v2.sh
```

Train the all-label or Ki/Kd-only model:

```bash
bash affinityV2/train_affinity_v2.sh
bash affinityV2/train_affinity_v2_kikd.sh
```

CASF is not called after each training epoch. Run the formal CASF-2016 scoring
evaluation explicitly after model selection:

```bash
bash affinityV2/evaluate_casf_v2.sh
```

The evaluator writes per-complex predictions and reports RMSE, MAE, Pearson
correlation, Spearman correlation, and CASF-style linear-fit standard
deviation. State whether the training labels include IC50 or only Ki/Kd.

### 5. Docking

Train the learned rigid-transform initializer on the time split:

```bash
bash docking/train_pdbbind_timesplit_rt.sh
```

Train pose refinement or pose scoring:

```bash
bash docking/docking_code/pose_refine.sh
bash docking/docking_code/pose_score_pdbbind_vina.sh
```

The RT initializer predicts one rigid transform from a ligand conformer and a
receptor representation. Pose scoring and pose refinement are separate
objectives. When reporting docking results, distinguish:

- cognate redocking from blind docking;
- model-only pose initialization from search-engine-refined poses;
- direct-coordinate RMSD from symmetry-corrected RMSD;
- top-1 performance from best-of-N performance;
- native-pose supervision from decoy-only supervision.

## Evaluation and leakage control

For a paper-quality experiment, preserve the following boundaries:

1. Fix train/validation/test identifiers before training and archive them with
   the run configuration.
2. Select checkpoints and hyperparameters only with training and validation
   data.
3. Keep CASF-2016 out of PDBbind affinity training, pose-decoy construction,
   early stopping, and checkpoint selection.
4. Keep ADMET test scaffolds fixed and hold out validation scaffolds as complete
   groups.
5. Use the same conformer count and RMSD definition for every conformer method
   in a comparison.
6. For every table, report the random seeds, number of independent runs,
   aggregation rule, and uncertainty estimate.
7. Record any failed molecules or complexes and the deterministic rule used to
   exclude them.

The affinity V2 random split prevents exact PDB-code overlap but does not by
itself remove protein-family, ligand-scaffold, or close-homologue overlap. Use
cluster- or scaffold-aware splits for claims about stronger out-of-distribution
generalization.

## Reproducibility record

Every formal run should retain:

```text
git commit
Python, PyTorch, CUDA, and GPU versions
complete command line
random seeds and data split files
dataset release and checksums
pretrained-checkpoint checksum and provenance
epoch-level training/validation metrics
checkpoint-selection metric
final per-sample predictions
aggregate metrics with uncertainty
```

A minimal machine-readable run record can be produced with:

```bash
git rev-parse HEAD
python -c "import torch; print(torch.__version__, torch.version.cuda)"
python -m pip freeze
```

Do not commit the resulting environment dump, checkpoints, data, or prediction
files to this source-only repository; archive them with the corresponding
experiment artifact instead.

## Validation

The following checks cover imports, command-line interfaces, affinity design
constraints, and docking geometry:

```bash
python -m compileall \
  -x 'docking/data/CASF-2016|ADMET/referencecode|docking/test/compare' \
  models data utils ADMET conformationgen affinityV2 docking

python -m affinityV2.check_design

python -m unittest \
  docking.test.test_rt_initializer_shared_samples \
  docking.test.test_protein_receptor
```

The excluded CASF power-analysis utilities are upstream Python 2 scripts, not
maintained Python 3 modules. The repository's Python evaluators generate the
prediction files and summary metrics used by the maintained workflow.

For a new environment, also run every `--help` command from the Environment
section before allocating GPUs. Full training tests require the corresponding
datasets and are intentionally not part of the source-only repository.

## Responsible interpretation

This repository implements research models and benchmarking pipelines. It does
not provide validated clinical, safety, or therapeutic recommendations.
Predicted affinities, molecular properties, conformers, and poses require
independent computational and experimental validation before scientific or
operational use.

## Citation

If this code contributes to a publication, cite the accompanying paper and the
original datasets and baseline methods used in that experiment. The final
paper citation should be added here when bibliographic metadata is available.
