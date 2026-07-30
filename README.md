# 3DMPG

3DMPG is a research framework for learning transferable molecular
representations from atom types and three-dimensional coordinates. A shared
E(3)-equivariant `EMolGNet` encoder is pretrained with complementary denoising,
compatibility scoring, and rigid-pose refinement objectives, then transferred
to molecular property prediction, conformer generation, protein–ligand
affinity prediction, and docking.

All commands use paths relative to the repository or to the script that
launches them; no machine-specific absolute path is required.

## Scope

The maintained workflows are:

| Workflow | Input | Primary output | Entry point |
|---|---|---|---|
| Unified pretraining | Molecular LMDB with atom types and conformers | Shared 3D encoder checkpoint | `train.sh`, `train_unified.py` |
| ADMET | Molecular conformers and scaffold splits | Property-specific predictor | `ADMET/train.py` |
| Conformer generation | Train/validation/test conformer LMDBs | Recycled coordinate generator | `conformationgen/train_conf_gen_model.py` |
| Binding affinity | PDBbind complexes and pose decoys | Predicted pK and pose-aware representation | `affinityV2/train.py` |
| Docking RT initialization | Ligand and receptor structures | Ligand rigid transform | `docking/train_rt.py` |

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
3DMPG/
├── models/                  # Shared EMolGNet and unified pretraining model
├── data/                    # LMDB reader
├── utils/                   # Molecular feature and coordinate utilities
├── train_unified.py         # Pretraining loop and task curriculum
├── train.sh                 # Reproducible two-GPU pretraining launcher
├── ADMET/                   # Eleven molecular-property tasks
├── conformationgen/         # Conformer fine-tuning, inference, and metrics
├── affinityV2/              # Affinity training, Vina data preparation, CASF evaluation
├── docking/                 # RT initialization and docking evaluation
└── requirements_pretrain.txt
```

## Environment

The reference environment uses Linux, Python 3.10, PyTorch 2.8.0, and CUDA
12.8. The pinned PyTorch Geometric extensions in
`requirements_pretrain.txt` use the same PyTorch/CUDA ABI.

```bash
conda create -n 3dmpg python=3.10 -y
conda activate 3dmpg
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
| MGLTools | PDBQT preparation |
| GNINA or smina | Docking baselines and model-initialized local search |
| Open Babel (`obabel`, `obrms`) | Structure conversion and optional RMSD evaluation |
| Reduce | Optional receptor protonation/preparation |

These external tools are not required for unified pretraining, ADMET, or
native-only affinity data loading.

## Data interfaces

3DMPG is a source-only repository: datasets, molecular/protein structures,
split lists, generated LMDBs, checkpoints, and benchmark packages are excluded
from Git. Obtain public inputs from the sources below under their applicable
licenses. For formal experiments, record the dataset release, download date,
checksum, and exact split identifiers. Runtime locations are configured
through the command-line interfaces of the tracked entry points.

### Datasets

| Workflow | Dataset and role | Source |
|---|---|---|
| Unified pretraining | Uni-Mol molecular pretraining corpus: approximately 19 million molecules with RDKit-generated conformers | [Uni-Mol data release](https://github.com/deepmodeling/Uni-Mol/blob/main/unimol/README.md#uni-mols-3d-conformation-data) |
| ADMET | PharmaBench: eleven classification/regression tasks using its supplied scaffold split labels | [PharmaBench dataset](https://doi.org/10.6084/m9.figshare.25559469.v1) |
| Conformer generation | GEOM-Drugs conformer ensembles | [GEOM dataset](https://doi.org/10.7910/DVN/JNGTDF) |
| Binding affinity and RT Docking | PDBbind general set v2020 | [PDBbind website](https://www.pdbbind-plus.org.cn/) |
| Binding-affinity evaluation | CASF-2016 core set | [CASF-2016 website](https://www.pdbbind-plus.org.cn/) |
| RT Docking split | Time split and no-ligand-overlap training subset introduced by EquiBind | [EquiBind split source](https://github.com/HannesStark/EquiBind/tree/main/data) |

Locally derived inputs are rebuilt from those sources with tracked code:

| Derived input | Reproduction entry point |
|---|---|
| PharmaBench 3D conformers | `python ADMET/smiles_to_3d.py --help` |
| Leakage-controlled Affinity V2 identifiers | `python -m affinityV2.export_pose_split_codes --help` |
| Split-matched Vina pose decoys | From `affinityV2`: `python prepare_pose_decoys_v2.py` (all labels) or `python prepare_pose_decoys_v2.py --kikd` |
| Optional native-complex cache | `python -m affinityV2.prepare_native_cache --help` |

The affinity preparation scripts dock only the fixed PDBbind
training/validation identifiers and exclude CASF codes. RT Docking reads the
licensed PDBbind structures directly and uses the public EquiBind split
identifiers. Dataset licenses also govern locally derived artifacts.

### Unified pretraining

Each LMDB record must contain at least:

```python
{
    "atoms": ["C", "N", "O"],
    "coordinates": [array_like_num_atoms_by_3, ...],
}
```

Integer atom types are also accepted. Training selects a conformer, verifies
the coordinate shape, centers the molecule, and constructs the radius graph at
runtime. `train_unified.py --help` documents the training and validation LMDB
arguments and the small-run controls.

### ADMET

The ADMET loader consumes conformer records with molecule identifiers, unified
SMILES, labels, scaffold identifiers, supplied train/test membership, and
conformer references. The supplied test partition is kept fixed; validation
scaffolds are held out from the training partition.

### PDBbind and CASF

Affinity and docking use PDBbind-style complex directories. CASF-2016 is an
external evaluation set and is excluded from affinity train/validation splits
by PDB code. Pose-decoy LMDBs must be generated from the exact affinity split;
the affinity loader audits train/validation overlap and CASF contamination
before training.

## Reproducing the workflows

Run each shell launcher from the directory containing it so that its visible
relative paths match the corresponding Python command.

### 1. Unified pretraining

The maintained launcher uses two visible GPUs and a four-stage curriculum:

```bash
bash train.sh
```

For a small functional run, use the sample limits exposed by
`train_unified.py --help`. Checkpoints and loss records are written under the
selected output directory; Weights & Biases logging is opt-in.

For downstream transfer, use an encoder state whose architecture matches the
downstream configuration: hidden dimension 512, six layers, eight attention
heads, and 96 radial basis functions in the provided launchers. Record the
source pretraining checkpoint and its Git commit with every downstream result.

### 2. ADMET fine-tuning

Inspect the single-task training interface:

```bash
python ADMET/train.py --help
```

Select one property directly. Each property has a maintained default
fine-tuning configuration in `ADMET/train.py`; explicit command-line arguments
override that preset:

```bash
python ADMET/train.py --task ames
python ADMET/train.py --task cyp_2c9 --lr 5e-5 --batch-size 16
```

Inspect checkpoint-only evaluation:

```bash
python ADMET/test.py --help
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

Generate split-matched Vina decoys for the selected label mode:

```bash
cd affinityV2

# All labels (Ki/Kd/IC50; default)
python prepare_pose_decoys_v2.py

# Ki/Kd only
python prepare_pose_decoys_v2.py --kikd
```

Train the all-label or Ki/Kd-only model:

```bash
# All labels (default)
python train.py

# Ki/Kd only
python train.py --kikd
```

CASF is not called after each training epoch. Run the formal CASF-2016 scoring
evaluation explicitly after model selection:

```bash
bash evaluate_casf_v2.sh
```

The evaluator writes per-complex predictions and reports RMSE, MAE, Pearson
correlation, Spearman correlation, and CASF-style linear-fit standard
deviation. State whether the training labels include IC50 or only Ki/Kd.

### 5. Docking

Train the learned rigid-transform initializer on the time split:

```bash
bash docking/train_pdbbind_timesplit_rt.sh
```

The RT initializer predicts one rigid transform from a ligand conformer and a
receptor representation. When reporting docking results, distinguish:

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
random seeds and data split identifiers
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

Archive the resulting environment record with the corresponding experiment
artifact.

## Validation

The following checks cover imports and command-line interfaces:

```bash
git ls-files -z '*.py' |
  xargs -0 python -m py_compile

python docking/test/test_rt_initializer.py --help
```

The maintained Python evaluators generate predictions and summary metrics
without vendoring a benchmark data package.

For a new environment, also run every `--help` command from the Environment
section before allocating GPUs. Full training tests require the corresponding
datasets.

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
