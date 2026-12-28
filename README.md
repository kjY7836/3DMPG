# 3DMPG

3DMPG is a framework for learning transferable molecular
representations from atom types and three-dimensional coordinates. A shared
E(3)-equivariant `EMolGNet` encoder is pretrained with complementary denoising,
compatibility scoring, and rigid-pose refinement objectives, then transferred
to molecular property prediction, conformer generation, protein–ligand
affinity prediction, and docking.


## Scope

The maintained workflows are:

| Workflow | Input | Primary output | Entry point |
|---|---|---|---|
| Unified pretraining | Molecular LMDB with atom types and conformers | Shared 3D encoder checkpoint | `train.sh`, `train_unified.py` |
| ADMET | Molecular conformers and scaffold splits | Property-specific predictor | `ADMET/train.py` |
| Conformer generation | Train/validation/test conformer LMDBs | Recycled coordinate | `conformationgen/train_conf_gen_model.py` |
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
affinity and docking workflows.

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

Locally inputs are rebuilt from those sources with tracked code:

| input | Reproduction entry point |
|---|---|
| PharmaBench 3D conformers | `python ADMET/smiles_to_3d.py --help` |
| Leakage-controlled Affinity V2 identifiers | `python affinityV2/export_pose_split_codes --help` |
| Split-matched Vina pose decoys | From `affinityV2`: `python prepare_pose_decoys_v2.py` |
| Optional native-complex cache | `python affinityV2/prepare_native_cache --help` |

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

Each Bash launcher switches to its own directory. Run it there with
`bash script.sh` or copy its Python command into a terminal in that directory.
Run the examples below from the repository root unless a section specifies a
different directory. Dual-GPU pretraining uses PyTorch's distributed launcher.

### 1. Unified pretraining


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
The ADMET, GEOM and affinity launchers read `epoch_3_encoder.pt` from the repository root. Docking reads `unified_encoder_init.pt` there.

### 2. ADMET fine-tuning

Generate conformers with `ADMET/smiles_to_3d.py`. It adds explicit hydrogens
and the SDF loader retains them. Each training invocation fits one property.
Ames uses logit averaging, EMA and a ranking loss. PPB freezes the first two
encoder blocks and uses a sigmoid head. The reported best epochs are outcomes
of validation selection, not fixed stopping points.

Inspect the single-task training interface:

```bash
python ADMET/train.py --help
```

Select one property directly. Each property has a maintained default
fine-tuning configuration in `ADMET/presets.py`; explicit command-line arguments
override that preset:

```bash
python ADMET/train.py --task ames
python ADMET/train.py --task cyp_2c9
```

For the explicit Ames configuration, run these commands from the repository root.
The evaluation script loads the best checkpoint written by the training script.

```bash
bash ADMET/train.sh
bash ADMET/test.sh
```

Inspect checkpoint-only evaluation:

```bash
python ADMET/test.py --help
```

Report ROC-AUC, PR-AUC, F1, and accuracy for classification tasks; report RMSE,
MAE, R², Pearson correlation, and Spearman correlation for regression tasks.


### 3. Conformer generation

The GEOM launcher follows the supplementary text with dropout `0.25` for both datasets, linear decay from `2e-5` for QM9 and cosine decay from `3e-5` for Drugs. Archived checkpoints differ in QM9 learning rate (`3e-5`) and Drugs dropout (`0.0`).

```bash
bash conformationgen/finetune_qm9.sh
bash conformationgen/finetune_drugs.sh
```

The lowest-validation-loss checkpoints are `conformationgen/runs/geom_qm9/best.pt`
and `conformationgen/runs/geom_drugs/best.pt`.

Evaluate the selected checkpoint using the paper RMSD thresholds of 0.50 Å for QM9 and 1.25 Å for Drugs.

```bash
bash conformationgen/evaluate_qm9.sh
bash conformationgen/evaluate_drugs.sh
```

### 4. Affinity prediction

Run the following steps in `affinityV2`. Generate split-matched Vina decoys:

```bash
cd affinityV2
bash prepare_pose_decoys_v2.sh
```

Train the affinity model with the launcher's explicit configuration:

```bash
bash train_affinity_v2.sh
```

Run the formal CASF-2016 scoring
evaluation explicitly after model selection:

```bash
bash evaluate_casf_v2.sh
```

The evaluator writes per-complex predictions and reports RMSE, MAE, Pearson
correlation, Spearman correlation, and CASF-style linear-fit standard
deviation. Report the exact affinity-label definition used for training.

### 5. Docking

Train the learned rigid-transform initializer on the time split:

```bash
bash docking/train_pdbbind_timesplit_rt.sh
```

For the three-way docking evaluation, place the selected checkpoint at
`docking/checkpoints/rt_initializer_best.pt` and the GNINA executable at
`docking/test/gnina`. The launcher prepares the test complexes with Open Babel
and Reduce, then runs evaluation with `obrms` on PATH.

```bash
bash docking/test/run_pdbbind_timesplit_rt_rdkit_all3.sh
```

The RT initializer predicts one rigid transform from a ligand conformer and a
receptor representation. When reporting docking results, distinguish:

- cognate redocking from blind docking;
- model-only pose initialization from search-engine-refined poses;
- direct-coordinate RMSD from symmetry-corrected RMSD;
- top-1 performance from best-of-N performance;
- native-pose supervision from decoy-only supervision.


## Responsible interpretation

This repository implements research models and benchmarking pipelines. 
Predicted affinities, molecular properties, conformers, and poses require
independent computational and experimental validation before scientific or
operational use.

## Citation

If this code contributes to a publication, cite the accompanying paper and the
original datasets and baseline methods used in that experiment. The final
paper citation should be added here when bibliographic metadata is available.
