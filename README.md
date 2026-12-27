# PepMetaStack

### Heterogeneous Stacking Meta-Regression for Quantitative Prediction of Antimicrobial Peptide Activity and Hemolytic Potential

PepMetaStack is a stacking-based regression framework for quantitative
antimicrobial peptide activity and hemolytic potential prediction.

The framework integrates pretrained protein language model embeddings
with complementary sequence descriptors and combines predictions from
heterogeneous base regressors through trainable Ridge meta-regression.

## Framework

PepMetaStack consists of:

- Pretrained protein language model representations, primarily ProtT5.
- Physicochemical descriptors, BLOSUM62 composition features, and
  length-dependent sinusoidal features.
- Five heterogeneous base regressors: SVR, Extra Trees,
  HistGradientBoosting, KNN, and MLP.
- A Ridge meta-regressor trained using out-of-fold base-model predictions.

For hemolytic activity prediction, Pfeature descriptors are used
alongside ProtT5 representations.

## Evaluated endpoints

| Dataset | Prediction task | Evaluation protocol |
|---|---|---|
| GRAMPA | *E. coli* MIC | Five-fold development validation and independent test |
| GRAMPA | MIC for five additional microbial species | Five 80:20 training-validation splits |
| HemoPI2 | HC50 | Development validation and independent test |
| QMAP | MIC for three bacterial species and HC50 | Five predefined homology-aware test splits |

## Installation

Clone the repository together with the official QMAP submodule:

```bash
git clone --recurse-submodules https://github.com/PremSinghBist/PepMetaStack.git
cd PepMetaStack
```

Create the core regression environment:

```bash
conda create -n pepmetastack python=3.10 -y
conda activate pepmetastack
python -m pip install -r requirements.txt
```

Protein language model feature extraction additionally requires
a compatible PyTorch and Transformers environment. See the
[reproducibility guide](docs/REPRODUCIBILITY.md).

## Datasets

The dataset archive associated with this study is available via:

**Zenodo DOI:** [10.5281/zenodo.25679107](https://doi.org/10.5281/zenodo.25679107)

### Dataset and results archive (Version 2.0)

The Zenodo release contains 17 files:

- `data.zip`: original dataset archive (approximately 2.44 GiB).
- `data_update.zip.part-000` through `data_update.zip.part-011`:
  incremental dataset updates (approximately 355 MiB).
- `results.zip`: updated experimental results (approximately 12 MiB).
- `release_manifest.json`: release inventory and provenance.
- `README_DATA.txt`: archive reconstruction and extraction instructions.
- `checksums.sha256`: integrity checksums.

Download all release files and follow the
[reproducibility guide](docs/REPRODUCIBILITY.md)
to reconstruct the complete datasets.

The original dataset archive was inherited from
[Version 1](https://doi.org/10.5281/zenodo.23992894).

QMAP data and official benchmark definitions are available through
the [QMAP repository](https://github.com/anthol42/QMAP), which is
included as a pinned Git submodule.

Data, pretrained embeddings, generated models, and experimental
outputs are not tracked directly in this Git repository.

## Running the experiments

Run commands from the repository root after preparing the required
datasets and feature files.

### Primary MIC prediction

```bash
python train.py
```

### Hemolytic activity prediction

```bash
python ridge_regression_hemolysis_with_pfeature.py
```

### QMAP homology-aware benchmarking

```bash
bash run_qmap_all.sh
```

### QMAP aggregation comparison

```bash
bash run_qmap_aggregation_all.sh
```

### PLM representation comparison

```bash
python run_plm_validation_pipeline.py
```

## Reproducibility

Instructions for preparing datasets, generating features, executing
benchmarking experiments, and locating results are provided in:

[Reproducibility Guide](docs/REPRODUCIBILITY.md)

## Authors

- Prem Singh Bist
- Jagath C. Rajapakse

College of Computing and Data Science,
Nanyang Technological University, Singapore.

## Citation

If you use PepMetaStack, please cite:

Bist, P. S., and Rajapakse, J. C.
*Heterogeneous Stacking Meta-Regression for Quantitative Prediction of
Antimicrobial Peptide Activity and Hemolytic Potential.*

Publication DOI: To be updated upon publication.
