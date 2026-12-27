# PepMetaStack Reproducibility Guide

This document describes the experimental workflow and required
inputs for PepMetaStack.

All commands should be executed from the repository root.

## 1. Environment setup

```bash
git clone --recurse-submodules https://github.com/PremSinghBist/PepMetaStack.git
cd PepMetaStack

conda create -n pepmetastack python=3.10 -y
conda activate pepmetastack

python -m pip install -r requirements.txt
```

For an existing clone, initialize the QMAP submodule using:

```bash
git submodule update --init --recursive
```

The core dependency versions in `requirements.txt` correspond
to the recorded regression environment.

### Protein language model extraction

Embedding generation requires a compatible PyTorch installation
for the available CPU or CUDA environment.

Install PyTorch following the appropriate instructions at:

https://pytorch.org/get-started/locally/

The manuscript reports Transformers version 4.57.3 for PLM
embedding extraction. Install the corresponding tokenizer and
model dependencies in the embedding-extraction environment:

```bash
python -m pip install transformers==4.57.3 sentencepiece accelerate
```

Pretrained models may require substantial storage and GPU memory.
Experiments using already extracted embeddings do not require
rerunning feature extraction.

The recorded dependency versions are provided for reproducibility;
a fresh end-to-end environment installation has not yet been
independently validated.

## 2. Data availability and directory structure

The study dataset archive is associated with:

https://doi.org/10.5281/zenodo.25679107

The published Version 2.0 archive is available at
[https://doi.org/10.5281/zenodo.25679107](https://doi.org/10.5281/zenodo.25679107).

Download all 17 files into a single directory.

### Archive integrity and reconstruction

From the download directory, execute:

```bash
sha256sum -c checksums.sha256
echo "152bc277f2cefe09325c39cf5cb884b9  data.zip" | md5sum -c

cat data_update.zip.part-{000..011} > data_update.zip

echo "0ce6ddd4d45f24c406835c443e2f1af4c24ca38e7d1209eb7376bb0c2b4d0ab5  data_update.zip" | sha256sum -c

unzip -tq data.zip
unzip -tq data_update.zip
unzip -tq results.zip
```

### Dataset extraction

Use a fresh PepMetaStack repository clone.

Extract the original data.zip first, preserving the expected
data/ directory structure. If the archive already contains
a top-level data/ directory, extract it into the repository
root; otherwise extract it into data/.

Then apply the incremental archive and extract the results
from the repository root:

```bash
unzip -o /path/to/downloaded/data_update.zip
unzip -o /path/to/downloaded/results.zip
```

The incremental archive intentionally adds or replaces files
from the original archive. Follow this extraction order.

The original archive was inherited from
[Version 1](https://doi.org/10.5281/zenodo.23992894).

Organize the extracted files according to the expected paths
below. Additional derived embeddings and descriptors can be
generated using the feature-extraction scripts.

The `data/`, `model/`, and `results/` directories are excluded
from Git version control.

```text
data/
├── ecoli_five_fold_dataset.csv
├── ecoli_phyiochem.csv
├── ecoli_blosum62_features.csv
├── ecoli_sinusoidal_encoding.csv
├── prott5/
├── esm2/
├── hemolysis/
│   └── pfeatures/
└── qmap/
    ├── dbaasp.json
    ├── benchmark_split_0.json
    ├── benchmark_split_1.json
    ├── benchmark_split_2.json
    ├── benchmark_split_3.json
    ├── benchmark_split_4.json
    ├── processed/
    └── features/
```

This structure describes expected input locations, not a manifest
of the Zenodo archive.

## 3. Feature extraction

The principal feature-extraction implementations are:

| Representation | Script |
|---|---|
| ProtT5 embeddings | `seqs_prott5.py`, `prott5_feature_extractor.py` |
| ESM-2 embeddings | `seqs_esm2.py` |
| AMP-specific ProtT5 adaptation | `prott5_fineTuning.py` |
| Physicochemical descriptors | `physiochem_feature_extractor.py` |
| BLOSUM62 composition | `blosum62.py` |
| Length-dependent sinusoidal encoding | `position_encoding_extractor.py` |
| Hemolysis Pfeature descriptors | `compute_pfeatures_hemopi.py` |

The original extraction scripts use dataset-specific input and output
paths. Review their entry-point configurations before executing them
for a particular dataset.

## 4. Primary GRAMPA MIC experiment

The main experiment uses the predefined development and independent
test partitions in:

```text
data/ecoli_five_fold_dataset.csv
```

The configured embedding and descriptor paths are:

```text
data/prott5/prot_t5_xl_uniref50_ecoli.npz
data/prott5/ecoli_finetuned_prott5.npz
data/esm2/esm2_t33_650M_UR50D_1280_ecoli.npz
data/ecoli_phyiochem.csv
data/ecoli_blosum62_features.csv
data/ecoli_sinusoidal_encoding.csv
```

ProtT5 is selected as the primary representation. Pfeature is
disabled for this experiment. Check which embedding files are loaded
by the entry-point configuration, including any unselected sources.

Run:

```bash
python train.py
```

The script performs outer five-fold validation and final training
on the complete development partition, followed by independent
test evaluation.

The manuscript's primary MIC results are summarized across ten
random-seed runs on identical development and test partitions.
MIC training and evaluation use the log10-transformed MIC scale.

Check the configured seed list and output directory before running:

```bash
grep -nE 'RAND_SEED|EXPERIMENT_NAME|OUTPUT_PATH' train.py
```

The current script writes results under:

```text
results/ecoli_random_seed/
```

Earlier audited runs may use a different output directory. Relevant
outputs include validation metrics, independent-test metrics,
independent-test predictions, and meta-learner coefficients.

## 5. Species-specific MIC experiments

The species-specific representation and generalization experiments
are implemented in:

```text
bacterial_generalization_ablation.py
```

The study evaluates five additional microbial species using five
random 80:20 training-validation splits.

Dataset selection, feature paths, and representation settings are
defined in the experimental script.

## 6. Quantitative hemolytic activity prediction

Expected dataset and feature paths include:

```text
data/hemolysis/cross_val_dataset.csv
data/hemolysis/independent_dataset.csv
data/hemolysis/hemolysis_prott5.npz
data/hemolysis/pfeatures/crossvalidation_pfeatures.npz
data/hemolysis/pfeatures/independent_test_pfeatures.npz
```

Run:

```bash
python ridge_regression_hemolysis_with_pfeature.py
```

The final HC50 configuration combines ProtT5 representations with
Pfeature descriptors.

Results are generated under:

```text
results/PepMetaStack_hemolysis_with_prott5_pfeature/
```

The HemoPI2 comparison uses the same 386 independent test peptides.
The PepMetaStack training predictions are on a log10 scale and
are converted to natural-log units for the matched comparison.

The released HemoPI2 Random Forest model and matched comparison
are associated with:

```text
hemolyis_model/HemoPI2_reg.sav
hemopi2_matched_independent_audit.py
```

The original HemoPI2 model was serialized using scikit-learn 1.3.1.
A matching compatibility environment is recommended for evaluating
that serialized estimator. Do not downgrade the main regression
environment without considering dependency compatibility.

## 7. QMAP homology-aware benchmark

The evaluated endpoints are:

- MIC against Escherichia coli.
- MIC against Staphylococcus aureus.
- MIC against Pseudomonas aeruginosa.
- HC50.

### 7.1. Prepare the official QMAP data

The external QMAP repository is available as a Git submodule:

```bash
git submodule update --init --recursive
```

The official toolkit is installed by `requirements.txt` as
`qmap-benchmark==0.1.1`.

Obtain the official DBAASP dataset and five benchmark split JSON
files following the upstream QMAP documentation.

Place them under `data/qmap/` with the expected names:

```text
dbaasp.json
benchmark_split_0.json
benchmark_split_1.json
benchmark_split_2.json
benchmark_split_3.json
benchmark_split_4.json
```

The following command locates matching files, if present in the
checked-out upstream dataset directory:

```bash
find external/QMAP/data -type f \
    \( -name 'dbaasp.json' -o -name 'benchmark_split_*.json' \)
```

Construct the homology-aware development partitions:

```bash
python qmap_dataset_preparation.py
python qmap_train_val_split.py
```

Test sequences and development sequences sharing greater than
60% sequence identity with test peptides are excluded from
the development set. Additional exact overlaps after sequence
normalization are removed.

Training and validation partitions are constructed using normalized
sequence groups, with a fixed seed of 42.

### 7.2. Generate QMAP features

Run the following feature-extraction scripts:

```bash
python qmap_physico_feature_extractor.py
python qmap_blosum62_feature_extractor.py
python qmap_sinusoidal_feature_extractor.py
python qmap_prott5_feature_extractor.py
python qmap_pfeature_extractor.py
```

The expected output files are:

```text
data/qmap/features/physicochemical.csv
data/qmap/features/blosum62.csv
data/qmap/features/sinusoidal.csv
data/qmap/features/prott5_mean.npz
data/qmap/features/pfeature_hc50.npz
```

ProtT5 extraction requires model weights and an appropriate
embedding-extraction environment.

Missing feature values are handled using median imputation
within the regression pipelines. Standardization is applied
to SVR, KNN, and MLP.

Feature verification is implemented in:

```text
qmap_feature_verification.py
```

### 7.3. Execute QMAP experiments

Run all five splits for the four prediction endpoints:

```bash
bash run_qmap_all.sh
```

This evaluates 20 fold-endpoint combinations.

QMAP uses grouped cross-validation for out-of-fold predictions.
The Ridge regularization parameter is selected through nested
grouped cross-validation.

Aggregate the benchmark results using:

```bash
python qmap_aggregate_results.py
```

Independent-test predictions are stored under:

```text
results/qmap/<endpoint>/fold_<fold>/test_predictions.csv
```

All QMAP evaluation metrics use log10-transformed consensus
activity values.

### 7.4. Conventional prediction aggregation

```bash
bash run_qmap_aggregation_all.sh
python qmap_aggregation_summary.py
```

The comparison includes the validation-selected best individual
learner, uniform averaging, optimized weighted averaging,
and PepMetaStack Ridge meta-regression.

### 7.5. External baseline comparison

The matched comparison uses previously reported QMAP baseline
results rather than independently retraining those models.

The required upstream aggregate baseline files are:

```text
external/QMAP/eval_prev_works/AMP_regression_EC_SA/results/full.csv
external/QMAP/eval_prev_works/Antimicrobial-Peptides/results/full.csv
external/QMAP/eval_prev_works/Linear/results/full.csv
external/QMAP/eval_prev_works/HemoLinear/results/full.csv
```

If these files are not present, consult the upstream QMAP evaluation
instructions before running the comparison.

```bash
python qmap_baseline_coverage_audit.py
python qmap_matched_baseline_comparison.py
```

PepMetaStack predictions are matched by peptide ID and sequence
to the reconstructed official filtered test subsets. Sample
coverage is checked against the published aggregate baselines.

Results are saved under:

```text
results/qmap_baseline_comparison/
```

## 8. Ablation studies

| Experimental component | Implementation |
|---|---|
| PLM representation comparison | `run_plm_validation_pipeline.py` |
| Biological feature and feature-fusion ablation | `feature_fusion_ablation.py` |
| Base-predictor ablation | `base_predictors_ablation.py` |
| Meta-learner ablation | `meta_learners_ablation.py` |

Run the PLM representation validation experiment using:

```bash
python run_plm_validation_pipeline.py
```

This pipeline evaluates eight PLM configurations on the five
predefined development validation folds, excluding the independent
test dataset.

The pipeline prepares the development-only ESM-2 representations
and fold-specific fusion representations as required. Existing
ProtT5, ProstT5 and AMP-fine-tuned ProtT5 embeddings are expected
at the configured input paths.

Results include:

```text
results/plm_validation_5fold/plm_validation_fold_metrics.csv
results/plm_validation_5fold/plm_validation_summary.csv
results/plm_validation_5fold/01_plm_representations_validation.csv
```

## 9. Statistical and numerical audits

The repository includes scripts for checking:

- QMAP partition statistics.
- Official QMAP metric calculation.
- External baseline sample coverage.
- Matched-subset prediction alignment.
- Conventional aggregation comparisons.
- Matched HemoPI2 independent-test performance.

Relevant implementations include:

```text
qmap_partition_statistics.py
qmap_official_metric_audit.py
qmap_baseline_coverage_audit.py
qmap_aggregation_official_audit.py
qmap_paired_aggregation_analysis.py
hemopi2_matched_independent_audit.py
```

The reusable Wilcoxon function is provided separately. Paired
significance tests require genuinely paired, non-duplicated
observations. No statistical significance claim against MSCMamba
is made on the basis of duplicated random-seed results.

## 10. Experimental outputs

Generated predictions, fold-level metrics, summary statistics,
meta-learner coefficients, and plots are written to `results/`.

The plotting scripts in the repository correspond to the
experimental analyses described in the manuscript.
