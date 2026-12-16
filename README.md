# HBB Gene-Based Mutation Detection and Classification for Beta-Thalassemia

An academic bioinformatics and machine-learning project that explores binary classification of HBB gene sequence variants associated with Beta-Thalassemia.

> **Research-use disclaimer:** This repository is an academic research prototype. Its predictions are not medical diagnoses, are not clinical diagnostic probabilities, and must not be used for patient care or clinical decision-making.

## Project Overview

Beta-Thalassemia is an inherited blood disorder associated with pathogenic variants in the **HBB** gene, which encodes the beta-globin subunit. This project explores a computational workflow for representing HBB sequence variants and classifying them into two groups using conventional machine learning and a one-dimensional Convolutional Neural Network (1D-CNN).

The binary target classes are:

- **Class 0 — Benign / Likely Benign**
- **Class 1 — Beta-Thalassemia-associated Pathogenic / Likely Pathogenic**

The project also includes a mutation-flagging prototype that compares a reference DNA window with a mutated DNA window and checks for a single-nucleotide substitution.

## Data Sources and Curation

- **NCBI GenBank / RefSeq:** HBB-related sequence records and reference sequence information.
- **NCBI ClinVar:** Clinical variant classifications and condition-specific evidence used for label review.
- **Reference sequence used in the project:** `NG_059281.1` (HBB RefSeqGene).
- **Reference transcript recorded in the project:** `NM_000518.5`.

The initial candidate dataset contained 158 records. Following the project's Beta-Thalassemia-specific ClinVar evidence audit, **137 records** were retained as supported for the experiment and **21 records** with insufficient verification evidence were excluded.

| Curated dataset | Records |
|---|---:|
| Benign / Likely Benign | 20 |
| Pathogenic / Likely Pathogenic | 117 |
| **ClinVar-supported total** | **137** |
| Excluded as insufficiently verified | 21 |

The retained dataset is imbalanced, with substantially more Pathogenic than Benign records. The labels reflect the project's ClinVar evidence review procedure and should not be interpreted as independent clinical validation.

## Methodology

The implemented workflow includes:

1. Define the HBB / Beta-Thalassemia binary classification problem.
2. Collect HBB-related sequence records from NCBI GenBank using Biopython.
3. Review variant classifications and condition-specific evidence using NCBI ClinVar.
4. Preprocess and quality-check reference and alternate sequence windows.
5. Represent sequence differences using delta k-mer features.
6. Train and evaluate a conventional machine-learning baseline.
7. Train and evaluate a proposed 1D-CNN sequence model.
8. Compare model performance and inspect classification errors.
9. Apply a mutation-flagging function to held-out reference/mutated sequence pairs.

### Sequence representation

- Paired reference and mutated sequence windows: **101 bp** each.
- Nucleotide alphabet: A, C, G, T.
- Delta k-mer representation: mutated k-mer counts minus reference k-mer counts.
- The evaluated Random Forest baseline used **k = 4** (256 delta k-mer features).
- The proposed CNN input shape was **(101, 9)**: four reference one-hot channels, four mutated one-hot channels, and one mutation-indicator channel.

### Models

- **Baseline:** Random Forest using k=4 delta k-mer features.
- **Proposed model:** 1D-CNN using paired reference and mutated sequence windows.

## Experimental Setup

The ClinVar-supported records were divided into:

| Partition | Samples |
|---|---:|
| Training | 61 |
| Validation | 38 |
| Held-out test | 38 |
| **Total** | **137** |

The split was group-aware: the six identified sequence groups were kept separate across partitions. However, the held-out test partition contains only **one independent sequence group**, which substantially limits the strength of generalisation claims.

## Results

Both models were evaluated on the same 38 held-out test samples.

| Metric | Random Forest (k=4) | Proposed 1D-CNN |
|---|---:|---:|
| Accuracy | 76.32% | **89.47%** |
| Balanced Accuracy | 46.77% | **71.43%** |
| Macro F1 | 43.28% | **76.97%** |
| Weighted F1 | 70.62% | **87.69%** |
| Benign Precision | 0.00% | **100.00%** |
| Benign Recall | 0.00% | **42.86%** |
| Benign F1 | 0.00% | **60.00%** |
| Pathogenic Precision | 80.56% | **88.57%** |
| Pathogenic Recall | 93.55% | **100.00%** |
| Pathogenic F1 | 86.57% | **93.94%** |
| ROC-AUC | 51.15% | **80.65%** |
| PR-AUC / Average Precision | 85.21% | **94.87%** |

### Confusion matrices

Rows represent actual classes; columns represent predicted classes. Class order is `[Benign, Pathogenic]`.

**Random Forest**

```text
[[0, 7],
 [2, 29]]
```

**Proposed 1D-CNN**

```text
[[3, 4],
 [0, 31]]
```

The CNN correctly classified 34 of the 38 test records. It identified all 31 Pathogenic records in this test partition, but correctly identified only 3 of the 7 Benign records. Its Benign recall is therefore limited and should be discussed alongside its overall accuracy.

The test-set majority-class reference accuracy is **81.58%** (31 of 38 records). The CNN's accuracy is higher on this test set, but the small test size and single test group mean this result should be treated as exploratory.

## Mutation Flagging Prototype

The mutation-flagging module:

- accepts a reference and mutated sequence window of exactly 101 bp each;
- validates that the sequences contain only A, C, G, and T;
- checks that exactly one nucleotide differs;
- reports the relative 1-based position within the 101-bp window and the REF/ALT substitution;
- obtains a classification score from the verified CNN model.

On the 38 held-out test pairs, the module produced **34 correct classifications out of 38 (89.47%)**.

The reported position is relative to the input sequence window; it is **not** a genome-wide coordinate. The CNN output is a model score, not a clinical diagnostic probability.

## Repository Contents

```text
HBB_Beta_Thalassemia_Project/
├── data/
│   ├── raw/            # Collected GenBank and ClinVar evidence files
│   ├── processed/     # Curated datasets, sequence windows and k-mer features
│   └── reference/     # HBB reference sequence files and metadata
├── docs/              # Project definition and documentation
├── models/            # Saved baseline and CNN model artefacts
├── notebooks/         # Dataset verification notebook currently included
├── results/           # Metrics, predictions, audits, plots and analysis reports
├── hbb_frontend_app.py
├── requirements.txt
├── .gitignore
└── README.md
```

**Source-code availability note:** The current repository snapshot includes the dataset-verification notebook, Streamlit frontend, saved model artefacts, and experiment outputs. Separate, complete source files for every model-training and mutation-flagging experiment are not currently present in the inspected `notebooks/`, `src/`, or `app/` folders. Consequently, the saved results and model artefacts are available for review, but the full training pipeline is not yet independently reproducible from this repository alone. Add the original training notebooks/scripts when available.

## Installation

The project was developed in a Python 3.11 environment. A virtual environment is recommended.

### Windows PowerShell

```powershell
# Clone the repository first, then enter its folder
cd HBB_Beta_Thalassemia_Project

# Create and activate a virtual environment
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, consult the Python documentation for your environment's execution-policy settings or activate the environment using the appropriate method for your shell.

## Run the Streamlit Prototype

From the repository root, with the virtual environment activated:

```powershell
streamlit run hbb_frontend_app.py
```

The frontend is configured to load:

```text
models/hbb_proposed_cnn_verified.keras
```

Use only sequence inputs matching the application's stated format and constraints. This prototype is for research demonstration, not clinical use.

## Evaluation Artefacts

Selected files in `results/` include:

- `final_verified_model_comparison.csv`
- `final_verified_classification_reports.csv`
- `final_confusion_matrices.png`
- `final_roc_curve.png`
- `final_precision_recall_curve.png`
- `final_model_performance_comparison.png`
- `final_cnn_training_curves.png`
- `hbb_mutation_flagging_test_results.csv`
- `step9_result_analysis.md`

## Limitations

- The ClinVar-supported dataset contains 137 records, which is small for training and evaluating a deep-learning model.
- The class distribution is imbalanced (20 Benign versus 117 Pathogenic records).
- Only six independent sequence groups were identified, and the held-out test partition contains one group.
- The test set contains only 38 records; metrics may change substantially on a different independent test set.
- CNN Benign recall is 42.86%, so some Benign variants were classified as Pathogenic.
- ClinVar classifications and condition associations are database evidence, not independent experimental validation.
- The model is limited to the sequence representation and variant scope implemented in the prototype; it is not a comprehensive HBB variant interpretation system.

## Future Work

- Add more independently sourced and carefully reviewed HBB variant records.
- Improve class balance and expand the number of independent sequence groups.
- Evaluate with group-aware cross-validation and a genuinely external test dataset.
- Improve minority-class performance, especially Benign recall.
- Add complete, versioned training and preprocessing scripts/notebooks to make the workflow reproducible.
- Strengthen variant-coordinate and HGVS validation against a clearly specified reference assembly/transcript.
- Perform independent biological and clinical validation before considering any real-world clinical application.

## References and Resources

- [NCBI ClinVar](https://www.ncbi.nlm.nih.gov/clinvar/)
- [NCBI GenBank](https://www.ncbi.nlm.nih.gov/genbank/)
- [NCBI RefSeq](https://www.ncbi.nlm.nih.gov/refseq/)
- [Biopython](https://biopython.org/)
- [TensorFlow](https://www.tensorflow.org/)
- [scikit-learn](https://scikit-learn.org/)
- [Streamlit](https://streamlit.io/)

## Acknowledgements

Developed as a B.Tech academic major project. Dataset curation, model experimentation, evaluation and interpretation were carried out as part of the student project team.
