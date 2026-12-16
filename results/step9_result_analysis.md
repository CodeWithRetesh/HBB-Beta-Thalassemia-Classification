# HBB Gene-Based Mutation Detection and Classification
## Step 9 — Result Analysis

## 1. Project Overview

This project investigates the classification of HBB gene sequence
variants associated with Beta-Thalassemia using conventional machine
learning and a proposed one-dimensional Convolutional Neural Network
(1D-CNN).

The task is formulated as a binary classification problem:

- Class 0: Benign / Likely Benign
- Class 1: Beta-Thalassemia-associated Pathogenic / Likely Pathogenic

The system also includes a mutation flagging module that identifies
a single nucleotide difference between a reference sequence window
and a mutated sequence window.

## 2. Dataset Summary

The project collected HBB-related GenBank records and used ClinVar
as a supplementary source for clinical classification evidence.

The curated candidate dataset contained 158 records. Following the
Beta-Thalassemia-specific ClinVar evidence audit, 137 records were
retained as supported records, while 21 records with insufficient
verification evidence were excluded.

| Dataset information | Value |
|---|---:|
| ClinVar-supported records | 137 |
| Benign records | 20 |
| Pathogenic records | 117 |
| Records excluded as unverified | 21 |
| Training samples | 61 |
| Validation samples | 38 |
| Held-out test samples | 38 |
| Independent sequence groups | 6 |
| Independent groups in test set | 1 |

The dataset is imbalanced, with more Pathogenic records than Benign
records. Therefore, accuracy alone is not sufficient for evaluating
the classifiers.

## 3. Feature Representation and Models

### 3.1 Baseline Model

The baseline model uses delta k-mer features. The feature
representation is obtained by subtracting the reference-sequence
k-mer counts from the mutated-sequence k-mer counts.

The selected k-mer configuration is k=4, containing 256 features.
The selected baseline classifier is Random Forest.

### 3.2 Proposed Model

The proposed model is a 1D-CNN that receives an encoded reference
and mutated sequence pair.

Each input contains 101 nucleotide positions and 9 channels:
four reference one-hot channels, four mutated one-hot channels,
and one mutation-indicator channel.

The CNN learns sequence patterns associated with the two
classification classes.

## 4. Experimental Evaluation

Both models were evaluated on the same 38 held-out test samples.
Their sample identifiers and true labels were checked before
the comparison.

### 4.1 Model Performance

| Metric | Baseline Random Forest | Proposed 1D-CNN |
|---|---:|---:|
| Accuracy | 76.32% | 89.47% |
| Balanced Accuracy | 46.77% | 71.43% |
| Macro F1 | 43.28% | 76.97% |
| Weighted F1 | 70.62% | 87.69% |
| ROC-AUC | 51.15% | 80.65% |
| PR-AUC | 85.21% | 94.87% |

The proposed CNN achieved an accuracy improvement of
13.16 percentage points over the Random Forest
baseline on this test set.

The test-set majority-class reference accuracy was
81.58%. The CNN exceeded this reference by
7.89 percentage points.

### 4.2 Confusion Matrix Analysis

**Baseline Random Forest**

| Actual class | Predicted Benign | Predicted Pathogenic |
|---|---:|---:|
| Benign | 0 | 7 |
| Pathogenic | 2 | 29 |

**Proposed 1D-CNN**

| Actual class | Predicted Benign | Predicted Pathogenic |
|---|---:|---:|
| Benign | 3 | 4 |
| Pathogenic | 0 | 31 |

The CNN correctly identified 3 out of 7
Benign test records and 31 out of 31
Pathogenic test records.

This indicates strong Pathogenic-class detection within this
particular held-out test group, but Benign-class recall remains
limited.

## 5. Mutation Flagging Module

The mutation flagging module accepts a reference and mutated
sequence window, validates the nucleotide alphabet, and checks
whether exactly one nucleotide differs.

It reports the relative mutation position within the 101-base-pair
window, the reference and alternate nucleotide, and the CNN
classification output.

On the held-out test set:

- Mutation pairs processed: 38
- Correct classifications: 34
- Mutation flagging accuracy: 89.47%

The reported mutation position is relative to the input sequence
window. It must not be interpreted as a genome-wide coordinate.

The CNN score is a model output, not a clinical diagnostic
probability.

## 6. Overall Result Analysis

The proposed 1D-CNN outperformed the selected Random Forest
baseline on the evaluated held-out samples in accuracy, balanced
accuracy, Macro F1 and ROC-AUC.

The CNN also performed better than the majority-class reference
in test accuracy. However, its Benign recall was limited, showing
that the model still makes errors on the minority class.

These results support the proposed CNN as the better-performing
experimental model among the two evaluated models. They do not
establish clinical diagnostic performance.

## 7. Limitations

1. The verified dataset contains only 137 records.
2. The dataset is class-imbalanced: 20 Benign and 117 Pathogenic.
3. Only six independent sequence groups are available.
4. The held-out test partition contains only one independent group.
5. The test set contains 38 records, so the reported metrics may
   change substantially with a different test group.
6. Benign recall of the CNN is 42.86%.
7. ClinVar classifications are database evidence and should not be
   interpreted as a substitute for independent clinical validation.
8. Model scores are not clinical diagnostic probabilities.

## 8. Future Scope

- Collect a larger and more balanced dataset with stronger
  independent clinical evidence.
- Increase the number of independent sequence groups.
- Evaluate with group-aware cross-validation and an external
  independent test dataset.
- Improve minority-class performance, especially Benign recall.
- Investigate probability calibration and threshold selection
  using validation data only.
- Validate mutation annotations against consistent reference
  sequence coordinates and HGVS descriptions.
- Perform independent clinical and biological validation before
  considering any real-world diagnostic use.

## 9. Conclusion

In this experiment, the proposed 1D-CNN achieved
89.47% accuracy on 38 held-out test samples,
compared with 76.32% for the selected
Random Forest baseline.

The mutation flagging module correctly classified
34 of 38 held-out
mutation records.

The findings demonstrate the feasibility of an HBB sequence
classification pipeline for an academic research prototype.
Due to the limited dataset size and independent group count,
further validation is required before making broader
generalisation or clinical claims.