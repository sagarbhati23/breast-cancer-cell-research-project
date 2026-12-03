# Project Progress Report

## Project Information

- **Title:** Breast Cancer Cell Image Classification for Histopathological Diagnosis
- **Authors:** Sagar Bhati and Om Vinay Saxena
- **Institution:** Galgotias University
- **Dataset:** BreakHis
- **Last Updated:** 3 December 2026
- **Project Status:** Under Development

## 1. Project Objective

To develop a deep learning system for classifying breast cancer histopathological images into eight subtypes, investigate subtype-level classification errors, and evaluate targeted techniques for improving classification performance.

## 2. Project Development Status

| Phase | Description | Status |
|---|---|---|
| 1 | Dataset preparation and validation | Completed |
| 2 | Baseline model development and training | Completed |
| 3 | Baseline evaluation and error analysis | Completed |
| 4 | Class-weighted model training | Completed |
| 5 | Weighted model evaluation and comparison | Completed |
| 6 | Final model selection and test evaluation | Completed |
| 7 | Application development and integration | Pending |
| 8 | Final testing and documentation | Pending |

## 3. Completed Work

### Phase 1: Dataset Preparation and Validation

- Selected the BreakHis histopathological image dataset.
- Organized 7,909 images associated with 82 patients.
- Identified eight histopathological subtypes and four magnification levels.
- Generated structured dataset metadata.
- Verified image paths and dataset integrity.
- Verified patient-level separation across the official five folds.
- Prepared patient-disjoint training, validation and testing subsets using Fold 1.

| Dataset subset | Images | Patients |
|---|---:|---:|
| Training | 3,623 | 39 |
| Validation | 1,382 | 15 |
| Testing | 2,904 | 28 |
| Total | 7,909 | 82 |

**Evidence:**

- [Dataset metadata](../metadata/dataset.csv)
- [Dataset validation script](../src/data/validate_dataset.py)
- [Dataset loader](../src/data/breakhis_dataset.py)
- [Dataset splitting script](../src/data/create_fold_split.py)

### Phase 2: Baseline Model Development and Training

- Implemented the ResNet-18 convolutional neural network.
- Configured the model for eight-class classification.
- Initialized the model without pretrained weights.
- Implemented image preprocessing and normalization.
- Used standard cross-entropy loss and the Adam optimizer.
- Completed five training epochs using CPU-based training.

| Metric | Result |
|---|---:|
| Final training accuracy | 73.48% |
| Validation accuracy | 39.15% |
| Validation macro-F1 | 0.250 |
| Test accuracy | 40.84% |
| Test macro-F1 | 0.227 |

**Evidence:**

- [Model architecture](../src/models/resnet18.py)
- [Baseline training script](../src/training/train_baseline.py)
- [Training history](../results/metrics/baseline_pilot.csv)

### Phase 3: Baseline Evaluation and Error Analysis

- Evaluated the baseline model using classification metrics.
- Generated classification reports and confusion matrices.
- Identified major subtype-level classification errors.
- Observed zero validation recall for lobular carcinoma, phyllodes tumor and tubular adenoma.
- Identified class imbalance as a potential contributing factor requiring experimental investigation.

**Major validation errors:**

| Actual subtype | Predicted subtype | Incorrect predictions |
|---|---|---:|
| Lobular carcinoma | Fibroadenoma | 101 |
| Papillary carcinoma | Ductal carcinoma | 127 |
| Tubular adenoma | Ductal carcinoma | 105 |
| Phyllodes tumor | Fibroadenoma | 36 |

**Evidence:**

- [Baseline evaluation script](../src/evaluation/evaluate_baseline.py)
- [Validation analysis script](../src/evaluation/analyze_validation.py)
- [Validation classification report](../results/metrics/validation_results.csv)
- [Validation confusion matrix](../results/metrics/validation_confusion_matrix.csv)
- [Error analysis](../results/metrics/error_analysis.txt)
- [Baseline test results](../results/metrics/baseline_results.csv)

### Phase 4: Class-Weighted Model Training

- Introduced class-weighted cross-entropy loss.
- Assigned greater loss weights to underrepresented training classes.
- Retained the ResNet-18 architecture and existing dataset splits.
- Optimized CPU thread configuration.
- Implemented checkpoint saving and training resumption.
- Completed five training epochs.

| Metric | Result |
|---|---:|
| Final training accuracy | 69.11% |
| Validation accuracy | 32.71% |
| Validation macro-F1 | 0.2368 |
| Total training duration | Approximately 57 minutes |

**Evidence:**

- [Weighted training script](../src/training/train_weighted.py)
- [Weighted training history](../results/metrics/weighted_history.csv)

### Phase 5: Weighted Model Evaluation and Comparison

- Evaluated the weighted model on the validation dataset.
- Generated subtype-level classification metrics.
- Generated a confusion matrix.
- Compared baseline and weighted model performance.

| Metric | Baseline | Weighted |
|---|---:|---:|
| Validation accuracy | 39.15% | 32.71% |
| Validation macro-F1 | 0.250 | 0.237 |
| Validation macro-recall | 0.278 | 0.272 |

**Key findings:**

- Recall improved for four out of eight subtypes.
- Ductal carcinoma recall decreased.
- Three subtypes continued to have zero recall.
- Overall validation accuracy and macro-F1 decreased.
- Class weighting alone was insufficient to resolve the identified classification problems under the tested conditions.

**Evidence:**

- [Weighted evaluation script](../src/evaluation/evaluate_weighted.py)
- [Weighted classification report](../results/metrics/weighted_validation_results.csv)
- [Weighted confusion matrix](../results/metrics/weighted_validation_confusion_matrix.csv)

## 4. Current Research Findings

The experiments demonstrate that improved recognition of individual subtypes does not necessarily result in improved overall classification performance.

The baseline model currently achieves better overall validation performance than the class-weighted model.

The findings are preliminary and limited to a single dataset fold, a single random seed and five training epochs per model. The CPU thread configuration also differed between the experiments.

## 5. Pending Work

### Phase 7: Application Development and Integration

- Develop a user interface for image classification.
- Integrate the selected trained model.
- Implement image uploading and preprocessing.
- Display predicted subtypes and model-estimated probabilities.
- Include a research prototype disclaimer.

### Phase 8: Final Testing and Documentation

- Perform end-to-end application testing.
- Prepare project execution instructions.
- Complete research documentation.
- Prepare the final project report and presentation.

## 6. Final Model Selection and Test Evaluation

**Status:** Completed

The baseline ResNet-18 was selected based on its superior validation accuracy and macro-F1 before weighted model test evaluation.

| Test metric | Baseline | Weighted |
|---|---:|---:|
| Accuracy | 40.84% | 34.64% |
| Macro-F1 | 0.227 | 0.245 |

The weighted model improved test F1-score for five of eight subtypes but reduced overall accuracy.

The baseline remains the selected model.

## 7. Supporting Documentation

- [Research Experiment Log](EXPERIMENT_LOG.md)
- [Model Performance Comparison](MODEL_COMPARISON.md)

The repository's Git commit history, source code, experimental results and locally stored model checkpoints support the traceability of the completed work.

This project is an experimental research prototype and is not validated for clinical diagnosis.

