# Comparative Analysis of Baseline and Class-Weighted ResNet-18 Models

## Project Information

- **Project:** Breast Cancer Cell Image Classification for Histopathological Diagnosis
- **Authors:** Sagar Bhati and Om Vinay Saxena
- **Institution:** Galgotias University
- **Dataset:** BreakHis
- **Last Updated:** 3 December 2026

## 1. Purpose of Comparison

The purpose of this experiment is to determine whether class-weighted cross-entropy improves the recognition of underrepresented breast cancer histopathological subtypes compared with standard cross-entropy.

The comparison focuses on both overall classification performance and individual subtype-level performance.

## 2. Models Under Comparison

### Model A: Baseline ResNet-18

The baseline model uses standard cross-entropy loss, assigning equal loss weight to each training sample.

It serves as the reference model for evaluating subsequent experimental interventions.

### Model B: Class-Weighted ResNet-18

The weighted model uses class-weighted cross-entropy loss, assigning greater importance to underrepresented classes during training.

The intervention was introduced after baseline error analysis revealed poor recognition of several histopathological subtypes.

## 3. Experimental Configuration

| Parameter | Baseline Model | Weighted Model |
|---|---|---|
| Architecture | ResNet-18 | ResNet-18 |
| Pretrained weights | None | None |
| Parameters | 11,180,616 | 11,180,616 |
| Input dimensions | 224 x 224 x 3 | 224 x 224 x 3 |
| Output classes | 8 | 8 |
| Training loss | Standard cross-entropy | Weighted cross-entropy |
| Validation loss | Standard cross-entropy | Standard cross-entropy |
| Optimizer | Adam | Adam |
| Learning rate | 0.0001 | 0.0001 |
| Batch size | 4 | 4 |
| Training epochs | 5 | 5 |
| Random seed | 42 | 42 |
| CPU threads | 4 | 12 |
| Training images | 3,623 | 3,623 |
| Validation images | 1,382 | 1,382 |
| Dataset fold | Fold 1 | Fold 1 |
| Training device | CPU | CPU |

Both models use the same architecture, preprocessing pipeline and patient-disjoint dataset splits. CPU thread configurations differ between the experiments.

## 4. Epoch-Wise Performance Comparison

### Training Accuracy

| Epoch | Baseline | Weighted |
|---:|---:|---:|
| 1 | 54.26% | 41.51% |
| 2 | 64.64% | 55.15% |
| 3 | 68.56% | 60.25% |
| 4 | 71.71% | 65.86% |
| 5 | 73.48% | 69.11% |

### Validation Accuracy

| Epoch | Baseline | Weighted |
|---:|---:|---:|
| 1 | 21.49% | 12.08% |
| 2 | 36.90% | 35.82% |
| 3 | 18.74% | 21.49% |
| 4 | 24.89% | 28.08% |
| 5 | 39.15% | 32.71% |

### Observations

- Both models demonstrated increasing training accuracy.
- Validation accuracy fluctuated across epochs.
- The baseline achieved its highest validation accuracy at epoch 5.
- The weighted model achieved its highest validation accuracy at epoch 2.
- The weighted model achieved its highest validation macro-F1 at epoch 5.
- Final fifth-epoch checkpoints were used for the comparison.

## 5. Overall Validation Performance

| Metric | Baseline | Weighted | Better Model |
|---|---:|---:|---|
| Training accuracy | 73.48% | 69.11% | Baseline |
| Validation accuracy | 39.15% | 32.71% | Baseline |
| Validation loss | 4.1106 | 4.9513 | Baseline |
| Macro-precision | 0.231 | 0.215 | Baseline |
| Macro-recall | 0.278 | 0.272 | Baseline |
| Macro-F1 | 0.250 | 0.237 | Baseline |
| Weighted-average F1 | 0.344 | 0.298 | Baseline |

### Interpretation

The weighted model demonstrated a reduction of approximately 6.44 percentage points in validation accuracy and 0.013 in macro-F1.

Macro-F1 is particularly relevant because it assigns equal importance to the F1-score of every subtype, regardless of class frequency.

The baseline performed better on both overall validation accuracy and macro-F1.

## 6. Subtype-Level Performance Comparison

### Precision

| Subtype | Baseline | Weighted |
|---|---:|---:|
| Adenosis | 0.655 | 0.637 |
| Ductal carcinoma | 0.529 | 0.450 |
| Fibroadenoma | 0.175 | 0.182 |
| Lobular carcinoma | 0.000 | 0.000 |
| Mucinous carcinoma | 0.353 | 0.230 |
| Papillary carcinoma | 0.135 | 0.224 |
| Phyllodes tumor | 0.000 | 0.000 |
| Tubular adenoma | 0.000 | 0.000 |

### Recall

| Subtype | Baseline | Weighted | Change (percentage points) |
|---|---:|---:|---:|
| Adenosis | 86.36% | 93.18% | +6.82 |
| Ductal carcinoma | 73.09% | 43.85% | -29.24 |
| Fibroadenoma | 19.92% | 22.03% | +2.11 |
| Lobular carcinoma | 0.00% | 0.00% | 0.00 |
| Mucinous carcinoma | 34.42% | 40.26% | +5.84 |
| Papillary carcinoma | 8.45% | 18.31% | +9.86 |
| Phyllodes tumor | 0.00% | 0.00% | 0.00 |
| Tubular adenoma | 0.00% | 0.00% | 0.00 |

### F1-Score

| Subtype | Baseline | Weighted | Outcome |
|---|---:|---:|---|
| Adenosis | 0.745 | 0.757 | Improved |
| Ductal carcinoma | 0.613 | 0.444 | Decreased |
| Fibroadenoma | 0.186 | 0.200 | Improved |
| Lobular carcinoma | 0.000 | 0.000 | Unchanged |
| Mucinous carcinoma | 0.349 | 0.292 | Decreased |
| Papillary carcinoma | 0.104 | 0.202 | Improved |
| Phyllodes tumor | 0.000 | 0.000 | Unchanged |
| Tubular adenoma | 0.000 | 0.000 | Unchanged |

### Subtype-Level Findings

- Recall improved for four subtypes.
- F1-score improved for three subtypes.
- Papillary carcinoma demonstrated the largest recall improvement.
- Ductal carcinoma demonstrated a substantial recall reduction.
- Mucinous carcinoma recall improved, but its precision and F1-score decreased.
- Lobular carcinoma, phyllodes tumor and tubular adenoma remained unrecognized in terms of validation recall.

These findings demonstrate why multiple evaluation metrics are necessary when assessing an imbalanced multiclass classification problem.

## 7. Confusion Matrix Analysis

### Class Abbreviations

| Abbreviation | Subtype |
|---|---|
| A | Adenosis |
| DC | Ductal carcinoma |
| F | Fibroadenoma |
| LC | Lobular carcinoma |
| MC | Mucinous carcinoma |
| PC | Papillary carcinoma |
| PT | Phyllodes tumor |
| TA | Tubular adenoma |

Rows represent actual classes, and columns represent predicted classes. Diagonal entries represent correct classifications.

### Baseline Validation Confusion Matrix

| Actual / Predicted | A | DC | F | LC | MC | PC | PT | TA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 114 | 1 | 0 | 0 | 14 | 0 | 3 | 0 |
| DC | 0 | 315 | 37 | 8 | 60 | 10 | 1 | 0 |
| F | 38 | 40 | 47 | 0 | 17 | 44 | 39 | 11 |
| LC | 0 | 2 | 101 | 0 | 0 | 0 | 0 | 0 |
| MC | 20 | 6 | 45 | 2 | 53 | 4 | 4 | 20 |
| PC | 0 | 127 | 0 | 0 | 2 | 12 | 1 | 0 |
| PT | 2 | 0 | 36 | 0 | 4 | 5 | 0 | 13 |
| TA | 0 | 105 | 3 | 2 | 0 | 14 | 0 | 0 |

### Weighted Validation Confusion Matrix

| Actual / Predicted | A | DC | F | LC | MC | PC | PT | TA |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | 123 | 0 | 0 | 0 | 8 | 1 | 0 | 0 |
| DC | 4 | 189 | 42 | 9 | 166 | 21 | 0 | 0 |
| F | 45 | 20 | 52 | 0 | 21 | 50 | 43 | 5 |
| LC | 0 | 1 | 102 | 0 | 0 | 0 | 0 | 0 |
| MC | 19 | 4 | 38 | 3 | 62 | 9 | 0 | 19 |
| PC | 2 | 103 | 1 | 0 | 6 | 26 | 4 | 0 |
| PT | 0 | 0 | 42 | 0 | 4 | 2 | 0 | 12 |
| TA | 0 | 103 | 8 | 3 | 3 | 7 | 0 | 0 |

## 8. Analysis of Targeted Classification Errors

| Actual subtype | Predicted subtype | Baseline errors | Weighted errors | Change |
|---|---|---:|---:|---:|
| Lobular carcinoma | Fibroadenoma | 101 | 102 | +1 |
| Papillary carcinoma | Ductal carcinoma | 127 | 103 | -24 |
| Tubular adenoma | Ductal carcinoma | 105 | 103 | -2 |
| Phyllodes tumor | Fibroadenoma | 36 | 42 | +6 |

### Interpretation

The class-weighted intervention reduced the number of papillary carcinoma images incorrectly classified as ductal carcinoma.

However, it did not resolve the classification errors involving lobular carcinoma, phyllodes tumor and tubular adenoma.

An additional substantial change was observed in ductal carcinoma images incorrectly classified as mucinous carcinoma, increasing from 60 to 166 images.

The intervention therefore altered the distribution of classification errors rather than consistently eliminating them.

## 9. Research Hypothesis Evaluation

### Hypothesis

Increasing the loss contribution of underrepresented histopathological subtypes may improve their recognition and overall balanced classification performance.

### Experimental Outcome

The hypothesis received partial support at the individual subtype recall level but was not supported at the overall macro-F1 level.

Class weighting improved recall for four subtypes but reduced overall validation accuracy and macro-F1.

Three subtypes continued to have zero recall.

### Conclusion

Class-weighted cross-entropy alone was insufficient to resolve the identified subtype-level classification problems under the current experimental conditions.

This finding does not establish that class weighting is ineffective in general. Additional experiments would be required to investigate alternative configurations and training strategies.

## 10. Final Model Selection

### Proposed Selection Criteria

Primary criterion:

- Validation macro-F1.

Secondary criteria:

- Validation accuracy.
- Subtype-level recall and F1-score.
- Distribution of classification errors.

### Recommended Model

**Baseline ResNet-18**

### Justification

- Higher validation macro-F1.
- Higher validation accuracy.
- Higher macro-precision and macro-recall.
- Higher weighted-average F1.
- Better overall performance under the evaluated configuration.

The baseline is the recommended candidate among the two existing models. This recommendation does not imply that its absolute performance is adequate for clinical use.

**Selection status:** Completed. Baseline ResNet-18 selected based on validation performance.

## 11. Test Evaluation Status

| Metric | Baseline | Weighted |
|---|---:|---:|
| Test images | 2,904 | 2,904 |
| Test accuracy | 40.84% | 34.64% |
| Test macro-F1 | 0.227 | 0.245 |

Baseline test results were examined during an earlier development phase. Consequently, the test set cannot be described as completely untouched throughout the research process.

Any subsequent comparative test evaluation should be conducted after fixing the model selection decision and should not be used to revise that decision.

### Final Test Findings

| Subtype | Baseline F1 | Weighted F1 |
|---|---:|---:|
| Adenosis | 0.225 | 0.313 |
| Ductal carcinoma | 0.708 | 0.635 |
| Fibroadenoma | 0.332 | 0.218 |
| Lobular carcinoma | 0.005 | 0.072 |
| Mucinous carcinoma | 0.107 | 0.109 |
| Papillary carcinoma | 0.114 | 0.165 |
| Phyllodes tumor | 0.063 | 0.205 |
| Tubular adenoma | 0.257 | 0.245 |

The weighted model improved test macro-F1 but reduced overall test accuracy. This indicates an observed trade-off between overall accuracy and balanced subtype recognition.

The baseline remains the selected model because model selection was based on validation results.

### Supporting Evidence

- [Weighted test evaluation](../src/evaluation/evaluate_weighted_test.py)
- [Weighted test results](../results/metrics/weighted_test_results.csv)
- [Weighted test confusion matrix](../results/metrics/weighted_test_confusion_matrix.csv)

## 12. Experimental Limitations

- Single-fold evaluation.
- Single random seed.
- Limited training duration of five epochs per model.
- No pretrained model weights.
- CPU-based computational constraints.
- Different CPU thread configurations.
- Limited generalization to unseen patients.
- No repeated trials or statistical significance testing.
- No established causal explanation for individual classification errors.
- Earlier examination of baseline test results.
- No clinical validation.

The comparison represents a preliminary experimental investigation rather than a definitive assessment of breast cancer classification methods.

## 13. Potential Future Improvements

The following approaches may be investigated in future experiments:

- Transfer learning using pretrained CNN architectures.
- Data augmentation.
- Balanced sampling.
- Focal loss.
- Histopathological stain normalization.
- Magnification-aware training.
- Extended training with validation-based checkpoint selection.
- Explainability using Grad-CAM.
- Evaluation across all five official dataset folds.

These approaches have not been implemented or evaluated as part of the current comparison.

## 14. Supporting Experimental Evidence

### Baseline Model

- [Model architecture](../src/models/resnet18.py)
- [Baseline training script](../src/training/train_baseline.py)
- [Baseline training history](../results/metrics/baseline_pilot.csv)
- [Baseline validation results](../results/metrics/validation_results.csv)
- [Baseline validation confusion matrix](../results/metrics/validation_confusion_matrix.csv)
- [Baseline test results](../results/metrics/baseline_results.csv)
- [Baseline test confusion matrix](../results/metrics/confusion_matrix.csv)

### Weighted Model

- [Weighted training script](../src/training/train_weighted.py)
- [Weighted training history](../results/metrics/weighted_history.csv)
- [Weighted evaluation script](../src/evaluation/evaluate_weighted.py)
- [Weighted validation results](../results/metrics/weighted_validation_results.csv)
- [Weighted validation confusion matrix](../results/metrics/weighted_validation_confusion_matrix.csv)

### Additional Documentation

- [Project Progress Report](PROJECT_PROGRESS.md)
- [Research Experiment Log](EXPERIMENT_LOG.md)
- [Baseline Error Analysis](../results/metrics/error_analysis.txt)

## 15. Final Summary

The experimental comparison established that class weighting produced mixed subtype-level improvements but failed to improve overall balanced classification performance.

The baseline ResNet-18 remains the preferred candidate among the two evaluated models.

The results highlight the importance of subtype-level error analysis, balanced evaluation metrics and experimental validation when developing classification systems for imbalanced histopathological datasets.

This project is intended exclusively for academic research and demonstration purposes and is not a clinically validated diagnostic system.
