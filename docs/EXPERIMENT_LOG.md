# Research Experiment Log

## Project Information

- **Project:** Breast Cancer Cell Image Classification for Histopathological Diagnosis
- **Authors:** Sagar Bhati and Om Vinay Saxena
- **Institution:** Galgotias University
- **Dataset:** BreakHis
- **Framework:** PyTorch
- **Last Updated:** 3 December 2026

## 1. Research Objective

To investigate subtype-level classification errors in breast cancer histopathological images and determine whether targeted training interventions can improve the recognition of difficult and underrepresented subtypes without increasing model architectural complexity.

## 2. Experimental Environment

| Component | Specification |
|---|---|
| Operating system | Windows 11 |
| Processor | Intel Core i5-1235U |
| Physical cores | 10 |
| Logical processors | 12 |
| RAM | 16 GB |
| GPU | Intel Iris Xe Graphics |
| Training device | CPU |
| Python | 3.12.10 |
| PyTorch | 2.14.1+cpu |
| Development environment | Visual Studio Code |
| Version control | Git and GitHub |

GPU acceleration was unavailable in the installed PyTorch environment. All model training and evaluation were performed using the CPU.

## 3. Experiment 01: Dataset Preparation and Validation

**Status:** Completed

### Objective

Prepare a reliable dataset for training and evaluating breast cancer subtype classification models while preventing patient-level data leakage.

### Dataset Characteristics

| Property | Value |
|---|---:|
| Total images | 7,909 |
| Patients | 82 |
| Benign images | 2,480 |
| Malignant images | 5,429 |
| Subtypes | 8 |
| Magnification levels | 4 |
| Official dataset folds | 5 |

### Class Distribution

| Subtype | Diagnosis | Images |
|---|---|---:|
| Adenosis | Benign | 444 |
| Fibroadenoma | Benign | 1,014 |
| Phyllodes tumor | Benign | 453 |
| Tubular adenoma | Benign | 569 |
| Ductal carcinoma | Malignant | 3,451 |
| Lobular carcinoma | Malignant | 626 |
| Mucinous carcinoma | Malignant | 792 |
| Papillary carcinoma | Malignant | 560 |
| Total | | 7,909 |

### Procedure

1. Organized the original BreakHis dataset.
2. Extracted image paths, patient identifiers, diagnoses, subtypes and magnification levels.
3. Generated a consolidated metadata CSV file.
4. Verified the existence of all 7,909 image paths.
5. Checked patient-level separation across the five official folds.
6. Created training, validation and testing subsets from Fold 1.

### Final Dataset Split

| Subset | Images | Patients |
|---|---:|---:|
| Training | 3,623 | 39 |
| Validation | 1,382 | 15 |
| Testing | 2,904 | 28 |
| Total | 7,909 | 82 |

### Observations

- No missing image paths were detected.
- No patient overlap was detected between the prepared subsets.
- All eight subtypes were represented.
- The dataset exhibited substantial class imbalance.
- Ductal carcinoma was the largest class.

### Conclusion

The dataset was successfully prepared for patient-disjoint model training and evaluation.

### Supporting Evidence

- [Dataset metadata](../metadata/dataset.csv)
- [Dataset validation](../src/data/validate_dataset.py)
- [Dataset loader](../src/data/breakhis_dataset.py)
- [Dataset splitting](../src/data/create_fold_split.py)
- [Training split](../metadata/splits/fold_1_train.csv)
- [Validation split](../metadata/splits/fold_1_val.csv)
- [Testing split](../metadata/splits/fold_1_test.csv)

## 4. Experiment 02: Baseline ResNet-18 Model

**Status:** Completed

### Objective

Establish a reference classification model against which subsequent training interventions can be evaluated.

### Model Selection

ResNet-18 was selected because it provides a relatively lightweight convolutional neural network architecture suitable for experimentation on CPU-constrained hardware.

The model was initialized from scratch without pretrained weights. Its final classification layer was configured to predict eight histopathological subtypes.

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | ResNet-18 |
| Pretrained weights | None |
| Trainable parameters | 11,180,616 |
| Input image size | 224 x 224 |
| Input channels | 3 (RGB) |
| Output classes | 8 |
| Normalization | ImageNet mean and standard deviation |
| Loss function | Cross-entropy loss |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 4 |
| Epochs | 5 |
| Random seed | 42 |
| Gradient clipping | Maximum norm of 1.0 |
| CPU threads | 4 |
| Dataset fold | Fold 1 |

### Training History

| Epoch | Training loss | Training accuracy | Validation loss | Validation accuracy |
|---:|---:|---:|---:|---:|
| 1 | 1.3078 | 54.26% | 4.2900 | 21.49% |
| 2 | 1.0029 | 64.64% | 3.7335 | 36.90% |
| 3 | 0.8777 | 68.56% | 4.1163 | 18.74% |
| 4 | 0.8224 | 71.71% | 4.1148 | 24.89% |
| 5 | 0.7555 | 73.48% | 4.1106 | 39.15% |

Values are rounded for readability. The original CSV contains the recorded training results.

### Final Evaluation Results

| Metric | Validation | Test |
|---|---:|---:|
| Accuracy | 39.15% | 40.84% |
| Macro-F1 | 0.250 | 0.227 |

### Observations

- Training loss consistently decreased.
- Training accuracy consistently increased.
- Validation accuracy fluctuated substantially.
- A considerable gap existed between training and validation accuracy.
- Several subtypes were poorly recognized.

### Interpretation

The model learned patterns from the training dataset but demonstrated limited generalization to unseen patients. The training-validation performance gap suggests possible overfitting, although additional experiments would be required to establish its causes.

### Supporting Evidence

- [Model architecture](../src/models/resnet18.py)
- [Training script](../src/training/train_baseline.py)
- [Training history](../results/metrics/baseline_pilot.csv)
- [Evaluation script](../src/evaluation/evaluate_baseline.py)
- [Test classification results](../results/metrics/baseline_results.csv)
- [Test confusion matrix](../results/metrics/confusion_matrix.csv)

**Local model checkpoint:** `models/resnet18_baseline.pth`

## 5. Experiment 03: Subtype-Level Error Analysis

**Status:** Completed

### Objective

Identify the specific histopathological subtypes that the baseline model struggles to classify rather than relying exclusively on overall accuracy.

### Methodology

The baseline model was evaluated on the validation dataset using:

- Accuracy
- Precision
- Recall
- F1-score
- Macro-F1
- Confusion matrix

### Baseline Validation Performance

| Subtype | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Adenosis | 0.655 | 0.864 | 0.745 | 132 |
| Ductal carcinoma | 0.529 | 0.731 | 0.613 | 431 |
| Fibroadenoma | 0.175 | 0.199 | 0.186 | 236 |
| Lobular carcinoma | 0.000 | 0.000 | 0.000 | 103 |
| Mucinous carcinoma | 0.353 | 0.344 | 0.349 | 154 |
| Papillary carcinoma | 0.135 | 0.085 | 0.104 | 142 |
| Phyllodes tumor | 0.000 | 0.000 | 0.000 | 60 |
| Tubular adenoma | 0.000 | 0.000 | 0.000 | 124 |

### Major Classification Errors

| Actual subtype | Incorrectly predicted subtype | Images |
|---|---|---:|
| Lobular carcinoma | Fibroadenoma | 101 |
| Papillary carcinoma | Ductal carcinoma | 127 |
| Tubular adenoma | Ductal carcinoma | 105 |
| Phyllodes tumor | Fibroadenoma | 36 |

### Observations

- Three subtypes had zero validation recall.
- Ductal carcinoma achieved considerably better recall than several underrepresented subtypes.
- Some malignant images were incorrectly classified as benign subtypes.
- Overall accuracy alone concealed important subtype-level weaknesses.

### Research Hypothesis

Class imbalance may contribute to poor recognition of underrepresented subtypes.

Increasing their importance in the training loss may improve their classification performance.

This hypothesis requires experimental evaluation. Class imbalance was not established as the sole cause of the observed errors.

### Decision

Introduce class-weighted cross-entropy loss while retaining the same model architecture and dataset splits.

### Supporting Evidence

- [Validation analysis script](../src/evaluation/analyze_validation.py)
- [Validation classification report](../results/metrics/validation_results.csv)
- [Validation confusion matrix](../results/metrics/validation_confusion_matrix.csv)
- [Error analysis record](../results/metrics/error_analysis.txt)

## 6. Experiment 04: CPU Training Optimization

**Status:** Completed

### Objective

Investigate whether changing the number of CPU threads could reduce model training time without requiring GPU acceleration or architectural modifications.

### Methodology

A synthetic training benchmark was conducted using ResNet-18 and a batch of four RGB images of size 224 x 224.

Different PyTorch CPU thread configurations were evaluated.

### Benchmark Results

| CPU threads | Average time per batch |
|---:|---:|
| 4 | 1.2923 seconds |
| 6 | 0.3805 seconds |
| 8 | 0.3213 seconds |
| 10 | 0.3575 seconds |
| 12 | 0.2885 seconds |

The 12-thread configuration was measured in a separate benchmark run.

### Decision

Use 12 CPU threads for the subsequent weighted model training experiment.

Additional implementation improvements included:

- Periodic training progress reporting.
- Estimated remaining training time.
- Epoch-level checkpoint saving.
- Training resumption support.
- Incremental training history saving.

### Limitation

The synthetic benchmark does not represent the complete training workload, which also includes image loading, preprocessing and validation.

The actual weighted model training duration was approximately 57 minutes. The synthetic benchmark therefore did not establish an equivalent improvement in end-to-end training speed.

The difference in CPU thread configuration between the baseline and weighted experiments is also recorded as an experimental limitation.

## 7. Experiment 05: Class-Weighted ResNet-18

**Status:** Completed

### Objective

Investigate whether assigning greater importance to underrepresented classes during training improves their classification performance.

### Proposed Intervention

Standard cross-entropy loss assigns equal weight to individual training samples. Consequently, classes containing more training samples contribute more frequently to the training objective.

Class-weighted cross-entropy modifies the loss contribution of samples according to their class.

The balanced class weights were calculated using:

    w(c) = N / (K * n(c))

Where:

- w(c) = weight assigned to class c
- N = total number of training samples
- K = total number of classes
- n(c) = number of training samples belonging to class c

Weights were calculated exclusively from the training subset.

### Calculated Class Weights

| Subtype | Class weight |
|---|---:|
| Adenosis | 3.7428 |
| Ductal carcinoma | 0.2406 |
| Fibroadenoma | 1.0131 |
| Lobular carcinoma | 2.2758 |
| Mucinous carcinoma | 1.1524 |
| Papillary carcinoma | 1.9776 |
| Phyllodes tumor | 2.8663 |
| Tubular adenoma | 2.3344 |

### Training Configuration

| Parameter | Value |
|---|---|
| Architecture | ResNet-18 |
| Pretrained weights | None |
| Training loss | Class-weighted cross-entropy |
| Validation loss | Standard cross-entropy |
| Optimizer | Adam |
| Learning rate | 0.0001 |
| Batch size | 4 |
| Epochs | 5 |
| Random seed | 42 |
| Gradient clipping | Maximum norm of 1.0 |
| CPU threads | 12 |
| Dataset fold | Fold 1 |
| Checkpoint saving | After each completed epoch |

### Training History

| Epoch | Training loss | Training accuracy | Validation loss | Validation accuracy | Validation macro-F1 | Duration (s) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.7702 | 41.51% | 4.5183 | 12.08% | 0.1074 | 631.5 |
| 2 | 1.4382 | 55.15% | 4.0978 | 35.82% | 0.2223 | 658.5 |
| 3 | 1.2857 | 60.25% | 4.8397 | 21.49% | 0.1514 | 884.2 |
| 4 | 1.1780 | 65.86% | 4.0860 | 28.08% | 0.1764 | 607.6 |
| 5 | 1.0931 | 69.11% | 4.9513 | 32.71% | 0.2368 | 635.2 |

**Total training duration:** 3,417 seconds (56 minutes and 57 seconds).

### Observations

- Training loss consistently decreased.
- Training accuracy consistently increased.
- Validation performance remained unstable.
- Final validation accuracy was lower than the baseline.
- Final validation macro-F1 was lower than the baseline.
- The highest validation accuracy occurred at epoch 2.
- The highest validation macro-F1 occurred at epoch 5.

Training loss values should not be directly compared with the baseline training loss because the two experiments used different loss objectives.

### Supporting Evidence

- [Weighted training script](../src/training/train_weighted.py)
- [Weighted training history](../results/metrics/weighted_history.csv)

**Local checkpoints:**

- `models/resnet18_weighted.pth`
- `models/weighted_resume.pth`

## 8. Experiment 06: Weighted Model Evaluation

**Status:** Completed

### Objective

Determine whether the class-weighted training intervention improved individual subtype recognition and overall classification performance.

### Methodology

The final fifth-epoch weighted model was evaluated using the same 1,382 validation images used for baseline validation.

### Weighted Model Validation Results

| Subtype | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Adenosis | 0.637 | 0.932 | 0.757 | 132 |
| Ductal carcinoma | 0.450 | 0.439 | 0.444 | 431 |
| Fibroadenoma | 0.182 | 0.220 | 0.200 | 236 |
| Lobular carcinoma | 0.000 | 0.000 | 0.000 | 103 |
| Mucinous carcinoma | 0.230 | 0.403 | 0.292 | 154 |
| Papillary carcinoma | 0.224 | 0.183 | 0.202 | 142 |
| Phyllodes tumor | 0.000 | 0.000 | 0.000 | 60 |
| Tubular adenoma | 0.000 | 0.000 | 0.000 | 124 |

### Overall Comparison

| Metric | Baseline | Weighted |
|---|---:|---:|
| Training accuracy | 73.48% | 69.11% |
| Validation accuracy | 39.15% | 32.71% |
| Macro-precision | 0.231 | 0.215 |
| Macro-recall | 0.278 | 0.272 |
| Macro-F1 | 0.250 | 0.237 |
| Weighted-average F1 | 0.344 | 0.298 |

### Comparison of Major Classification Errors

| Misclassification | Baseline | Weighted |
|---|---:|---:|
| Lobular carcinoma to fibroadenoma | 101 | 102 |
| Papillary carcinoma to ductal carcinoma | 127 | 103 |
| Tubular adenoma to ductal carcinoma | 105 | 103 |
| Phyllodes tumor to fibroadenoma | 36 | 42 |

### Findings

- Recall improved for adenosis, fibroadenoma, mucinous carcinoma and papillary carcinoma.
- F1-score improved for three subtypes.
- Ductal carcinoma recall decreased substantially.
- Lobular carcinoma, phyllodes tumor and tubular adenoma continued to have zero recall.
- Overall validation accuracy decreased by approximately 6.44 percentage points.
- Overall validation macro-F1 decreased.
- The intervention did not adequately resolve the original classification errors.

### Experimental Conclusion

Class-weighted cross-entropy produced mixed subtype-level results but did not improve overall validation performance under the tested conditions.

The research hypothesis was therefore not supported as an overall performance improvement, although some individual subtypes benefited in terms of recall.

This is a negative experimental result and provides evidence that class weighting alone was insufficient in the current experimental configuration.

### Supporting Evidence

- [Weighted evaluation script](../src/evaluation/evaluate_weighted.py)
- [Weighted validation results](../results/metrics/weighted_validation_results.csv)
- [Weighted validation confusion matrix](../results/metrics/weighted_validation_confusion_matrix.csv)
- [Detailed model comparison](MODEL_COMPARISON.md)

## Experiment 07: Final Comparative Test Evaluation

**Status:** Completed

Both models were evaluated on 2,904 patient-disjoint test images.

| Metric | Baseline | Weighted |
|---|---:|---:|
| Accuracy | 40.84% | 34.64% |
| Macro-precision | 0.240 | 0.295 |
| Macro-recall | 0.244 | 0.249 |
| Macro-F1 | 0.227 | 0.245 |
| Weighted-average F1 | 0.374 | 0.360 |

The weighted model improved test F1-score for five of eight subtypes.

The baseline remains selected based on validation performance. Test results were not used to revise model selection.

### Supporting Evidence

- [Weighted test evaluation script](../src/evaluation/evaluate_weighted_test.py)
- [Weighted test classification report](../results/metrics/weighted_test_results.csv)
- [Weighted test confusion matrix](../results/metrics/weighted_test_confusion_matrix.csv)

## 9. Experimental Limitations

- Only one of the five official dataset folds was used for model training and evaluation.
- Each model was trained using a single random seed.
- Training was limited to five epochs per model.
- Both models were initialized without pretrained weights.
- Training was constrained by CPU-based hardware.
- CPU thread configurations differed between the two training experiments.
- The causes of individual subtype-level errors have not been conclusively established.
- Baseline test results were examined before final model selection.
- Weighted model test evaluation has been completed.
- No clinical validation has been conducted.

The results should be interpreted as preliminary findings rather than general conclusions about the effectiveness of class weighting.

## 10. Upcoming Experiments and Development

| Activity | Status |
|---|---|
| Final model selection | Completed |
| Final comparative test evaluation | Completed |
| Model integration into an application | Pending |
| End-to-end application testing | Pending |
| Final research documentation | Pending |

## 11. Reproducibility and Evidence

The experiments are supported by:

- Version-controlled source code.
- Dataset metadata and patient-disjoint split files.
- Recorded epoch-wise training histories.
- Classification reports.
- Confusion matrices.
- Locally saved model checkpoints.
- Git commit history.

Future experiments should record their objectives, configuration, results, observations, limitations, supporting files and resulting decisions in this document.

This project is intended for academic research and demonstration purposes only. It is not a clinically validated diagnostic system.
