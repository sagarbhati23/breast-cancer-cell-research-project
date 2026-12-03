from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.data.breakhis_dataset import (
    BreakHisDataset,
    create_transform,
    SUBTYPES,
)
from src.models.resnet18 import create_model

ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "metadata" / "splits"
RESULTS = ROOT / "results" / "metrics"
CHECKPOINT = ROOT / "models" / "resnet18_weighted.pth"

CLASSES = SUBTYPES

torch.set_num_threads(12)
device = torch.device("cpu")

# Load the test dataset
test_df = pd.read_csv(SPLITS / "fold_1_test.csv")

loader = DataLoader(
    BreakHisDataset(test_df, create_transform()),
    batch_size=4,
    shuffle=False,
    num_workers=0,
)

# Load the trained weighted model
model = create_model().to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINT,
        map_location=device,
        weights_only=True,
    )
)

model.eval()

y_true, y_pred = [], []

print(f"Test images: {len(test_df)}")
print("Evaluating weighted ResNet-18...")

# Generate predictions
with torch.inference_mode():
    for i, (images, labels) in enumerate(loader, start=1):
        outputs = model(images.to(device))

        y_true.extend(labels.tolist())
        y_pred.extend(outputs.argmax(1).tolist())

        if i % 25 == 0 or i == len(loader):
            evaluated = min(
                i * loader.batch_size,
                len(test_df)
            )

            print(
                f"Evaluated {evaluated}/{len(test_df)} images "
                f"({evaluated / len(test_df):.1%})",
                flush=True,
            )

RESULTS.mkdir(parents=True, exist_ok=True)

class_indices = list(range(len(CLASSES)))

# Generate classification report
report = classification_report(
    y_true,
    y_pred,
    labels=class_indices,
    target_names=CLASSES,
    output_dict=True,
    zero_division=0,
)

report_df = pd.DataFrame(report).transpose()

report_df.to_csv(
    RESULTS / "weighted_test_results.csv"
)

# Generate confusion matrix
matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=class_indices,
)

matrix_df = pd.DataFrame(
    matrix,
    index=CLASSES,
    columns=CLASSES,
)

matrix_df.to_csv(
    RESULTS / "weighted_test_confusion_matrix.csv"
)

# Calculate overall metrics
accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=class_indices,
    average="macro",
    zero_division=0,
)

# Display results
print("\nWeighted Model Test Results")
print("-" * 50)

print(f"Test accuracy: {accuracy:.2%}")
print(f"Test macro-F1: {macro_f1:.4f}")

print("\nClassification Report:")
print(report_df.round(3).to_string())

print("\nConfusion Matrix:")
print(matrix_df.to_string())

print("\nEvaluation completed successfully.")
print("Results saved to results/metrics/")