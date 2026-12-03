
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
CHECKPOINTS = ROOT / "models"

torch.set_num_threads(12)
device = torch.device("cpu")

# Load validation dataset
val_df = pd.read_csv(SPLITS / "fold_1_val.csv")

val_loader = DataLoader(
    BreakHisDataset(val_df, create_transform()),
    batch_size=4,
    shuffle=False,
    num_workers=0,
)

# Load trained weighted model
model = create_model().to(device)

model.load_state_dict(
    torch.load(
        CHECKPOINTS / "resnet18_weighted.pth",
        map_location=device,
        weights_only=True,
    )
)

model.eval()

y_true = []
y_pred = []

print(f"Validation images: {len(val_df)}")
print("Evaluating weighted model...", flush=True)

# Generate predictions
with torch.inference_mode():
    for batch_idx, (images, labels) in enumerate(
        val_loader, start=1
    ):
        outputs = model(images.to(device))

        y_true.extend(labels.tolist())
        y_pred.extend(outputs.argmax(1).tolist())

        if batch_idx % 25 == 0 or batch_idx == len(val_loader):
            print(
                f"\rProgress: "
                f"{batch_idx / len(val_loader):.1%}",
                end="",
                flush=True,
            )

labels = list(range(len(SUBTYPES)))

# Calculate classification metrics
report = classification_report(
    y_true,
    y_pred,
    labels=labels,
    target_names=SUBTYPES,
    output_dict=True,
    zero_division=0,
)

matrix = confusion_matrix(
    y_true,
    y_pred,
    labels=labels,
)

accuracy = accuracy_score(y_true, y_pred)

macro_f1 = f1_score(
    y_true,
    y_pred,
    labels=labels,
    average="macro",
    zero_division=0,
)

# Save classification report
RESULTS.mkdir(parents=True, exist_ok=True)

pd.DataFrame(report).transpose().to_csv(
    RESULTS / "weighted_validation_results.csv"
)

# Save confusion matrix
pd.DataFrame(
    matrix,
    index=SUBTYPES,
    columns=SUBTYPES,
).to_csv(
    RESULTS / "weighted_validation_confusion_matrix.csv"
)

# Display final results
print("\n\nWeighted model validation results")
print(f"Accuracy: {accuracy:.2%}")
print(f"Macro-F1: {macro_f1:.4f}")

print(
    classification_report(
        y_true,
        y_pred,
        labels=labels,
        target_names=SUBTYPES,
        zero_division=0,
    )
)

print("Confusion matrix:")
print(
    pd.DataFrame(
        matrix,
        index=SUBTYPES,
        columns=SUBTYPES,
    ).to_string()
)

print("\nEvaluation complete. Results saved.")
