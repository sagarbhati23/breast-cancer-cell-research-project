
from pathlib import Path
import time

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score

from src.data.breakhis_dataset import (
    BreakHisDataset,
    create_transform,
    SUBTYPES,
)
from src.models.resnet18 import create_model

# Project paths
ROOT = Path(__file__).resolve().parents[2]
SPLITS = ROOT / "metadata" / "splits"
RESULTS = ROOT / "results" / "metrics"
CHECKPOINTS = ROOT / "models"

# Training configuration
BATCH_SIZE = 4
EPOCHS = 5
LEARNING_RATE = 0.0001
CPU_THREADS = 12

torch.manual_seed(42)
torch.set_num_threads(CPU_THREADS)
device = torch.device("cpu")

# Load dataset splits
train_df = pd.read_csv(SPLITS / "fold_1_train.csv")
val_df = pd.read_csv(SPLITS / "fold_1_val.csv")

print(f"Training images: {len(train_df)}", flush=True)
print(f"Validation images: {len(val_df)}", flush=True)
print(f"Device: {device}", flush=True)
print(f"CPU threads: {CPU_THREADS}", flush=True)

# Image preprocessing
transform = create_transform()

train_loader = DataLoader(
    BreakHisDataset(train_df, transform),
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
)

val_loader = DataLoader(
    BreakHisDataset(val_df, transform),
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0,
)

# Initialize model
model = create_model().to(device)

# Calculate class weights
class_counts = train_df["subtype"].value_counts()

weights = torch.tensor(
    [
        len(train_df) / (len(SUBTYPES) * class_counts[subtype])
        for subtype in SUBTYPES
    ],
    dtype=torch.float32,
).to(device)

print("\nClass weights:", flush=True)

for subtype, weight in zip(SUBTYPES, weights):
    print(f"{subtype}: {weight.item():.4f}", flush=True)

# Loss functions and optimizer
criterion = nn.CrossEntropyLoss(weight=weights)
evaluation_criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE,
)

RESULTS.mkdir(parents=True, exist_ok=True)
CHECKPOINTS.mkdir(parents=True, exist_ok=True)

history = []
start_epoch = 0

resume_path = CHECKPOINTS / "weighted_resume.pth"
model_path = CHECKPOINTS / "resnet18_weighted.pth"
history_path = RESULTS / "weighted_history.csv"

# Save checkpoints safely
def save_checkpoint(data, path):
    temporary_path = path.with_suffix(".tmp")
    torch.save(data, temporary_path)
    temporary_path.replace(path)

# Resume previous training if available
if resume_path.exists():
    checkpoint = torch.load(
        resume_path,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])

    history = checkpoint["history"]
    start_epoch = checkpoint["epoch"]

    torch.set_rng_state(checkpoint["rng_state"])

    print(
        f"\nResuming after epoch {start_epoch}",
        flush=True,
    )

    pd.DataFrame(history).to_csv(history_path, index=False)
    save_checkpoint(model.state_dict(), model_path)

# Training loop
try:
    for epoch in range(start_epoch, EPOCHS):
        start = time.time()

        model.train()

        train_loss = 0.0
        train_weight_sum = 0.0
        train_true, train_pred = [], []

        print(f"\nStarting epoch {epoch + 1}/{EPOCHS}")

        for batch_idx, (images, labels) in enumerate(
            train_loader, start=1
        ):
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0,
            )

            optimizer.step()

            batch_weight = weights[labels].sum().item()

            train_loss += loss.item() * batch_weight
            train_weight_sum += batch_weight

            train_true.extend(labels.tolist())
            train_pred.extend(outputs.argmax(1).tolist())

            # Display progress every 25 batches
            if batch_idx % 25 == 0 or batch_idx == len(train_loader):
                elapsed = time.time() - start
                progress = batch_idx / len(train_loader)
                remaining = (elapsed / progress) - elapsed

                print(
                    f"\rEpoch {epoch + 1}/{EPOCHS} | "
                    f"Batch {batch_idx}/{len(train_loader)} | "
                    f"Progress: {progress:.1%} | "
                    f"ETA: {remaining / 60:.1f} min",
                    end="",
                    flush=True,
                )

        # Validation
        print("\nValidating...", flush=True)

        model.eval()

        val_loss = 0.0
        val_true, val_pred = [], []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)

                outputs = model(images)
                loss = evaluation_criterion(outputs, labels)

                val_loss += loss.item() * labels.size(0)

                val_true.extend(labels.tolist())
                val_pred.extend(outputs.argmax(1).tolist())

        # Calculate epoch metrics
        row = {
            "epoch": epoch + 1,
            "train_weighted_loss": train_loss / train_weight_sum,
            "train_accuracy": float(
                accuracy_score(train_true, train_pred)
            ),
            "val_loss": val_loss / len(val_df),
            "val_accuracy": float(
                accuracy_score(val_true, val_pred)
            ),
            "val_macro_f1": float(
                f1_score(
                    val_true,
                    val_pred,
                    labels=list(range(len(SUBTYPES))),
                    average="macro",
                    zero_division=0,
                )
            ),
            "seconds": round(time.time() - start, 1),
        }

        history.append(row)

        # Save resumable checkpoint
        save_checkpoint(
            {
                "epoch": epoch + 1,
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "history": history,
                "rng_state": torch.get_rng_state(),
            },
            resume_path,
        )

        # Save metrics and model weights
        pd.DataFrame(history).to_csv(
            history_path,
            index=False,
        )

        save_checkpoint(
            model.state_dict(),
            model_path,
        )

        print(f"\nEpoch {epoch + 1} completed.")
        print(f"Training accuracy: {row['train_accuracy']:.2%}")
        print(f"Validation accuracy: {row['val_accuracy']:.2%}")
        print(f"Validation macro-F1: {row['val_macro_f1']:.4f}")
        print(f"Epoch time: {row['seconds'] / 60:.2f} minutes")
        print("Checkpoint saved successfully.", flush=True)

    print("\nWeighted training complete.", flush=True)
    print("Metrics and model saved successfully.", flush=True)

except KeyboardInterrupt:
    print("\nTraining interrupted.", flush=True)
    print(
        "Run the same command again to resume "
        "from the last saved epoch.",
        flush=True,
    )
