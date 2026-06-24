"""
train_mobilenet.py
------------------
Trains a MobileNetV3-Small model (mobile model) on the trash_classification
dataset. Optimised for small size and fast inference.

Usage:
    python src/train_mobilenet.py
"""

import os
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
from tqdm import tqdm

from dataset_loader import get_dataloaders, NUM_CLASSES

# ── Config ────────────────────────────────────────────────────────────────────
EPOCHS       = 15
BATCH_SIZE   = 32
LR           = 1e-3
WEIGHT_DECAY = 1e-4
MODEL_PATH   = os.path.join(os.path.dirname(__file__), "..", "models", "mobilenet_model.pth")
DEVICE       = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_mobilenet(num_classes: int) -> nn.Module:
    """MobileNetV3-Small with a custom classifier head."""
    model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.IMAGENET1K_V1)

    # Replace the classifier (last Linear layer keeps the 1024-dim hidden layer)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)

    return model


def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

    return running_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    running_loss, correct, total = 0.0, 0, 0

    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        _, predicted = outputs.max(1)
        correct += predicted.eq(labels).sum().item()
        total   += labels.size(0)

    return running_loss / total, correct / total


def main():
    os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)

    train_loader, val_loader, _, class_names = get_dataloaders(batch_size=BATCH_SIZE)

    model = build_mobilenet(NUM_CLASSES).to(DEVICE)
    print(f"\nTraining MobileNetV3-Small on {DEVICE}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_acc = 0.0
    history = []

    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()

        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, DEVICE)
        val_loss,   val_acc   = evaluate(model, val_loader, criterion, DEVICE)
        scheduler.step()

        elapsed = time.time() - t0
        history.append({
            "epoch": epoch,
            "train_loss": train_loss, "train_acc": train_acc,
            "val_loss": val_loss,     "val_acc": val_acc,
        })

        print(f"Epoch {epoch:02d}/{EPOCHS} | "
              f"Train loss {train_loss:.4f} acc {train_acc:.4f} | "
              f"Val loss {val_loss:.4f} acc {val_acc:.4f} | "
              f"{elapsed:.1f}s")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save({
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_acc": val_acc,
                "class_names": class_names,
            }, MODEL_PATH)
            print(f"  ✓ Saved best model (val_acc={val_acc:.4f})")

    print(f"\nTraining complete. Best val accuracy: {best_val_acc:.4f}")
    print(f"Model saved to: {MODEL_PATH}")
    return history


if __name__ == "__main__":
    main()
