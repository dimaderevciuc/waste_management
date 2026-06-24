"""
evaluate.py
-----------
Evaluates a saved model on the test split and prints:
  - Accuracy, Precision, Recall, F1-score
  - Per-class report
  - Confusion matrix (saved as PNG)

Usage:
    python src/evaluate.py --model resnet
    python src/evaluate.py --model mobilenet
"""

import os
import argparse
import time

import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from torchvision import models

from dataset_loader import get_dataloaders, NUM_CLASSES, CLASS_NAMES

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


# ── Model builders (must match train scripts) ─────────────────────────────────
def build_resnet(num_classes):
    model = models.resnet50(weights=None)
    in_features = model.fc.in_features
    model.fc = nn.Sequential(nn.Dropout(0.4), nn.Linear(in_features, num_classes))
    return model


def build_mobilenet(num_classes):
    model = models.mobilenet_v3_small(weights=None)
    in_features = model.classifier[-1].in_features
    model.classifier[-1] = nn.Linear(in_features, num_classes)
    return model


MODEL_REGISTRY = {
    "resnet":    (build_resnet,    "resnet_model.pth"),
    "mobilenet": (build_mobilenet, "mobilenet_model.pth"),
}


def load_model(name: str):
    builder, filename = MODEL_REGISTRY[name]
    path = os.path.join(MODELS_DIR, filename)
    checkpoint = torch.load(path, map_location=DEVICE)

    model = builder(NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    print(f"Loaded {name} from {path}  (saved at epoch {checkpoint['epoch']}, "
          f"val_acc={checkpoint['val_acc']:.4f})")
    return model


@torch.no_grad()
def get_predictions(model, loader):
    all_labels, all_preds = [], []

    for images, labels in loader:
        images = images.to(DEVICE)
        outputs = model(images)
        _, predicted = outputs.max(1)
        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(predicted.cpu().numpy())

    return np.array(all_labels), np.array(all_preds)


def measure_inference_time(model, loader, n_batches=10):
    """Returns average inference time per image in milliseconds."""
    model.eval()
    times = []

    with torch.no_grad():
        for i, (images, _) in enumerate(loader):
            if i >= n_batches:
                break
            images = images.to(DEVICE)
            t0 = time.perf_counter()
            _ = model(images)
            t1 = time.perf_counter()
            times.append((t1 - t0) / images.size(0) * 1000)  # ms per image

    return float(np.mean(times))


def plot_confusion_matrix(y_true, y_pred, class_names, title, save_path):
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=class_names, yticklabels=class_names)
    plt.title(title)
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(save_path, dpi=120)
    plt.close()
    print(f"Confusion matrix saved → {save_path}")


def evaluate_model(name: str):
    _, _, test_loader, _ = get_dataloaders(batch_size=32)

    model = load_model(name)
    y_true, y_pred = get_predictions(model, test_loader)
    ms_per_image   = measure_inference_time(model, test_loader)

    # ── Metrics ───────────────────────────────────────────────────────────────
    acc  = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec  = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1   = f1_score(y_true, y_pred, average="weighted", zero_division=0)

    print(f"\n{'='*50}")
    print(f"  Results for: {name.upper()}")
    print(f"{'='*50}")
    print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-score  : {f1:.4f}")
    print(f"  Inference : {ms_per_image:.2f} ms / image")
    print(f"\nPer-class report:\n")
    print(classification_report(y_true, y_pred, target_names=CLASS_NAMES, zero_division=0))

    # ── Confusion matrix ──────────────────────────────────────────────────────
    cm_path = os.path.join(MODELS_DIR, f"{name}_confusion_matrix.png")
    plot_confusion_matrix(y_true, y_pred, CLASS_NAMES,
                          title=f"Confusion Matrix – {name.capitalize()}",
                          save_path=cm_path)

    return {
        "name": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "inference_ms": ms_per_image,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["resnet", "mobilenet"], required=True,
                        help="Which model to evaluate")
    args = parser.parse_args()
    evaluate_model(args.model)
