"""
compare_models.py
-----------------
Loads both saved models and prints a side-by-side comparison table including:
  - Test accuracy, F1-score
  - Model size on disk (MB)
  - Parameter count
  - Inference speed (ms / image)

Usage:
    python src/compare_models.py
"""

import os
import torch

from evaluate import evaluate_model, load_model, MODEL_REGISTRY

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")


def get_model_size_mb(path: str) -> float:
    """Returns .pth file size in megabytes."""
    return os.path.getsize(path) / (1024 ** 2)


def get_param_count(model) -> int:
    return sum(p.numel() for p in model.parameters())


def main():
    print("\n" + "=" * 60)
    print("  MODEL COMPARISON — Waste Classification")
    print("=" * 60)

    results = {}
    param_counts = {}
    sizes_mb = {}

    for name, (builder, filename) in MODEL_REGISTRY.items():
        path = os.path.join(MODELS_DIR, filename)
        if not os.path.exists(path):
            print(f"[SKIP] {name}: model file not found at {path}")
            print(f"       Run train_{name.replace('net','net')}.py first.\n")
            continue

        # Run full evaluation
        metrics = evaluate_model(name)
        results[name] = metrics

        # Model size
        sizes_mb[name] = get_model_size_mb(path)

        # Param count
        model = load_model(name)
        param_counts[name] = get_param_count(model)

    if len(results) < 2:
        print("\nTrain both models first to see the comparison.")
        return

    # ── Print comparison table ────────────────────────────────────────────────
    r = results["resnet"]
    m = results["mobilenet"]

    print("\n\n" + "=" * 60)
    print(f"  {'Metric':<22} {'ResNet50':>15} {'MobileNetV3-S':>15}")
    print("=" * 60)
    print(f"  {'Accuracy':<22} {r['accuracy']*100:>14.2f}% {m['accuracy']*100:>14.2f}%")
    print(f"  {'F1-Score (weighted)':<22} {r['f1']:>15.4f} {m['f1']:>15.4f}")
    print(f"  {'Precision':<22} {r['precision']:>15.4f} {m['precision']:>15.4f}")
    print(f"  {'Recall':<22} {r['recall']:>15.4f} {m['recall']:>15.4f}")
    print(f"  {'Inference (ms/img)':<22} {r['inference_ms']:>14.2f}  {m['inference_ms']:>14.2f} ")
    print(f"  {'Model size (MB)':<22} {sizes_mb['resnet']:>14.1f}  {sizes_mb['mobilenet']:>14.1f} ")
    print(f"  {'Parameters':<22} {param_counts['resnet']:>15,} {param_counts['mobilenet']:>15,}")
    print("=" * 60)

    # ── Verdict ───────────────────────────────────────────────────────────────
    acc_winner  = "ResNet50" if r["accuracy"] > m["accuracy"] else "MobileNetV3-S"
    size_winner = "MobileNetV3-S" if sizes_mb["mobilenet"] < sizes_mb["resnet"] else "ResNet50"
    speed_winner = "MobileNetV3-S" if m["inference_ms"] < r["inference_ms"] else "ResNet50"

    print(f"\n  Best accuracy  → {acc_winner}")
    print(f"  Smallest model → {size_winner} ({min(sizes_mb.values()):.1f} MB)")
    print(f"  Fastest model  → {speed_winner} ({min(r['inference_ms'], m['inference_ms']):.2f} ms/img)")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
