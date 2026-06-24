"""
predict.py
----------
Runs inference on a single image using a saved model.

Usage:
    python src/predict.py --image path/to/image.jpg --model resnet
    python src/predict.py --image path/to/image.jpg --model mobilenet
"""

import os
import argparse
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from PIL import Image

from dataset_loader import CLASS_NAMES, NUM_CLASSES, IMAGENET_MEAN, IMAGENET_STD

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

# ── Pre-processing (eval mode, no augmentation) ───────────────────────────────
predict_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


def load_model(name: str):
    from evaluate import build_resnet, build_mobilenet, MODEL_REGISTRY
    builder, filename = MODEL_REGISTRY[name]
    path = os.path.join(MODELS_DIR, filename)

    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}\nRun train_{name}.py first.")

    checkpoint = torch.load(path, map_location=DEVICE)
    model = builder(NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    return model


def predict(image_path: str, model_name: str = "mobilenet"):
    """
    Predicts the waste class of a single image.

    Returns
    -------
    dict with keys: predicted_class, confidence, all_probabilities, inference_ms
    """
    # Load and preprocess image
    image = Image.open(image_path).convert("RGB")
    tensor = predict_transform(image).unsqueeze(0).to(DEVICE)  # (1, 3, 224, 224)

    model = load_model(model_name)

    # Inference
    t0 = time.perf_counter()
    with torch.no_grad():
        logits = model(tensor)
        probs  = F.softmax(logits, dim=1).squeeze(0)
    t1 = time.perf_counter()

    inference_ms = (t1 - t0) * 1000
    confidence, pred_idx = probs.max(0)
    predicted_class = CLASS_NAMES[pred_idx.item()]

    return {
        "predicted_class": predicted_class,
        "confidence": confidence.item(),
        "all_probabilities": {cls: probs[i].item() for i, cls in enumerate(CLASS_NAMES)},
        "inference_ms": inference_ms,
    }


def main():
    parser = argparse.ArgumentParser(description="Predict waste class from an image.")
    parser.add_argument("--image", required=True, help="Path to input image")
    parser.add_argument("--model", choices=["resnet", "mobilenet"], default="mobilenet",
                        help="Which model to use (default: mobilenet)")
    args = parser.parse_args()

    result = predict(args.image, args.model)

    print(f"\nModel      : {args.model.upper()}")
    print(f"Image      : {args.image}")
    print(f"Prediction : {result['predicted_class'].capitalize()}")
    print(f"Confidence : {result['confidence']*100:.1f}%")
    print(f"Inference  : {result['inference_ms']:.1f} ms")
    print("\nAll class probabilities:")
    for cls, prob in sorted(result["all_probabilities"].items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 30)
        print(f"  {cls:<10} {prob*100:5.1f}%  {bar}")


if __name__ == "__main__":
    main()
