"""
export_mobile.py
----------------
Exports the trained MobileNetV3-Small model to:
  1. ONNX format       → models/mobilenet_model.onnx
  2. TorchScript       → models/mobilenet_model_scripted.pt

These formats can be deployed on:
  - Smartphones (via ONNX Runtime Mobile / CoreML / TFLite converters)
  - Edge devices and Raspberry Pi

Usage:
    python src/export_mobile.py
"""

import os
import torch

from dataset_loader import NUM_CLASSES
from evaluate import build_mobilenet

DEVICE     = torch.device("cpu")   # Export on CPU for maximum compatibility
MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
PTH_PATH   = os.path.join(MODELS_DIR, "mobilenet_model.pth")
ONNX_PATH  = os.path.join(MODELS_DIR, "mobilenet_model.onnx")
TS_PATH    = os.path.join(MODELS_DIR, "mobilenet_model_scripted.pt")


def load_model():
    if not os.path.exists(PTH_PATH):
        raise FileNotFoundError(f"Model not found: {PTH_PATH}\nRun train_mobilenet.py first.")

    checkpoint = torch.load(PTH_PATH, map_location=DEVICE)
    model = build_mobilenet(NUM_CLASSES)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(DEVICE)
    model.eval()
    print(f"Loaded MobileNetV3-Small from {PTH_PATH}")
    return model


def export_onnx(model):
    dummy_input = torch.randn(1, 3, 224, 224)

    torch.onnx.export(
        model,
        dummy_input,
        ONNX_PATH,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=["image"],
        output_names=["logits"],
        dynamic_axes={"image": {0: "batch_size"}, "logits": {0: "batch_size"}},
    )
    size_mb = os.path.getsize(ONNX_PATH) / (1024 ** 2)
    print(f"ONNX export  → {ONNX_PATH}  ({size_mb:.1f} MB)")


def export_torchscript(model):
    scripted = torch.jit.script(model)
    scripted.save(TS_PATH)
    size_mb = os.path.getsize(TS_PATH) / (1024 ** 2)
    print(f"TorchScript  → {TS_PATH}  ({size_mb:.1f} MB)")


def main():
    os.makedirs(MODELS_DIR, exist_ok=True)
    model = load_model()

    print("\nExporting …")
    export_onnx(model)
    export_torchscript(model)

    print("\nDone. Deployment-ready models:")
    for path in [ONNX_PATH, TS_PATH]:
        size_mb = os.path.getsize(path) / (1024 ** 2)
        print(f"  {path}  ({size_mb:.1f} MB)")


if __name__ == "__main__":
    main()
