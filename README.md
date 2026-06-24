# Waste Classification AI

Classifies waste images into 5 categories using two PyTorch models:
a heavy **ResNet50** (max accuracy) and a lightweight **MobileNetV3-Small** (fast & small).

## Dataset
[ethanwan/trash_classification](https://huggingface.co/datasets/ethanwan/trash_classification)

| Split      | Images |
|------------|--------|
| Train      | 456    |
| Validation | 133    |
| Test       | 68     |

**Classes:** `glass` · `metal` · `paper` · `plastic` · `trash`

---

## Setup

```bash
pip install -r requirements.txt
```

---

## Workflow

### 1 — Train models

```bash
python src/train_resnet.py       # Heavy model  → models/resnet_model.pth
python src/train_mobilenet.py    # Mobile model → models/mobilenet_model.pth
```

### 2 — Evaluate

```bash
python src/evaluate.py --model resnet
python src/evaluate.py --model mobilenet
```

### 3 — Compare

```bash
python src/compare_models.py
```

### 4 — Predict a single image

```bash
python src/predict.py --image path/to/image.jpg --model mobilenet
```

Example output:
```
Prediction : Plastic
Confidence : 92.3%
Inference  : 8.1 ms
```

### 5 — Export mobile model

```bash
python src/export_mobile.py
# → models/mobilenet_model.onnx
# → models/mobilenet_model_scripted.pt
```

---

## Project structure

```
waste-classification-ai/
├── models/                      # Saved .pth, .onnx, .pt files
├── notebooks/experiments.ipynb  # Interactive exploration
├── src/
│   ├── dataset_loader.py        # HuggingFace → PyTorch DataLoaders
│   ├── train_resnet.py          # Train ResNet50
│   ├── train_mobilenet.py       # Train MobileNetV3-Small
│   ├── evaluate.py              # Metrics + confusion matrix
│   ├── compare_models.py        # Side-by-side comparison table
│   ├── predict.py               # Single-image inference
│   └── export_mobile.py         # ONNX + TorchScript export
└── requirements.txt
```

---

## Key differences from the original spec

| Spec | This project |
|------|-------------|
| TrashNet (~2500 imgs, 6 classes) | ethanwan/trash_classification (657 imgs, 5 classes — no `cardboard`) |
| Manual 70/15/15 split | Pre-split by dataset (train/val/test) |
| Load from local folder | Load via HuggingFace `datasets` library |
| MobileNetV2 | MobileNetV3-Small (faster, same size range) |
