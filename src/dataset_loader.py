"""
dataset_loader.py
-----------------
Loads the ethanwan/trash_classification dataset from HuggingFace and returns
PyTorch DataLoaders for train, validation, and test splits.

Classes (5):
    0 - glass
    1 - metal
    2 - paper
    3 - plastic
    4 - trash
"""

from datasets import load_dataset
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from PIL import Image
import numpy as np

# ── Label map ────────────────────────────────────────────────────────────────
CLASS_NAMES = ["glass", "metal", "paper", "plastic", "trash"]
NUM_CLASSES = len(CLASS_NAMES)

# ── Transforms ───────────────────────────────────────────────────────────────
# ImageNet statistics work well for ResNet / MobileNet pre-trained weights
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

train_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])

eval_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
])


# ── PyTorch Dataset wrapper ───────────────────────────────────────────────────
class TrashDataset(Dataset):
    """Wraps a HuggingFace dataset split for PyTorch."""

    def __init__(self, hf_split, transform=None):
        self.data      = hf_split
        self.transform = transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        item  = self.data[idx]
        image = item["image"]

        # HuggingFace returns PIL images; ensure RGB
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.array(image))
        image = image.convert("RGB")

        label = item["label"]

        if self.transform:
            image = self.transform(image)

        return image, label


# ── Public API ────────────────────────────────────────────────────────────────
def get_dataloaders(batch_size: int = 32, num_workers: int = 2):
    """
    Downloads (or loads from cache) ethanwan/trash_classification and returns
    three DataLoaders.

    Returns
    -------
    train_loader, val_loader, test_loader, class_names
    """
    print("Loading dataset from HuggingFace …")
    hf_dataset = load_dataset("ethanwan/trash_classification")

    train_ds = TrashDataset(hf_dataset["train"],      transform=train_transform)
    val_ds   = TrashDataset(hf_dataset["validation"], transform=eval_transform)
    test_ds  = TrashDataset(hf_dataset["test"],       transform=eval_transform)

    print(f"  Train : {len(train_ds)} images")
    print(f"  Val   : {len(val_ds)}   images")
    print(f"  Test  : {len(test_ds)}  images")
    print(f"  Classes ({NUM_CLASSES}): {CLASS_NAMES}")

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=True)

    return train_loader, val_loader, test_loader, CLASS_NAMES


if __name__ == "__main__":
    train_loader, val_loader, test_loader, class_names = get_dataloaders()
    images, labels = next(iter(train_loader))
    print(f"\nSample batch — images: {images.shape}, labels: {labels.shape}")
