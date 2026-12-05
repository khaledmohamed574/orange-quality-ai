from __future__ import annotations

import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, models, transforms


CLASS_NAMES = [
    "blackspotted_orange",
    "cankered_orange",
    "fresh_orange",
    "green_orange",
    "rotten_orange",
]


def make_transforms(image_size: int = 224) -> tuple[transforms.Compose, transforms.Compose]:
    train = transforms.Compose([
        transforms.RandomResizedCrop(image_size, scale=(0.8, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.15, hue=0.02),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    evaluate = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
    ])
    return train, evaluate


class TransformSubset(torch.utils.data.Subset):
    def __init__(self, dataset, indices, transform):
        super().__init__(dataset, indices)
        self.transform = transform

    def __getitem__(self, index):
        image, target = self.dataset.samples[self.indices[index]]
        image = datasets.folder.pil_loader(image)
        return self.transform(image), target

    def __getitems__(self, indices):
        return [self.__getitem__(index) for index in indices]


def train_classifier(source: Path, output: Path, epochs: int = 20, batch_size: int = 32, seed: int = 42) -> dict:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    train_transform, eval_transform = make_transforms()
    full_train = datasets.ImageFolder(source, transform=train_transform)
    class_to_idx = full_train.class_to_idx

    if set(full_train.classes) != set(CLASS_NAMES):
        raise ValueError(f"Expected classes {CLASS_NAMES}, found {full_train.classes}")

    test_size = int(len(full_train) * 0.15)
    val_size = int(len(full_train) * 0.15)
    train_size = len(full_train) - test_size - val_size
    generator = torch.Generator().manual_seed(seed)
    train_indices, val_indices, test_indices = random_split(
        range(len(full_train)), [train_size, val_size, test_size], generator=generator
    )

    train_set = TransformSubset(full_train, train_indices.indices, train_transform)
    val_set = TransformSubset(full_train, val_indices.indices, eval_transform)
    test_set = TransformSubset(full_train, test_indices.indices, eval_transform)

    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, len(CLASS_NAMES))
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-4)

    best_state = copy.deepcopy(model.state_dict())
    best_val_accuracy = -1.0

    for epoch in range(epochs):
        model.train()
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(inputs), targets)
            loss.backward()
            optimizer.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                predictions = model(inputs).argmax(dim=1)
                correct += int((predictions == targets).sum().item())
                total += targets.numel()
        accuracy = correct / max(total, 1)
        if accuracy > best_val_accuracy:
            best_val_accuracy = accuracy
            best_state = copy.deepcopy(model.state_dict())
        print(json.dumps({"epoch": epoch + 1, "validation_accuracy": accuracy}))

    output.mkdir(parents=True, exist_ok=True)
    model.load_state_dict(best_state)
    weight_path = output / "quality_classifier.pt"
    torch.save({"state_dict": model.state_dict(), "class_to_idx": class_to_idx, "architecture": "resnet18"}, weight_path)

    # Evaluate on the reserved test subset
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            predictions = model(inputs).argmax(dim=1)
            correct += int((predictions == targets).sum().item())
            total += targets.numel()
    test_accuracy = correct / max(total, 1)

    return {
        "weight_path": str(weight_path),
        "train_images": train_size,
        "validation_images": val_size,
        "test_images_reserved": test_size,
        "best_validation_accuracy": best_val_accuracy,
        "device": str(device),
        "class_to_idx": class_to_idx,
        "test_accuracy": test_accuracy,  # Add test accuracy to the return dictionary
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("orignal_data/dataset"))
    parser.add_argument("--output", type=Path, default=Path("orange_detection_tracking/weights"))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(train_classifier(args.source, args.output, args.epochs, args.batch_size, args.seed), indent=2))


if __name__ == "__main__":
    main()
