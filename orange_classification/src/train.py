from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets.folder import default_loader

import yaml

from .model import count_parameters, create_resnet18, set_feature_extraction, set_fine_tuning
from .transforms import eval_transform, train_transform
from .utils import set_seed, write_json


class ManifestDataset:
    def __init__(self, manifest_path: Path, split: str, class_names: list[str], transform):
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        class_to_index = {name: index for index, name in enumerate(class_names)}
        samples: list[tuple[str, int]] = []
        for class_name in class_names:
            for path_text in manifest["splits"][split].get(class_name, []):
                samples.append((path_text, class_to_index[class_name]))
        self.samples = samples
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        path, target = self.samples[index]
        image = default_loader(path)
        if self.transform:
            image = self.transform(image)
        return image, target, path


def load_config(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as file:
        return yaml.safe_load(file) or {}


def run_epoch(model, loader, criterion, optimizer, device, autocast, scaler, training: bool):
    model.train(training)
    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(training):
        for images, targets, _ in loader:
            images = images.to(device)
            targets = targets.to(device)

            if training:
                optimizer.zero_grad(set_to_none=True)

            if autocast:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    logits = model(images)
                    loss = criterion(logits, targets)
            else:
                logits = model(images)
                loss = criterion(logits, targets)

            if training:
                if scaler:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()

            total_loss += float(loss.item()) * images.size(0)
            correct += int((logits.argmax(dim=1) == targets).sum().item())
            total += targets.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def train(config_path: Path) -> dict:
    config = load_config(config_path)
    set_seed(int(config["seed"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    autocast = bool(config.get("mixed_precision", True)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=autocast)

    class_names = list(config["class_names"])
    manifest_path = Path(config["manifest"])
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Split manifest missing: {manifest_path}")

    image_size = int(config["image_size"])
    train_set = ManifestDataset(manifest_path, "train", class_names, train_transform(image_size))
    val_set = ManifestDataset(manifest_path, "val", class_names, eval_transform(image_size))

    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    try:
        model = create_resnet18(num_classes=len(class_names), pretrained=True)
        pretrained_loaded = True
    except Exception as exc:
        print(json.dumps({"warning": "ImageNet pretrained weights unavailable; using random initialization", "error": str(exc)}))
        model = create_resnet18(num_classes=len(class_names), pretrained=False)
        pretrained_loaded = False

    model = model.to(device)

    criterion = nn.CrossEntropyLoss()

    reports_dir = Path(config["output_reports"])
    models_dir = Path(config["output_models"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    history: list[dict] = []
    best_val_loss = float("inf")
    epochs_without_improvement = 0

    stage1_epochs = int(config["stage1_epochs"])
    stage2_epochs = int(config["stage2_epochs"])

    print(json.dumps({
        "device": str(device),
        "cuda_available": torch.cuda.is_available(),
        "train_images": len(train_set),
        "val_images": len(val_set),
        "class_names": class_names,
        "batch_size": batch_size,
        "image_size": image_size,
        "mixed_precision": autocast,
    }, indent=2))

    set_feature_extraction(model)
    trainable, total = count_parameters(model)
    print(json.dumps({"trainable_parameters": trainable, "total_parameters": total}, indent=2))

    optimizer = torch.optim.AdamW(
        filter(lambda parameter: parameter.requires_grad, model.parameters()),
        lr=float(config["learning_rate_head"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

    epoch_number = 0

    for stage_name, stage_epochs in (("feature_extraction", stage1_epochs), ("fine_tuning", stage2_epochs)):
        if stage_name == "fine_tuning":
            set_fine_tuning(model)
            trainable, total = count_parameters(model)
            print(json.dumps({"stage": stage_name, "trainable_parameters": trainable, "total_parameters": total}, indent=2))
            optimizer = torch.optim.AdamW([
                {"params": model.fc.parameters(), "lr": float(config["learning_rate_head"])},
                {"params": [parameter for name, parameter in model.named_parameters() if not name.startswith("fc.")], "lr": float(config["learning_rate_backbone"])},
            ], weight_decay=float(config["weight_decay"]))
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=3)

        for _ in range(stage_epochs):
            epoch_number += 1
            started = time.perf_counter()
            train_loss, train_accuracy = run_epoch(model, train_loader, criterion, optimizer, device, autocast, scaler, True)
            val_loss, val_accuracy = run_epoch(model, val_loader, criterion, optimizer, device, autocast, scaler, False)
            scheduler.step(val_loss)
            learning_rates = [group["lr"] for group in optimizer.param_groups]

            record = {
                "epoch": epoch_number,
                "stage": stage_name,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "train_accuracy": train_accuracy,
                "val_accuracy": val_accuracy,
                "learning_rates": learning_rates,
                "epoch_duration_seconds": time.perf_counter() - started,
            }
            history.append(record)
            print(json.dumps(record, indent=2))

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_without_improvement = 0
                checkpoint = {
                    "model_state_dict": model.state_dict(),
                    "class_names": class_names,
                    "class_to_index": {name: index for index, name in enumerate(class_names)},
                    "image_size": image_size,
                    "imagenet_mean": [0.485, 0.456, 0.406],
                    "imagenet_std": [0.229, 0.224, 0.225],
                    "architecture": "resnet18",
                    "config": config,
                    "epoch": epoch_number,
                    "best_val_loss": best_val_loss,
                }
                torch.save(checkpoint, models_dir / "best_model.pth")
            else:
                epochs_without_improvement += 1

            torch.save({
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "class_to_index": {name: index for index, name in enumerate(class_names)},
                "image_size": image_size,
                "imagenet_mean": [0.485, 0.456, 0.406],
                "imagenet_std": [0.229, 0.224, 0.225],
                "architecture": "resnet18",
                "config": config,
                "epoch": epoch_number,
                "best_val_loss": best_val_loss,
            }, models_dir / "latest_checkpoint.pth")

            if epochs_without_improvement >= int(config["patience"]):
                break

    history_path = reports_dir / "training_history.json"
    write_json(history_path, {"history": history, "best_val_loss": best_val_loss})

    with (reports_dir / "training_history.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["epoch", "stage", "train_loss", "val_loss", "train_accuracy", "val_accuracy", "learning_rates", "epoch_duration_seconds"])
        writer.writeheader()
        for record in history:
            writer.writerow(record)

    return {
        "device": str(device),
        "epochs_completed": len(history),
        "best_val_loss": best_val_loss,
        "train_images": len(train_set),
        "val_images": len(val_set),
        "models_dir": str(models_dir),
        "history_path": str(history_path),
        "pretrained_weights_loaded": pretrained_loaded,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("orange_classification/config/config.yaml"))
    args = parser.parse_args()
    print(json.dumps(train(args.config), indent=2))


if __name__ == "__main__":
    main()
