from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import seaborn as sns
import torch
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .model import create_resnet18
from .train import ManifestDataset
from .transforms import eval_transform


def evaluate(model_path: Path, manifest_path: Path, reports_dir: Path, class_names: list[str], batch_size: int = 32, device_name: str | None = None):
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    test_set = ManifestDataset(manifest_path, "test", class_names, eval_transform(224))
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    checkpoint = torch.load(model_path, map_location="cpu")
    model = create_resnet18(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    predictions: list[int] = []
    targets: list[int] = []
    confidences: list[float] = []
    paths: list[str] = []

    with torch.inference_mode():
        for images, target_values, image_paths in test_loader:
            images = images.to(device)
            logits = model(images)
            probabilities = torch.softmax(logits, dim=1)
            predicted = logits.argmax(dim=1)
            predictions.extend(predicted.cpu().tolist())
            targets.extend(target_values.tolist())
            confidences.extend(probabilities.max(dim=1).values.cpu().tolist())
            paths.extend(image_paths)

    accuracy = sum(p == t for p, t in zip(predictions, targets)) / max(len(targets), 1)
    report = classification_report(targets, predictions, target_names=class_names, output_dict=True, zero_division=0)

    matrix = confusion_matrix(targets, predictions, labels=list(range(len(class_names))))
    reports_dir.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 7))
    sns.heatmap(matrix, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=axis)
    axis.set_xlabel("Predicted")
    axis.set_ylabel("Actual")
    axis.set_title("Confusion Matrix - Orange Quality")
    fig.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig)

    misclassified_dir = reports_dir / "misclassified_samples"
    misclassified_dir.mkdir(parents=True, exist_ok=True)
    errors: list[dict] = []
    for path, actual, predicted, confidence in zip(paths, targets, predictions, confidences):
        if actual == predicted:
            continue
        record = {
            "image_path": path,
            "actual_label": class_names[actual],
            "predicted_label": class_names[predicted],
            "confidence": confidence,
        }
        errors.append(record)

        try:
            image = Image.open(path).convert("RGB")
            image.save(misclassified_dir / f"actual-{class_names[actual]}__pred-{class_names[predicted]}__{len(errors):04d}.jpg")
        except Exception:
            pass

    output = {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": matrix.tolist(),
        "test_images": len(targets),
        "misclassified_count": len(errors),
        "misclassified_samples": errors,
    }
    (reports_dir / "classification_report.json").write_text(json.dumps(output, indent=2), encoding="utf-8")
    (reports_dir / "misclassified_samples.json").write_text(json.dumps(errors, indent=2), encoding="utf-8")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("orange_classification/models/best_model.pth"))
    parser.add_argument("--manifest", type=Path, default=Path("orange_classification/dataset/split_manifest.json"))
    parser.add_argument("--reports", type=Path, default=Path("orange_classification/reports"))
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    class_names = ["fresh", "green", "cankered", "rotten", "blackspotted"]
    print(json.dumps(evaluate(args.model, args.manifest, args.reports, class_names, args.batch_size), indent=2))


if __name__ == "__main__":
    main()
