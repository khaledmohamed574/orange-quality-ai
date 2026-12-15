from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image

from .model import create_resnet18
from .transforms import IMAGENET_MEAN, IMAGENET_STD, eval_transform


_TRANSFORM_CACHE: dict[int, object] = {}


def _get_eval_transform(image_size: int):
    transform = _TRANSFORM_CACHE.get(image_size)
    if transform is None:
        transform = eval_transform(image_size)
        _TRANSFORM_CACHE[image_size] = transform
    return transform


def load_classifier(model_path: str | Path, device_name: str | None = None):
    weights_path = Path(model_path)
    if not weights_path.is_file():
        raise FileNotFoundError(f"Classifier checkpoint not found: {weights_path}")
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(str(weights_path), map_location="cpu")
    class_names = list(checkpoint["class_names"])
    model = create_resnet18(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device=device, memory_format=torch.channels_last)
    model.eval()
    image_size = int(checkpoint.get("image_size", 224))
    return model, class_names, image_size, device


def probabilities_from_tensor(model, class_names: list[str], tensor, device) -> dict:
    with torch.inference_mode():
        inputs = tensor.to(device=device, memory_format=torch.channels_last)
        probabilities = torch.softmax(model(inputs), dim=1)[0]
    predicted_index = int(probabilities.argmax().item())
    return {
        "predicted_class": class_names[predicted_index],
        "confidence": float(probabilities[predicted_index].item()),
        "probabilities": {
            class_name: float(probabilities[index].item())
            for index, class_name in enumerate(class_names)
        },
    }


def predict_bgr_crop(crop: np.ndarray, model, class_names: list[str], image_size: int, device) -> dict:
    if not isinstance(crop, np.ndarray) or crop.ndim != 3 or crop.size == 0:
        raise ValueError("crop must be a non-empty NumPy BGR image")
    resized = cv2.resize(crop, (image_size, image_size), interpolation=cv2.INTER_LINEAR)
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)
    tensor = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).contiguous().to(dtype=torch.float32)
    tensor.div_(255.0).sub_(mean).div_(std)
    return probabilities_from_tensor(model, class_names, tensor, device)


def predict_image(
    image_path: str | Path,
    model_path: str | Path = "orange_classification/models/best_model.pth",
    device_name: str | None = None,
) -> dict:
    model, class_names, image_size, device = load_classifier(model_path, device_name)
    with Image.open(image_path) as raw_img:
        image = raw_img.convert("RGB")
    tensor = _get_eval_transform(image_size)(image).unsqueeze(0)
    return probabilities_from_tensor(model, class_names, tensor, device)


def predict_batch(
    image_paths: list[str | Path],
    model_path: str | Path = "orange_classification/models/best_model.pth",
    device_name: str | None = None,
) -> list[dict]:
    if not image_paths:
        return []
    model, class_names, image_size, device = load_classifier(model_path, device_name)
    transform = _get_eval_transform(image_size)
    tensors = []
    for path in image_paths:
        with Image.open(path) as raw_img:
            tensors.append(transform(raw_img.convert("RGB")))
    batch = torch.stack(tensors, dim=0).to(device=device, memory_format=torch.channels_last)
    with torch.inference_mode():
        probabilities = torch.softmax(model(batch), dim=1).detach().cpu().numpy()

    results: list[dict] = []
    for row in probabilities:
        predicted_index = int(np.argmax(row))
        results.append({
            "predicted_class": class_names[predicted_index],
            "confidence": float(row[predicted_index]),
            "probabilities": {
                class_name: float(row[index])
                for index, class_name in enumerate(class_names)
            },
        })
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("orange_classification/models/best_model.pth"))
    args = parser.parse_args()
    print(json.dumps(predict_image(args.image, args.model), indent=2))


if __name__ == "__main__":
    main()
