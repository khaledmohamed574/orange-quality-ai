from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .model import create_resnet18
from .transforms import eval_transform


def load_classifier(model_path: str | Path, device_name: str | None = None):
    device = torch.device(device_name or ("cuda" if torch.cuda.is_available() else "cpu"))
    checkpoint = torch.load(str(model_path), map_location="cpu")
    class_names = list(checkpoint["class_names"])
    model = create_resnet18(num_classes=len(class_names), pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()
    image_size = int(checkpoint.get("image_size", 224))
    return model, class_names, image_size, device


def probabilities_from_tensor(model, class_names: list[str], tensor, device) -> dict:
    with torch.inference_mode():
        probabilities = torch.softmax(model(tensor.to(device)), dim=1)[0]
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
    if not isinstance(crop, np.ndarray) or crop.ndim != 3:
        raise ValueError("crop must be a NumPy BGR image")
    rgb = crop[:, :, ::-1].copy()
    pil_image = Image.fromarray(rgb).convert("RGB")
    tensor = eval_transform(image_size)(pil_image).unsqueeze(0)
    return probabilities_from_tensor(model, class_names, tensor, device)


def predict_image(image_path: str | Path, model_path: str | Path = "orange_classification/models/best_model.pth", device_name: str | None = None) -> dict:
    model, class_names, image_size, device = load_classifier(model_path, device_name)
    image = Image.open(image_path).convert("RGB")
    tensor = eval_transform(image_size)(image).unsqueeze(0)
    return probabilities_from_tensor(model, class_names, tensor, device)


def predict_batch(image_paths: list[str | Path], model_path: str | Path = "orange_classification/models/best_model.pth", device_name: str | None = None) -> list[dict]:
    return [predict_image(path, model_path, device_name) for path in image_paths]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path("orange_classification/models/best_model.pth"))
    args = parser.parse_args()
    print(json.dumps(predict_image(args.image, args.model), indent=2))


if __name__ == "__main__":
    main()
