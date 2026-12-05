from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms


class OrangeQualityClassifier:
    """Loads a locally trained PyTorch classifier and returns quality predictions."""

    def __init__(self, weights: str | Path, device: str | None = None):
        checkpoint = torch.load(str(weights), map_location="cpu")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))

        if "class_names" in checkpoint:
            class_names = list(checkpoint["class_names"])
            self.idx_to_class = {i: name for i, name in enumerate(class_names)}
        elif "class_to_idx" in checkpoint:
            class_to_idx = checkpoint["class_to_idx"]
            self.idx_to_class = {int(index): name for name, index in class_to_idx.items()}
        else:
            self.idx_to_class = {0: "fresh", 1: "green", 2: "cankered", 3: "rotten", 4: "blackspotted"}

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(self.idx_to_class))
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model.to(self.device)

        self.transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=(0.485, 0.456, 0.406),
                std=(0.229, 0.224, 0.225),
            ),
        ])

    def predict(self, image: np.ndarray | Image.Image) -> dict:
        if isinstance(image, np.ndarray):
            if image.ndim != 3:
                raise ValueError("image must be a NumPy BGR or RGB array")
            pil_image = Image.fromarray(image[:, :, ::-1].copy()).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_image = image.convert("RGB")
        else:
            raise TypeError("image must be a NumPy array or PIL Image")

        tensor = self.transform(pil_image).unsqueeze(0).to(self.device)
        with torch.inference_mode():
            logits = self.model(tensor)
            probabilities = torch.softmax(logits, dim=1)[0]
            predicted_index = int(probabilities.argmax().item())

        return {
            "quality": self.idx_to_class[predicted_index],
            "confidence": float(probabilities[predicted_index].item()),
            "probabilities": {
                self.idx_to_class[index]: float(probabilities[index].item())
                for index in range(len(self.idx_to_class))
            },
        }
