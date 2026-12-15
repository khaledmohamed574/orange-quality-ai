from __future__ import annotations

from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from PIL import Image
from torch import nn
from torchvision import models


IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class OrangeQualityClassifier:
    """Loads a locally trained PyTorch ResNet18 classifier and runs single or batched inference."""

    def __init__(self, weights: str | Path, device: str | None = None):
        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"Quality classifier weights not found: {weights_path}")

        try:
            checkpoint = torch.load(str(weights_path), map_location="cpu")
        except Exception as exc:
            raise RuntimeError(f"Failed to load quality classifier weights from {weights_path}: {exc}") from exc

        if not isinstance(checkpoint, dict):
            raise RuntimeError(f"Invalid checkpoint format in {weights_path}: expected dict")

        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.image_size = int(checkpoint.get("image_size", 224))

        if "class_names" in checkpoint:
            class_names = list(checkpoint["class_names"])
            self.idx_to_class = {i: name for i, name in enumerate(class_names)}
        elif "class_to_idx" in checkpoint:
            class_to_idx = checkpoint["class_to_idx"]
            self.idx_to_class = {int(index): name for name, index in class_to_idx.items()}
        else:
            self.idx_to_class = {0: "fresh", 1: "green", 2: "cankered", 3: "rotten", 4: "blackspotted"}

        self.class_names = [self.idx_to_class[i] for i in sorted(self.idx_to_class)]

        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        if state_dict is None:
            raise RuntimeError(f"Checkpoint {weights_path} is missing 'model_state_dict' / 'state_dict'")

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, len(self.idx_to_class))
        model.load_state_dict(state_dict)
        model.eval()
        self.model = model.to(device=self.device, memory_format=torch.channels_last)

        # Precompute normalization tensors once (kept on CPU for fast in-place preprocessing before device transfer)
        self._mean = torch.tensor(IMAGENET_MEAN, dtype=torch.float32).view(1, 3, 1, 1)
        self._std = torch.tensor(IMAGENET_STD, dtype=torch.float32).view(1, 3, 1, 1)

    def _prepare_rgb_array(self, image: np.ndarray | Image.Image) -> np.ndarray:
        size = (self.image_size, self.image_size)
        if isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3 or image.size == 0:
                raise ValueError("image must be a non-empty NumPy BGR image with 3 channels")
            resized = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR)
            return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        if isinstance(image, Image.Image):
            rgb_pil = image.convert("RGB")
            if rgb_pil.size != size:
                rgb_pil = rgb_pil.resize(size, Image.Resampling.BILINEAR)
            return np.asarray(rgb_pil, dtype=np.uint8)
        raise TypeError("image must be a NumPy array or PIL Image")

    def _preprocess_batch(self, images: Sequence[np.ndarray | Image.Image]) -> torch.Tensor:
        count = len(images)
        size = self.image_size
        batch_uint8 = np.empty((count, size, size, 3), dtype=np.uint8)
        for idx, image in enumerate(images):
            batch_uint8[idx] = self._prepare_rgb_array(image)

        tensor = torch.from_numpy(batch_uint8).permute(0, 3, 1, 2).contiguous().to(dtype=torch.float32)
        tensor.div_(255.0).sub_(self._mean).div_(self._std)
        return tensor.to(device=self.device, memory_format=torch.channels_last, non_blocking=(self.device.type == "cuda"))

    def predict(self, image: np.ndarray | Image.Image) -> dict:
        return self.predict_batch([image])[0]

    def predict_batch(self, images: Sequence[np.ndarray | Image.Image]) -> list[dict]:
        if not images:
            return []
        batch_tensor = self._preprocess_batch(images)
        with torch.inference_mode():
            logits = self.model(batch_tensor)
            probabilities = torch.softmax(logits, dim=1)
            probs_cpu = probabilities.detach().cpu().numpy()

        results: list[dict] = []
        num_classes = len(self.class_names)
        for row in probs_cpu:
            predicted_index = int(np.argmax(row))
            results.append({
                "quality": self.class_names[predicted_index],
                "confidence": float(row[predicted_index]),
                "probabilities": {
                    self.class_names[index]: float(row[index])
                    for index in range(num_classes)
                },
            })
        return results
