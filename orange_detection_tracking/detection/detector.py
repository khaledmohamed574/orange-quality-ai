from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from orange_detection_tracking.detection.class_filter import (
    filter_detection_boxes,
    keep_class,
    resolve_target_class_indices,
)
from orange_detection_tracking.tracking.tracker import _first, _scalar


def resolve_device(device: str | None = None) -> str:
    if device is None or str(device).strip().lower() == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    return str(device)


def resolve_half(half: bool | str | None, device: str) -> bool:
    if half is None or (isinstance(half, str) and half.strip().lower() == "auto"):
        return str(device).lower().startswith("cuda") and torch.cuda.is_available()
    return bool(half)


class OrangeDetector:
    def __init__(
        self,
        weights: str | Path,
        confidence: float = 0.08,
        iou: float = 0.60,
        device: str | None = None,
        target_class_name: str = "orange",
        target_class_names: Sequence[str] | None = ("orange", "apple", "carrot"),
        imgsz: int = 800,
        agnostic_nms: bool = True,
        min_box_area: float = 100.0,
        max_box_area_ratio: float = 0.25,
        max_aspect_ratio: float | None = 2.2,
        max_det: int = 300,
        augment: bool = False,
        half: bool | str | None = "auto",
    ):
        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"YOLO detection weights not found: {weights_path}")

        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        self.confidence = float(confidence)
        self.iou = float(iou)
        self.device = resolve_device(device)
        self.target_class_name = target_class_name
        targets = list(target_class_names) if target_class_names else [target_class_name]
        self.target_class_ids = resolve_target_class_indices(self.model.names, targets)
        self.target_class_id = self.target_class_ids[0]
        self._allowed_class_set = set(self.target_class_ids)
        self.imgsz = int(imgsz)
        self.agnostic_nms = bool(agnostic_nms)
        self.min_box_area = float(min_box_area)
        self.max_box_area_ratio = float(max_box_area_ratio)
        self.max_aspect_ratio = max_aspect_ratio
        self.max_det = int(max_det)
        self.augment = bool(augment)
        self.half = resolve_half(half, self.device)

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy BGR image")

        predict_kwargs: dict[str, Any] = {
            "conf": self.confidence,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "max_det": self.max_det,
            "agnostic_nms": self.agnostic_nms,
            "augment": self.augment,
            "device": self.device,
            "classes": self.target_class_ids,
            "verbose": False,
        }
        if self.half:
            predict_kwargs["half"] = True
        result = self.model.predict(frame, **predict_kwargs)[0]

        boxes = result.boxes
        if boxes is None:
            return []

        detections: list[dict[str, Any]] = []
        if hasattr(boxes, "xyxy") and hasattr(boxes, "conf"):
            xyxy_arr = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
            conf_arr = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
            cls_arr = None
            if getattr(boxes, "cls", None) is not None:
                cls_arr = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)

            for i in range(len(xyxy_arr)):
                class_id = int(cls_arr[i]) if cls_arr is not None else None
                if class_id is None or class_id not in self._allowed_class_set:
                    if not keep_class(class_id, self._allowed_class_set):
                        continue
                x1, y1, x2, y2 = xyxy_arr[i]
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(conf_arr[i]),
                    "class_id": class_id,
                })
        else:
            for box in boxes:
                class_id = int(_scalar(_first(box.cls))) if getattr(box, "cls", None) is not None else None
                if not keep_class(class_id, self._allowed_class_set):
                    continue
                xyxy_val = _first(box.xyxy)
                x1, y1, x2, y2 = np.asarray(
                    xyxy_val.detach().cpu().numpy() if hasattr(xyxy_val, "detach") else xyxy_val
                ).tolist()
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(_scalar(_first(box.conf))),
                    "class_id": class_id,
                })

        return filter_detection_boxes(
            detections,
            frame.shape,
            min_box_area=self.min_box_area,
            max_box_area_ratio=self.max_box_area_ratio,
            max_aspect_ratio=self.max_aspect_ratio,
            suppress_enclosing=True,
        )
