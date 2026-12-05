from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from orange_detection_tracking.detection.class_filter import keep_class, resolve_target_class_index
from orange_detection_tracking.tracking.tracker import _first, _scalar


class OrangeDetector:
    def __init__(
        self,
        weights: str | Path,
        confidence: float = 0.25,
        iou: float = 0.45,
        device: str = "cpu",
        target_class_name: str = "orange",
    ):
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        self.confidence = confidence
        self.iou = iou
        self.device = device
        self.target_class_name = target_class_name
        self.target_class_id = resolve_target_class_index(self.model.names, target_class_name)

    def detect(self, frame: np.ndarray) -> list[dict[str, Any]]:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("frame must be a NumPy BGR image")

        result = self.model.predict(
            frame,
            conf=self.confidence,
            iou=self.iou,
            device=self.device,
            classes=[self.target_class_id],
            verbose=False,
        )[0]

        detections: list[dict[str, Any]] = []
        if result.boxes is None:
            return detections

        for box in result.boxes:
            class_id = int(_scalar(_first(box.cls))) if getattr(box, "cls", None) is not None else None
            if not keep_class(class_id, [self.target_class_id]):
                continue
            x1, y1, x2, y2 = np.asarray(_first(box.xyxy).detach().cpu().numpy() if hasattr(_first(box.xyxy), "detach") else _first(box.xyxy)).tolist()
            detections.append({
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": float(_scalar(_first(box.conf))),
                "class_id": class_id,
            })
        return detections
