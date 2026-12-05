from __future__ import annotations

from typing import Any, Iterable

import numpy as np

from orange_detection_tracking.detection.class_filter import keep_class


def _scalar(value: Any) -> float:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if hasattr(value, "item"):
            return float(value.item())
        if hasattr(value, "numpy"):
            return float(np.asarray(value).reshape(-1)[0])
    if hasattr(value, "item"):
        return float(value.item())
    return float(value)


def _first(value: Any) -> Any:
    try:
        return value[0]
    except Exception:
        return value


class OrangeTracker:
    """Ultralytics ByteTrack/BoT-SORT adapter separated from detection."""

    def __init__(
        self,
        model: Any,
        tracker: str = "bytetrack.yaml",
        conf: float = 0.25,
        iou: float = 0.45,
        classes: Iterable[int] | None = None,
        min_box_area: float = 0.0,
    ):
        self.model = model
        self.tracker = tracker
        self.conf = conf
        self.iou = iou
        self.classes = None if classes is None else [int(value) for value in classes]
        self.min_box_area = float(min_box_area)

    def update(self, frame: np.ndarray) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "persist": True,
            "tracker": self.tracker,
            "conf": self.conf,
            "iou": self.iou,
            "verbose": False,
        }
        if self.classes is not None:
            kwargs["classes"] = self.classes

        result = self.model.track(frame, **kwargs)[0]

        tracks: list[dict[str, Any]] = []
        if result.boxes is None or result.boxes.id is None:
            return tracks

        for box, track_id in zip(result.boxes, result.boxes.id):
            if track_id is None:
                continue
            class_id = None
            if hasattr(box, "cls") and box.cls is not None:
                class_id = int(_scalar(_first(box.cls)))
            if not keep_class(class_id, self.classes):
                continue

            x1, y1, x2, y2 = np.asarray(_first(box.xyxy).detach().cpu().numpy() if hasattr(_first(box.xyxy), "detach") else _first(box.xyxy)).tolist()
            area = max(0.0, (x2 - x1) * (y2 - y1))
            if area < self.min_box_area:
                continue

            tracks.append({
                "fruit_id": int(_scalar(track_id)),
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": float(_scalar(_first(box.conf))),
                "class_id": class_id,
            })
        return tracks
