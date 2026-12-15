from __future__ import annotations

from typing import Any, Iterable

import numpy as np
import torch

from orange_detection_tracking.detection.class_filter import filter_detection_boxes, keep_class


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
        conf: float = 0.08,
        iou: float = 0.60,
        classes: Iterable[int] | None = None,
        min_box_area: float = 0.0,
        imgsz: int = 960,
        agnostic_nms: bool = True,
        max_box_area_ratio: float = 0.25,
        max_aspect_ratio: float | None = 2.2,
        suppress_enclosing: bool = True,
        device: str | None = None,
        max_det: int = 300,
        augment: bool = False,
        half: bool | str | None = "auto",
    ):
        self.model = model
        self.tracker = tracker
        self.conf = float(conf)
        self.iou = float(iou)
        self.classes = None if classes is None else [int(value) for value in classes]
        self._allowed_class_set = None if self.classes is None else set(self.classes)
        self.min_box_area = float(min_box_area)
        self.imgsz = int(imgsz)
        self.agnostic_nms = bool(agnostic_nms)
        self.max_box_area_ratio = float(max_box_area_ratio)
        self.max_aspect_ratio = max_aspect_ratio
        self.suppress_enclosing = bool(suppress_enclosing)
        if device is None or str(device).strip().lower() == "auto":
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = str(device)
        self.max_det = int(max_det)
        self.augment = bool(augment)
        if half is None or (isinstance(half, str) and half.strip().lower() == "auto"):
            self.half = self.device.lower().startswith("cuda") and torch.cuda.is_available()
        else:
            self.half = bool(half)

    def reset(self) -> None:
        """Reset internal ByteTrack predictor state so track IDs do not leak across videos."""
        predictor = getattr(self.model, "predictor", None)
        if predictor is not None and hasattr(predictor, "trackers"):
            for tracker in getattr(predictor, "trackers", []) or []:
                if hasattr(tracker, "reset"):
                    tracker.reset()
            predictor.trackers = []

    def update(self, frame: np.ndarray) -> list[dict[str, Any]]:
        kwargs: dict[str, Any] = {
            "persist": True,
            "tracker": self.tracker,
            "conf": self.conf,
            "iou": self.iou,
            "imgsz": self.imgsz,
            "agnostic_nms": self.agnostic_nms,
            "verbose": False,
        }
        if self.classes is not None:
            kwargs["classes"] = self.classes
        # Only pass Ultralytics-specific runtime args when supported by underlying YOLO model (preserve FakeModel mocks)
        if hasattr(self.model, "predict"):
            kwargs["device"] = self.device
            kwargs["max_det"] = self.max_det
            kwargs["augment"] = self.augment
            if self.half:
                kwargs["half"] = True

        result = self.model.track(frame, **kwargs)[0]
        boxes = result.boxes
        if boxes is None or boxes.id is None:
            return []

        deduped_by_id: dict[int, dict[str, Any]] = {}

        if hasattr(boxes, "xyxy") and hasattr(boxes, "conf"):
            xyxy_arr = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
            conf_arr = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
            id_arr = boxes.id.detach().cpu().numpy() if hasattr(boxes.id, "detach") else np.asarray(boxes.id)
            cls_arr = None
            if getattr(boxes, "cls", None) is not None:
                cls_arr = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)

            for i in range(len(xyxy_arr)):
                raw_id = id_arr[i]
                if raw_id is None or np.isnan(raw_id):
                    continue
                fruit_id = int(raw_id)
                if fruit_id < 0:
                    continue

                class_id = int(cls_arr[i]) if cls_arr is not None else None
                if not keep_class(class_id, self._allowed_class_set):
                    continue

                conf_val = float(conf_arr[i])
                existing = deduped_by_id.get(fruit_id)
                if existing is not None and existing["confidence"] >= conf_val:
                    continue

                x1, y1, x2, y2 = xyxy_arr[i]
                deduped_by_id[fruit_id] = {
                    "fruit_id": fruit_id,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": conf_val,
                    "class_id": class_id,
                }
        else:
            for box, track_id in zip(boxes, boxes.id):
                if track_id is None:
                    continue
                fruit_id = int(_scalar(track_id))
                if fruit_id < 0:
                    continue
                class_id = None
                if hasattr(box, "cls") and box.cls is not None:
                    class_id = int(_scalar(_first(box.cls)))
                if not keep_class(class_id, self._allowed_class_set):
                    continue

                conf_val = float(_scalar(_first(box.conf)))
                existing = deduped_by_id.get(fruit_id)
                if existing is not None and existing["confidence"] >= conf_val:
                    continue

                xyxy_val = _first(box.xyxy)
                x1, y1, x2, y2 = np.asarray(
                    xyxy_val.detach().cpu().numpy() if hasattr(xyxy_val, "detach") else xyxy_val
                ).tolist()
                deduped_by_id[fruit_id] = {
                    "fruit_id": fruit_id,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": conf_val,
                    "class_id": class_id,
                }

        tracks = list(deduped_by_id.values())
        frame_shape = frame.shape if hasattr(frame, "shape") else None
        return filter_detection_boxes(
            tracks,
            frame_shape,
            min_box_area=self.min_box_area,
            max_box_area_ratio=self.max_box_area_ratio,
            max_aspect_ratio=self.max_aspect_ratio,
            suppress_enclosing=self.suppress_enclosing,
        )
