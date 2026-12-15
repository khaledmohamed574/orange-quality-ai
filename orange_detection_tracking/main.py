from __future__ import annotations

import csv
import json
import logging
import os
import queue
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import yaml

from orange_detection_tracking.integration.freshguard_client import FreshGuardClient
from orange_detection_tracking.paths import default_classifier_checkpoint, resolve_path
from orange_detection_tracking.quality import get_cached_classifier
from orange_detection_tracking.quality.mapping import (
    DEFAULT_REVIEW_THRESHOLD,
    VIDEO_MODEL_VERSION,
    apply_green_peel_calibration,
    build_cv_prediction_contract,
    load_quality_mapping,
    summarize_good_bad,
    to_binary_classification,
)
from orange_detection_tracking.tracking.line_crossing import LineCrossing
from orange_detection_tracking.tracking.tracker import OrangeTracker
from orange_detection_tracking.detection.class_filter import filter_detection_boxes, keep_class
from orange_detection_tracking.utils.crop_extraction import extract_crop
from orange_detection_tracking.utils.visualization import draw_image_detections, draw_tracks

try:
    import psutil
except ImportError:  # pragma: no cover - optional telemetry dependency
    psutil = None


class OrangeTrackingSystem:
    """Main class handling video processing, quality classification, and inspection submission."""

    def _queue_path(self) -> Path:
        """Path to the JSON file that stores unsent inspections."""
        return Path(__file__).with_name("unsent_inspections.json")

    def _load_queue(self) -> list[dict]:
        try:
            qpath = self._queue_path()
            if qpath.exists():
                data = json.loads(qpath.read_text(encoding="utf-8"))
                return data if isinstance(data, list) else []
        except Exception as exc:
            self.logger.error(f"Failed to load inspection queue: {exc}")
        return []

    def _save_queue(self, queue_items: list[dict]) -> None:
        try:
            qpath = self._queue_path()
            if not queue_items:
                if qpath.exists():
                    qpath.unlink(missing_ok=True)
                self._has_queued_inspections = False
                return
            qpath.write_text(json.dumps(queue_items, ensure_ascii=False, indent=2), encoding="utf-8")
            self._has_queued_inspections = True
        except Exception as exc:
            self.logger.error(f"Failed to save inspection queue: {exc}")

    def _queue_inspection(self, payload: dict, image_path: str | None = None) -> None:
        """Add a failed inspection payload to the persistent queue."""
        with self._queue_lock:
            queue_items = self._load_queue()
            queue_items.append({"payload": payload, "image_path": str(image_path) if image_path else None, "attempts": 0})
            self._save_queue(queue_items)
        self.logger.info("Queued inspection for later retry")

    def retry_queued_inspections(self, max_attempts: int = 3) -> None:
        """Attempt to resend queued inspections (throttled and skipped in O(1) when empty)."""
        if not self.freshguard_client or not self._has_queued_inspections:
            return
        now = time.monotonic()
        if (now - self._last_retry_time) < self._retry_interval_seconds:
            return
        self._last_retry_time = now

        with self._queue_lock:
            queue_items = self._load_queue()
            if not queue_items:
                self._has_queued_inspections = False
                return
            new_queue: list[dict] = []
            for item in queue_items:
                attempts = item.get("attempts", 0) + 1
                payload = item["payload"]
                image_path = item.get("image_path")
                try:
                    self.freshguard_client.submit_inspection(
                        product_type=payload["product_type"],
                        status=payload["status"],
                        confidence=float(payload["confidence"]),
                        line_id=int(payload["line_id"]),
                        captured_at=payload["captured_at"],
                        defect_type=payload.get("defect_type"),
                        size_category=payload.get("size_category"),
                        needs_review=bool(payload.get("needs_review", False)),
                        model_version=payload.get("model_version"),
                        image_path=image_path,
                    )
                    self.logger.info(f"Retried inspection succeeded after {attempts} attempt(s)")
                except Exception as exc:
                    if attempts < max_attempts:
                        item["attempts"] = attempts
                        new_queue.append(item)
                        self.logger.warning(f"Retry {attempts}/{max_attempts} failed: {exc}")
                    else:
                        self.logger.error(f"Giving up on inspection after {attempts} attempts: {exc}")
            self._save_queue(new_queue)

    def __init__(
        self,
        weights: str | Path,
        tracking_config: str | Path,
        line_config: str | Path,
        freshguard_config: str | Path | None = None,
        quality_config: str | Path | None = None,
        padding: int = 8,
        progress_reporter: Callable | None = None,
        quality_weights: str | Path | None = None,
    ):
        """Initialize the tracking system."""
        self.progress_reporter = progress_reporter

        # Logger setup
        self.logger = logging.getLogger("OrangeTrackingSystem")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        # Validate weights and config paths
        weights_path = Path(weights)
        if not weights_path.is_file():
            raise FileNotFoundError(f"YOLO weights file not found: {weights_path}")

        with Path(tracking_config).open("r", encoding="utf-8") as file:
            tracking = yaml.safe_load(file) or {}
        with Path(line_config).open("r", encoding="utf-8") as file:
            line = yaml.safe_load(file) or {}

        # FreshGuard configuration
        self.freshguard_client: FreshGuardClient | None = None
        self.freshguard_line_id = 1
        self.freshguard_product_type = "orange"
        self.freshguard_model_version: str | None = None
        self.freshguard_enable_upload = False
        if freshguard_config is not None:
            with Path(freshguard_config).open("r", encoding="utf-8") as file:
                freshguard = yaml.safe_load(file) or {}
            self.freshguard_line_id = int(freshguard.get("line_id", 1))
            self.freshguard_product_type = str(freshguard.get("product_type", "orange"))
            self.freshguard_model_version = freshguard.get("model_version")
            self.freshguard_enable_upload = bool(freshguard.get("enable_upload", False))
            self.freshguard_client = FreshGuardClient(
                base_url=str(freshguard.get("base_url", "http://localhost:3000")),
                timeout_seconds=float(freshguard.get("timeout_seconds", 5)),
                upload_timeout_seconds=float(freshguard.get("upload_timeout_seconds", 15)),
            )

        self._queue_lock = threading.Lock()
        self._has_queued_inspections = bool(self.freshguard_client is not None and self._queue_path().exists())
        self._last_retry_time = 0.0
        self._retry_interval_seconds = 10.0

        self.video_model_version = (
            str(self.freshguard_model_version).strip()
            if self.freshguard_model_version
            else VIDEO_MODEL_VERSION
        )
        if len(self.video_model_version) > 50:
            raise ValueError("model_version must be at most 50 characters")
        self.review_threshold = float(os.getenv("REVIEW_THRESHOLD", str(DEFAULT_REVIEW_THRESHOLD)))

        # Quality mapping configuration (single source of truth matching FreshGuard backend enums)
        self.quality_mapping = load_quality_mapping(quality_config)

        # Load YOLO model
        from ultralytics import YOLO

        self.model = YOLO(str(weights_path))
        from orange_detection_tracking.detection.class_filter import resolve_target_class_indices

        target_names = tracking.get("target_class_names")
        if not target_names:
            target_names = [tracking.get("target_class_name", "orange")]
        try:
            orange_class_ids = resolve_target_class_indices(self.model.names, target_names)
        except Exception as e:
            raise RuntimeError(f"Failed to resolve orange class index in YOLO model: {e}")
        self.orange_class_ids = orange_class_ids
        self.orange_class_idx = orange_class_ids[0]

        # Initialise tracker and line crossing
        tracker_cfg = resolve_path(str(tracking.get("tracker", "bytetrack.yaml")))
        max_aspect = tracking.get("max_aspect_ratio", 2.2)
        self.tracker = OrangeTracker(
            self.model,
            tracker=str(tracker_cfg),
            conf=float(tracking.get("conf_threshold", 0.08)),
            iou=float(tracking.get("iou_threshold", 0.60)),
            classes=self.orange_class_ids,
            min_box_area=float(tracking.get("min_box_area", 100.0)),
            imgsz=int(tracking.get("imgsz", 960)),
            agnostic_nms=bool(tracking.get("agnostic_nms", True)),
            max_box_area_ratio=float(tracking.get("max_box_area_ratio", 0.25)),
            max_aspect_ratio=float(max_aspect) if max_aspect is not None else None,
            suppress_enclosing=bool(tracking.get("suppress_enclosing_boxes", True)),
            device=tracking.get("device"),
            max_det=int(tracking.get("max_det", 300)),
            augment=bool(tracking.get("augment", False)),
            half=tracking.get("half", "auto"),
        )
        self.min_track_frames = max(1, int(tracking.get("min_track_frames", 3)))
        self.max_quality_samples = max(1, int(tracking.get("max_quality_samples", 5)))
        self.quality_sample_interval = max(1, int(tracking.get("quality_sample_interval", 5)))
        self.line = LineCrossing(
            orientation=line.get("orientation", "horizontal"),
            position_ratio=float(line.get("position_ratio", 0.65)),
            margin=int(line.get("crossing_margin", 3)),
            crossing_direction=line.get("crossing_direction", "down"),
            line_points=line.get("line_points"),
        )
        self.padding = padding

        # Load (and reuse from cache) ResNet18 quality classifier
        self._quality_classifier_obj = None
        self.quality_classifier = None
        if quality_weights is not None:
            explicit_q_path = Path(quality_weights)
            if not explicit_q_path.is_file():
                raise FileNotFoundError(f"Quality classifier weights not found: {explicit_q_path}")
            self._quality_classifier_obj = get_cached_classifier(explicit_q_path)
        else:
            quality_model_path = Path("orange_classification/models/best_model.pth")
            if not quality_model_path.is_file():
                quality_model_path = default_classifier_checkpoint()
            if quality_model_path.is_file():
                self._quality_classifier_obj = get_cached_classifier(quality_model_path)
            else:
                self.logger.warning(f"ResNet18 checkpoint not found at {quality_model_path}; quality classification disabled")

        if self._quality_classifier_obj is not None:
            self.quality_classifier = (
                self._quality_classifier_obj.model,
                list(self._quality_classifier_obj.class_names),
                self._quality_classifier_obj.image_size,
                str(self._quality_classifier_obj.device),
            )

        # Runtime state & telemetry
        self._in_run_inference = False
        self._submission_queue: queue.Queue | None = None
        self._submission_thread: threading.Thread | None = None
        self.reset_state()

    def reset_state(self) -> None:
        """Reset per-video tracking, crossing, classification, and performance counters."""
        self.tracker.reset()
        self.frame_index = 0
        self.start_time = time.perf_counter()
        self.previous_centers: dict[int, tuple[float, float]] = {}
        self.crossed_ids: set[int] = set()
        self.crossed_fruits: list[dict] = []
        self._crossed_fruit_map: dict[int, dict] = {}
        self._crossed_dirty = False
        self.fruit_states: dict[int, dict] = {}
        self.total_frames = 0
        self.good_count = 0
        self.bad_count = 0
        self.avg_latency = 0.0
        self.fps = 0.0
        self.yolo_time_seconds = 0.0
        self.resnet_time_seconds = 0.0
        self.resnet_calls = 0
        self.resnet_batches = 0

    def _refresh_counts(self) -> None:
        good = 0
        bad = 0
        for state in self.fruit_states.values():
            cls_label = state.get("classification")
            if cls_label == "good":
                good += 1
            elif cls_label == "bad":
                bad += 1
        self.good_count = good
        self.bad_count = bad
        if self._crossed_dirty:
            self.crossed_fruits = list(self._crossed_fruit_map.values())
            self._crossed_dirty = False

    def get_classified_fruits(self) -> list[dict]:
        """Return sorted summary records for all classified oranges tracked in the video."""
        fruits = [
            dict(state["record"])
            for state in self.fruit_states.values()
            if state.get("record") is not None
        ]
        return sorted(
            fruits,
            key=lambda item: (item["timestamp"], item["frame_index"], item["fruit_id"]),
        )

    def get_class_breakdown(self) -> dict[str, int]:
        breakdown: dict[str, int] = {}
        for state in self.fruit_states.values():
            record = state.get("record")
            if record is not None:
                cls_name = str(record["predicted_class"])
                breakdown[cls_name] = breakdown.get(cls_name, 0) + 1
        return breakdown

    def _start_submission_worker(self) -> None:
        if self.freshguard_client is None:
            return
        self._submission_queue = queue.Queue()

        def _worker() -> None:
            assert self._submission_queue is not None
            while True:
                task = self._submission_queue.get()
                if task is None:
                    self._submission_queue.task_done()
                    break
                state, item, contract, captured_at = task
                try:
                    response = self.submit_crossing(
                        fruit=item,
                        status=contract["status"],
                        confidence=contract["confidence"],
                        defect_type=contract["defect_type"],
                        size_category=contract["size_category"],
                        needs_review=contract["needs_review"],
                        captured_at=captured_at,
                        upload_image=False,
                    )
                    state["api_status"] = "submitted"
                    self.logger.info(f"Submitted inspection for fruit {item['fruit_id']}: {response}")
                except Exception as exc:
                    state["api_status"] = f"error:{type(exc).__name__}"
                    self.logger.error(f"Failed to submit inspection for fruit {item['fruit_id']}: {exc}")
                    payload = {
                        "product_type": contract["product_type"],
                        "status": contract["status"],
                        "confidence": contract["confidence"],
                        "line_id": self.freshguard_line_id,
                        "captured_at": captured_at,
                        "defect_type": contract["defect_type"],
                        "size_category": contract["size_category"],
                        "needs_review": contract["needs_review"],
                        "model_version": contract["model_version"],
                    }
                    self._queue_inspection(payload, None)
                finally:
                    self._submission_queue.task_done()

        self._submission_thread = threading.Thread(target=_worker, name="FreshGuardSubmitter", daemon=True)
        self._submission_thread.start()

    def _stop_submission_worker(self) -> None:
        if self._submission_queue is not None:
            self._submission_queue.put(None)
            self._submission_queue.join()
        if self._submission_thread is not None:
            self._submission_thread.join(timeout=10.0)
        self._submission_queue = None
        self._submission_thread = None

    def _submit_or_queue_inspection(self, state: dict, item: dict, contract: dict, captured_at: str) -> None:
        if self.freshguard_client is None or state["submitted"]:
            return
        state["submitted"] = True
        if self._submission_queue is not None:
            state["api_status"] = "queued"
            self._submission_queue.put((state, dict(item), dict(contract), captured_at))
            return

        try:
            response = self.submit_crossing(
                fruit=item,
                status=contract["status"],
                confidence=contract["confidence"],
                defect_type=contract["defect_type"],
                size_category=contract["size_category"],
                needs_review=contract["needs_review"],
                captured_at=captured_at,
                upload_image=False,
            )
            state["api_status"] = "submitted"
            self.logger.info(f"Submitted inspection for fruit {item['fruit_id']}: {response}")
        except Exception as exc:
            state["api_status"] = f"error:{type(exc).__name__}"
            self.logger.error(f"Failed to submit inspection for fruit {item['fruit_id']}: {exc}")
            payload = {
                "product_type": contract["product_type"],
                "status": contract["status"],
                "confidence": contract["confidence"],
                "line_id": self.freshguard_line_id,
                "captured_at": captured_at,
                "defect_type": contract["defect_type"],
                "size_category": contract["size_category"],
                "needs_review": contract["needs_review"],
                "model_version": contract["model_version"],
            }
            self._queue_inspection(payload, None)

    def detect_and_track(self, frame: np.ndarray) -> list[dict]:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3 or frame.size == 0:
            raise ValueError("frame must be a non-empty NumPy BGR image")

        self.retry_queued_inspections()
        height, width = frame.shape[:2]

        t_yolo0 = time.perf_counter()
        tracked = self.tracker.update(frame)
        self.yolo_time_seconds += time.perf_counter() - t_yolo0

        timestamp = time.perf_counter() - self.start_time
        crop_padding = min(self.padding, 2)

        pending_samples: list[tuple[dict, dict, np.ndarray, float, str]] = []
        frame_items: list[tuple[dict, dict, bool, float, str]] = []

        for item in tracked:
            fruit_id = item["fruit_id"]
            bbox = item["bbox"]
            x1, y1, x2, y2 = bbox
            center = ((x1 + x2) / 2.0, (y1 + y2) / 2.0)

            crossed = fruit_id in self.crossed_ids
            newly_crossed = False
            if not crossed:
                newly_crossed = self.line.crosses(self.previous_centers.get(fruit_id), center, width, height)
                if newly_crossed:
                    self.crossed_ids.add(fruit_id)
                    crossed = True
            self.previous_centers[fruit_id] = center

            w_px = float(x2 - x1)
            h_px = float(y2 - y1)
            diameter_px = round((w_px + h_px) / 2.0, 1)
            if diameter_px < 120:
                size_cat = "small"
            elif diameter_px <= 180:
                size_cat = "medium"
            else:
                size_cat = "large"

            state = self.fruit_states.get(fruit_id)
            if state is None:
                state = {
                    "fruit_id": fruit_id,
                    "seen_frames": 0,
                    "first_frame": self.frame_index,
                    "first_timestamp": round(timestamp, 2),
                    "prob_sums": {},
                    "sample_count": 0,
                    "last_sample_frame": -999,
                    "quality": None,
                    "classification": None,
                    "record": None,
                    "submitted": False,
                    "api_status": "idle",
                }
                self.fruit_states[fruit_id] = state

            state["seen_frames"] += 1
            state["last_frame"] = self.frame_index
            state["last_timestamp"] = round(timestamp, 2)

            should_sample = (
                self.quality_classifier is not None
                and (state["seen_frames"] >= self.min_track_frames or newly_crossed)
                and state["sample_count"] < self.max_quality_samples
                and (
                    state["sample_count"] == 0
                    or newly_crossed
                    or (self.frame_index - state["last_sample_frame"]) >= self.quality_sample_interval
                )
            )

            if should_sample:
                try:
                    crop = extract_crop(frame, bbox, crop_padding, copy=False)
                except ValueError:
                    crop = None
                if crop is not None:
                    pending_samples.append((state, item, crop, diameter_px, size_cat))

            frame_items.append((state, item, crossed, diameter_px, size_cat))

        if pending_samples:
            batch_results = self.classify_crops_batch([sample[2] for sample in pending_samples])
            for (state, item, _crop, diameter_px, size_cat), sample_quality in zip(pending_samples, batch_results):
                fruit_id = item["fruit_id"]
                x1, y1, x2, y2 = item["bbox"]
                for cls_name, prob_val in (sample_quality.get("probabilities") or {}).items():
                    state["prob_sums"][cls_name] = state["prob_sums"].get(cls_name, 0.0) + float(prob_val)
                state["sample_count"] += 1
                state["last_sample_frame"] = self.frame_index

                sample_cnt = state["sample_count"]
                avg_probs = {
                    cls_name: round(total_prob / sample_cnt, 4)
                    for cls_name, total_prob in state["prob_sums"].items()
                }
                if avg_probs:
                    best_class = max(avg_probs, key=avg_probs.get)
                    best_conf = float(avg_probs[best_class])
                else:
                    best_class = str(sample_quality.get("predicted_class"))
                    best_conf = float(sample_quality.get("confidence", 0.0))

                contract = build_cv_prediction_contract(
                    predicted_class=best_class,
                    confidence=best_conf,
                    probabilities=avg_probs or sample_quality.get("probabilities"),
                    product_type=self.freshguard_product_type,
                    size_category=size_cat,
                    model_version=self.video_model_version,
                    review_threshold=self.review_threshold,
                    quality_mapping=self.quality_mapping,
                )
                status = contract["status"]
                classification = to_binary_classification(status)
                defect_type = contract["defect_type"]
                captured_at = datetime.now(timezone.utc).isoformat()

                prev_classification = state.get("classification")
                if prev_classification != classification:
                    if prev_classification == "good":
                        self.good_count = max(0, self.good_count - 1)
                    elif prev_classification == "bad":
                        self.bad_count = max(0, self.bad_count - 1)
                    if classification == "good":
                        self.good_count += 1
                    elif classification == "bad":
                        self.bad_count += 1

                state["classification"] = classification
                state["quality"] = {
                    "predicted_class": contract["predicted_class"],
                    "confidence": contract["confidence"],
                    "probabilities": contract["probabilities"],
                    "status": status,
                    "classification": classification,
                    "defect_type": defect_type,
                }
                state["record"] = {
                    "fruit_id": fruit_id,
                    "frame_index": state["first_frame"],
                    "timestamp": state["first_timestamp"],
                    "captured_at": captured_at,
                    "product_type": contract["product_type"],
                    "predicted_class": contract["predicted_class"],
                    "status": status,
                    "classification": classification,
                    "defect_type": defect_type,
                    "confidence": contract["confidence"],
                    "needs_review": contract["needs_review"],
                    "size_px": diameter_px,
                    "size_category": contract["size_category"],
                    "model_version": contract["model_version"],
                    "samples": sample_cnt,
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                }

                self._submit_or_queue_inspection(state, item, contract, captured_at)

        objects: list[dict] = []
        for state, item, crossed, diameter_px, size_cat in frame_items:
            fruit_id = item["fruit_id"]
            x1, y1, x2, y2 = item["bbox"]
            if crossed and state.get("record") is not None:
                self._crossed_fruit_map[fruit_id] = dict(state["record"])
                self._crossed_dirty = True

            objects.append({
                "fruit_id": fruit_id,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": round(float(item["confidence"]), 4),
                "size_px": diameter_px,
                "size_category": size_cat,
                "frame_index": self.frame_index,
                "timestamp": round(timestamp, 3),
                "crossed_line": crossed,
                "quality": state["quality"],
                "api_status": state["api_status"],
            })

        if self._crossed_dirty:
            self.crossed_fruits = list(self._crossed_fruit_map.values())
            self._crossed_dirty = False

        self.frame_index += 1

        if self.progress_reporter and not self._in_run_inference:
            self.progress_reporter(
                frame_idx=self.frame_index,
                total_frames=self.total_frames,
                fps=self.fps,
                stage="detect",
                good=self.good_count,
                bad=self.bad_count,
                latency=self.avg_latency,
            )
        return objects

    def classify_crops_batch(self, crops: list[np.ndarray]) -> list[dict]:
        """Classify a batch of BGR orange crops in a single ResNet18 forward pass."""
        if not crops:
            return []
        if self.quality_classifier is None:
            raise RuntimeError("A trained ResNet18 quality checkpoint is not available")

        t0 = time.perf_counter()
        if self._quality_classifier_obj is not None:
            raw_predictions = self._quality_classifier_obj.predict_batch(crops)
            calibrated_results = [
                apply_green_peel_calibration(
                    crop,
                    {
                        "predicted_class": raw["quality"],
                        "confidence": raw["confidence"],
                        "probabilities": raw["probabilities"],
                    },
                )
                for crop, raw in zip(crops, raw_predictions)
            ]
        else:
            # Fallback if quality_classifier was replaced externally (e.g., in tests)
            model, class_names, image_size, device = self.quality_classifier
            import torch
            from PIL import Image
            from orange_classification.src.transforms import eval_transform

            transform = eval_transform(image_size)
            tensors = [
                transform(Image.fromarray(c[:, :, ::-1].copy()).convert("RGB"))
                for c in crops
            ]
            batch_tensor = torch.stack(tensors, dim=0).to(device)
            with torch.inference_mode():
                probs_batch = torch.softmax(model(batch_tensor), dim=1).detach().cpu().numpy()
            calibrated_results = []
            for crop, row in zip(crops, probs_batch):
                index = int(np.argmax(row))
                raw_prediction = {
                    "predicted_class": class_names[index],
                    "confidence": float(row[index]),
                    "probabilities": {name: float(row[i]) for i, name in enumerate(class_names)},
                }
                calibrated_results.append(apply_green_peel_calibration(crop, raw_prediction))

        self.resnet_time_seconds += time.perf_counter() - t0
        self.resnet_calls += len(crops)
        self.resnet_batches += 1
        return calibrated_results

    def classify_crop(self, crop: np.ndarray) -> dict:
        return self.classify_crops_batch([crop])[0]

    def submit_crossing(
        self,
        fruit: dict,
        *,
        status: str,
        confidence: float | None = None,
        defect_type: str | None = None,
        size_category: str | None = None,
        needs_review: bool = False,
        captured_at: str | None = None,
        upload_image: bool = False,
    ) -> dict[str, object]:
        if self.freshguard_client is None:
            raise RuntimeError("FreshGuard integration is not configured")
        fruit_id = int(fruit["fruit_id"])
        image_path: str | None = None
        if upload_image and fruit.get("crop") is not None:
            image_path = str(Path("outputs") / "predictions" / f"fruit_{fruit_id}_frame_{fruit['frame_index']}.jpg")
            Path(image_path).parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(image_path, fruit["crop"])
        response = self.freshguard_client.submit_inspection(
            product_type=self.freshguard_product_type,
            status=status,
            confidence=float(confidence if confidence is not None else fruit["confidence"]),
            line_id=self.freshguard_line_id,
            captured_at=captured_at or datetime.now(timezone.utc).isoformat(),
            defect_type=defect_type,
            size_category=size_category,
            needs_review=needs_review,
            model_version=self.video_model_version,
            image_path=image_path,
        )
        return response

    def run_inference(self, video_path: str, output_dir: str | Path | None = None) -> dict:
        """Run video inference processing.
        Generates annotated video, results.json, and results.csv.
        """
        if self.frame_index > 0:
            self.reset_state()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {video_path}")

        writer = None
        frame_idx = 0
        proc = psutil.Process(os.getpid()) if psutil is not None else None
        if proc is not None:
            proc.cpu_percent(interval=None)

        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            if total <= 0:
                total = 0
                while True:
                    ret, _ = cap.read()
                    if not ret:
                        break
                    total += 1
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            self.total_frames = total

            width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if width <= 0 or height <= 0:
                raise RuntimeError(f"Unable to read valid frame dimensions from video: {video_path}")
            video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

            out_path = Path(output_dir) if output_dir else Path("outputs") / "placeholder"
            out_path.mkdir(parents=True, exist_ok=True)
            video_out_file = out_path / "annotated.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(video_out_file), fourcc, video_fps, (width, height))
            if not writer.isOpened():
                raise RuntimeError("Could not create annotated.mp4. OpenCV mp4v output codec is unavailable.")

            start = time.perf_counter()
            line_pts = self.line.position(width, height)

            self._in_run_inference = True
            self._start_submission_worker()
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                objects = self.detect_and_track(frame)
                elapsed = time.perf_counter() - start
                frame_idx += 1
                self.fps = frame_idx / elapsed if elapsed > 0 else 0.0
                self.avg_latency = elapsed / frame_idx

                annotated_frame = draw_tracks(frame, objects, line_pts, len(self.crossed_ids), self.fps, inplace=True)
                writer.write(annotated_frame)
                if self.progress_reporter:
                    self.progress_reporter(
                        frame_idx,
                        self.total_frames,
                        self.fps,
                        "processing",
                        self.good_count,
                        self.bad_count,
                        self.avg_latency,
                    )
        finally:
            self._in_run_inference = False
            self._stop_submission_worker()
            cap.release()
            if writer is not None:
                writer.release()

        if frame_idx == 0:
            raise RuntimeError(f"No frames could be decoded from video: {video_path}")

        processing_time = time.perf_counter() - start
        cpu_percent = round(float(proc.cpu_percent(interval=None)), 1) if proc is not None else None
        memory_mb = round(float(proc.memory_info().rss / (1024 * 1024)), 1) if proc is not None else None

        all_fruits = self.get_classified_fruits()
        sorted_crossed = sorted(
            self.crossed_fruits,
            key=lambda item: (item["timestamp"], item["frame_index"], item["fruit_id"]),
        )
        final_classification = summarize_good_bad(self.good_count, self.bad_count) or "unknown"
        class_breakdown = self.get_class_breakdown()

        summary = {
            "total_frames": self.total_frames,
            "processed_frames": frame_idx,
            "video_duration_seconds": round(frame_idx / video_fps, 2) if video_fps > 0 else 0,
            "processing_time_seconds": round(processing_time, 2),
            "avg_fps": round(self.fps, 2),
            "avg_latency_ms": round(self.avg_latency * 1000, 2),
            "yolo_time_seconds": round(self.yolo_time_seconds, 3),
            "avg_yolo_ms": round((self.yolo_time_seconds / frame_idx) * 1000, 2),
            "resnet_time_seconds": round(self.resnet_time_seconds, 3),
            "avg_resnet_ms": round((self.resnet_time_seconds / max(1, self.resnet_calls)) * 1000, 2) if self.resnet_calls else 0.0,
            "resnet_calls": self.resnet_calls,
            "resnet_batches": self.resnet_batches,
            "cpu_percent": cpu_percent,
            "memory_mb": memory_mb,
            "device": str(self.tracker.device),
            "total_tracked_count": len(self.fruit_states),
            "total_detected_count": len(all_fruits),
            "total_crossed_count": len(sorted_crossed),
            "good_count": self.good_count,
            "bad_count": self.bad_count,
            "final_classification": final_classification,
            "class_breakdown": class_breakdown,
        }

        result_data = {
            "summary": summary,
            "fruits": all_fruits,
            "crossed_fruits": sorted_crossed,
        }

        with (out_path / "results.json").open("w", encoding="utf-8") as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)

        csv_rows = all_fruits if all_fruits else sorted_crossed
        with (out_path / "results.csv").open("w", encoding="utf-8", newline="") as f:
            csv_writer = csv.writer(f)
            csv_writer.writerow([
                "fruit_id",
                "frame_index",
                "timestamp",
                "captured_at",
                "product_type",
                "predicted_class",
                "status",
                "classification",
                "defect_type",
                "confidence",
                "needs_review",
                "size_px",
                "size_category",
                "model_version",
                "bbox",
            ])
            for fruit in csv_rows:
                csv_writer.writerow([
                    fruit["fruit_id"],
                    fruit["frame_index"],
                    fruit["timestamp"],
                    fruit["captured_at"],
                    fruit["product_type"],
                    fruit["predicted_class"],
                    fruit["status"],
                    fruit.get("classification", to_binary_classification(fruit["status"])),
                    fruit["defect_type"],
                    fruit["confidence"],
                    fruit["needs_review"],
                    fruit["size_px"],
                    fruit["size_category"],
                    fruit["model_version"],
                    ";".join(map(str, fruit["bbox"])),
                ])

        return result_data

    def inspect_image(self, image: np.ndarray, *, augment: bool | None = None) -> dict[str, Any]:
        """Run YOLO detection + crop extraction + batched ResNet18 classification on a single BGR image."""
        if not isinstance(image, np.ndarray) or image.ndim != 3 or image.size == 0:
            raise ValueError("image must be a non-empty NumPy BGR image")
        if self.quality_classifier is None:
            raise RuntimeError("A trained ResNet18 quality checkpoint is not available")

        t_total0 = time.perf_counter()
        t_yolo0 = time.perf_counter()
        # Use native 640px scale for small/close-up images so COCO YOLO11n detects single oranges reliably,
        # while keeping configured high-res imgsz for wide multi-orange scenes.
        img_h, img_w = image.shape[:2]
        infer_imgsz = 640 if max(img_h, img_w) <= 800 else self.tracker.imgsz
        use_augment = self.tracker.augment if augment is None else bool(augment)
        predict_kwargs: dict[str, Any] = {
            "conf": self.tracker.conf,
            "iou": self.tracker.iou,
            "imgsz": infer_imgsz,
            "max_det": self.tracker.max_det,
            "agnostic_nms": self.tracker.agnostic_nms,
            "augment": use_augment,
            "device": self.tracker.device,
            "classes": self.orange_class_ids,
            "verbose": False,
        }
        if self.tracker.half:
            predict_kwargs["half"] = True
        result = self.model.predict(image, **predict_kwargs)[0]

        detections: list[dict[str, Any]] = []
        boxes = result.boxes
        if boxes is not None and hasattr(boxes, "xyxy") and hasattr(boxes, "conf"):
            xyxy_arr = boxes.xyxy.detach().cpu().numpy() if hasattr(boxes.xyxy, "detach") else np.asarray(boxes.xyxy)
            conf_arr = boxes.conf.detach().cpu().numpy() if hasattr(boxes.conf, "detach") else np.asarray(boxes.conf)
            cls_arr = None
            if getattr(boxes, "cls", None) is not None:
                cls_arr = boxes.cls.detach().cpu().numpy() if hasattr(boxes.cls, "detach") else np.asarray(boxes.cls)
            allowed = set(self.orange_class_ids)
            for i in range(len(xyxy_arr)):
                class_id = int(cls_arr[i]) if cls_arr is not None else None
                if not keep_class(class_id, allowed):
                    continue
                x1, y1, x2, y2 = xyxy_arr[i]
                detections.append({
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                    "confidence": float(conf_arr[i]),
                    "class_id": class_id,
                })
        # Allow large single-orange photos (up to 98% of frame area) in standalone image inspection.
        detections = filter_detection_boxes(
            detections,
            image.shape,
            min_box_area=self.tracker.min_box_area,
            max_box_area_ratio=0.98,
            max_aspect_ratio=self.tracker.max_aspect_ratio,
            suppress_enclosing=self.tracker.suppress_enclosing,
        )
        yolo_ms = (time.perf_counter() - t_yolo0) * 1000.0

        crop_padding = min(self.padding, 2)
        valid_items: list[tuple[dict[str, Any], np.ndarray]] = []
        for det in detections:
            try:
                crop = extract_crop(image, det["bbox"], crop_padding, copy=False)
                valid_items.append((det, crop))
            except ValueError:
                continue

        t_resnet0 = time.perf_counter()
        batch_preds = (
            self.classify_crops_batch([c for _, c in valid_items])
            if valid_items and self.quality_classifier is not None
            else []
        )
        resnet_ms = (time.perf_counter() - t_resnet0) * 1000.0

        inspections: list[dict[str, Any]] = []
        class_breakdown: dict[str, int] = {}
        good_count = 0
        bad_count = 0

        for idx, ((det, crop), pred) in enumerate(zip(valid_items, batch_preds), start=1):
            x1, y1, x2, y2 = det["bbox"]
            diameter_px = round((float(x2 - x1) + float(y2 - y1)) / 2.0, 1)
            size_cat = "small" if diameter_px < 120 else ("medium" if diameter_px <= 180 else "large")
            contract = build_cv_prediction_contract(
                predicted_class=pred["predicted_class"],
                confidence=pred["confidence"],
                probabilities=pred["probabilities"],
                product_type=self.freshguard_product_type,
                size_category=size_cat,
                model_version=self.video_model_version,
                review_threshold=self.review_threshold,
                quality_mapping=self.quality_mapping,
            )
            cls_bin = to_binary_classification(contract["status"])
            if cls_bin == "good":
                good_count += 1
            else:
                bad_count += 1
            pred_cls = contract["predicted_class"]
            class_breakdown[pred_cls] = class_breakdown.get(pred_cls, 0) + 1

            inspections.append({
                "orange_index": idx,
                "bbox": det["bbox"],
                "detection_confidence": round(float(det["confidence"]), 4),
                "predicted_class": pred_cls,
                "status": contract["status"],
                "classification": cls_bin,
                "defect_type": contract["defect_type"],
                "confidence": contract["confidence"],
                "confidence_percentage": contract["confidence_percentage"],
                "needs_review": contract["needs_review"],
                "size_px": diameter_px,
                "size_category": contract["size_category"],
                "probabilities": contract["probabilities"],
                "crop_bgr": crop.copy(),
            })

        annotated = draw_image_detections(image, inspections)
        total_ms = (time.perf_counter() - t_total0) * 1000.0

        return {
            "annotated_image": annotated,
            "detections": inspections,
            "summary": {
                "detected_count": len(detections),
                "classified_count": len(inspections),
                "good_count": good_count,
                "bad_count": bad_count,
                "class_breakdown": class_breakdown,
                "yolo_ms": round(yolo_ms, 2),
                "resnet_ms": round(resnet_ms, 2),
                "total_ms": round(total_ms, 2),
                "device": str(self.tracker.device),
            },
        }
