from __future__ import annotations

import argparse
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import yaml
import os, logging
import csv
import json

from orange_detection_tracking.integration.freshguard_client import FreshGuardClient
from orange_detection_tracking.paths import default_classifier_checkpoint, resolve_path
from orange_detection_tracking.tracking.line_crossing import LineCrossing
from orange_detection_tracking.tracking.tracker import OrangeTracker
from orange_detection_tracking.utils.crop_extraction import extract_crop
from orange_detection_tracking.utils.visualization import draw_tracks
from orange_detection_tracking.quality import load_classifier
from orange_detection_tracking.quality.mapping import (
    DEFAULT_REVIEW_THRESHOLD,
    VIDEO_MODEL_VERSION,
    build_cv_prediction_contract,
    load_quality_mapping,
)


class OrangeTrackingSystem:
    """Main class handling video processing and inspection submission."""

    def _queue_path(self) -> Path:
        """Path to the JSON file that stores unsent inspections."""
        return Path(__file__).with_name("unsent_inspections.json")

    def _load_queue(self) -> list[dict]:
        try:
            if self._queue_path().exists():
                return json.loads(self._queue_path().read_text(encoding="utf-8"))
        except Exception as exc:
            self.logger.error(f"Failed to load inspection queue: {exc}")
        return []

    def _save_queue(self, queue: list[dict]) -> None:
        try:
            self._queue_path().write_text(json.dumps(queue, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception as exc:
            self.logger.error(f"Failed to save inspection queue: {exc}")

    def _queue_inspection(self, payload: dict, image_path: str | None = None) -> None:
        """Add a failed inspection payload to the persistent queue."""
        queue = self._load_queue()
        queue.append({"payload": payload, "image_path": str(image_path) if image_path else None, "attempts": 0})
        self._save_queue(queue)
        self.logger.info("Queued inspection for later retry")

    def retry_queued_inspections(self, max_attempts: int = 3) -> None:
        """Attempt to resend queued inspections."""
        queue = self._load_queue()
        if not queue or not self.freshguard_client:
            return
        new_queue: list[dict] = []
        for item in queue:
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
        progress_reporter: callable | None = None,
    ):
        """Initialize the tracking system."""
        self.progress_reporter = progress_reporter
        
        # Load tracking and line configs
        with Path(tracking_config).open("r", encoding="utf-8") as file:
            tracking = yaml.safe_load(file)
        with Path(line_config).open("r", encoding="utf-8") as file:
            line = yaml.safe_load(file)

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
        self.model = YOLO(str(weights))
        from orange_detection_tracking.detection.class_filter import resolve_target_class_index
        try:
            orange_class_idx = resolve_target_class_index(self.model.names, target="orange")
        except Exception as e:
            raise RuntimeError(f"Failed to resolve orange class index in YOLO model: {e}")
        self.orange_class_idx = orange_class_idx

        # Initialise tracker and line crossing
        tracker_cfg = resolve_path(str(tracking.get("tracker", "bytetrack.yaml")))
        self.tracker = OrangeTracker(
            self.model,
            tracker=str(tracker_cfg),
            conf=float(tracking.get("conf_threshold", 0.25)),
            iou=float(tracking.get("iou_threshold", 0.45)),
            classes=[self.orange_class_idx],
            min_box_area=float(tracking.get("min_box_area", 0.0)),
        )
        self.line = LineCrossing(
            orientation=line.get("orientation", "horizontal"),
            position_ratio=float(line.get("position_ratio", 0.65)),
            margin=int(line.get("crossing_margin", 3)),
            crossing_direction=line.get("crossing_direction", "down"),
            line_points=line.get("line_points"),
        )
        self.padding = padding
        self.frame_index = 0
        self.start_time = time.perf_counter()
        self.previous_centers: dict[int, tuple[float, float]] = {}
        self.crossed_ids: set[int] = set()
        self.crossed_fruits: list[dict] = []
        self.quality_classifier = None
        
        quality_model_path = Path("orange_classification/models/best_model.pth")
        if not quality_model_path.is_file():
            quality_model_path = default_classifier_checkpoint()
        if quality_model_path.is_file():
            self.quality_classifier = load_classifier(quality_model_path)

        # Progress tracking attributes
        self.total_frames = 0
        self.good_count = 0
        self.bad_count = 0
        self.avg_latency = 0
        self.fps = 0
        
        # Logger setup
        self.logger = logging.getLogger("OrangeTrackingSystem")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter("[%(asctime)s] %(levelname)s: %(message)s")
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

    def detect_and_track(self, frame: np.ndarray) -> list[dict]:
        if not isinstance(frame, np.ndarray) or frame.ndim != 3:
            raise ValueError("frame must be a NumPy BGR image")
        
        self.retry_queued_inspections()
        height, width = frame.shape[:2]
        tracked = self.tracker.update(frame)
        timestamp = time.perf_counter() - self.start_time
        objects: list[dict] = []
        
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

            # Calculate size from bounding box
            w_px = float(x2 - x1)
            h_px = float(y2 - y1)
            diameter_px = round((w_px + h_px) / 2.0, 1)
            if diameter_px < 120:
                size_cat = "small"
            elif diameter_px <= 180:
                size_cat = "medium"
            else:
                size_cat = "large"

            # Extract crop for possible classification
            try:
                crop = extract_crop(frame, bbox, self.padding)
            except ValueError:
                crop = None
                
            quality = None
            api_status = "idle"
            
            if newly_crossed and crop is not None and self.quality_classifier is not None:
                quality = self.classify_crop(crop)
                contract = build_cv_prediction_contract(
                    predicted_class=str(quality.get("predicted_class")),
                    confidence=float(quality.get("confidence", 0.0)),
                    probabilities=quality.get("probabilities"),
                    product_type=self.freshguard_product_type,
                    size_category=size_cat,
                    model_version=self.video_model_version,
                    review_threshold=self.review_threshold,
                    quality_mapping=self.quality_mapping,
                )
                status = contract["status"]
                defect_type = contract["defect_type"]
                captured_at = datetime.now(timezone.utc).isoformat()

                if status == "good":
                    self.good_count += 1
                else:
                    self.bad_count += 1

                self.crossed_fruits.append({
                    "fruit_id": fruit_id,
                    "frame_index": self.frame_index,
                    "timestamp": round(timestamp, 2),
                    "captured_at": captured_at,
                    "product_type": contract["product_type"],
                    "predicted_class": contract["predicted_class"],
                    "status": status,
                    "defect_type": defect_type,
                    "confidence": contract["confidence"],
                    "needs_review": contract["needs_review"],
                    "size_px": diameter_px,
                    "size_category": contract["size_category"],
                    "model_version": contract["model_version"],
                    "bbox": [int(x1), int(y1), int(x2), int(y2)],
                })

                if self.freshguard_client is not None:
                    try:
                        response = self.submit_crossing(
                            fruit=item,
                            status=status,
                            confidence=contract["confidence"],
                            defect_type=defect_type,
                            size_category=contract["size_category"],
                            needs_review=contract["needs_review"],
                            captured_at=captured_at,
                            upload_image=False,
                        )
                        api_status = "submitted"
                        self.logger.info(f"Submitted inspection for fruit {fruit_id}: {response}")
                    except Exception as exc:
                        api_status = f"error:{type(exc).__name__}"
                        self.logger.error(f"Failed to submit inspection for fruit {fruit_id}: {exc}")
                        payload = {
                            "product_type": contract["product_type"],
                            "status": status,
                            "confidence": contract["confidence"],
                            "line_id": self.freshguard_line_id,
                            "captured_at": captured_at,
                            "defect_type": defect_type,
                            "size_category": contract["size_category"],
                            "needs_review": contract["needs_review"],
                            "model_version": contract["model_version"],
                        }
                        self._queue_inspection(payload, None)

            objects.append({
                "fruit_id": fruit_id,
                "bbox": [int(x1), int(y1), int(x2), int(y2)],
                "confidence": round(float(item["confidence"]), 4),
                "size_px": diameter_px,
                "size_category": size_cat,
                "frame_index": self.frame_index,
                "timestamp": round(timestamp, 3),
                "crossed_line": crossed,
                "quality": quality,
                "api_status": api_status,
            })
            
        self.frame_index += 1
        
        # Report progress if a reporter is set
        if self.progress_reporter:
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

    def classify_crop(self, crop: np.ndarray) -> dict:
        if self.quality_classifier is None:
            raise RuntimeError("A trained ResNet18 quality checkpoint is not available")
        model, class_names, image_size, device = self.quality_classifier
        import torch
        from orange_classification.src.transforms import eval_transform
        from PIL import Image
        pil_image = Image.fromarray(crop[:, :, ::-1].copy()).convert("RGB")
        tensor = eval_transform(image_size)(pil_image).unsqueeze(0).to(device)
        with torch.inference_mode():
            probabilities = torch.softmax(model(tensor), dim=1)[0]
        index = int(probabilities.argmax().item())
        return {
            "predicted_class": class_names[index],
            "confidence": float(probabilities[index].item()),
            "probabilities": {name: float(probabilities[i].item()) for i, name in enumerate(class_names)},
        }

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
        import pathlib
        import csv
        import json

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Unable to open video file: {video_path}")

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
            cap.release()
            raise RuntimeError(f"Unable to read valid frame dimensions from video: {video_path}")
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0

        out_path = Path(output_dir) if output_dir else Path("outputs") / "placeholder"
        out_path.mkdir(parents=True, exist_ok=True)
        video_out_file = out_path / "annotated.mp4"
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(video_out_file), fourcc, video_fps, (width, height))
        if not writer.isOpened():
            cap.release()
            raise RuntimeError("Could not create annotated.mp4. OpenCV mp4v output codec is unavailable.")

        start = time.time()
        frame_idx = 0
        line_pts = self.line.line_points or ((0, int(height * 0.65)), (width, int(height * 0.65)))

        while True:
            ret, frame = cap.read()
            if not ret:
                break
            objects = self.detect_and_track(frame)
            elapsed = time.time() - start
            self.fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0
            self.avg_latency = elapsed / (frame_idx + 1) if frame_idx >= 0 else 0

            # Draw overlay on annotated video
            annotated_frame = draw_tracks(frame, objects, line_pts, len(self.crossed_ids), self.fps)
            writer.write(annotated_frame)
            frame_idx += 1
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

        cap.release()
        writer.release()

        if frame_idx == 0:
            raise RuntimeError(f"No frames could be decoded from video: {video_path}")

        summary = {
            "total_frames": self.total_frames,
            "processed_frames": frame_idx,
            "video_duration_seconds": round(frame_idx / video_fps, 2) if video_fps > 0 else 0,
            "processing_time_seconds": round(time.time() - start, 2),
            "avg_fps": round(self.fps, 2),
            "avg_latency_ms": round(self.avg_latency * 1000, 2),
            "total_crossed_count": len(self.crossed_fruits),
            "good_count": self.good_count,
            "bad_count": self.bad_count,
        }

        sorted_crossed = sorted(
            self.crossed_fruits,
            key=lambda item: (item["timestamp"], item["frame_index"], item["fruit_id"]),
        )
        result_data = {
            "summary": summary,
            "crossed_fruits": sorted_crossed,
        }

        with (out_path / "results.json").open("w", encoding="utf-8") as f:
            json.dump(result_data, f, ensure_ascii=False, indent=2)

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
                "defect_type",
                "confidence",
                "needs_review",
                "size_px",
                "size_category",
                "model_version",
                "bbox",
            ])
            for fruit in sorted_crossed:
                csv_writer.writerow([
                    fruit["fruit_id"],
                    fruit["frame_index"],
                    fruit["timestamp"],
                    fruit["captured_at"],
                    fruit["product_type"],
                    fruit["predicted_class"],
                    fruit["status"],
                    fruit["defect_type"],
                    fruit["confidence"],
                    fruit["needs_review"],
                    fruit["size_px"],
                    fruit["size_category"],
                    fruit["model_version"],
                    ";".join(map(str, fruit["bbox"]))
                ])

        return result_data
