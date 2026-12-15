# Orange AI — Computer Vision Integration Documentation

This document specifies the Computer Vision (CV) input/output contracts, labels, tracking semantics, sorting-line events, backend communication interfaces, and error-handling behavior. It preserves 100% compatibility with the Backend (`backend/app.py` and FreshGuard `/api/ingest/inspection`) and Mobile teams.

---

## 1. CV Input Requirements

### A. Single Image Inspection (`POST /predict/image` & `OrangeTrackingSystem.inspect_image`)
- **HTTP Multipart Field**: `file` or `image`
- **Formats**: `.jpg`, `.jpeg`, `.png` (`image/jpeg`, `image/png`)
- **Max Size (API)**: 5 MB (`MAX_IMAGE_BYTES = 5 * 1024 * 1024`)
- **Optional Form Field**: `product_type` (default `"orange"`, only `"orange"` is supported by this CV model)
- **Internal Array Format**: NumPy `uint8` BGR image `(H, W, 3)` for CV pipeline (`PIL.Image` RGB for `/predict/image` and `OrangeQualityClassifier.predict`)
- **ResNet18 Input Tensor**: RGB `(N, 3, 224, 224)` normalized with ImageNet mean `(0.485, 0.456, 0.406)` and std `(0.229, 0.224, 0.225)`

### B. Video Stream Inspection (`POST /process_video` & `OrangeTrackingSystem.run_inference`)
- **HTTP Multipart Field**: `video` or `file`
- **Formats**: `.mp4`, `.avi`, `.mov`, `.mkv`
- **Max Size (API)**: 500 MB default (`MAX_VIDEO_MB` env var)
- **Internal Frame Format**: Sequential BGR frames `(H, W, 3)` decoded via `cv2.VideoCapture`

---

## 2. CV Output Format

### A. Single Image API Response (`POST /predict/image`)
```json
{
  "success": true,
  "product_type": "orange",
  "predicted_class": "fresh",
  "status": "good",
  "final_classification": "good",
  "defect_type": null,
  "confidence": 0.9998,
  "confidence_percentage": "99.98%",
  "needs_review": false,
  "size_category": null,
  "model_version": "orange-resnet18-v1",
  "probabilities": {
    "fresh": 0.9998,
    "green": 0.0001,
    "cankered": 0.0001,
    "rotten": 0.0,
    "blackspotted": 0.0
  },
  "device_used": "cpu"
}
```

### B. Video Job Status (`GET /status/{job_id}`) & `results.json`
`results.json` contains:
- `summary`: `{ total_frames, processed_frames, video_duration_seconds, processing_time_seconds, avg_fps, avg_latency_ms, yolo_time_seconds, avg_yolo_ms, resnet_time_seconds, avg_resnet_ms, resnet_calls, resnet_batches, cpu_percent, memory_mb, device, total_tracked_count, total_detected_count, total_crossed_count, good_count, bad_count, final_classification, class_breakdown }`
- `fruits`: List of all classified tracked orange records sorted by `(timestamp, frame_index, fruit_id)`
- `crossed_fruits`: Subset of `fruits` that crossed the virtual sorting line
- Artifacts served at: `/output/{job_id}/annotated.mp4`, `/output/{job_id}/results.json`, `/output/{job_id}/results.csv`

---

## 3. Classification Labels & Mapping

Configured in `orange_detection_tracking/configs/quality_mapping.yaml` and enforced by `orange_detection_tracking/quality/mapping.py`:

| ResNet18 `predicted_class` | FreshGuard `status` | Binary `classification` | `defect_type` |
|---|---|---|---|
| `fresh` | `good` | `good` | `null` |
| `green` | `defective` | `bad` | `unripe` |
| `cankered` | `defective` | `bad` | `cankered` |
| `rotten` | `defective` | `bad` | `rotten` |
| `blackspotted` | `defective` | `bad` | `blackspotted` |

---

## 4. Confidence Score Format

- `confidence`: Float rounded to 4 decimal places in `[0.0, 1.0]` (validated by `normalize_confidence`).
- `confidence_percentage`: String formatted to 2 decimal places with `%` suffix (e.g., `"94.00%"`).
- `probabilities`: Dict mapping each of the 5 class names to a float rounded to 4 decimal places.
- `needs_review`: Boolean `true` when `confidence < 0.70` (`DEFAULT_REVIEW_THRESHOLD` / `REVIEW_THRESHOLD` env) or when the top-2 class probability margin `< 0.15` (`DEFAULT_MARGIN_THRESHOLD`).

---

## 5. Bounding Box Format

- **Coordinate System**: Pixel coordinates `[x1, y1, x2, y2]` (`int` list), top-left `(x1, y1)` to bottom-right `(x2, y2)` in original frame resolution.
- **Size Calculation**: `size_px = round(((x2 - x1) + (y2 - y1)) / 2.0, 1)`
- **Size Categories**:
  - `small`: `size_px < 120`
  - `medium`: `120 <= size_px <= 180`
  - `large`: `size_px > 180`
  - (`null` for single-image classification without bounding-box detection)

---

## 6. Tracking ID Format

- `fruit_id`: Positive `int` assigned by Ultralytics ByteTrack (`OrangeTracker.update`).
- Duplicate track IDs within the same frame are deduplicated (keeping the highest-confidence box), and invalid negative IDs are filtered out.
- Track states are persisted in `OrangeTrackingSystem.fruit_states[fruit_id]` and reset cleanly on each `run_inference()` call via `reset_state()`.

---

## 7. Sorting-Line Event Structure

Configured via `orange_detection_tracking/configs/line_config.yaml` (`orientation`, `position_ratio`, `crossing_direction`, `crossing_margin`, `line_points`).

A crossing occurs once per `fruit_id` (`crossed_ids` prevents duplicate crossing triggers) when the bounding-box center transitions across the line threshold in the configured direction. Each `crossed_fruits` record contains:
```json
{
  "fruit_id": 2,
  "frame_index": 27,
  "timestamp": 4.06,
  "captured_at": "2026-12-05T11:11:52.251442+00:00",
  "product_type": "orange",
  "predicted_class": "fresh",
  "status": "good",
  "classification": "good",
  "defect_type": null,
  "confidence": 1.0,
  "needs_review": false,
  "size_px": 148.5,
  "size_category": "medium",
  "model_version": "yolo11n-resnet18-v1",
  "samples": 3,
  "bbox": [868, 278, 1011, 432]
}
```

---

## 8. Backend Communication Interface

The CV module communicates with the FreshGuard backend strictly over HTTP via `FreshGuardClient` (`orange_detection_tracking/integration/freshguard_client.py`):
- `GET /health`
- `POST /api/ingest/inspection` (JSON or multipart form-data with optional JPEG/PNG `image`)
- `POST /api/ingest/inspections/batch` (JSON array)
- `GET /api/quality/needs-review?limit=&offset=`

FastAPI CV service endpoints in `backend/app.py` (unchanged):
- `GET /`, `GET /health`
- `POST /predict/image`
- `POST /process_video`
- `GET /status/{job_id}`
- `GET /output/{job_id}/{filename}`

---

## 9. Error Handling

- **Invalid/Missing Model Weights**: `OrangeTrackingSystem`, `OrangeDetector`, and `OrangeQualityClassifier` raise `FileNotFoundError` / `RuntimeError` immediately rather than failing silently.
- **Invalid Images/Videos**: Non-image bytes, unsupported MIME/extensions, empty files, corrupted video streams, or 0-frame videos raise explicit `ValueError` / `RuntimeError` (HTTP `400` in `backend/app.py`, `"failed"` job stage in async video processing, and UI error banners in `streamlit_app.py`).
- **Backend Connection Failure**: During video processing, `FreshGuardClient` submissions run on a non-blocking background worker thread (`FreshGuardSubmitter`) so network outages never stall frame processing. Failed submissions are persisted to `orange_detection_tracking/unsent_inspections.json` and retried safely (throttled to avoid per-frame blocking).

---

## 10. Expected Response Behavior

- **FreshGuard Ingest (`201 Created`)**: Must return JSON object containing `"id"`.
- **FreshGuard Validation (`400 Bad Request`)**: Raises `FreshGuardError` with server detail without crashing the CV pipeline.
- **CV Service (`200 OK`)**: `POST /predict/image` returns `ClassificationResponse`; `POST /process_video` returns `{ "success": true, "job_id": ..., "status": "queued", "message": ... }` and updates `GET /status/{job_id}` asynchronously until `"completed"` or `"failed"`.
