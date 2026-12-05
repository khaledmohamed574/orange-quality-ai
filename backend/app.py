import os
import sys
import time
import uuid
import pathlib
import threading
from typing import Dict, Any
from io import BytesIO

from PIL import Image, UnidentifiedImageError
import torch
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# Project Paths & Imports
# ---------------------------------------------------------------------------
BASE_DIR = pathlib.Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from orange_classification.src.model import create_resnet18
from orange_classification.src.transforms import eval_transform
from orange_detection_tracking.paths import (
    default_line_config,
    default_quality_mapping_config,
    default_tracking_config,
)
from orange_detection_tracking.quality.mapping import (
    DEFAULT_REVIEW_THRESHOLD,
    IMAGE_MODEL_VERSION,
    build_cv_prediction_contract,
    load_quality_mapping,
    validate_product_type,
)

MAX_IMAGE_BYTES = 5 * 1024 * 1024
MAX_VIDEO_BYTES = int(os.getenv("MAX_VIDEO_MB", "500")) * 1024 * 1024
ALLOWED_IMAGE_MIMES = {"image/jpeg", "image/jpg", "image/png"}
ALLOWED_IMAGE_EXTS = {".jpg", ".jpeg", ".png"}
ALLOWED_VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv"}
REVIEW_THRESHOLD = float(os.getenv("REVIEW_THRESHOLD", str(DEFAULT_REVIEW_THRESHOLD)))
YOLO_WEIGHTS_PATH = BASE_DIR / "orange_detection_tracking" / "weights" / "yolo11n.pt"
if not YOLO_WEIGHTS_PATH.is_file():
    YOLO_WEIGHTS_PATH = BASE_DIR / "yolo11n.pt"

app = FastAPI(
    title="Orange Quality & Tracking AI API",
    description="Backend API for Orange Quality Classification (ResNet18) and Video Inspection Pipeline",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ---------------------------------------------------------------------------
# Model Loader (Singleton pattern)
# ---------------------------------------------------------------------------
MODEL_PATH = BASE_DIR / "orange_classification" / "models" / "best_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

classifier_model = None
classifier_classes: list[str] = []
classifier_image_size = 224
quality_mapping = load_quality_mapping(default_quality_mapping_config())


def get_classifier():
    global classifier_model, classifier_classes, classifier_image_size
    if classifier_model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        checkpoint = torch.load(str(MODEL_PATH), map_location="cpu")
        classifier_classes = list(checkpoint["class_names"])
        classifier_image_size = int(checkpoint.get("image_size", 224))
        classifier_model = create_resnet18(num_classes=len(classifier_classes), pretrained=False)
        classifier_model.load_state_dict(checkpoint["model_state_dict"])
        classifier_model = classifier_model.to(DEVICE)
        classifier_model.eval()
    return classifier_model, classifier_classes, classifier_image_size


video_jobs: Dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Schemas
# ---------------------------------------------------------------------------
class ClassificationResponse(BaseModel):
    success: bool
    product_type: str
    predicted_class: str
    status: str
    defect_type: str | None = None
    confidence: float
    confidence_percentage: str
    needs_review: bool
    size_category: str | None = None
    model_version: str
    probabilities: Dict[str, float]
    device_used: str


class JobStatusResponse(BaseModel):
    job_id: str
    stage: str
    total_frames: int
    processed_frames: int
    progress_percentage: int
    fps: float
    elapsed_seconds: int
    elapsed: int
    estimated_remaining: int = 0
    stats: Dict[str, Any]
    video_url: str | None = None
    json_url: str | None = None
    csv_url: str | None = None
    error: str | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------
@app.get("/", tags=["Health"])
@app.get("/health", tags=["Health"])
def root():
    return {
        "status": "online",
        "service": "Orange AI Inspection Service",
        "version": "2.0.0",
        "model_version": IMAGE_MODEL_VERSION,
        "device": str(DEVICE),
        "docs_url": "/docs",
    }


@app.post("/predict/image", response_model=ClassificationResponse, tags=["Classification"])
async def predict_single_image(
    file: UploadFile | None = File(None),
    image: UploadFile | None = File(None),
    product_type: str = Form("orange"),
):
    """
    Classify an orange image into one of 5 quality categories and return
    a FreshGuard-aligned contract payload (without persisting to Backend DB).
    Accepts multipart field 'file' (default) or 'image' (JPG/JPEG/PNG, max 5MB).
    """
    try:
        validated_product = validate_product_type(product_type)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    if validated_product != "orange":
        raise HTTPException(
            status_code=400,
            detail=f"This CV model only supports product_type 'orange', got {validated_product!r}.",
        )

    upload = file or image
    if upload is None:
        raise HTTPException(
            status_code=400,
            detail="Missing image file. Send via multipart/form-data with field name 'file' or 'image'.",
        )

    ext = pathlib.Path(upload.filename).suffix.lower() if upload.filename else ""
    if ext and ext not in ALLOWED_IMAGE_EXTS:
        raise HTTPException(
            status_code=400,
            detail="Unsupported image extension. Allowed: .jpg, .jpeg, .png.",
        )

    content_type = (upload.content_type or "").lower()
    if content_type not in ALLOWED_IMAGE_MIMES:
        if not ((not content_type or content_type == "application/octet-stream") and ext in ALLOWED_IMAGE_EXTS):
            raise HTTPException(
                status_code=400,
                detail="Unsupported image MIME type. Allowed: image/jpeg, image/png.",
            )

    contents = await upload.read()
    if not contents:
        raise HTTPException(status_code=400, detail="Uploaded image file is empty.")
    if len(contents) > MAX_IMAGE_BYTES:
        raise HTTPException(status_code=400, detail="Image exceeds maximum allowed size of 5MB.")

    try:
        pil_image = Image.open(BytesIO(contents)).convert("RGB")
    except (UnidentifiedImageError, OSError):
        raise HTTPException(status_code=400, detail="Uploaded file could not be decoded as a valid image.")

    try:
        model, class_names, img_size = get_classifier()
        transform = eval_transform(img_size)
        tensor = transform(pil_image).unsqueeze(0).to(DEVICE)

        with torch.inference_mode():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            pred_idx = int(probs.argmax().item())
            confidence = float(probs[pred_idx].item())

        prob_dict = {
            class_name: round(float(probs[i].item()), 4)
            for i, class_name in enumerate(class_names)
        }
        contract = build_cv_prediction_contract(
            predicted_class=class_names[pred_idx],
            confidence=confidence,
            probabilities=prob_dict,
            product_type=validated_product,
            size_category=None,  # Single-image ResNet18 classifier has no bounding-box size calibration
            model_version=IMAGE_MODEL_VERSION,
            review_threshold=REVIEW_THRESHOLD,
            quality_mapping=quality_mapping,
        )
        return ClassificationResponse(
            success=True,
            product_type=contract["product_type"],
            predicted_class=contract["predicted_class"],
            status=contract["status"],
            defect_type=contract["defect_type"],
            confidence=contract["confidence"],
            confidence_percentage=contract["confidence_percentage"],
            needs_review=contract["needs_review"],
            size_category=contract["size_category"],
            model_version=contract["model_version"],
            probabilities=contract["probabilities"],
            device_used=str(DEVICE),
        )
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {str(exc)}")


@app.post("/process_video", tags=["Video Pipeline"])
async def process_video(video: UploadFile | None = File(None), file: UploadFile | None = File(None)):
    """
    Upload a conveyor belt video for orange detection, tracking, counting and quality grading.
    Accepts form field 'video' or 'file' (max 50MB).
    """
    upload = video or file
    if upload is None:
        raise HTTPException(
            status_code=400,
            detail="Missing video file. Send via multipart/form-data with field name 'video' or 'file'.",
        )

    filename = upload.filename or ""
    ext = pathlib.Path(filename).suffix.lower()
    if ext not in ALLOWED_VIDEO_EXTS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported video format '{ext}'. Allowed: {sorted(ALLOWED_VIDEO_EXTS)}",
        )

    job_id = str(uuid.uuid4())
    upload_dir = BASE_DIR / "uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = pathlib.Path(filename).name
    video_path = upload_dir / f"{job_id}_{safe_name}"

    total_bytes = 0
    with open(video_path, "wb") as buffer:
        while chunk := await upload.read(1024 * 1024):
            total_bytes += len(chunk)
            if total_bytes > MAX_VIDEO_BYTES:
                buffer.close()
                video_path.unlink(missing_ok=True)
                max_mb = MAX_VIDEO_BYTES // (1024 * 1024)
                raise HTTPException(status_code=400, detail=f"Video exceeds maximum allowed size of {max_mb}MB.")
            buffer.write(chunk)

    if total_bytes == 0:
        video_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Uploaded video file is empty.")

    video_jobs[job_id] = {
        "job_id": job_id,
        "stage": "queued",
        "total_frames": 0,
        "processed_frames": 0,
        "progress_percentage": 0,
        "fps": 0.0,
        "elapsed_seconds": 0,
        "start_time": time.time(),
        "stats": {"good": 0, "bad": 0, "latency_ms": 0.0},
    }

    def _run_bg():
        try:
            from orange_detection_tracking.main import OrangeTrackingSystem

            out_dir = BASE_DIR / "outputs" / job_id
            out_dir.mkdir(parents=True, exist_ok=True)

            def on_progress(frame_idx, total_frames, fps, stage, good, bad, latency):
                if job_id in video_jobs:
                    video_jobs[job_id].update({
                        "total_frames": total_frames,
                        "processed_frames": frame_idx,
                        "progress_percentage": int((frame_idx / total_frames) * 100) if total_frames > 0 else 0,
                        "fps": round(fps, 1),
                        "elapsed_seconds": int(time.time() - video_jobs[job_id]["start_time"]),
                        "stats": {"good": good, "bad": bad, "latency_ms": round(latency * 1000, 1)},
                    })

            system = OrangeTrackingSystem(
                weights=str(YOLO_WEIGHTS_PATH),
                tracking_config=str(default_tracking_config()),
                line_config=str(default_line_config()),
                freshguard_config=None,
                quality_config=str(default_quality_mapping_config()),
                progress_reporter=on_progress,
            )
            video_jobs[job_id]["stage"] = "processing"
            system.run_inference(str(video_path), output_dir=out_dir)

            video_jobs[job_id].update({
                "stage": "completed",
                "progress_percentage": 100,
                "video_url": f"/output/{job_id}/annotated.mp4",
                "json_url": f"/output/{job_id}/results.json",
                "csv_url": f"/output/{job_id}/results.csv",
                "stats": {
                    "good": system.good_count,
                    "bad": system.bad_count,
                    "latency_ms": round(system.avg_latency * 1000, 1),
                },
            })
        except Exception as ex:
            video_jobs[job_id]["stage"] = "failed"
            video_jobs[job_id]["error"] = str(ex)

    threading.Thread(target=_run_bg, daemon=True).start()
    return {
        "success": True,
        "job_id": job_id,
        "status": "queued",
        "message": "Video accepted and processing started.",
    }


@app.get("/status/{job_id}", response_model=JobStatusResponse, tags=["Video Pipeline"])
def get_job_status(job_id: str):
    """
    Check the current status and metrics of a video processing job.
    """
    job = video_jobs.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job ID not found")

    total = job.get("total_frames", 0)
    processed = job.get("processed_frames", 0)
    stage = job.get("stage", "unknown")
    fps_val = float(job.get("fps", 0.0))
    percent = int((processed / total) * 100) if total > 0 else (100 if stage == "completed" else 0)
    elapsed = int(time.time() - job.get("start_time", time.time()))
    if stage in ("completed", "failed"):
        estimated_remaining = 0
    elif fps_val > 0 and total > processed:
        estimated_remaining = int((total - processed) / fps_val)
    else:
        estimated_remaining = 0

    return JobStatusResponse(
        job_id=job_id,
        stage=stage,
        total_frames=total,
        processed_frames=processed,
        progress_percentage=percent,
        fps=fps_val,
        elapsed_seconds=elapsed,
        elapsed=elapsed,
        estimated_remaining=estimated_remaining,
        stats=job.get("stats", {}),
        video_url=job.get("video_url"),
        json_url=job.get("json_url"),
        csv_url=job.get("csv_url"),
        error=job.get("error"),
    )


@app.get("/output/{job_id}/{filename}", tags=["Video Pipeline"])
def download_result_file(job_id: str, filename: str):
    """
    Download output files (annotated video, CSV, JSON).
    """
    file_path = BASE_DIR / "outputs" / job_id / filename
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail="Result file not found")
    return FileResponse(file_path)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.app:app", host="0.0.0.0", port=8000, reload=True)
