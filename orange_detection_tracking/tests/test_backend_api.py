from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

import backend.app as backend_app
from orange_detection_tracking.quality.mapping import ALLOWED_DEFECT_TYPES, IMAGE_MODEL_VERSION


client = TestClient(backend_app.app)


def _make_test_image_bytes() -> bytes:
    image = Image.new("RGB", (64, 64), color=(255, 140, 0))
    buf = BytesIO()
    image.save(buf, format="JPEG")
    return buf.getvalue()


def test_health_and_root_endpoints():
    for path in ("/", "/health"):
        resp = client.get(path)
        assert resp.status_code == 200
        payload = resp.json()
        assert payload["status"] == "online"
        assert payload["model_version"] == IMAGE_MODEL_VERSION


def test_yolo_weights_path_exists():
    assert Path(backend_app.YOLO_WEIGHTS_PATH).is_file()


def test_predict_image_contract_with_real_model():
    img_bytes = _make_test_image_bytes()
    resp = client.post(
        "/predict/image",
        files={"image": ("orange_test.jpg", img_bytes, "image/jpeg")},
        data={"product_type": "orange"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["success"] is True
    assert data["product_type"] == "orange"
    assert data["status"] in {"good", "defective"}
    assert data["final_classification"] == ("good" if data["status"] == "good" else "bad")
    if data["status"] == "good":
        assert data["defect_type"] is None
    else:
        assert data["defect_type"] in ALLOWED_DEFECT_TYPES
    assert 0.0 <= data["confidence"] <= 1.0
    assert data["confidence_percentage"].endswith("%")
    assert isinstance(data["needs_review"], bool)
    assert data["size_category"] is None
    assert data["model_version"] == IMAGE_MODEL_VERSION
    assert set(data["probabilities"].keys()) == {"fresh", "green", "cankered", "rotten", "blackspotted"}


def test_predict_image_rejects_unsupported_product_and_mime():
    img_bytes = _make_test_image_bytes()
    bad_prod = client.post(
        "/predict/image",
        files={"image": ("orange_test.jpg", img_bytes, "image/jpeg")},
        data={"product_type": "apple"},
    )
    assert bad_prod.status_code == 400

    bad_mime = client.post(
        "/predict/image",
        files={"image": ("orange_test.gif", img_bytes, "image/gif")},
    )
    assert bad_mime.status_code == 400


def test_job_status_contains_freshguard_and_streamlit_fields():
    job_id = "test-job-123"
    backend_app.video_jobs[job_id] = {
        "job_id": job_id,
        "stage": "processing",
        "total_frames": 100,
        "processed_frames": 40,
        "progress_percentage": 40,
        "fps": 10.0,
        "elapsed_seconds": 4,
        "start_time": backend_app.time.time() - 4,
        "stats": {"good": 3, "bad": 1, "latency_ms": 25.0},
    }
    try:
        resp = client.get(f"/status/{job_id}")
        assert resp.status_code == 200
        status = resp.json()
        assert status["job_id"] == job_id
        assert status["stage"] == "processing"
        assert status["total_frames"] == 100
        assert status["processed_frames"] == 40
        assert status["progress_percentage"] == 40
        assert status["fps"] == 10.0
        assert status["elapsed_seconds"] >= 4
        assert status["elapsed"] >= 4
        assert status["estimated_remaining"] == 6
        assert status["final_classification"] == "good"
    finally:
        backend_app.video_jobs.pop(job_id, None)
