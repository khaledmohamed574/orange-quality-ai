import pytest

from orange_detection_tracking.integration.freshguard_client import FreshGuardClient, FreshGuardError


class FakeResponse:
    def __init__(self, status_code, data):
        self.status_code = status_code
        self._data = data
        self.text = str(data)

    def json(self):
        return self._data

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(self.text)


def test_payload_rejects_missing_defect_type():
    client = FreshGuardClient("http://localhost:3000")
    with pytest.raises(ValueError):
        client.submit_inspection(
            product_type="orange",
            status="defective",
            confidence=0.9,
            line_id=1,
            defect_type=None,
        )


def test_payload_rejects_invalid_size():
    client = FreshGuardClient("http://localhost:3000")
    with pytest.raises(ValueError):
        client.submit_inspection(
            product_type="orange",
            status="good",
            confidence=0.9,
            line_id=1,
            size_category="huge",
        )


def test_needs_review_validation():
    client = FreshGuardClient("http://localhost:3000")
    with pytest.raises(ValueError):
        client.needs_review(limit=1001)


def test_multipart_serializes_lowercase_boolean_and_checks_size(tmp_path, monkeypatch):
    import numpy as np
    import cv2

    img_path = tmp_path / "sample.jpg"
    cv2.imwrite(str(img_path), np.zeros((32, 32, 3), dtype=np.uint8))

    captured = {}

    def fake_post(url, data=None, files=None, timeout=None, **kwargs):
        captured["url"] = url
        captured["data"] = data
        captured["files"] = list((files or {}).keys())
        return FakeResponse(201, {"id": 99})

    monkeypatch.setattr("orange_detection_tracking.integration.freshguard_client.requests.post", fake_post)

    client = FreshGuardClient("http://10.247.191.184:3000")
    res = client.submit_inspection(
        product_type="orange",
        status="defective",
        confidence=0.88,
        defect_type="rotten",
        line_id=1,
        needs_review=True,
        size_category="medium",
        model_version="orange-resnet18-v1",
        image_path=img_path,
    )
    assert res == {"id": 99}
    assert captured["url"] == "http://10.247.191.184:3000/api/ingest/inspection"
    assert captured["data"]["needs_review"] == "true"
    assert captured["data"]["line_id"] == "1"
    assert captured["files"] == ["image"]
