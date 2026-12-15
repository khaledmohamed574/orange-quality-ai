from __future__ import annotations

import pytest

from orange_detection_tracking.integration.freshguard_client import FreshGuardClient
from orange_detection_tracking.paths import default_quality_mapping_config
from orange_detection_tracking.quality.mapping import (
    ALLOWED_DEFECT_TYPES,
    IMAGE_MODEL_VERSION,
    VIDEO_MODEL_VERSION,
    apply_green_peel_calibration,
    build_cv_prediction_contract,
    compute_needs_review,
    load_quality_mapping,
    map_quality_decision,
    normalize_confidence,
    summarize_good_bad,
    to_binary_classification,
)


def test_quality_mapping_yaml_matches_backend_enums():
    mapping = load_quality_mapping(default_quality_mapping_config())
    assert mapping["good_classes"] == ["fresh"]
    assert mapping["defect_types"] == {
        "green": "unripe",
        "cankered": "cankered",
        "rotten": "rotten",
        "blackspotted": "blackspotted",
    }
    for cls_name in mapping["defect_types"]:
        decision = map_quality_decision(cls_name, mapping)
        assert decision["status"] == "defective"
        assert decision["defect_type"] in ALLOWED_DEFECT_TYPES


def test_unknown_class_rejected():
    mapping = load_quality_mapping(default_quality_mapping_config())
    with pytest.raises(ValueError, match="No quality mapping"):
        map_quality_decision("unknown_spot", mapping)


def test_normalize_confidence_and_percentage():
    assert normalize_confidence(0.94123) == 0.9412
    assert normalize_confidence("94.00%") == 0.94
    with pytest.raises(ValueError):
        normalize_confidence(1.5)
    with pytest.raises(ValueError):
        normalize_confidence(True)


def test_needs_review_threshold_and_margin():
    assert compute_needs_review(0.69, {"fresh": 0.69, "rotten": 0.31}) is True
    assert compute_needs_review(0.75, {"fresh": 0.55, "rotten": 0.45}) is True
    assert compute_needs_review(0.85, {"fresh": 0.85, "rotten": 0.15}) is False


def test_build_contract_image_and_video_shapes():
    image_payload = build_cv_prediction_contract(
        predicted_class="cankered",
        confidence=0.94,
        probabilities={"cankered": 0.94, "fresh": 0.04, "rotten": 0.02},
        product_type="orange",
        size_category=None,
        model_version=IMAGE_MODEL_VERSION,
    )
    assert image_payload["product_type"] == "orange"
    assert image_payload["status"] == "defective"
    assert image_payload["defect_type"] == "cankered"
    assert image_payload["confidence"] == 0.94
    assert image_payload["confidence_percentage"] == "94.00%"
    assert image_payload["needs_review"] is False
    assert image_payload["size_category"] is None
    assert image_payload["model_version"] == "orange-resnet18-v1"

    video_payload = build_cv_prediction_contract(
        predicted_class="fresh",
        confidence=0.65,
        probabilities={"fresh": 0.65, "green": 0.35},
        product_type="orange",
        size_category="medium",
        model_version=VIDEO_MODEL_VERSION,
    )
    assert video_payload["status"] == "good"
    assert video_payload["defect_type"] is None
    assert video_payload["needs_review"] is True
    assert video_payload["size_category"] == "medium"
    assert video_payload["model_version"] == "yolo11n-resnet18-v1"


def test_freshguard_client_rejects_unmapped_enums():
    client = FreshGuardClient("http://localhost:3000")
    with pytest.raises(ValueError, match="Invalid defect_type"):
        client.submit_inspection(
            product_type="orange",
            status="defective",
            confidence=0.9,
            line_id=1,
            defect_type="black_spots",
        )
    with pytest.raises(ValueError, match="Invalid product_type"):
        client.submit_inspection(
            product_type="banana",
            status="good",
            confidence=0.9,
            line_id=1,
        )


def test_binary_good_bad_helpers_and_green_calibration():
    import numpy as np

    assert to_binary_classification("good") == "good"
    assert to_binary_classification("defective") == "bad"
    assert summarize_good_bad(0, 0) is None
    assert summarize_good_bad(5, 2) == "good"
    assert summarize_good_bad(1, 3) == "bad"

    # Pure green BGR crop -> HSV hue ~60 should calibrate 'fresh' -> 'green'
    green_crop = np.full((60, 60, 3), (30, 180, 40), dtype=np.uint8)
    calibrated = apply_green_peel_calibration(
        green_crop,
        {
            "predicted_class": "fresh",
            "confidence": 0.99,
            "probabilities": {"fresh": 0.99, "green": 0.01, "rotten": 0.0, "cankered": 0.0, "blackspotted": 0.0},
        },
    )
    assert calibrated["predicted_class"] == "green"
    assert calibrated["confidence"] >= 0.75

    # Pure orange BGR crop -> stays 'fresh'
    orange_crop = np.full((60, 60, 3), (0, 140, 255), dtype=np.uint8)
    untouched = apply_green_peel_calibration(
        orange_crop,
        {
            "predicted_class": "fresh",
            "confidence": 0.99,
            "probabilities": {"fresh": 0.99, "green": 0.01, "rotten": 0.0, "cankered": 0.0, "blackspotted": 0.0},
        },
    )
    assert untouched["predicted_class"] == "fresh"
