from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

import cv2
import numpy as np
import yaml


ALLOWED_PRODUCT_TYPES = ("tomato", "apple", "potato", "orange")
ALLOWED_DEFECT_TYPES = ("rotten", "bruised", "mold", "cankered", "blackspotted", "unripe")
ALLOWED_SIZE_CATEGORIES = ("small", "medium", "large")
DEFAULT_REVIEW_THRESHOLD = 0.7
DEFAULT_MARGIN_THRESHOLD = 0.15
IMAGE_MODEL_VERSION = "orange-resnet18-v1"
VIDEO_MODEL_VERSION = "yolo11n-resnet18-v1"

DEFAULT_GOOD_CLASSES = ["fresh"]
DEFAULT_DEFECT_TYPES = {
    "green": "unripe",
    "unripe": "unripe",
    "cankered": "cankered",
    "canker": "cankered",
    "rotten": "rotten",
    "rot": "rotten",
    "blackspotted": "blackspotted",
    "black_spots": "blackspotted",
    "bruised": "bruised",
    "mold": "mold",
}


def to_binary_classification(status: str) -> str:
    """Map inspection status ('good' or 'defective') to binary 'good' / 'bad'."""
    return "good" if str(status).strip().lower() == "good" else "bad"


def summarize_good_bad(good_count: int, bad_count: int) -> str | None:
    """Return overall batch classification ('good' or 'bad'), or None when empty."""
    total = int(good_count) + int(bad_count)
    if total <= 0:
        return None
    return "good" if int(good_count) >= int(bad_count) else "bad"


def measure_inner_green_ratio(bgr_image: np.ndarray) -> float:
    """Compute fraction of green-hue pixels in the inner 60% of a BGR crop."""
    if not isinstance(bgr_image, np.ndarray) or bgr_image.ndim != 3 or bgr_image.size == 0:
        return 0.0
    height, width = bgr_image.shape[:2]
    y1 = int(height * 0.2)
    y2 = max(y1 + 1, int(height * 0.8))
    x1 = int(width * 0.2)
    x2 = max(x1 + 1, int(width * 0.8))
    inner = bgr_image[y1:y2, x1:x2]
    if inner.size == 0:
        inner = bgr_image
    hsv = cv2.cvtColor(inner, cv2.COLOR_BGR2HSV)
    green_mask = (hsv[:, :, 0] >= 26) & (hsv[:, :, 0] <= 88) & (hsv[:, :, 1] >= 45) & (hsv[:, :, 2] >= 35)
    return float(green_mask.mean())


def apply_green_peel_calibration(
    bgr_image: np.ndarray,
    prediction: Mapping[str, Any],
    *,
    green_ratio_threshold: float = 0.35,
) -> dict[str, Any]:
    """Calibrate ResNet18 predictions on glossy/dark-background green oranges.

    Studio training data for `fresh` never exceeds ~0.10 inner green ratio, whereas
    unripe/green oranges on wet conveyor belts often have 0.60-0.95 green ratio.
    """
    predicted_class = str(prediction.get("predicted_class", ""))
    confidence = float(prediction.get("confidence", 0.0))
    probs = {str(k): float(v) for k, v in (prediction.get("probabilities") or {}).items()}

    if predicted_class.strip().lower() != "fresh" or "green" not in probs:
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probs,
        }

    green_ratio = measure_inner_green_ratio(bgr_image)
    if green_ratio < green_ratio_threshold:
        return {
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probs,
        }

    calibrated_green = round(max(0.75, min(0.99, green_ratio)), 4)
    other_sum = sum(v for k, v in probs.items() if k != "green")
    remaining = max(0.0, 1.0 - calibrated_green)
    new_probs: dict[str, float] = {}
    for cls_name, val in probs.items():
        if cls_name == "green":
            new_probs[cls_name] = calibrated_green
        elif other_sum > 0.0:
            new_probs[cls_name] = round((val / other_sum) * remaining, 4)
        else:
            new_probs[cls_name] = round(remaining / max(1, len(probs) - 1), 4)

    return {
        "predicted_class": "green",
        "confidence": calibrated_green,
        "probabilities": new_probs,
    }


def validate_product_type(product_type: str) -> str:
    """Validate product_type against the FreshGuard backend enum."""
    normalized = str(product_type).strip().lower()
    if normalized not in ALLOWED_PRODUCT_TYPES:
        raise ValueError(
            f"Invalid product_type {product_type!r}. Allowed: {', '.join(ALLOWED_PRODUCT_TYPES)}"
        )
    return normalized


def validate_defect_type(defect_type: str | None, status: str) -> str | None:
    """Validate defect_type consistency with status against FreshGuard backend rules."""
    if status == "good":
        if defect_type is not None:
            raise ValueError("defect_type must be None when status is 'good'")
        return None
    if status != "defective":
        raise ValueError(f"Invalid status {status!r}; expected 'good' or 'defective'")
    if defect_type is None or not str(defect_type).strip():
        raise ValueError("defect_type is required when status is 'defective'")
    normalized = str(defect_type).strip().lower()
    if normalized not in ALLOWED_DEFECT_TYPES:
        raise ValueError(
            f"Invalid defect_type {defect_type!r}. Allowed: {', '.join(ALLOWED_DEFECT_TYPES)}"
        )
    return normalized


def normalize_confidence(value: float | int | str) -> float:
    """Convert numeric or percentage confidence (e.g. '94.00%') into a float in [0, 1]."""
    if isinstance(value, bool):
        raise ValueError("confidence must be numeric, not bool")
    if isinstance(value, str):
        text = value.strip()
        if text.endswith("%"):
            numeric = float(text[:-1].strip()) / 100.0
        else:
            numeric = float(text)
    else:
        numeric = float(value)

    if not 0.0 <= numeric <= 1.0:
        raise ValueError(f"confidence must be between 0 and 1, got {numeric}")
    return round(numeric, 4)


def compute_needs_review(
    confidence: float,
    probabilities: Mapping[str, float] | None = None,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
) -> bool:
    """Return True when confidence is below threshold or top-2 probability margin is narrow."""
    if confidence < review_threshold:
        return True
    if probabilities and len(probabilities) >= 2:
        sorted_probs = sorted((float(v) for v in probabilities.values()), reverse=True)
        if (sorted_probs[0] - sorted_probs[1]) < margin_threshold:
            return True
    return False


def load_quality_mapping(path: str | Path | None = None) -> dict[str, Any]:
    """Load and validate class-to-FreshGuard mapping from YAML or defaults."""
    if path is None:
        return {
            "good_classes": list(DEFAULT_GOOD_CLASSES),
            "defect_types": dict(DEFAULT_DEFECT_TYPES),
        }

    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        raw = yaml.safe_load(file) or {}

    good_classes = [str(name) for name in raw.get("good_classes", DEFAULT_GOOD_CLASSES)]
    defect_types = {
        str(class_name): str(defect)
        for class_name, defect in (raw.get("defect_types") or DEFAULT_DEFECT_TYPES).items()
    }
    if not good_classes:
        raise ValueError("quality mapping good_classes must not be empty")
    for defect in defect_types.values():
        validate_defect_type(defect, "defective")
    return {"good_classes": good_classes, "defect_types": defect_types}


def map_quality_decision(predicted_class: str, mapping: dict[str, Any]) -> dict[str, str | None]:
    """Map a classifier class name into FreshGuard status and validated defect_type."""
    class_name = str(predicted_class).strip().lower()
    good_classes = {str(name).strip().lower() for name in mapping["good_classes"]}
    defect_types = {
        str(name).strip().lower(): str(defect)
        for name, defect in mapping["defect_types"].items()
    }

    if class_name in good_classes:
        return {"status": "good", "defect_type": None}
    if class_name not in defect_types:
        raise ValueError(f"No quality mapping for predicted class {predicted_class!r}")
    validated_defect = validate_defect_type(defect_types[class_name], "defective")
    return {"status": "defective", "defect_type": validated_defect}


def build_cv_prediction_contract(
    *,
    predicted_class: str,
    confidence: float | int | str,
    probabilities: Mapping[str, float] | None = None,
    product_type: str = "orange",
    size_category: str | None = None,
    model_version: str = IMAGE_MODEL_VERSION,
    review_threshold: float = DEFAULT_REVIEW_THRESHOLD,
    margin_threshold: float = DEFAULT_MARGIN_THRESHOLD,
    quality_mapping: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a unified, validated CV prediction payload compatible with FreshGuard Backend."""
    validated_product = validate_product_type(product_type)
    if size_category is not None and size_category not in ALLOWED_SIZE_CATEGORIES:
        raise ValueError(
            f"Invalid size_category {size_category!r}. Allowed: {', '.join(ALLOWED_SIZE_CATEGORIES)}"
        )
    if not isinstance(model_version, str) or not model_version.strip() or len(model_version) > 50:
        raise ValueError("model_version must be a non-empty string with at most 50 characters")

    mapping = quality_mapping or load_quality_mapping()
    decision = map_quality_decision(predicted_class, mapping)
    norm_confidence = normalize_confidence(confidence)
    needs_review = compute_needs_review(
        norm_confidence,
        probabilities=probabilities,
        review_threshold=review_threshold,
        margin_threshold=margin_threshold,
    )

    return {
        "product_type": validated_product,
        "predicted_class": str(predicted_class),
        "status": decision["status"],
        "defect_type": decision["defect_type"],
        "confidence": norm_confidence,
        "confidence_percentage": f"{norm_confidence * 100:.2f}%",
        "needs_review": needs_review,
        "size_category": size_category,
        "model_version": model_version,
        "probabilities": (
            {str(k): round(float(v), 4) for k, v in probabilities.items()}
            if probabilities is not None
            else {}
        ),
    }
