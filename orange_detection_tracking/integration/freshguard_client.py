from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import requests

from orange_detection_tracking.quality.mapping import (
    ALLOWED_SIZE_CATEGORIES,
    validate_defect_type,
    validate_product_type,
)


class FreshGuardError(RuntimeError):
    pass


class FreshGuardClient:
    def __init__(
        self,
        base_url: str,
        timeout_seconds: float = 5.0,
        upload_timeout_seconds: float = 15.0,
    ):
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.upload_timeout_seconds = upload_timeout_seconds

    def health(self) -> dict[str, Any]:
        response = requests.get(f"{self.base_url}/health", timeout=self.timeout_seconds)
        response.raise_for_status()
        return response.json()

    def submit_inspection(
        self,
        *,
        product_type: str,
        status: str,
        confidence: float,
        line_id: int,
        captured_at: str | None = None,
        defect_type: str | None = None,
        batch_id: int | None = None,
        size_category: str | None = None,
        needs_review: bool = False,
        model_version: str | None = None,
        image_path: str | Path | None = None,
    ) -> dict[str, Any]:
        validated_product = validate_product_type(product_type)
        if status not in {"good", "defective"}:
            raise ValueError("status must be 'good' or 'defective'")
        if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= float(confidence) <= 1:
            raise ValueError("confidence must be between 0 and 1")
        if not isinstance(line_id, int) or isinstance(line_id, bool) or line_id <= 0:
            raise ValueError("line_id must be a positive integer")
        validated_defect = validate_defect_type(defect_type, status)
        if size_category is not None and size_category not in ALLOWED_SIZE_CATEGORIES:
            raise ValueError("size_category must be small, medium, or large")
        if not isinstance(needs_review, bool):
            raise ValueError("needs_review must be a boolean")
        if model_version is not None:
            if not isinstance(model_version, str) or len(model_version) > 50:
                raise ValueError("model_version must be a string with at most 50 characters")

        timestamp = captured_at or datetime.now(timezone.utc).isoformat()
        payload: dict[str, Any] = {
            "product_type": validated_product,
            "status": status,
            "confidence": float(confidence),
            "line_id": line_id,
            "captured_at": timestamp,
            "needs_review": needs_review,
        }
        if validated_defect is not None:
            payload["defect_type"] = validated_defect
        if batch_id is not None:
            payload["batch_id"] = batch_id
        if size_category is not None:
            payload["size_category"] = size_category
        if model_version is not None:
            payload["model_version"] = model_version

        url = f"{self.base_url}/api/ingest/inspection"

        try:
            return self._post_inspection(url, payload, image_path)
        except requests.RequestException as exc:
            raise FreshGuardError(f"FreshGuard request failed: {exc}") from exc

    def _post_inspection(self, url: str, payload: dict[str, Any], image_path: str | Path | None) -> dict[str, Any]:
        if image_path is None:
            response = requests.post(url, json=payload, timeout=self.timeout_seconds)
        else:
            path = Path(image_path)
            if not path.is_file():
                raise ValueError(f"image file does not exist: {path}")
            if path.stat().st_size > 5 * 1024 * 1024:
                raise ValueError("image file exceeds maximum allowed size of 5 MiB")
            fields = {
                key: (
                    ("true" if value else "false")
                    if isinstance(value, bool)
                    else (str(value) if isinstance(value, (int, float)) else value)
                )
                for key, value in payload.items()
            }
            image = cv2.imread(str(path))
            if image is None:
                raise ValueError("unable to read image")
            if path.suffix.lower() in {".jpg", ".jpeg"}:
                mime = "image/jpeg"
            elif path.suffix.lower() == ".png":
                mime = "image/png"
            else:
                raise ValueError("image must be JPEG or PNG")

            with path.open("rb") as file:
                response = requests.post(
                    url,
                    data=fields,
                    files={"image": (path.name, file, mime)},
                    timeout=self.upload_timeout_seconds,
                )

        if response.status_code == 201:
            data = response.json()
            if not isinstance(data, dict) or "id" not in data:
                raise FreshGuardError("response 201 did not contain inspection id")
            return data
        if response.status_code == 400:
            try:
                detail = response.json()
            except requests.JSONDecodeError:
                detail = {"error": response.text}
            raise FreshGuardError(f"FreshGuard rejected inspection: {detail}")
        raise FreshGuardError(f"FreshGuard request failed: {response.status_code} {response.text}")

    def submit_batch(self, inspections: list[dict[str, Any]]) -> dict[str, Any]:
        if not isinstance(inspections, list) or not inspections:
            raise ValueError("inspections must be a non-empty list")
        response = requests.post(
            f"{self.base_url}/api/ingest/inspections/batch",
            json=inspections,
            timeout=self.timeout_seconds,
        )
        if response.status_code == 201:
            return response.json()
        if response.status_code == 400:
            try:
                detail = response.json()
            except requests.JSONDecodeError:
                detail = {"error": response.text}
            raise FreshGuardError(f"FreshGuard rejected batch: {detail}")
        raise FreshGuardError(f"FreshGuard batch request failed: {response.status_code} {response.text}")

    def needs_review(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or not 1 <= limit <= 1000:
            raise ValueError("limit must be between 1 and 1000")
        if not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be non-negative")
        response = requests.get(
            f"{self.base_url}/api/quality/needs-review",
            params={"limit": limit, "offset": offset},
            timeout=self.timeout_seconds,
        )
        response.raise_for_status()
        data = response.json()
        inspections = data.get("inspections")
        if not isinstance(inspections, list):
            raise FreshGuardError("FreshGuard needs-review response did not contain inspections")
        return inspections
