# FreshGuard Backend Integration

The CV module submits inspection results only through HTTP. It never connects to the backend SQLite database.

## Configuration

Configure `orange_detection_tracking/configs/freshguard.yaml`:

- `base_url`: Backend base URL, for example `http://192.168.1.25:3000`
- `line_id`: Positive integer matching the FreshGuard production-line mapping
- `product_type`: Product-class value agreed with the backend
- `model_version`: Optional model version string, maximum 50 characters
- `enable_upload`: If true, crossing submissions can upload crops as JPEG/PNG images

## Single JSON Inspection

Use `FreshGuardClient.submit_inspection()` without `image_path` to send JSON.

The method validates:

- Required `product_type`, `status`, `confidence`, `line_id`, and `captured_at`
- `status` is `good` or `defective`
- `defect_type` is required for defective results
- `confidence` is between 0 and 1
- `size_category` is `small`, `medium`, or `large`
- `needs_review` is an actual boolean

## Single Multipart Inspection

Pass `image_path` to upload one JPEG or PNG image. The HTTP client sends `image` as multipart data and automatically derives `image/jpeg` or `image/png`.

## Batch JSON Inspection

Use `FreshGuardClient.submit_batch()` for JSON arrays.

## Health and Review

- `health()` calls `/health`
- `needs_review(limit, offset)` calls `/api/quality/needs-review`

## Status Semantics

Detection/tracking does not infer `good` or `defective`. A downstream quality classifier must provide status and optional defect type before calling `submit_crossing()`.
