from __future__ import annotations

import cv2
import numpy as np


def _draw_label_pill(
    canvas: np.ndarray,
    text: str,
    x: int,
    y: int,
    bg_color: tuple[int, int, int],
    *,
    font_scale: float = 0.5,
    thickness: int = 1,
) -> None:
    """Draw readable text inside a solid colored pill clamped within frame bounds."""
    h, w = canvas.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
    pad = 4
    box_w = tw + pad * 2
    box_h = th + baseline + pad * 2

    px1 = max(0, min(x, max(0, w - box_w)))
    py2 = max(box_h, min(y, h))
    py1 = max(0, py2 - box_h)
    px2 = min(w, px1 + box_w)

    cv2.rectangle(canvas, (px1, py1), (px2, py2), bg_color, -1)
    cv2.putText(
        canvas,
        text,
        (px1 + pad, py2 - baseline - pad),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def draw_tracks(
    frame: np.ndarray,
    objects: list[dict],
    line_points: tuple[tuple[int, int], tuple[int, int]],
    crossed_count: int,
    fps: float,
    *,
    inplace: bool = False,
) -> np.ndarray:
    canvas = frame if inplace else frame.copy()
    cv2.line(canvas, line_points[0], line_points[1], (0, 0, 255), 2)

    good_visible = 0
    bad_visible = 0
    frame_height = canvas.shape[0]

    for obj in objects:
        x1, y1, x2, y2 = obj["bbox"]
        quality = obj.get("quality") or {}
        classification = quality.get("classification")
        if classification == "good":
            color = (0, 180, 0)
            good_visible += 1
        elif classification == "bad":
            color = (0, 0, 220)
            bad_visible += 1
        else:
            color = (255, 165, 0) if obj.get("crossed_line") else (0, 200, 230)

        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        detection_conf = obj.get("confidence")
        detection_text = f"{detection_conf:.2f}" if isinstance(detection_conf, (int, float)) else "n/a"
        predicted = quality.get("predicted_class")
        class_conf = quality.get("confidence")

        if predicted and classification:
            conf_text = f"{class_conf * 100:.1f}%" if isinstance(class_conf, (int, float)) else "n/a"
            header = f"ID {obj['fruit_id']} | {str(predicted).capitalize()} ({conf_text})"
        else:
            crossing_text = "crossed" if obj.get("crossed_line") else "tracked"
            header = f"ID {obj['fruit_id']} | det {detection_text} ({crossing_text})"

        _draw_label_pill(canvas, header, x1, max(22, y1 - 2), color, font_scale=0.48, thickness=1)

        api_status = obj.get("api_status") or "idle"
        if api_status != "idle":
            cv2.putText(
                canvas,
                f"API {api_status}",
                (x1, min(frame_height - 8, y2 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                color,
                1,
                cv2.LINE_AA,
            )

    cv2.putText(canvas, f"Tracked: {len(objects)} (Good:{good_visible} Bad:{bad_visible})", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, f"Crossed: {crossed_count}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, f"FPS: {fps:.1f}", (10, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, "Detector: YOLO11n + ByteTrack + ResNet18", (10, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return canvas


def draw_image_detections(frame: np.ndarray, detections: list[dict]) -> np.ndarray:
    """Draw YOLO bounding boxes and ResNet18 quality predictions on a single image."""
    canvas = frame.copy()
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        classification = det.get("classification")
        color = (0, 180, 0) if classification == "good" else (0, 0, 220)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        predicted = str(det.get("predicted_class", "unknown")).capitalize()
        conf = float(det.get("confidence", 0.0))
        label = f"#{det.get('orange_index', 1)} {predicted} {conf * 100:.1f}%"
        _draw_label_pill(canvas, label, x1, max(24, y1 - 2), color, font_scale=0.52, thickness=1)
    return canvas
