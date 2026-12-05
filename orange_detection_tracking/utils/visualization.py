from __future__ import annotations

import cv2
import numpy as np


def draw_tracks(frame: np.ndarray, objects: list[dict], line_points: tuple[tuple[int, int], tuple[int, int]], crossed_count: int, fps: float) -> np.ndarray:
    canvas = frame.copy()
    cv2.line(canvas, line_points[0], line_points[1], (0, 0, 255), 2)

    for obj in objects:
        x1, y1, x2, y2 = obj["bbox"]
        color = (0, 255, 0) if not obj["crossed_line"] else (255, 0, 0)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)

        detection_conf = obj.get("confidence")
        detection_text = f"{detection_conf:.2f}" if isinstance(detection_conf, (int, float)) else "n/a"
        crossing_text = "crossed" if obj.get("crossed_line") else "tracked"
        cv2.putText(
            canvas,
            f"ID {obj['fruit_id']} det {detection_text} {crossing_text}",
            (x1, max(18, y1 - 28)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )

        quality = obj.get("quality") or {}
        predicted = quality.get("predicted_class")
        class_conf = quality.get("confidence")
        if predicted:
            conf_text = f"{class_conf:.2f}" if isinstance(class_conf, (int, float)) else "n/a"
            cv2.putText(
                canvas,
                f"{predicted} {conf_text}",
                (x1, max(36, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                1,
                cv2.LINE_AA,
            )

        api_status = obj.get("api_status") or "idle"
        cv2.putText(
            canvas,
            f"API {api_status}",
            (x1, min(frame.shape[0] - 8, y2 + 16)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )

    cv2.putText(canvas, f"Tracked: {len(objects)}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, f"Crossed: {crossed_count}", (10, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, f"FPS: {fps:.1f}", (10, 79), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(canvas, "Detector: COCO YOLO11n prototype", (10, 106), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
    return canvas
