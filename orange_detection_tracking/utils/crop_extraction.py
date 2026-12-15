from __future__ import annotations

import numpy as np


def extract_crop(
    frame: np.ndarray,
    bbox: list[int] | tuple[int, int, int, int],
    padding: int = 8,
    *,
    copy: bool = True,
) -> np.ndarray:
    if not isinstance(frame, np.ndarray) or frame.ndim != 3:
        raise ValueError("frame must be a NumPy BGR image")
    if len(bbox) != 4:
        raise ValueError("bbox must contain x1, y1, x2, y2")

    x1, y1, x2, y2 = map(int, bbox)
    height, width = frame.shape[:2]
    x1 = max(0, x1 - padding)
    y1 = max(0, y1 - padding)
    x2 = min(width, x2 + padding)
    y2 = min(height, y2 + padding)
    if x2 <= x1 or y2 <= y1:
        raise ValueError("bbox does not produce a valid crop")
    view = frame[y1:y2, x1:x2]
    return view.copy() if copy else view
