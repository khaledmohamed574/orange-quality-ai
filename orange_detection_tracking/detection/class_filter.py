from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence


def iter_class_names(names: Mapping[Any, Any] | Iterable[Any]) -> Iterable[tuple[int, str]]:
    if isinstance(names, Mapping):
        for index, name in names.items():
            yield int(index), str(name)
        return
    for index, name in enumerate(names):
        yield index, str(name)


def resolve_target_class_index(names: Mapping[Any, Any] | Iterable[Any], target: str = "orange") -> int:
    expected = target.strip().lower()
    matches = [index for index, name in iter_class_names(names) if name.strip().lower() == expected]
    if not matches:
        available = [name for _, name in iter_class_names(names)]
        raise RuntimeError(f"Class {target!r} was not found in model.names={available}")
    return matches[0]


def resolve_target_class_indices(
    names: Mapping[Any, Any] | Iterable[Any],
    targets: Sequence[str] = ("orange",),
) -> list[int]:
    """Resolve one or more target class names against model.names, keeping all matches found."""
    normalized_targets = [str(item).strip().lower() for item in targets if str(item).strip()]
    if not normalized_targets:
        raise ValueError("targets must contain at least one class name")

    name_to_indices: dict[str, list[int]] = {}
    for index, name in iter_class_names(names):
        name_to_indices.setdefault(name.strip().lower(), []).append(index)

    resolved: list[int] = []
    seen: set[int] = set()
    for target in normalized_targets:
        for idx in name_to_indices.get(target, []):
            if idx not in seen:
                seen.add(idx)
                resolved.append(idx)

    if not resolved:
        available = [name for _, name in iter_class_names(names)]
        raise RuntimeError(f"None of target classes {list(targets)!r} were found in model.names={available}")
    return resolved


def keep_class(class_id: int | None, allowed: Iterable[int] | None) -> bool:
    if allowed is None:
        return True
    if class_id is None:
        return False
    return int(class_id) in {int(value) for value in allowed}


def filter_detection_boxes(
    items: list[dict[str, Any]],
    frame_shape: tuple[int, ...] | None,
    *,
    min_box_area: float = 0.0,
    max_box_area_ratio: float = 1.0,
    max_aspect_ratio: float | None = None,
    suppress_enclosing: bool = True,
) -> list[dict[str, Any]]:
    """Filter out implausible, oversized, or multi-fruit enclosing bounding boxes."""
    frame_area = 0.0
    if frame_shape is not None and len(frame_shape) >= 2:
        frame_area = float(max(0, int(frame_shape[0])) * max(0, int(frame_shape[1])))

    kept: list[dict[str, Any]] = []
    for item in items:
        x1, y1, x2, y2 = item["bbox"]
        w = max(0.0, float(x2 - x1))
        h = max(0.0, float(y2 - y1))
        if w <= 0.0 or h <= 0.0:
            continue
        area = w * h
        if area < min_box_area:
            continue
        if frame_area > 0.0 and max_box_area_ratio < 1.0 and (area / frame_area) > max_box_area_ratio:
            continue
        if max_aspect_ratio is not None and max(w / h, h / w) > max_aspect_ratio:
            continue
        kept.append(item)

    if not suppress_enclosing or len(kept) < 3:
        return kept

    filtered: list[dict[str, Any]] = []
    for idx, outer in enumerate(kept):
        ox1, oy1, ox2, oy2 = outer["bbox"]
        outer_area = max(1.0, float((ox2 - ox1) * (oy2 - oy1)))
        contained_count = 0
        for jdx, inner in enumerate(kept):
            if idx == jdx:
                continue
            ix1, iy1, ix2, iy2 = inner["bbox"]
            inner_area = max(1.0, float((ix2 - ix1) * (iy2 - iy1)))
            if outer_area <= 2.0 * inner_area:
                continue
            inter_x1 = max(ox1, ix1)
            inter_y1 = max(oy1, iy1)
            inter_x2 = min(ox2, ix2)
            inter_y2 = min(oy2, iy2)
            inter_area = max(0.0, float(inter_x2 - inter_x1)) * max(0.0, float(inter_y2 - inter_y1))
            if (inter_area / inner_area) >= 0.7:
                contained_count += 1
                if contained_count >= 2:
                    break
        if contained_count < 2:
            filtered.append(outer)
    return filtered
