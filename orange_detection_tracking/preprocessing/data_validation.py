from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import cv2

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def validate_yolo_dataset(root: Path) -> dict:
    report: dict = {"root": str(root), "valid": True, "splits": {}, "errors": []}
    for split in ("train", "val", "test"):
        image_dir = root / "images" / split
        label_dir = root / "labels" / split
        if not image_dir.is_dir():
            report["valid"] = False
            report["errors"].append(f"Missing image directory: {image_dir}")
            continue

        images = sorted(p for p in image_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        missing_labels = 0
        invalid_labels = 0
        boxes = 0
        for image_path in images:
            label_path = label_dir / f"{image_path.stem}.txt"
            if not label_path.is_file():
                missing_labels += 1
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                invalid_labels += 1
                continue
            for line in label_path.read_text(encoding="utf-8").splitlines():
                fields = line.split()
                if len(fields) != 5:
                    invalid_labels += 1
                    continue
                try:
                    cls, x, y, w, h = map(float, fields)
                except ValueError:
                    invalid_labels += 1
                    continue
                if int(cls) != 0:
                    invalid_labels += 1
                if not (0 < w <= 1 and 0 < h <= 1 and 0 <= x <= 1 and 0 <= y <= 1):
                    invalid_labels += 1
                else:
                    boxes += 1

        report["splits"][split] = {
            "images": len(images),
            "missing_labels": missing_labels,
            "invalid_labels": invalid_labels,
            "boxes": boxes,
        }
        if missing_labels or invalid_labels:
            report["valid"] = False

    if not (root / "data.yaml").is_file():
        report["errors"].append("Missing data.yaml")
        report["valid"] = False
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = validate_yolo_dataset(args.root)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["valid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
