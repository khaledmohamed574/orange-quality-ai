from __future__ import annotations

import argparse
import hashlib
import random
import shutil
from pathlib import Path

import cv2


def prepare_yolo_split(source_root: Path, output_root: Path, seed: int = 42) -> dict:
    """Create a YOLO layout only when an annotation source is supplied."""
    yolo_labels = list(source_root.rglob("*.txt"))
    if not yolo_labels:
        raise ValueError("No YOLO .txt annotations found. This script refuses to fabricate labels.")

    image_by_stem: dict[str, Path] = {}
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    for image in source_root.rglob("*"):
        if image.is_file() and image.suffix.lower() in extensions:
            image_by_stem.setdefault(image.stem, image)

    groups: dict[str, list[tuple[Path, Path]]] = {}
    for label in yolo_labels:
        image = image_by_stem.get(label.stem)
        if image is None:
            continue
        digest = hashlib.sha1(image.read_bytes()).hexdigest()
        groups.setdefault(digest, []).append((image, label))

    samples = [items[0] for items in groups.values()]
    random.Random(seed).shuffle(samples)
    train_end = int(len(samples) * 0.70)
    val_end = int(len(samples) * 0.85)

    for split, items in (
        ("train", samples[:train_end]),
        ("val", samples[train_end:val_end]),
        ("test", samples[val_end:]),
    ):
        (output_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for image, label in items:
            shutil.copy2(image, output_root / "images" / split / image.name)
            shutil.copy2(label, output_root / "labels" / split / label.name)

    return {"train": train_end, "val": val_end - train_end, "test": len(samples) - val_end}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(prepare_yolo_split(args.source, args.output, args.seed))


if __name__ == "__main__":
    main()
