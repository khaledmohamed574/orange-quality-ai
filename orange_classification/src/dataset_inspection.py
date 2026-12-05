from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def inspect_dataset(source: Path) -> dict:
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {source}")

    class_counts: Counter[str] = Counter()
    dimensions: Counter[tuple[int, int]] = Counter()
    formats: Counter[str] = Counter()
    corrupt: list[str] = []
    hash_owner: dict[str, str] = {}
    duplicates: list[list[str]] = []

    for class_dir in sorted(source.iterdir()):
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            class_counts[class_dir.name] += 1
            try:
                with Image.open(path) as image:
                    image.verify()
                with Image.open(path) as image:
                    dimensions[(image.width, image.height)] += 1
                    formats[image.format or "UNKNOWN"] += 1

                digest = hashlib.md5(path.read_bytes()).hexdigest()
                if digest in hash_owner:
                    duplicates.append([hash_owner[digest], str(path)])
                else:
                    hash_owner[digest] = str(path)
            except Exception as exc:
                corrupt.append(f"{path}: {exc}")

    total = sum(class_counts.values())
    return {
        "source": str(source),
        "total_images": total,
        "class_counts": dict(sorted(class_counts.items())),
        "class_distribution_percent": {
            name: round(count / total * 100.0, 4) if total else 0.0
            for name, count in sorted(class_counts.items())
        },
        "dimensions": {f"{w}x{h}": count for (w, h), count in dimensions.most_common()},
        "formats": dict(sorted(formats.items())),
        "corrupt_count": len(corrupt),
        "corrupt_images": corrupt,
        "exact_duplicate_count": len(duplicates),
        "exact_duplicates": duplicates,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("orignal_data/dataset"))
    parser.add_argument("--output", type=Path, default=Path("orange_classification/reports/dataset_report.json"))
    args = parser.parse_args()
    report = inspect_dataset(args.source)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
