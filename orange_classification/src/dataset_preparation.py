from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

CANONICAL_CLASS_NAMES = {
    "fresh": "fresh",
    "fresh_orange": "fresh",
    "green": "green",
    "green_orange": "green",
    "cankered": "cankered",
    "cankered_orange": "cankered",
    "rotten": "rotten",
    "rotten_orange": "rotten",
    "blackspotted": "blackspotted",
    "blackspotted_orange": "blackspotted",
}


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def prepare_split(source: Path, manifest_path: Path, seed: int = 42) -> dict:
    if not source.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {source}")

    class_to_paths: dict[str, list[Path]] = defaultdict(list)
    seen_hashes: dict[str, str] = {}
    excluded_duplicates: list[dict[str, str]] = []
    excluded_corrupt: list[dict[str, str]] = []

    for class_dir in sorted(source.iterdir(), key=lambda p: p.name):
        if not class_dir.is_dir():
            continue
        for path in sorted(class_dir.rglob("*")):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception as exc:
                excluded_corrupt.append({"path": str(path), "reason": str(exc)})
                continue

            digest = md5(path)
            if digest in seen_hashes:
                excluded_duplicates.append({
                    "path": str(path),
                    "kept_path": seen_hashes[digest],
                    "reason": "exact duplicate",
                })
                continue
            seen_hashes[digest] = str(path)
            class_name = CANONICAL_CLASS_NAMES.get(class_dir.name, class_dir.name)
            class_to_paths[class_name].append(path)

    rng = random.Random(seed)
    manifest: dict[str, dict] = {"train": {}, "val": {}, "test": {}}
    counts: dict[str, dict[str, int]] = {}

    for class_name in sorted(class_to_paths):
        paths = class_to_paths[class_name]
        rng.shuffle(paths)
        test_count = int(len(paths) * 0.15)
        val_count = int(len(paths) * 0.15)
        train_count = len(paths) - test_count - val_count

        test_paths = paths[:test_count]
        val_paths = paths[test_count:test_count + val_count]
        train_paths = paths[test_count + val_count:]

        for split_name, split_paths in (("train", train_paths), ("val", val_paths), ("test", test_paths)):
            manifest[split_name][class_name] = [str(path) for path in split_paths]
        counts[class_name] = {"train": train_count, "val": val_count, "test": test_count}

    split_manifest = {
        "seed": seed,
        "strategy": "stratified-random-fixed-seed",
        "source": str(source),
        "split_ratios": {"train": 0.70, "val": 0.15, "test": 0.15},
        "class_counts": counts,
        "excluded_corrupt": excluded_corrupt,
        "excluded_exact_duplicates": excluded_duplicates,
        "splits": manifest,
    }

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(split_manifest, indent=2), encoding="utf-8")
    return split_manifest


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("orignal_data/dataset"))
    parser.add_argument("--manifest", type=Path, default=Path("orange_classification/dataset/split_manifest.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    report = prepare_split(args.source, args.manifest, args.seed)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
