from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="Orange quality classification pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    inspect_parser = subparsers.add_parser("inspect")
    inspect_parser.add_argument("--source", type=Path, default=Path("orignal_data/dataset"))
    inspect_parser.add_argument("--output", type=Path, default=Path("orange_classification/reports/dataset_report.json"))

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--source", type=Path, default=Path("orignal_data/dataset"))
    prepare_parser.add_argument("--manifest", type=Path, default=Path("orange_classification/dataset/split_manifest.json"))
    prepare_parser.add_argument("--seed", type=int, default=42)

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--config", type=Path, default=Path("orange_classification/config/config.yaml"))

    evaluate_parser = subparsers.add_parser("evaluate")
    evaluate_parser.add_argument("--model", type=Path, default=Path("orange_classification/models/best_model.pth"))

    predict_parser = subparsers.add_parser("predict")
    predict_parser.add_argument("--image", type=Path, required=True)
    predict_parser.add_argument("--model", type=Path, default=Path("orange_classification/models/best_model.pth"))

    args = parser.parse_args()

    if args.command == "inspect":
        from .src.dataset_inspection import inspect_dataset
        report = inspect_dataset(args.source)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2))
    elif args.command == "prepare":
        from .src.dataset_preparation import prepare_split
        print(json.dumps(prepare_split(args.source, args.manifest, args.seed), indent=2))
    elif args.command == "train":
        from .src.train import train
        print(json.dumps(train(args.config), indent=2))
    elif args.command == "evaluate":
        from .src.evaluate import evaluate
        class_names = ["fresh", "green", "cankered", "rotten", "blackspotted"]
        print(json.dumps(evaluate(args.model, Path("orange_classification/dataset/split_manifest.json"), Path("orange_classification/reports"), class_names), indent=2))
    elif args.command == "predict":
        from .src.inference import predict_image
        print(json.dumps(predict_image(args.image, args.model), indent=2))


if __name__ == "__main__":
    main()
