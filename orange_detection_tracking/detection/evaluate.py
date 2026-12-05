from __future__ import annotations

import argparse
import json
from pathlib import Path


def evaluate(weights: str | Path, data_config: str | Path, split: str = "test") -> dict:
    from ultralytics import YOLO

    model = YOLO(str(weights))
    metrics = model.val(data=str(data_config), split=split, plots=True, verbose=True)
    report = {
        "precision": float(metrics.box.mp),
        "recall": float(metrics.box.mr),
        "map50": float(metrics.box.map50),
        "map50_95": float(metrics.box.map),
        "speed_ms_per_image": dict(metrics.speed),
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--output", type=Path, default=Path("outputs/evaluation/test_metrics.json"))
    args = parser.parse_args()
    report = evaluate(args.weights, args.data, "test")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
