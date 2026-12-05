from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import yaml

from orange_detection_tracking.paths import resolve_path


def train(config_path: str | Path) -> str:
    resolved_config = resolve_path(config_path)
    with resolved_config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    seed = int(config.get("seed", 42))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    from ultralytics import YOLO

    instance_config = config.get("instance_dataset", {})
    raw_data_config = instance_config.get("data_config", resolved_config.parent / "data.yaml")
    data_config_path = resolve_path(str(raw_data_config), default=resolved_config.parent / "data.yaml")
    if not data_config_path.is_file():
        raise FileNotFoundError(
            f"Missing YOLO instance data config: {data_config_path}. "
            "Provide verified orange bounding-box annotations before training."
        )

    weights_ref = str(config["model"])
    weights_candidate = resolve_path(weights_ref)
    if not weights_candidate.is_file():
        packaged_weights = resolved_config.parent.parent / "weights" / Path(weights_ref).name
        if packaged_weights.is_file():
            weights_candidate = packaged_weights
    model = YOLO(str(weights_candidate) if weights_candidate.is_file() else weights_ref)
    results = model.train(
        data=str(data_config_path),
        imgsz=int(config["imgsz"]),
        epochs=int(config["epochs"]),
        batch=int(config["batch"]),
        patience=int(config["patience"]),
        seed=seed,
        device=config["device"],
        workers=int(config["workers"]),
        cos_lr=bool(config["cos_lr"]),
        mosaic=float(config["mosaic"]),
        translate=float(config["translate"]),
        scale=float(config["scale"]),
        fliplr=float(config["fliplr"]),
        hsv_h=float(config["hsv_h"]),
        hsv_s=float(config["hsv_s"]),
        hsv_v=float(config["hsv_v"]),
        project="outputs/training",
        name="orange_yolo11",
        exist_ok=False,
    )
    return str(results.save_dir / "weights" / "best.pt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/model.yaml"))
    args = parser.parse_args()
    print(train(args.config))


if __name__ == "__main__":
    main()
