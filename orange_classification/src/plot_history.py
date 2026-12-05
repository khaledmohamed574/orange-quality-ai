from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def plot_history(history_path: Path, reports_dir: Path) -> dict:
    history = json.loads(history_path.read_text(encoding="utf-8"))["history"]
    if not history:
        raise ValueError("Training history is empty")

    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_accuracy = [row["train_accuracy"] for row in history]
    val_accuracy = [row["val_accuracy"] for row in history]

    reports_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].plot(epochs, train_loss, label="Train loss")
    axes[0].plot(epochs, val_loss, label="Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss History")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(epochs, train_accuracy, label="Train accuracy")
    axes[1].plot(epochs, val_accuracy, label="Validation accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_title("Accuracy History")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    fig.tight_layout()
    output = reports_dir / "training_plots.png"
    fig.savefig(output, dpi=160)
    return {"epochs_completed": len(history), "plot": str(output)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--history", type=Path, default=Path("orange_classification/reports/training_history.json"))
    parser.add_argument("--reports", type=Path, default=Path("orange_classification/reports"))
    args = parser.parse_args()
    print(json.dumps(plot_history(args.history, args.reports), indent=2))


if __name__ == "__main__":
    main()
