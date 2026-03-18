from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate post-training metric plots from metrics.jsonl."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Training output directory containing config.json and metrics.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional output directory for plots (default: <run-dir>/plots).",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_metrics(path: Path) -> list[dict]:
    if not path.exists():
        raise ValueError(f"metrics file not found: {path}")

    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))

    if not rows:
        raise ValueError(f"No metric rows found in: {path}")
    return rows


def filter_series(rows: list[dict], key: str) -> tuple[list[int], list[float]]:
    filtered = [(int(row["step"]), float(row[key])) for row in rows if key in row]
    filtered.sort(key=lambda x: x[0])
    return [x[0] for x in filtered], [x[1] for x in filtered]


def save_loss_plot(rows: list[dict], output_path: Path, max_steps: int) -> None:
    train_steps, train_loss = filter_series(rows, "train_loss")
    val_steps, val_loss = filter_series(rows, "val_loss")

    plt.figure(figsize=(10, 5))
    if train_steps:
        plt.plot(train_steps, train_loss, label="train_loss")
    if val_steps:
        plt.plot(val_steps, val_loss, marker="o", linestyle="--", label="val_loss")

    plt.title("Pretraining Loss")
    plt.xlabel(f"Step (max_steps={max_steps})")
    plt.ylabel("Cross-Entropy Loss")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_accuracy_plot(rows: list[dict], output_path: Path, max_steps: int) -> None:
    train_steps, train_acc = filter_series(rows, "train_accuracy")
    val_steps, val_acc = filter_series(rows, "val_accuracy")

    plt.figure(figsize=(10, 5))
    if train_steps:
        plt.plot(train_steps, train_acc, label="train_accuracy")
    if val_steps:
        plt.plot(val_steps, val_acc, marker="o", linestyle="--", label="val_accuracy")

    plt.title("Pretraining Next-Token Accuracy")
    plt.xlabel(f"Step (max_steps={max_steps})")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.0)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_lr_plot(rows: list[dict], output_path: Path, max_steps: int) -> None:
    steps, lr = filter_series(rows, "lr")

    plt.figure(figsize=(10, 5))
    if steps:
        plt.plot(steps, lr, label="learning_rate")

    plt.title("Learning Rate Schedule")
    plt.xlabel(f"Step (max_steps={max_steps})")
    plt.ylabel("Learning Rate")
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir
    output_dir = args.output_dir or (run_dir / "plots")
    output_dir.mkdir(parents=True, exist_ok=True)

    config = load_json(run_dir / "config.json")
    rows = load_metrics(run_dir / "metrics.jsonl")

    max_steps = int(config["train"]["max_steps"])

    loss_path = output_dir / "loss_curve.png"
    acc_path = output_dir / "accuracy_curve.png"
    lr_path = output_dir / "lr_curve.png"

    save_loss_plot(rows, loss_path, max_steps=max_steps)
    save_accuracy_plot(rows, acc_path, max_steps=max_steps)
    save_lr_plot(rows, lr_path, max_steps=max_steps)

    print(f"Saved: {loss_path}")
    print(f"Saved: {acc_path}")
    print(f"Saved: {lr_path}")


if __name__ == "__main__":
    main()
