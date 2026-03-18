from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare instruction-response JSONL files for SFT training."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where instruction_train.jsonl and instruction_validation.jsonl are saved.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="databricks/databricks-dolly-15k",
        help="Hugging Face dataset name to load.",
    )
    parser.add_argument(
        "--validation-size",
        type=int,
        default=1000,
        help="Number of examples held out for validation.",
    )
    parser.add_argument(
        "--train-limit",
        type=int,
        default=None,
        help="Optional cap on train examples after split.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=None,
        help="Optional cap on validation examples after split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split reproducibility.",
    )
    return parser.parse_args()


def format_prompt(instruction: str, context: str) -> str:
    instruction = instruction.strip()
    context = context.strip()
    if context:
        return (
            "### Instruction:\n"
            f"{instruction}\n\n"
            "### Input:\n"
            f"{context}\n\n"
            "### Response:\n"
        )
    return (
        "### Instruction:\n"
        f"{instruction}\n\n"
        "### Response:\n"
    )


def format_row(raw: dict[str, object]) -> dict[str, str] | None:
    instruction = str(raw.get("instruction", "")).strip()
    context = str(raw.get("context", "")).strip()
    response = str(raw.get("response", "")).strip()
    if not instruction or not response:
        return None

    return {
        "prompt": format_prompt(instruction, context),
        "response": response,
        "category": str(raw.get("category", "")),
    }


def write_jsonl(path: Path, rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False))
            handle.write("\n")


def main() -> None:
    args = parse_args()

    print(f"Loading dataset: {args.dataset_name}")
    dataset = load_dataset(args.dataset_name, split="train")
    split = dataset.train_test_split(test_size=args.validation_size, seed=args.seed)

    train_rows: list[dict[str, str]] = []
    val_rows: list[dict[str, str]] = []

    for raw in split["train"]:
        row = format_row(raw)
        if row is not None:
            train_rows.append(row)

    for raw in split["test"]:
        row = format_row(raw)
        if row is not None:
            val_rows.append(row)

    if args.train_limit is not None:
        train_rows = train_rows[: args.train_limit]
    if args.validation_limit is not None:
        val_rows = val_rows[: args.validation_limit]

    if not train_rows:
        raise ValueError("No train rows available after formatting/filtering.")
    if not val_rows:
        raise ValueError("No validation rows available after formatting/filtering.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    train_path = args.output_dir / "instruction_train.jsonl"
    val_path = args.output_dir / "instruction_validation.jsonl"
    manifest_path = args.output_dir / "instruction_manifest.json"

    write_jsonl(train_path, train_rows)
    write_jsonl(val_path, val_rows)

    manifest = {
        "dataset_name": args.dataset_name,
        "seed": args.seed,
        "validation_size": args.validation_size,
        "train_examples": len(train_rows),
        "validation_examples": len(val_rows),
        "train_file": str(train_path),
        "validation_file": str(val_path),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Saved train split: {train_path} ({len(train_rows)} rows)")
    print(f"Saved validation split: {val_path} ({len(val_rows)} rows)")
    print(f"Saved manifest: {manifest_path}")


if __name__ == "__main__":
    main()