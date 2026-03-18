from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare prompt/chosen/rejected JSONL files for DPO training."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where preference_train.jsonl and preference_validation.jsonl are saved.",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default="Anthropic/hh-rlhf",
        help="Hugging Face preference dataset name to load.",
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
        default=20000,
        help="Optional cap on train examples after split.",
    )
    parser.add_argument(
        "--validation-limit",
        type=int,
        default=1000,
        help="Optional cap on validation examples after split.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for split reproducibility.",
    )
    return parser.parse_args()


def split_prompt_response(transcript: str) -> tuple[str, str] | None:
    text = transcript.strip()
    marker_candidates = ["\n\nAssistant:", "Assistant:"]

    marker_idx = -1
    marker_used = ""
    for marker in marker_candidates:
        idx = text.rfind(marker)
        if idx > marker_idx:
            marker_idx = idx
            marker_used = marker

    if marker_idx < 0:
        return None

    prompt = text[: marker_idx + len(marker_used)].strip() + "\n"
    response = text[marker_idx + len(marker_used) :].strip()
    if not prompt or not response:
        return None
    return prompt, response


def format_row(raw: dict[str, object]) -> dict[str, str] | None:
    chosen_raw = str(raw.get("chosen", "")).strip()
    rejected_raw = str(raw.get("rejected", "")).strip()
    if not chosen_raw or not rejected_raw:
        return None

    chosen_split = split_prompt_response(chosen_raw)
    rejected_split = split_prompt_response(rejected_raw)
    if chosen_split is None or rejected_split is None:
        return None

    chosen_prompt, chosen_response = chosen_split
    rejected_prompt, rejected_response = rejected_split
    if chosen_prompt != rejected_prompt:
        return None

    return {
        "prompt": chosen_prompt,
        "chosen": chosen_response,
        "rejected": rejected_response,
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
    train_path = args.output_dir / "preference_train.jsonl"
    val_path = args.output_dir / "preference_validation.jsonl"
    manifest_path = args.output_dir / "preference_manifest.json"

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