from __future__ import annotations

import argparse
import json
from pathlib import Path

from llm_from_scratch.data_config import DEFAULT_TINYSTORIES_CONFIG
from llm_from_scratch.data_config import TinyStoriesPrepConfig
from llm_from_scratch.data_prep import iter_clean_texts
from llm_from_scratch.data_prep import load_tinystories_splits
from llm_from_scratch.data_prep import load_tokenizer
from llm_from_scratch.data_prep import maybe_limit_dataset
from llm_from_scratch.data_prep import pack_texts_to_jsonl
from llm_from_scratch.data_prep import write_cleaned_jsonl
from llm_from_scratch.data_prep import write_tokenizer_input_shards


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download TinyStories, export raw text, and optionally pack token IDs."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Folder where prepared data artifacts will be saved.",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        default=None,
        help="Optional path to tokenizer.json for sequence packing.",
    )
    parser.add_argument(
        "--sequence-length",
        type=int,
        default=DEFAULT_TINYSTORIES_CONFIG.sequence_length,
        help="Fixed sequence length for packed token IDs.",
    )
    parser.add_argument(
        "--raw-shard-size",
        type=int,
        default=DEFAULT_TINYSTORIES_CONFIG.raw_shard_size,
        help="Number of documents per raw text shard used for tokenizer training.",
    )
    parser.add_argument(
        "--max-train-examples",
        type=int,
        default=None,
        help="Optional cap on train examples for faster iteration.",
    )
    parser.add_argument(
        "--max-validation-examples",
        type=int,
        default=None,
        help="Optional cap on validation examples for faster iteration.",
    )
    return parser.parse_args()


def save_manifest(output_dir: Path, manifest: dict[str, object]) -> None:
    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()

    config = TinyStoriesPrepConfig(
        raw_shard_size=args.raw_shard_size,
        sequence_length=args.sequence_length,
    )

    output_dir = args.output_dir
    tokenizer_input_dir = output_dir / "tokenizer_input"
    cleaned_dir = output_dir / "cleaned"
    packed_dir = output_dir / "packed"

    print("Loading TinyStories splits")
    train_dataset, validation_dataset = load_tinystories_splits(config)

    train_dataset = maybe_limit_dataset(train_dataset, args.max_train_examples)
    validation_dataset = maybe_limit_dataset(validation_dataset, args.max_validation_examples)

    train_texts = list(iter_clean_texts(train_dataset, config.text_field, config.normalize_text))
    validation_texts = list(
        iter_clean_texts(validation_dataset, config.text_field, config.normalize_text)
    )

    print(f"Prepared {len(train_texts)} cleaned train texts")
    print(f"Prepared {len(validation_texts)} cleaned validation texts")

    tokenizer_docs, tokenizer_shards = write_tokenizer_input_shards(
        train_texts,
        tokenizer_input_dir,
        shard_size=config.raw_shard_size,
    )
    train_jsonl_count = write_cleaned_jsonl(train_texts, cleaned_dir / "train.jsonl")
    validation_jsonl_count = write_cleaned_jsonl(
        validation_texts,
        cleaned_dir / "validation.jsonl",
    )

    manifest: dict[str, object] = {
        "dataset": config.to_dict(),
        "train_examples": len(train_texts),
        "validation_examples": len(validation_texts),
        "tokenizer_input_documents": tokenizer_docs,
        "tokenizer_input_shards": tokenizer_shards,
        "cleaned_jsonl": {
            "train": train_jsonl_count,
            "validation": validation_jsonl_count,
        },
    }

    if args.tokenizer_path is not None:
        print(f"Packing token IDs with tokenizer: {args.tokenizer_path}")
        tokenizer = load_tokenizer(args.tokenizer_path)
        train_packing_stats = pack_texts_to_jsonl(
            train_texts,
            tokenizer,
            packed_dir / "train.jsonl",
            sequence_length=config.sequence_length,
            add_bos=config.add_bos,
            add_eos=config.add_eos,
        )
        validation_packing_stats = pack_texts_to_jsonl(
            validation_texts,
            tokenizer,
            packed_dir / "validation.jsonl",
            sequence_length=config.sequence_length,
            add_bos=config.add_bos,
            add_eos=config.add_eos,
        )
        manifest["packed"] = {
            "sequence_length": config.sequence_length,
            "train": train_packing_stats,
            "validation": validation_packing_stats,
        }
    else:
        print("Skipping token packing because --tokenizer-path was not provided")

    save_manifest(output_dir, manifest)
    print(f"Saved prepared dataset artifacts to: {output_dir}")


if __name__ == "__main__":
    main()