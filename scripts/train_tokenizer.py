from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

from llm_from_scratch.tokenizer_config import DEFAULT_TOKENIZER_CONFIG
from llm_from_scratch.tokenizer_config import TokenizerConfig
from llm_from_scratch.tokenizer_config import build_tokenizer
from llm_from_scratch.tokenizer_config import build_trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a byte-level BPE tokenizer on local UTF-8 text files."
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        required=True,
        help="Folder containing .txt files for tokenizer training.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Folder where tokenizer artifacts will be saved.",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=DEFAULT_TOKENIZER_CONFIG.vocab_size,
        help="Target vocabulary size.",
    )
    parser.add_argument(
        "--min-frequency",
        type=int,
        default=DEFAULT_TOKENIZER_CONFIG.min_frequency,
        help="Minimum merge frequency for BPE training.",
    )
    return parser.parse_args()


def find_text_files(input_dir: Path) -> list[Path]:
    if not input_dir.exists() or not input_dir.is_dir():
        raise ValueError(f"Input directory does not exist or is not a directory: {input_dir}")

    text_files = sorted(input_dir.rglob("*.txt"))
    if not text_files:
        raise ValueError(f"No .txt files found under: {input_dir}")
    return text_files


def training_corpus(paths: list[Path]) -> Iterable[str]:
    for path in paths:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if line:
                    yield line


def save_metadata(output_dir: Path, config: TokenizerConfig, text_files: list[Path]) -> None:
    metadata = {
        "tokenizer_type": "byte_level_bpe",
        "config": config.to_dict(),
        "training_files": [str(path) for path in text_files],
        "training_file_count": len(text_files),
    }
    metadata_path = output_dir / "tokenizer_config.json"
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()

    config = TokenizerConfig(
        vocab_size=args.vocab_size,
        min_frequency=args.min_frequency,
    )
    text_files = find_text_files(args.input_dir)

    tokenizer = build_tokenizer(config)
    trainer = build_trainer(config)

    print(f"Found {len(text_files)} training files")
    print(f"Training byte-level BPE tokenizer with vocab_size={config.vocab_size}")

    tokenizer.train_from_iterator(training_corpus(text_files), trainer=trainer)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(args.output_dir / "tokenizer.json"))
    save_metadata(args.output_dir, config, text_files)

    print(f"Saved tokenizer artifacts to: {args.output_dir}")


if __name__ == "__main__":
    main()