from __future__ import annotations

import json
import re
import unicodedata
from pathlib import Path
from typing import Iterable

from datasets import Dataset
from datasets import load_dataset
from tokenizers import Tokenizer

from llm_from_scratch.data_config import TinyStoriesPrepConfig


def load_tinystories_splits(config: TinyStoriesPrepConfig) -> tuple[Dataset, Dataset]:
    dataset = load_dataset(config.dataset_name)
    return dataset[config.train_split], dataset[config.validation_split]


def maybe_limit_dataset(dataset: Dataset, limit: int | None) -> Dataset:
    if limit is None:
        return dataset
    limit = min(limit, len(dataset))
    return dataset.select(range(limit))


def normalize_text(text: str, enabled: bool) -> str:
    if not enabled:
        return text.strip()

    text = unicodedata.normalize("NFKC", text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def iter_clean_texts(dataset: Dataset, text_field: str, normalize: bool) -> Iterable[str]:
    for row in dataset:
        text = normalize_text(str(row[text_field]), enabled=normalize)
        if text:
            yield text


def write_tokenizer_input_shards(texts: Iterable[str], output_dir: Path, shard_size: int) -> tuple[int, int]:
    output_dir.mkdir(parents=True, exist_ok=True)

    shard_index = 0
    shard_docs = 0
    total_docs = 0
    handle = None

    try:
        for text in texts:
            if handle is None or shard_docs >= shard_size:
                if handle is not None:
                    handle.close()
                shard_path = output_dir / f"part-{shard_index:05d}.txt"
                handle = shard_path.open("w", encoding="utf-8")
                shard_index += 1
                shard_docs = 0

            handle.write(text)
            handle.write("\n\n")
            shard_docs += 1
            total_docs += 1
    finally:
        if handle is not None:
            handle.close()

    return total_docs, shard_index


def write_cleaned_jsonl(texts: Iterable[str], output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for text in texts:
            handle.write(json.dumps({"text": text}, ensure_ascii=False))
            handle.write("\n")
            count += 1

    return count


def load_tokenizer(tokenizer_path: Path) -> Tokenizer:
    if not tokenizer_path.exists():
        raise ValueError(f"Tokenizer file not found: {tokenizer_path}")
    return Tokenizer.from_file(str(tokenizer_path))


def _special_token_id(tokenizer: Tokenizer, token: str) -> int | None:
    token_id = tokenizer.token_to_id(token)
    return token_id if token_id is not None else None


def pack_texts_to_jsonl(
    texts: Iterable[str],
    tokenizer: Tokenizer,
    output_path: Path,
    sequence_length: int,
    add_bos: bool,
    add_eos: bool,
) -> dict[str, int]:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    bos_id = _special_token_id(tokenizer, "<bos>") if add_bos else None
    eos_id = _special_token_id(tokenizer, "<eos>") if add_eos else None

    buffer: list[int] = []
    sequence_count = 0
    token_count = 0

    with output_path.open("w", encoding="utf-8") as handle:
        for text in texts:
            token_ids = tokenizer.encode(text).ids
            if bos_id is not None:
                token_ids = [bos_id] + token_ids
            if eos_id is not None:
                token_ids = token_ids + [eos_id]

            token_count += len(token_ids)
            buffer.extend(token_ids)

            while len(buffer) >= sequence_length:
                chunk = buffer[:sequence_length]
                handle.write(json.dumps({"input_ids": chunk}))
                handle.write("\n")
                buffer = buffer[sequence_length:]
                sequence_count += 1

    return {
        "packed_sequences": sequence_count,
        "packed_tokens": sequence_count * sequence_length,
        "leftover_tokens": len(buffer),
        "source_tokens": token_count,
    }