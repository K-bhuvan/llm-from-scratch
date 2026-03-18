from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset


def load_instruction_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise ValueError(f"Instruction data file not found: {path}")

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_idx, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue

            payload = json.loads(line)
            prompt = str(payload.get("prompt", "")).strip()
            response = str(payload.get("response", "")).strip()
            if not prompt or not response:
                continue

            rows.append({"prompt": prompt, "response": response})

    if not rows:
        raise ValueError(f"No usable prompt/response rows found in {path}")
    return rows


def build_sft_examples(
    rows: list[dict[str, str]],
    tokenizer: Tokenizer,
    max_seq_len: int,
    bos_token_id: int,
    eos_token_id: int,
) -> tuple[list[dict[str, list[int]]], int]:
    examples: list[dict[str, list[int]]] = []
    dropped = 0

    for row in rows:
        prompt_ids = tokenizer.encode(row["prompt"]).ids
        response_ids = tokenizer.encode(row["response"]).ids
        if not response_ids:
            dropped += 1
            continue

        input_ids = [bos_token_id] + prompt_ids + response_ids + [eos_token_id]
        labels = ([-100] * (1 + len(prompt_ids))) + response_ids + [eos_token_id]

        if len(input_ids) > max_seq_len:
            input_ids = input_ids[:max_seq_len]
            labels = labels[:max_seq_len]

        if all(label == -100 for label in labels):
            dropped += 1
            continue

        examples.append({"input_ids": input_ids, "labels": labels})

    if not examples:
        raise ValueError("All examples were dropped during tokenization/truncation.")

    return examples, dropped


class SFTDataset(Dataset[dict[str, list[int]]]):
    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


def collate_sft_batch(
    batch: list[dict[str, list[int]]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    max_len = max(len(row["input_ids"]) for row in batch)
    batch_size = len(batch)

    input_ids = torch.full((batch_size, max_len), fill_value=pad_token_id, dtype=torch.long)
    labels = torch.full((batch_size, max_len), fill_value=-100, dtype=torch.long)

    for row_idx, row in enumerate(batch):
        row_len = len(row["input_ids"])
        input_ids[row_idx, :row_len] = torch.tensor(row["input_ids"], dtype=torch.long)
        labels[row_idx, :row_len] = torch.tensor(row["labels"], dtype=torch.long)

    return {"input_ids": input_ids, "labels": labels}