from __future__ import annotations

import json
from pathlib import Path

import torch
from tokenizers import Tokenizer
from torch.utils.data import Dataset


def load_preference_jsonl(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        raise ValueError(f"Preference data file not found: {path}")

    rows: list[dict[str, str]] = []
    with path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if not line:
                continue

            payload = json.loads(line)
            prompt = str(payload.get("prompt", "")).strip()
            chosen = str(payload.get("chosen", "")).strip()
            rejected = str(payload.get("rejected", "")).strip()
            if not prompt or not chosen or not rejected:
                continue

            rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})

    if not rows:
        raise ValueError(f"No usable prompt/chosen/rejected rows found in {path}")
    return rows


def _tokenize_pair(
    tokenizer: Tokenizer,
    prompt: str,
    response: str,
    max_seq_len: int,
    bos_token_id: int,
    eos_token_id: int,
) -> tuple[list[int], list[int]] | None:
    prompt_ids = tokenizer.encode(prompt).ids
    response_ids = tokenizer.encode(response).ids
    if not response_ids:
        return None

    input_ids = [bos_token_id] + prompt_ids + response_ids + [eos_token_id]
    labels = ([-100] * (1 + len(prompt_ids))) + response_ids + [eos_token_id]

    if len(input_ids) > max_seq_len:
        input_ids = input_ids[:max_seq_len]
        labels = labels[:max_seq_len]

    if all(label == -100 for label in labels):
        return None

    return input_ids, labels


def build_dpo_examples(
    rows: list[dict[str, str]],
    tokenizer: Tokenizer,
    max_seq_len: int,
    bos_token_id: int,
    eos_token_id: int,
) -> tuple[list[dict[str, list[int]]], int]:
    examples: list[dict[str, list[int]]] = []
    dropped = 0

    for row in rows:
        chosen_pair = _tokenize_pair(
            tokenizer,
            row["prompt"],
            row["chosen"],
            max_seq_len,
            bos_token_id,
            eos_token_id,
        )
        rejected_pair = _tokenize_pair(
            tokenizer,
            row["prompt"],
            row["rejected"],
            max_seq_len,
            bos_token_id,
            eos_token_id,
        )

        if chosen_pair is None or rejected_pair is None:
            dropped += 1
            continue

        chosen_input_ids, chosen_labels = chosen_pair
        rejected_input_ids, rejected_labels = rejected_pair
        examples.append(
            {
                "chosen_input_ids": chosen_input_ids,
                "chosen_labels": chosen_labels,
                "rejected_input_ids": rejected_input_ids,
                "rejected_labels": rejected_labels,
            }
        )

    if not examples:
        raise ValueError("All preference examples were dropped during tokenization/truncation.")

    return examples, dropped


class DpoDataset(Dataset[dict[str, list[int]]]):
    def __init__(self, examples: list[dict[str, list[int]]]) -> None:
        self.examples = examples

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, index: int) -> dict[str, list[int]]:
        return self.examples[index]


def _pad_tensor(rows: list[list[int]], pad_value: int) -> torch.Tensor:
    max_len = max(len(row) for row in rows)
    tensor = torch.full((len(rows), max_len), fill_value=pad_value, dtype=torch.long)
    for idx, row in enumerate(rows):
        tensor[idx, : len(row)] = torch.tensor(row, dtype=torch.long)
    return tensor


def collate_dpo_batch(
    batch: list[dict[str, list[int]]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    chosen_input_ids = _pad_tensor([row["chosen_input_ids"] for row in batch], pad_value=pad_token_id)
    chosen_labels = _pad_tensor([row["chosen_labels"] for row in batch], pad_value=-100)
    rejected_input_ids = _pad_tensor(
        [row["rejected_input_ids"] for row in batch],
        pad_value=pad_token_id,
    )
    rejected_labels = _pad_tensor([row["rejected_labels"] for row in batch], pad_value=-100)

    return {
        "chosen_input_ids": chosen_input_ids,
        "chosen_labels": chosen_labels,
        "rejected_input_ids": rejected_input_ids,
        "rejected_labels": rejected_labels,
    }