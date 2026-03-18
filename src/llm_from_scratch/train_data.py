from __future__ import annotations

from pathlib import Path

import torch
from datasets import Dataset
from datasets import load_dataset


def load_packed_jsonl(path: Path) -> Dataset:
    if not path.exists():
        raise ValueError(f"Packed data file not found: {path}")

    dataset_dict = load_dataset("json", data_files={"data": str(path)})
    dataset = dataset_dict["data"]
    if "input_ids" not in dataset.column_names:
        raise ValueError(f"Expected 'input_ids' column in {path}")
    return dataset


def collate_input_ids(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
    # All examples are expected to already be fixed-length sequences.
    input_ids = torch.tensor([row["input_ids"] for row in batch], dtype=torch.long)
    return {"input_ids": input_ids}
