from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass


@dataclass(frozen=True)
class TinyStoriesPrepConfig:
    dataset_name: str = "roneneldan/TinyStories"
    train_split: str = "train"
    validation_split: str = "validation"
    text_field: str = "text"
    raw_shard_size: int = 5_000
    sequence_length: int = 512
    add_bos: bool = True
    add_eos: bool = True
    normalize_text: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DEFAULT_TINYSTORIES_CONFIG = TinyStoriesPrepConfig()