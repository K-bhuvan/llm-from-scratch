from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass


@dataclass(frozen=True)
class DPOConfig:
    train_file: str = "preference_train.jsonl"
    validation_file: str = "preference_validation.jsonl"
    sequence_length: int = 512

    micro_batch_size: int = 1
    grad_accum_steps: int = 8
    max_steps: int = 800

    learning_rate: float = 5e-6
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip_norm: float = 1.0
    dpo_beta: float = 0.1

    warmup_steps: int = 50
    eval_every_steps: int = 100
    eval_batches: int = 30
    log_every_steps: int = 10
    save_every_steps: int = 200

    seed: int = 42

    use_amp: bool = True
    amp_dtype: str = "bfloat16"

    def to_dict(self) -> dict[str, object]:
        return asdict(self)