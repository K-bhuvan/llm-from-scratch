from __future__ import annotations

from dataclasses import asdict
from dataclasses import dataclass

from tokenizers import Tokenizer
from tokenizers import decoders
from tokenizers import models
from tokenizers import normalizers
from tokenizers import pre_tokenizers
from tokenizers import processors
from tokenizers.trainers import BpeTrainer


@dataclass(frozen=True)
class TokenizerConfig:
    vocab_size: int = 32_000
    min_frequency: int = 2
    special_tokens: tuple[str, ...] = ("<pad>", "<bos>", "<eos>", "<unk>")
    unk_token: str = "<unk>"
    normalize_text: bool = True

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


DEFAULT_TOKENIZER_CONFIG = TokenizerConfig()


def build_tokenizer(config: TokenizerConfig) -> Tokenizer:
    tokenizer = Tokenizer(models.BPE(unk_token=config.unk_token))

    if config.normalize_text:
        tokenizer.normalizer = normalizers.Sequence([normalizers.NFKC()])

    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()
    tokenizer.post_processor = processors.ByteLevel(trim_offsets=False)

    return tokenizer


def build_trainer(config: TokenizerConfig) -> BpeTrainer:
    return BpeTrainer(
        vocab_size=config.vocab_size,
        min_frequency=config.min_frequency,
        special_tokens=list(config.special_tokens),
        show_progress=True,
    )