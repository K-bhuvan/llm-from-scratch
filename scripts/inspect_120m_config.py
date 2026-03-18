from __future__ import annotations

from llm_from_scratch.model_config import DEFAULT_120M_CONFIG
from llm_from_scratch.model_config import parameter_breakdown
from llm_from_scratch.model_config import static_training_memory_gb


def format_millions(value: int) -> str:
    return f"{value / 1_000_000:.2f}M"


def main() -> None:
    config = DEFAULT_120M_CONFIG
    breakdown = parameter_breakdown(config)

    print("120M MVP architecture")
    print(f"layers               : {config.n_layers}")
    print(f"hidden size          : {config.d_model}")
    print(f"attention heads      : {config.n_heads}")
    print(f"ffn hidden size      : {config.ffn_hidden_size}")
    print(f"vocab size           : {config.vocab_size}")
    print(f"max sequence length  : {config.max_seq_len}")
    print(f"tied embeddings      : {config.tie_word_embeddings}")
    print()
    print("Parameter breakdown")
    print(f"embeddings           : {format_millions(breakdown['embeddings'])}")
    print(f"attention per block  : {format_millions(breakdown['attention_per_block'])}")
    print(f"mlp per block        : {format_millions(breakdown['mlp_per_block'])}")
    print(f"norms per block      : {format_millions(breakdown['norms_per_block'])}")
    print(f"transformer total    : {format_millions(breakdown['transformer_total'])}")
    print(f"final layers         : {format_millions(breakdown['final_layers'])}")
    print(f"total parameters     : {format_millions(breakdown['total'])}")
    print()
    print(
        "rough static training memory (AdamW mixed precision, no activations): "
        f"{static_training_memory_gb(config):.2f} GB"
    )


if __name__ == "__main__":
    main()