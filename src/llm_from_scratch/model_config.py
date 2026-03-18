from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class GPTConfig:
    """Compact GPT-style config used to reason about model scale.

    The formulas in this module are approximate by design. They are here to
    explain how architecture choices affect parameter count before we build the
    actual model and training loop.
    """

    vocab_size: int = 32_000
    max_seq_len: int = 512
    n_layers: int = 14
    d_model: int = 768
    n_heads: int = 12
    ffn_hidden_size: int = 3_072
    tie_word_embeddings: bool = True
    use_bias: bool = True

    def validate(self) -> None:
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.ffn_hidden_size < self.d_model:
            raise ValueError("ffn_hidden_size must be at least d_model")
        if self.vocab_size <= 0 or self.max_seq_len <= 0:
            raise ValueError("vocab_size and max_seq_len must be positive")
        if self.n_layers <= 0 or self.d_model <= 0 or self.n_heads <= 0:
            raise ValueError("n_layers, d_model, and n_heads must be positive")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads


def _linear_params(in_features: int, out_features: int, use_bias: bool) -> int:
    weight = in_features * out_features
    bias = out_features if use_bias else 0
    return weight + bias


def embedding_params(config: GPTConfig) -> int:
    config.validate()
    return config.vocab_size * config.d_model


def attention_block_params(config: GPTConfig) -> int:
    config.validate()
    q_proj = _linear_params(config.d_model, config.d_model, config.use_bias)
    k_proj = _linear_params(config.d_model, config.d_model, config.use_bias)
    v_proj = _linear_params(config.d_model, config.d_model, config.use_bias)
    out_proj = _linear_params(config.d_model, config.d_model, config.use_bias)
    return q_proj + k_proj + v_proj + out_proj


def mlp_block_params(config: GPTConfig) -> int:
    config.validate()
    up_proj = _linear_params(config.d_model, config.ffn_hidden_size, config.use_bias)
    down_proj = _linear_params(config.ffn_hidden_size, config.d_model, config.use_bias)
    return up_proj + down_proj


def layer_norm_params(config: GPTConfig, count: int) -> int:
    config.validate()
    return count * (2 * config.d_model)


def transformer_block_params(config: GPTConfig) -> int:
    config.validate()
    return (
        attention_block_params(config)
        + mlp_block_params(config)
        + layer_norm_params(config, count=2)
    )


def final_layer_params(config: GPTConfig) -> int:
    config.validate()
    final_norm = layer_norm_params(config, count=1)
    if config.tie_word_embeddings:
        lm_head = 0
    else:
        lm_head = config.vocab_size * config.d_model
        if config.use_bias:
            lm_head += config.vocab_size
    return final_norm + lm_head


def total_parameters(config: GPTConfig) -> int:
    config.validate()
    return (
        embedding_params(config)
        + (config.n_layers * transformer_block_params(config))
        + final_layer_params(config)
    )


def parameter_breakdown(config: GPTConfig) -> dict[str, int]:
    config.validate()
    embeddings = embedding_params(config)
    attention_per_block = attention_block_params(config)
    mlp_per_block = mlp_block_params(config)
    norms_per_block = layer_norm_params(config, count=2)
    transformer_total = config.n_layers * transformer_block_params(config)
    final_layers = final_layer_params(config)
    total = total_parameters(config)

    return {
        "embeddings": embeddings,
        "attention_per_block": attention_per_block,
        "mlp_per_block": mlp_per_block,
        "norms_per_block": norms_per_block,
        "transformer_total": transformer_total,
        "final_layers": final_layers,
        "total": total,
    }


def static_training_memory_gb(config: GPTConfig, bytes_per_parameter: int = 16) -> float:
    """Rule-of-thumb static memory for AdamW mixed-precision training.

    This excludes activations, temporary kernels, dataloader buffers, and memory
    fragmentation. It is meant to explain scale, not replace measurement.
    """

    config.validate()
    return total_parameters(config) * bytes_per_parameter / (1024 ** 3)


DEFAULT_120M_CONFIG = GPTConfig()