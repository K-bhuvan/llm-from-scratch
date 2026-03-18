"""Generation configuration for the pretrained model."""

from dataclasses import dataclass


@dataclass
class GenerationConfig:
    """Parameters controlling text generation behavior.
    
    Attributes:
        max_new_tokens: Maximum number of tokens to generate beyond the prompt.
        temperature: Controls randomness. Lower = more deterministic, higher = more diverse.
            - 0.0: Greedy decoding (always pick highest probability token)
            - ~0.7: Balanced (typical for creative text)
            - >1.0: Very diverse/random
        top_k: Only sample from top-k most probable tokens. 
            - None or 0: Disabled
            - e.g., 50: Sample from top 50 tokens
        top_p: Nucleus sampling - sample from smallest set of tokens with cumulative 
               probability >= top_p. (Enables dynamic vocabulary pruning)
            - None or 1.0: Disabled
            - e.g., 0.9: Keep tokens until cumulative prob reaches 90%
        do_sample: If False, use greedy decoding (highest prob token each step).
                   If True, sample from distribution defined by temperature/top_k/top_p.
        seed: Random seed for reproducible generation.
    """
    max_new_tokens: int = 64
    temperature: float = 0.5
    top_k: int | None = None
    top_p: float | None = None
    do_sample: bool = True
    seed: int | None = None
