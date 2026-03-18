"""Generation utilities for autoregressive text generation."""

import time
from dataclasses import dataclass

import torch
from llm_from_scratch.generation_config import GenerationConfig


@dataclass(frozen=True)
class GenerationStats:
    """Performance stats for one generation call."""

    prompt_tokens: int
    generated_tokens: int
    total_sequence_tokens: int
    model_forward_tokens: int
    total_time_sec: float
    ttft_sec: float
    decode_time_sec: float
    output_toks_per_sec: float
    decode_toks_per_sec: float
    ms_per_output_token: float
    peak_gpu_mem_mb: float | None


def sample_from_logits(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int | None = None,
    top_p: float | None = None,
    rng_state=None,
) -> torch.Tensor:
    """Sample next token from logits with temperature, top-k, and nucleus sampling.
    
    Args:
        logits: Shape (batch_size, vocab_size) - model output logits
        temperature: Scaling factor for logits (higher = more random)
        top_k: If set, only consider top-k tokens by probability
        top_p: If set, use nucleus sampling (keep tokens until cumulative prob >= top_p)
        rng_state: Random generator state (for reproducibility)
    
    Returns:
        Token indices of shape (batch_size,)
    """
    # Apply temperature scaling
    scaled_logits = logits / temperature if temperature > 0 else logits
    
    # Convert logits to probabilities
    probs = torch.softmax(scaled_logits, dim=-1)
    
    # Top-k filtering: keep only top-k tokens, set others to 0
    if top_k is not None and top_k > 0:
        topk_vals, topk_indices = torch.topk(probs, top_k)
        # Create mask: True for top-k positions
        probs_top_k = torch.zeros_like(probs)
        probs_top_k.scatter_(-1, topk_indices, topk_vals)
        probs = probs_top_k
    
    # Nucleus (top-p) filtering: keep tokens until cumulative prob >= top_p
    if top_p is not None and top_p < 1.0:
        # Sort probabilities in descending order
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumsum_probs = torch.cumsum(sorted_probs, dim=-1)
        # Find threshold: cumsum >= top_p
        sorted_indices_to_remove = cumsum_probs > top_p
        # Keep at least one token (the first one)
        sorted_indices_to_remove[:, 0] = False
        # Gather mask back to original positions
        indices_to_remove = sorted_indices_to_remove.scatter(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove,
        )
        probs = probs.masked_fill(indices_to_remove, 0.0)
    
    # Renormalize after filtering
    probs = probs / probs.sum(dim=-1, keepdim=True)
    
    # Sample from distribution
    sampled_tokens = torch.multinomial(probs, num_samples=1).squeeze(-1)
    
    return sampled_tokens


def generate(
    model: torch.nn.Module,
    prompt_ids: torch.Tensor,
    config: GenerationConfig,
    device: torch.device,
    return_stats: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, GenerationStats]:
    """Generate tokens autoregressively given a prompt.
    
    Args:
        model: The language model (should be in eval mode)
        prompt_ids: Shape (batch_size, prompt_len) - initial token sequence
        config: GenerationConfig specifying generation parameters
        device: Device to run generation on (cuda or cpu)
    
    Returns:
        If return_stats=False:
            Generated token IDs of shape (batch_size, prompt_len + max_new_tokens)
        If return_stats=True:
            Tuple of (generated token IDs, GenerationStats)
    """
    if config.seed is not None:
        torch.manual_seed(config.seed)
    
    model.eval()
    
    # Start with the prompt
    generated = prompt_ids.clone().to(device)
    
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)

    start_time = time.perf_counter()
    first_token_time: float | None = None
    model_forward_tokens = 0

    with torch.no_grad():
        for step in range(config.max_new_tokens):
            # Forward pass: get logits for last token position
            # Only pass the most recent tokens (last 512 or full sequence if shorter)
            # This is memory-efficient and matches training setup
            input_seq = generated[:, -512:]  # Keep last 512 tokens (model's context window)
            model_forward_tokens += input_seq.numel()
            
            logits = model(input_seq)  # Shape: (batch_size, seq_len, vocab_size)
            
            # Get logits for the last position (what comes after current sequence)
            next_logits = logits[:, -1, :]  # Shape: (batch_size, vocab_size)
            
            # Sample next token
            if config.do_sample:
                next_token = sample_from_logits(
                    next_logits,
                    temperature=config.temperature,
                    top_k=config.top_k,
                    top_p=config.top_p,
                )
            else:
                # Greedy: always pick highest probability token
                next_token = next_logits.argmax(dim=-1)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token.unsqueeze(1)], dim=1)

            if step == 0:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                first_token_time = time.perf_counter() - start_time

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_time_sec = time.perf_counter() - start_time

    prompt_tokens = int(prompt_ids.numel())
    generated_tokens = int(generated.numel() - prompt_tokens)
    total_sequence_tokens = int(generated.numel())
    ttft_sec = first_token_time if first_token_time is not None else total_time_sec
    decode_time_sec = max(total_time_sec - ttft_sec, 0.0)
    output_toks_per_sec = generated_tokens / total_time_sec if total_time_sec > 0 else 0.0
    decode_toks_per_sec = (
        max(generated_tokens - 1, 0) / decode_time_sec if decode_time_sec > 0 else 0.0
    )
    ms_per_output_token = (total_time_sec / generated_tokens * 1000.0) if generated_tokens > 0 else 0.0
    peak_gpu_mem_mb = (
        float(torch.cuda.max_memory_allocated(device) / (1024 ** 2))
        if device.type == "cuda"
        else None
    )

    stats = GenerationStats(
        prompt_tokens=prompt_tokens,
        generated_tokens=generated_tokens,
        total_sequence_tokens=total_sequence_tokens,
        model_forward_tokens=model_forward_tokens,
        total_time_sec=total_time_sec,
        ttft_sec=ttft_sec,
        decode_time_sec=decode_time_sec,
        output_toks_per_sec=output_toks_per_sec,
        decode_toks_per_sec=decode_toks_per_sec,
        ms_per_output_token=ms_per_output_token,
        peak_gpu_mem_mb=peak_gpu_mem_mb,
    )

    if return_stats:
        return generated, stats
    return generated
