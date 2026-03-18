"""Demo: Generate text continuations with a pretrained model."""

import argparse
import json
import torch
from pathlib import Path

from llm_from_scratch.model import GPT
from llm_from_scratch.generation import generate
from llm_from_scratch.generation_config import GenerationConfig
from tokenizers import Tokenizer


def load_checkpoint(checkpoint_path: str, device: torch.device) -> tuple[GPT, dict]:
    """Load model from checkpoint file.
    
    Args:
        checkpoint_path: Path to .pt checkpoint file
        device: Device to load model onto
    
    Returns:
        Tuple of (model, checkpoint_dict) where checkpoint_dict contains training metadata
    """
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Extract train config from checkpoint
    train_config_dict = checkpoint.get("train_config")
    if train_config_dict is None:
        raise ValueError(f"Checkpoint missing 'train_config' key. Found keys: {checkpoint.keys()}")
    
    # Look for config.json in the checkpoint directory (same folder as .pt file)
    checkpoint_dir = Path(checkpoint_path).parent
    config_file = checkpoint_dir / "config.json"
    
    if config_file.exists():
        with open(config_file) as f:
            config_data = json.load(f)
            model_config_dict = config_data["model"]
    else:
        raise ValueError(
            f"Config file not found at {config_file}. "
            f"Cannot determine model architecture without config.json"
        )
    
    # Reconstruct model from architecture config
    from llm_from_scratch.model_config import GPTConfig
    
    model_config = GPTConfig(**model_config_dict)
    model = GPT(model_config)
    model.load_state_dict(checkpoint["model_state"])
    model = model.to(device)
    model.eval()
    
    return model, checkpoint


def main():
    parser = argparse.ArgumentParser(description="Generate text with pretrained model")
    parser.add_argument(
        "--checkpoint",
        required=True,
        help="Path to checkpoint .pt file (e.g., artifacts/pretrain_run1/checkpoint_best.pt)",
    )
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Path to tokenizer.json (e.g., artifacts/tokenizer/tokenizer.json)",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=128,
        help="Number of tokens to generate",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Sampling temperature (0=greedy, 1=balanced, >1=diverse)",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=None,
        help="Top-k sampling (keep top-k tokens)",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=None,
        help="Nucleus sampling threshold",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Once upon a time",
        help="Prompt to complete",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=1,
        help="Number of completions to generate per prompt",
    )
    
    args = parser.parse_args()
    
    # Setup
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load checkpoint
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.exists():
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return
    
    print(f"Loading checkpoint from {checkpoint_path}...")
    model, metadata = load_checkpoint(str(checkpoint_path), device)
    print(f"  Model loaded. Trained for {metadata.get('total_steps', '?')} steps")
    
    # Load tokenizer
    tokenizer_path = Path(args.tokenizer)
    if not tokenizer_path.exists():
        print(f"Error: Tokenizer not found at {tokenizer_path}")
        return
    
    print(f"Loading tokenizer from {tokenizer_path}...")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    
    # Create generation config
    gen_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=args.temperature > 0 or args.top_k is not None or args.top_p is not None,
        seed=args.seed,
    )
    
    print(f"\nGeneration config:")
    print(f"  max_new_tokens={gen_config.max_new_tokens}")
    print(f"  temperature={gen_config.temperature}")
    print(f"  top_k={gen_config.top_k}")
    print(f"  top_p={gen_config.top_p}")
    print(f"  do_sample={gen_config.do_sample}")
    print()
    
    # Encode prompt
    prompt = args.prompt
    prompt_ids = tokenizer.encode(prompt).ids
    
    print(f"Prompt: {prompt!r}")
    print(f"Prompt tokens ({len(prompt_ids)}): {prompt_ids[:50]}{'...' if len(prompt_ids) > 50 else ''}")
    print()
    
    sample_stats: list[dict[str, float]] = []

    # Generate completions
    for sample_idx in range(args.num_samples):
        print(f"--- Completion {sample_idx + 1} ---")
        
        # Convert to tensor
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)
        
        # Generate
        with torch.no_grad():
            generated_ids, stats = generate(
                model,
                prompt_tensor,
                gen_config,
                device,
                return_stats=True,
            )
        
        # Decode
        generated_ids_list = generated_ids[0].cpu().tolist()
        generated_text = tokenizer.decode(generated_ids_list)
        
        print(generated_text)
        print("\nMetrics:")
        print(f"  prompt_tokens={stats.prompt_tokens}")
        print(f"  generated_tokens={stats.generated_tokens}")
        print(f"  total_sequence_tokens={stats.total_sequence_tokens}")
        print(f"  model_forward_tokens={stats.model_forward_tokens}")
        print(f"  total_latency_sec={stats.total_time_sec:.3f}")
        print(f"  ttft_sec={stats.ttft_sec:.3f}")
        print(f"  decode_latency_sec={stats.decode_time_sec:.3f}")
        print(f"  output_tokens_per_sec={stats.output_toks_per_sec:.2f}")
        print(f"  decode_tokens_per_sec={stats.decode_toks_per_sec:.2f}")
        print(f"  ms_per_output_token={stats.ms_per_output_token:.2f}")
        if stats.peak_gpu_mem_mb is not None:
            print(f"  peak_gpu_mem_mb={stats.peak_gpu_mem_mb:.1f}")

        sample_stats.append(
            {
                "output_toks_per_sec": stats.output_toks_per_sec,
                "ttft_sec": stats.ttft_sec,
                "ms_per_output_token": stats.ms_per_output_token,
            }
        )
        print()

    if sample_stats:
        avg_output_tps = sum(x["output_toks_per_sec"] for x in sample_stats) / len(sample_stats)
        avg_ttft = sum(x["ttft_sec"] for x in sample_stats) / len(sample_stats)
        avg_ms_per_tok = sum(x["ms_per_output_token"] for x in sample_stats) / len(sample_stats)
        print("=== Aggregate Metrics ===")
        print(f"samples={len(sample_stats)}")
        print(f"avg_output_tokens_per_sec={avg_output_tps:.2f}")
        print(f"avg_ttft_sec={avg_ttft:.3f}")
        print(f"avg_ms_per_output_token={avg_ms_per_tok:.2f}")


if __name__ == "__main__":
    main()
