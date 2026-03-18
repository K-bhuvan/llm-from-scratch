from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from tokenizers import Tokenizer

from llm_from_scratch.generation import generate
from llm_from_scratch.generation_config import GenerationConfig
from llm_from_scratch.model import GPT
from llm_from_scratch.model_config import GPTConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive local chat demo for a checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Path to config.json containing model architecture under the 'model' key.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=84)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--top-p", type=float, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def load_model_config(path: Path) -> GPTConfig:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if "model" not in payload:
        raise ValueError(f"Expected 'model' key in config file: {path}")
    return GPTConfig(**payload["model"])


def load_model(checkpoint_path: Path, model_config: GPTConfig, device: torch.device) -> GPT:
    if not checkpoint_path.exists():
        raise ValueError(f"Checkpoint not found: {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GPT(model_config)
    model.load_state_dict(payload["model_state"])
    model = model.to(device)
    model.eval()
    return model


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model_config = load_model_config(args.model_config)
    model = load_model(args.checkpoint, model_config, device)

    gen_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=args.temperature > 0 or args.top_k is not None or args.top_p is not None,
        seed=args.seed,
    )

    print("Type a prompt and press Enter. Type 'exit' to quit.")
    while True:
        user_prompt = input("\nYou> ").strip()
        if not user_prompt:
            continue
        if user_prompt.lower() in {"exit", "quit"}:
            break

        prompt_ids = tokenizer.encode(user_prompt).ids
        prompt_tensor = torch.tensor([prompt_ids], dtype=torch.long, device=device)

        with torch.no_grad():
            generated_ids, stats = generate(
                model,
                prompt_tensor,
                gen_config,
                device,
                return_stats=True,
            )

        generated_text = tokenizer.decode(generated_ids[0].cpu().tolist())
        if generated_text.startswith(user_prompt):
            response = generated_text[len(user_prompt) :].strip()
        else:
            response = generated_text

        print("Assistant>", response)
        print(
            "[metrics] "
            f"tokens={stats.generated_tokens}, "
            f"latency={stats.total_time_sec:.3f}s, "
            f"tps={stats.output_toks_per_sec:.2f}"
        )


if __name__ == "__main__":
    main()