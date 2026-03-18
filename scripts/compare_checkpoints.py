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
    parser = argparse.ArgumentParser(
        description="Compare base/SFT/DPO checkpoints on a shared prompt pack."
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to tokenizer.json.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Path to config.json containing model architecture under the 'model' key.",
    )
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--sft-checkpoint", type=Path, required=True)
    parser.add_argument("--dpo-checkpoint", type=Path, required=True)
    parser.add_argument(
        "--prompt-pack",
        type=Path,
        default=None,
        help="Optional JSON file with a list of prompts under key 'prompts'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory to write comparison artifacts.",
    )
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.7)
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


def default_prompt_pack() -> list[str]:
    return [
        "Write a short bedtime story about a fox and a lighthouse.",
        "Explain gradient descent to a 12-year-old in 5 bullet points.",
        "Draft a polite email asking for a project deadline extension.",
        "Summarize why unit tests are useful in software projects.",
        "Give a 3-step plan to learn Python in 30 days.",
    ]


def load_prompts(path: Path | None) -> list[str]:
    if path is None:
        return default_prompt_pack()
    payload = json.loads(path.read_text(encoding="utf-8"))
    prompts = payload.get("prompts")
    if not isinstance(prompts, list) or not prompts:
        raise ValueError("Prompt pack must contain non-empty 'prompts' list")
    clean = [str(p).strip() for p in prompts if str(p).strip()]
    if not clean:
        raise ValueError("Prompt pack has no usable prompts")
    return clean


def run_model_on_prompt(
    model: GPT,
    tokenizer: Tokenizer,
    prompt: str,
    gen_config: GenerationConfig,
    device: torch.device,
) -> dict[str, object]:
    prompt_ids = tokenizer.encode(prompt).ids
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
    completion_text = generated_text[len(prompt) :] if generated_text.startswith(prompt) else generated_text

    return {
        "prompt": prompt,
        "completion": completion_text,
        "full_text": generated_text,
        "metrics": {
            "prompt_tokens": stats.prompt_tokens,
            "generated_tokens": stats.generated_tokens,
            "total_latency_sec": stats.total_time_sec,
            "ttft_sec": stats.ttft_sec,
            "output_tokens_per_sec": stats.output_toks_per_sec,
            "decode_tokens_per_sec": stats.decode_toks_per_sec,
            "ms_per_output_token": stats.ms_per_output_token,
        },
    }


def summarize(results: list[dict[str, object]]) -> dict[str, float]:
    output_tps = [float(r["metrics"]["output_tokens_per_sec"]) for r in results]
    ttft = [float(r["metrics"]["ttft_sec"]) for r in results]
    lat = [float(r["metrics"]["total_latency_sec"]) for r in results]

    return {
        "num_prompts": float(len(results)),
        "avg_output_tokens_per_sec": sum(output_tps) / len(output_tps),
        "avg_ttft_sec": sum(ttft) / len(ttft),
        "avg_total_latency_sec": sum(lat) / len(lat),
    }


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    model_config = load_model_config(args.model_config)
    prompts = load_prompts(args.prompt_pack)

    gen_config = GenerationConfig(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        do_sample=args.temperature > 0 or args.top_k is not None or args.top_p is not None,
        seed=args.seed,
    )

    models = {
        "base": load_model(args.base_checkpoint, model_config, device),
        "sft": load_model(args.sft_checkpoint, model_config, device),
        "dpo": load_model(args.dpo_checkpoint, model_config, device),
    }

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    comparison: dict[str, object] = {
        "generation_config": {
            "max_new_tokens": gen_config.max_new_tokens,
            "temperature": gen_config.temperature,
            "top_k": gen_config.top_k,
            "top_p": gen_config.top_p,
            "seed": gen_config.seed,
        },
        "checkpoints": {
            "base": str(args.base_checkpoint),
            "sft": str(args.sft_checkpoint),
            "dpo": str(args.dpo_checkpoint),
        },
        "models": {},
    }

    for model_name, model in models.items():
        model_results: list[dict[str, object]] = []
        print(f"Running prompt pack for model: {model_name}")
        for idx, prompt in enumerate(prompts, start=1):
            print(f"  [{idx}/{len(prompts)}] generating")
            model_results.append(run_model_on_prompt(model, tokenizer, prompt, gen_config, device))

        comparison["models"][model_name] = {
            "summary": summarize(model_results),
            "results": model_results,
        }

    output_path = output_dir / "checkpoint_comparison.json"
    output_path.write_text(json.dumps(comparison, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved comparison report: {output_path}")

    for model_name in ["base", "sft", "dpo"]:
        summary = comparison["models"][model_name]["summary"]
        print(
            f"{model_name}: avg_tps={summary['avg_output_tokens_per_sec']:.2f}, "
            f"avg_ttft={summary['avg_ttft_sec']:.3f}s, "
            f"avg_latency={summary['avg_total_latency_sec']:.3f}s"
        )


if __name__ == "__main__":
    main()