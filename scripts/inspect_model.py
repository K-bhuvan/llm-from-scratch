from __future__ import annotations

import torch

from llm_from_scratch.model import GPT
from llm_from_scratch.model_config import DEFAULT_120M_CONFIG
from llm_from_scratch.model_config import parameter_breakdown


def fmt(value: int) -> str:
    return f"{value / 1_000_000:.2f}M"


def pick_device() -> tuple[str, str | None]:
    if not torch.cuda.is_available():
        return "cpu", None

    # Some GPU/driver combinations report CUDA as available but fail at runtime
    # if the installed PyTorch build has no kernels for the GPU architecture.
    try:
        x = torch.tensor([1.0], device="cuda")
        _ = x * 2.0
        torch.cuda.synchronize()
        return "cuda", None
    except RuntimeError as exc:
        message = (
            "CUDA is visible but not usable with this PyTorch build. "
            "Falling back to CPU.\n"
            f"Original CUDA error: {exc}"
        )
        return "cpu", message


def main() -> None:
    config = DEFAULT_120M_CONFIG
    device, device_warning = pick_device()

    print(f"Device: {device}")
    if device_warning is not None:
        print(device_warning)
    print()

    # Instantiate the model
    model = GPT(config).to(device)

    # --- Parameter count comparison ---
    # This lets you see whether the real model matches the analytical budget
    # computed in Step 1. Small differences are expected because Step 1
    # approximations omit LayerNorm biases and a few edge terms.
    real_params = model.num_parameters(trainable_only=True)
    analytical = parameter_breakdown(config)

    print("Real vs analytical parameter count")
    print(f"  real (from model)    : {fmt(real_params)}")
    print(f"  analytical (Step 1)  : {fmt(analytical['total'])}")
    print(f"  difference           : {fmt(abs(real_params - analytical['total']))}")
    print()

    # --- Architecture summary ---
    print("Architecture")
    print(f"  layers               : {config.n_layers}")
    print(f"  d_model              : {config.d_model}")
    print(f"  n_heads              : {config.n_heads}")
    print(f"  head_dim             : {config.head_dim}")
    print(f"  ffn_hidden_size      : {config.ffn_hidden_size}")
    print(f"  vocab_size           : {config.vocab_size}")
    print(f"  max_seq_len          : {config.max_seq_len}")
    print(f"  tie_word_embeddings  : {config.tie_word_embeddings}")
    print()

    # --- Forward pass verification ---
    # Runs a small batch through the full model to confirm tensor shapes
    # flow correctly end to end. No training happens here.
    batch_size = 2
    seq_len = 64
    dummy_input = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

    with torch.no_grad():
        logits = model(dummy_input)

    print("Forward pass")
    print(f"  input shape          : {tuple(dummy_input.shape)}")
    print(f"  output logits shape  : {tuple(logits.shape)}")
    print(f"  expected             : ({batch_size}, {seq_len}, {config.vocab_size})")
    print()

    # --- GPU memory (if applicable) ---
    if device == "cuda":
        allocated = torch.cuda.memory_allocated(device) / (1024 ** 3)
        reserved = torch.cuda.memory_reserved(device) / (1024 ** 3)
        print("GPU memory after forward pass (model only, no optimizer)")
        print(f"  allocated : {allocated:.3f} GB")
        print(f"  reserved  : {reserved:.3f} GB")
        print()


if __name__ == "__main__":
    main()
