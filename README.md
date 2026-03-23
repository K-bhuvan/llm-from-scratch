# llm-from-scratch

![LLM from scratch hero image](docs/image_gpt.png)

_Header image generated with ChatGPT (OpenAI)._

Final model example:

```text
You> Tell me about an interesting story.
Assistant> It's important to be kind and kind to others.Once upon a time, there was a little girl named Lily. She loved to play with her toys and her favorite was a big, red ball. One day, she was playing with her ball when she accidentally dropped it. She was very sad and didn't know what to do.Her mom came into her room and asked her what was wrong
[metrics] tokens=84, latency=0.618s, tps=135.99
```

**Train an LLM from scratch: from pretraining to DPO in 9 clear steps.**

If you work in software but have never trained a language model, this is the right place to start.
Every component, tokenizer, model, training loop, instruction tuning, and preference alignment, is built explicitly in readable PyTorch so you can follow exactly what is happening at each stage.

The pipeline covers the full modern LLM training arc:

```
Tokenizer → Pretraining → Generation → SFT → DPO → Evaluation
```

By the end you will have trained a ~124M parameter decoder-only transformer end-to-end on your own machine.

---

## What Is Included

- Source package: `src/llm_from_scratch/`
- Runnable scripts: `scripts/`
- Build/dependency metadata: `pyproject.toml`
- Public documentation: this file, acknowledgments, and license

## Quick Start

1. Create and activate a Python 3.10+ environment (conda or venv).
2. Install dependencies from `pyproject.toml` in editable mode (recommended for all users):
3. Host OS: Windows with WSL2 (Ubuntu)
4. GPU: NVIDIA RTX 5060 Ti(16 GB Blackwell arch)

```bash
pip install -e .
```

3. Run scripts from the repo root, for example:

```bash
python scripts/inspect_model.py
```

Tip (quick run):

```bash
bash scripts/run_all_steps.sh
```

This runs the full pipeline end-to-end in order.

## Implementation Steps

This is the full staged workflow used in this repo.

### Step 1: Model shape and parameter budget
> Decide the model architecture upfront. Understand where the ~124M parameters come from before writing any training code.

```bash
python scripts/inspect_120m_config.py
```

### Step 2: Train tokenizer
> Build a byte-level BPE tokenizer from raw text. This makes tokenization a visible, inspectable part of the pipeline rather than a black box.

Default input directory in this repo:
- `data/tinystories/tokenizer_input` (created by the first command in Step 3)

So the standard flow is: run Step 3 command 1 first, then run this Step 2 command.

```bash
python scripts/train_tokenizer.py --input-dir data/tinystories/tokenizer_input --output-dir artifacts/tokenizer
```

### Step 3: Prepare pretraining data
> Download TinyStories, clean it, and pack token IDs into fixed-length sequences ready for the training loop.

Run these three commands in order:
1. Export TinyStories text and create `data/tinystories/tokenizer_input`
2. Train tokenizer on that folder
3. Re-run data prep with the tokenizer to create packed train/validation files

```bash
python scripts/prepare_tinystories.py --output-dir data/tinystories
python scripts/train_tokenizer.py --input-dir data/tinystories/tokenizer_input --output-dir artifacts/tokenizer
python scripts/prepare_tinystories.py --output-dir data/tinystories --tokenizer-path artifacts/tokenizer/tokenizer.json
```

### Step 4: Implement the model
> Implement each core transformer component explicitly in readable PyTorch (attention, MLP, residual connections), then verify the real parameter count matches Step 1.

```bash
python scripts/inspect_model.py
```

### Step 5: Run pretraining
> Train the model on packed token sequences with AMP and gradient accumulation. This is the base model everything else builds on.

```bash
python scripts/pretrain.py --data-dir data/tinystories/packed --output-dir artifacts/pretrain_run1
```

Step 5 results (from a representative pretraining run):
- best validation loss: 1.5956
- best checkpoint step: 2000

Loss curve:

![Pretraining loss curve](docs/results/loss_curve.png)

Accuracy curve:

![Pretraining accuracy curve](docs/results/accuracy_curve.png)

Learning-rate schedule:

![Pretraining learning-rate curve](docs/results/lr_curve.png)

### Step 6: Generate text from base checkpoint
> Load the pretrained model and run autoregressive generation. Experiment with temperature, top-k, and nucleus sampling to see how sampling choices affect output.

```bash
python scripts/generate.py --checkpoint artifacts/pretrain_run1/checkpoint_best.pt --tokenizer artifacts/tokenizer/tokenizer.json --prompt "Your prompt here" --max-new-tokens 128
```

### Step 7: Instruction tuning (SFT)
> Fine-tune the base model on prompt/response pairs so it learns to follow instructions. Loss is applied only on the response tokens, not the prompt.

```bash
python scripts/prepare_instruction_data.py --output-dir data/instruction_sft
python scripts/sft.py --data-dir data/instruction_sft --output-dir artifacts/sft_run1 --checkpoint artifacts/pretrain_run1/checkpoint_best.pt --tokenizer artifacts/tokenizer/tokenizer.json
```

### Step 8: Preference alignment (DPO)
> Use Direct Preference Optimization to align the SFT model with human preferences. The model learns to favor chosen responses over rejected ones using a frozen reference copy of itself.

```bash
python scripts/prepare_preference_data.py --output-dir data/preference_dpo
python scripts/dpo.py --data-dir data/preference_dpo --output-dir artifacts/dpo_run1 --policy-checkpoint artifacts/sft_run1/checkpoint_best.pt --model-config artifacts/pretrain_run1/config.json --tokenizer artifacts/tokenizer/tokenizer.json
```

### Step 9: Compare checkpoints and demo
> Run all three checkpoints (base, SFT, DPO) on the same prompts side by side to see how each training stage changed the model's behavior. Then chat with the final model interactively.

```bash
python scripts/compare_checkpoints.py --tokenizer artifacts/tokenizer/tokenizer.json --model-config artifacts/pretrain_run1/config.json --base-checkpoint artifacts/pretrain_run1/checkpoint_best.pt --sft-checkpoint artifacts/sft_run1/checkpoint_best.pt --dpo-checkpoint artifacts/dpo_run1/checkpoint_best.pt --output-dir artifacts/step9_compare
python scripts/demo_chat.py --checkpoint artifacts/dpo_run1/checkpoint_best.pt --tokenizer artifacts/tokenizer/tokenizer.json --model-config artifacts/pretrain_run1/config.json
```

## Data Sources Used by This Pipeline

The default scripts currently use these public Hugging Face datasets:
- TinyStories (`roneneldan/TinyStories`) for base pretraining data prep
- Databricks Dolly 15k (`databricks/databricks-dolly-15k`) for instruction SFT data prep
- Anthropic HH-RLHF (`Anthropic/hh-rlhf`) for DPO preference data prep

Please review and comply with each dataset's license and usage terms before training or distributing derived models.

Full links and attribution notes are in `ACKNOWLEDGMENTS.md`.

## License

This repository is released under the MIT License. See `LICENSE`.
