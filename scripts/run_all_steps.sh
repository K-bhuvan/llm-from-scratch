#!/usr/bin/env bash

set -euo pipefail

# End-to-end pipeline runner for llm-from-scratch.
# Assumes you already activated the desired Python environment.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-python}"
RUN_INSTALL="${RUN_INSTALL:-1}"
GEN_PROMPT="${GEN_PROMPT:-Tell me about an interesting story.}"
DEMO_PROMPT="${DEMO_PROMPT:-Tell me about an interesting story.}"

log_step() {
  printf "\n===== %s =====\n" "$1"
}

run_cmd() {
  printf "> %s\n" "$*"
  "$@"
}

if [[ "$RUN_INSTALL" == "1" ]]; then
  log_step "Setup: pip install -e ."
  run_cmd "$PYTHON_BIN" -m pip install -e .
fi

log_step "Step 1: Model shape and parameter budget"
run_cmd "$PYTHON_BIN" scripts/inspect_120m_config.py

log_step "Step 3a: Prepare TinyStories raw text for tokenizer input"
run_cmd "$PYTHON_BIN" scripts/prepare_tinystories.py --output-dir data/tinystories

log_step "Step 2: Train tokenizer"
run_cmd "$PYTHON_BIN" scripts/train_tokenizer.py \
  --input-dir data/tinystories/tokenizer_input \
  --output-dir artifacts/tokenizer

log_step "Step 3b: Pack TinyStories with tokenizer"
run_cmd "$PYTHON_BIN" scripts/prepare_tinystories.py \
  --output-dir data/tinystories \
  --tokenizer-path artifacts/tokenizer/tokenizer.json

log_step "Step 4: Inspect model implementation"
run_cmd "$PYTHON_BIN" scripts/inspect_model.py

log_step "Step 5: Pretraining"
run_cmd "$PYTHON_BIN" scripts/pretrain.py \
  --data-dir data/tinystories/packed \
  --output-dir artifacts/pretrain_run1

log_step "Step 6: Generate from base checkpoint"
run_cmd "$PYTHON_BIN" scripts/generate.py \
  --checkpoint artifacts/pretrain_run1/checkpoint_best.pt \
  --tokenizer artifacts/tokenizer/tokenizer.json \
  --prompt "$GEN_PROMPT" \
  --max-new-tokens 128

log_step "Step 7a: Prepare instruction data"
run_cmd "$PYTHON_BIN" scripts/prepare_instruction_data.py --output-dir data/instruction_sft

log_step "Step 7b: SFT"
run_cmd "$PYTHON_BIN" scripts/sft.py \
  --data-dir data/instruction_sft \
  --output-dir artifacts/sft_run1 \
  --checkpoint artifacts/pretrain_run1/checkpoint_best.pt \
  --tokenizer artifacts/tokenizer/tokenizer.json

log_step "Step 8a: Prepare preference data"
run_cmd "$PYTHON_BIN" scripts/prepare_preference_data.py --output-dir data/preference_dpo

log_step "Step 8b: DPO"
run_cmd "$PYTHON_BIN" scripts/dpo.py \
  --data-dir data/preference_dpo \
  --output-dir artifacts/dpo_run1 \
  --policy-checkpoint artifacts/sft_run1/checkpoint_best.pt \
  --model-config artifacts/pretrain_run1/config.json \
  --tokenizer artifacts/tokenizer/tokenizer.json

log_step "Step 9a: Compare checkpoints"
run_cmd "$PYTHON_BIN" scripts/compare_checkpoints.py \
  --tokenizer artifacts/tokenizer/tokenizer.json \
  --model-config artifacts/pretrain_run1/config.json \
  --base-checkpoint artifacts/pretrain_run1/checkpoint_best.pt \
  --sft-checkpoint artifacts/sft_run1/checkpoint_best.pt \
  --dpo-checkpoint artifacts/dpo_run1/checkpoint_best.pt \
  --output-dir artifacts/step9_compare

log_step "Step 9b: One-shot demo chat"
printf "%s\nexit\n" "$DEMO_PROMPT" | run_cmd "$PYTHON_BIN" scripts/demo_chat.py \
  --checkpoint artifacts/dpo_run1/checkpoint_best.pt \
  --tokenizer artifacts/tokenizer/tokenizer.json \
  --model-config artifacts/pretrain_run1/config.json

printf "\nAll steps completed successfully.\n"
