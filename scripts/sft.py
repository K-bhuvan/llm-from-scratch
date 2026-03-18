from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from llm_from_scratch.model import GPT
from llm_from_scratch.model_config import GPTConfig
from llm_from_scratch.sft_config import SFTConfig
from llm_from_scratch.sft_data import SFTDataset
from llm_from_scratch.sft_data import build_sft_examples
from llm_from_scratch.sft_data import collate_sft_batch
from llm_from_scratch.sft_data import load_instruction_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Supervised fine-tuning loop on instruction-response data."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory with instruction_train.jsonl and instruction_validation.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where SFT checkpoints and logs are saved.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="Base model checkpoint from pretraining (for model initialization).",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        required=True,
        help="Path to tokenizer.json.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional override for total optimizer steps.",
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional SFT checkpoint path to resume optimizer/scaler/step.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def choose_amp_dtype(config: SFTConfig, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if config.amp_dtype == "float16":
        return torch.float16
    return torch.bfloat16


def load_base_model(checkpoint_path: Path, device: torch.device) -> GPT:
    if not checkpoint_path.exists():
        raise ValueError(f"Checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)

    checkpoint_dir = checkpoint_path.parent
    config_path = checkpoint_dir / "config.json"
    if not config_path.exists():
        raise ValueError(f"Missing model config file at: {config_path}")

    config_data = json.loads(config_path.read_text(encoding="utf-8"))
    model_config = GPTConfig(**config_data["model"])

    model = GPT(model_config)
    model.load_state_dict(payload["model_state"])
    model = model.to(device)
    return model


def masked_next_token_loss(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
    )


def masked_next_token_accuracy(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    if not mask.any():
        return torch.tensor(0.0, device=logits.device)

    preds = shift_logits.argmax(dim=-1)
    correct = (preds == shift_labels) & mask
    return correct.float().sum() / mask.float().sum()


def cosine_lr(step: int, config: SFTConfig) -> float:
    if step < config.warmup_steps:
        return float(step + 1) / float(max(1, config.warmup_steps))

    progress = (step - config.warmup_steps) / float(max(1, config.max_steps - config.warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_eval(
    model: GPT,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    eval_batches: int,
) -> tuple[float, float]:
    model.eval()
    losses: list[float] = []
    accuracies: list[float] = []

    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= eval_batches:
                break

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            labels = batch["labels"].to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                logits = model(input_ids)
                loss = masked_next_token_loss(logits, labels)
                acc = masked_next_token_accuracy(logits, labels)

            losses.append(loss.item())
            accuracies.append(acc.item())

    model.train()
    avg_loss = sum(losses) / len(losses) if losses else float("nan")
    avg_acc = sum(accuracies) / len(accuracies) if accuracies else float("nan")
    return avg_loss, avg_acc


def save_checkpoint(
    path: Path,
    step: int,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: SFTConfig,
    best_val_loss: float,
    best_step: int,
) -> None:
    payload = {
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "sft_config": config.to_dict(),
        "best_val_loss": best_val_loss,
        "best_step": best_step,
    }
    torch.save(payload, path)


def maybe_resume(
    resume_path: Path | None,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[int, float, int]:
    if resume_path is None:
        return 0, float("inf"), -1
    if not resume_path.exists():
        raise ValueError(f"Resume checkpoint not found: {resume_path}")

    payload = torch.load(resume_path, map_location=device, weights_only=False)
    model.load_state_dict(payload["model_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    scaler.load_state_dict(payload["scaler_state"])
    step = int(payload.get("step", 0))
    best_val_loss = float(payload.get("best_val_loss", float("inf")))
    best_step = int(payload.get("best_step", -1))
    return step, best_val_loss, best_step


def append_metric(path: Path, payload: dict[str, float | int | str]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload))
        handle.write("\n")


def main() -> None:
    args = parse_args()
    config = SFTConfig()
    if args.max_steps is not None:
        config = SFTConfig(max_steps=args.max_steps)

    set_seed(config.seed)

    device = build_device()
    use_amp = config.use_amp and device.type == "cuda"
    amp_dtype = choose_amp_dtype(config, device)

    tokenizer = Tokenizer.from_file(str(args.tokenizer))
    pad_token_id = tokenizer.token_to_id("<pad>")
    bos_token_id = tokenizer.token_to_id("<bos>")
    eos_token_id = tokenizer.token_to_id("<eos>")

    if eos_token_id is None:
        raise ValueError("Tokenizer is missing required <eos> token")
    if bos_token_id is None:
        bos_token_id = eos_token_id
    if pad_token_id is None:
        pad_token_id = eos_token_id

    model = load_base_model(args.checkpoint, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    train_rows = load_instruction_jsonl(args.data_dir / config.train_file)
    val_rows = load_instruction_jsonl(args.data_dir / config.validation_file)

    train_examples, dropped_train = build_sft_examples(
        train_rows,
        tokenizer,
        max_seq_len=config.sequence_length,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )
    val_examples, dropped_val = build_sft_examples(
        val_rows,
        tokenizer,
        max_seq_len=config.sequence_length,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )

    train_dataset = SFTDataset(train_examples)
    val_dataset = SFTDataset(val_examples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.micro_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=lambda batch: collate_sft_batch(batch, pad_token_id=pad_token_id),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.micro_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=lambda batch: collate_sft_batch(batch, pad_token_id=pad_token_id),
        drop_last=False,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    tb_dir = output_dir / "tb"
    writer = SummaryWriter(log_dir=str(tb_dir))

    (output_dir / "config.json").write_text(
        json.dumps(
            {
                "sft": config.to_dict(),
                "base_checkpoint": str(args.checkpoint),
                "tokenizer": str(args.tokenizer),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    step, best_val_loss, best_step = maybe_resume(args.resume_from, model, optimizer, scaler, device)
    print(f"Device: {device.type}")
    print(f"Starting step: {step}")
    print(f"Train examples: {len(train_dataset)} (dropped={dropped_train})")
    print(f"Validation examples: {len(val_dataset)} (dropped={dropped_val})")
    print(f"TensorBoard log dir: {tb_dir}")

    model.train()
    running_loss = 0.0
    running_acc = 0.0
    micro_loss_sum = 0.0
    micro_acc_sum = 0.0
    grad_acc_counter = 0

    train_iter = iter(train_loader)
    while step < config.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        input_ids = batch["input_ids"].to(device, non_blocking=True)
        labels = batch["labels"].to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            logits = model(input_ids)
            raw_loss = masked_next_token_loss(logits, labels)
            raw_acc = masked_next_token_accuracy(logits, labels)
            loss = raw_loss / config.grad_accum_steps

        scaler.scale(loss).backward()
        micro_loss_sum += raw_loss.item()
        micro_acc_sum += raw_acc.item()
        grad_acc_counter += 1

        if grad_acc_counter < config.grad_accum_steps:
            continue

        lr_scale = cosine_lr(step, config)
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate * lr_scale

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        step_loss = micro_loss_sum / config.grad_accum_steps
        step_acc = micro_acc_sum / config.grad_accum_steps
        running_loss += step_loss
        running_acc += step_acc

        step += 1
        grad_acc_counter = 0
        micro_loss_sum = 0.0
        micro_acc_sum = 0.0

        if step % config.log_every_steps == 0:
            avg_loss = running_loss / config.log_every_steps
            avg_acc = running_acc / config.log_every_steps
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"step={step:05d} train_loss={avg_loss:.4f} "
                f"train_acc={avg_acc:.4f} lr={current_lr:.6e}"
            )
            writer.add_scalar("loss/train", avg_loss, step)
            writer.add_scalar("accuracy/train", avg_acc, step)
            writer.add_scalar("lr", current_lr, step)
            append_metric(
                metrics_path,
                {
                    "step": step,
                    "kind": "train",
                    "train_loss": avg_loss,
                    "train_accuracy": avg_acc,
                    "lr": current_lr,
                },
            )
            running_loss = 0.0
            running_acc = 0.0

        if step % config.eval_every_steps == 0:
            val_loss, val_acc = run_eval(
                model,
                val_loader,
                device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                eval_batches=config.eval_batches,
            )
            print(f"step={step:05d} val_loss={val_loss:.4f} val_acc={val_acc:.4f}")
            writer.add_scalar("loss/val", val_loss, step)
            writer.add_scalar("accuracy/val", val_acc, step)
            append_metric(
                metrics_path,
                {
                    "step": step,
                    "kind": "eval",
                    "val_loss": val_loss,
                    "val_accuracy": val_acc,
                },
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                best_path = output_dir / "checkpoint_best.pt"
                save_checkpoint(
                    best_path,
                    step,
                    model,
                    optimizer,
                    scaler,
                    config,
                    best_val_loss,
                    best_step,
                )
                print(
                    f"New best checkpoint: {best_path} "
                    f"(step={step}, val_loss={val_loss:.4f})"
                )

        if step % config.save_every_steps == 0:
            ckpt_path = output_dir / f"checkpoint_step_{step:05d}.pt"
            save_checkpoint(
                ckpt_path,
                step,
                model,
                optimizer,
                scaler,
                config,
                best_val_loss,
                best_step,
            )
            print(f"Saved checkpoint: {ckpt_path}")

    final_path = output_dir / "checkpoint_final.pt"
    save_checkpoint(
        final_path,
        step,
        model,
        optimizer,
        scaler,
        config,
        best_val_loss,
        best_step,
    )

    summary_path = output_dir / "best_checkpoint.json"
    summary_path.write_text(
        json.dumps(
            {
                "best_step": best_step,
                "best_val_loss": best_val_loss,
                "best_checkpoint": str(output_dir / "checkpoint_best.pt") if best_step > 0 else None,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"Training complete. Final checkpoint: {final_path}")
    if best_step > 0:
        print(f"Best checkpoint: {output_dir / 'checkpoint_best.pt'}")
        print(f"Best validation loss: {best_val_loss:.4f} at step {best_step}")
    writer.close()


if __name__ == "__main__":
    main()