from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from llm_from_scratch.model import GPT
from llm_from_scratch.model_config import DEFAULT_120M_CONFIG
from llm_from_scratch.train_config import PretrainConfig
from llm_from_scratch.train_data import collate_input_ids
from llm_from_scratch.train_data import load_packed_jsonl


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Single-GPU pretraining loop for packed JSONL token sequences."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory with train.jsonl and validation.jsonl packed token files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where checkpoints and logs are saved.",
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
        help="Optional checkpoint path to resume from.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def choose_amp_dtype(config: PretrainConfig, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if config.amp_dtype == "float16":
        return torch.float16
    return torch.bfloat16


def next_token_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    # Next-token prediction: use tokens 0..T-2 to predict 1..T-1.
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    return F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
    )


def next_token_accuracy(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :]
    shift_labels = input_ids[:, 1:]
    preds = shift_logits.argmax(dim=-1)
    correct = (preds == shift_labels).float()
    return correct.mean()


def cosine_lr(step: int, config: PretrainConfig) -> float:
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
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                logits = model(input_ids)
                loss = next_token_loss(logits, input_ids)
                acc = next_token_accuracy(logits, input_ids)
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
    config: PretrainConfig,
) -> None:
    payload = {
        "step": step,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "train_config": config.to_dict(),
    }
    torch.save(payload, path)


def maybe_resume(
    resume_path: Path | None,
    model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> int:
    if resume_path is None:
        return 0
    if not resume_path.exists():
        raise ValueError(f"Checkpoint not found: {resume_path}")

    ckpt = torch.load(resume_path, map_location=device)
    model.load_state_dict(ckpt["model_state"])
    optimizer.load_state_dict(ckpt["optimizer_state"])
    scaler.load_state_dict(ckpt["scaler_state"])
    return int(ckpt["step"])


def append_metric(path: Path, payload: dict[str, float | int | str]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload))
        handle.write("\n")


def main() -> None:
    args = parse_args()
    config = PretrainConfig()
    if args.max_steps is not None:
        config = PretrainConfig(max_steps=args.max_steps)

    set_seed(config.seed)

    device = build_device()
    use_amp = config.use_amp and device.type == "cuda"
    amp_dtype = choose_amp_dtype(config, device)

    model = GPT(DEFAULT_120M_CONFIG).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    train_path = args.data_dir / config.train_file
    val_path = args.data_dir / config.validation_file
    train_dataset = load_packed_jsonl(train_path)
    val_dataset = load_packed_jsonl(val_path)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.micro_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=collate_input_ids,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.micro_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=collate_input_ids,
        drop_last=False,
    )

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "metrics.jsonl"
    tb_dir = output_dir / "tb"
    writer = SummaryWriter(log_dir=str(tb_dir))

    (output_dir / "config.json").write_text(
        json.dumps({"train": config.to_dict(), "model": DEFAULT_120M_CONFIG.__dict__}, indent=2),
        encoding="utf-8",
    )

    step = maybe_resume(args.resume_from, model, optimizer, scaler, device)
    best_val_loss = float("inf")
    best_step = -1
    print(f"Device: {device.type}")
    print(f"Starting step: {step}")
    print(f"Train examples: {len(train_dataset)}")
    print(f"Validation examples: {len(val_dataset)}")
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

        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            logits = model(input_ids)
            raw_loss = next_token_loss(logits, input_ids)
            raw_acc = next_token_accuracy(logits, input_ids)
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

        # Convert accumulated micro-batch losses into one optimizer-step loss.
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
                save_checkpoint(best_path, step, model, optimizer, scaler, config)
                print(
                    f"New best checkpoint: {best_path} "
                    f"(step={step}, val_loss={val_loss:.4f})"
                )
                append_metric(
                    metrics_path,
                    {
                        "step": step,
                        "kind": "best",
                        "best_val_loss": best_val_loss,
                        "best_step": best_step,
                    },
                )

        if step % config.save_every_steps == 0:
            ckpt_path = output_dir / f"checkpoint_step_{step:05d}.pt"
            save_checkpoint(ckpt_path, step, model, optimizer, scaler, config)
            print(f"Saved checkpoint: {ckpt_path}")

    final_path = output_dir / "checkpoint_final.pt"
    save_checkpoint(final_path, step, model, optimizer, scaler, config)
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