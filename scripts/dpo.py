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

from llm_from_scratch.dpo_config import DPOConfig
from llm_from_scratch.dpo_data import DpoDataset
from llm_from_scratch.dpo_data import build_dpo_examples
from llm_from_scratch.dpo_data import collate_dpo_batch
from llm_from_scratch.dpo_data import load_preference_jsonl
from llm_from_scratch.model import GPT
from llm_from_scratch.model_config import GPTConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DPO training loop on preference data.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        required=True,
        help="Directory with preference_train.jsonl and preference_validation.jsonl.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Directory where DPO checkpoints and logs are saved.",
    )
    parser.add_argument(
        "--policy-checkpoint",
        type=Path,
        required=True,
        help="Policy initialization checkpoint (typically the SFT best checkpoint).",
    )
    parser.add_argument(
        "--reference-checkpoint",
        type=Path,
        default=None,
        help="Reference checkpoint path. Defaults to --policy-checkpoint.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        required=True,
        help="Path to config.json containing model architecture under the 'model' key.",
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
        help="Optional DPO checkpoint path to resume optimizer/scaler/step.",
    )
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def choose_amp_dtype(config: DPOConfig, device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    if config.amp_dtype == "float16":
        return torch.float16
    return torch.bfloat16


def load_model_config(path: Path) -> GPTConfig:
    if not path.exists():
        raise ValueError(f"Model config not found: {path}")

    payload = json.loads(path.read_text(encoding="utf-8"))
    if "model" not in payload:
        raise ValueError(f"Expected 'model' key in config file: {path}")
    return GPTConfig(**payload["model"])


def load_checkpoint_model(checkpoint_path: Path, model_config: GPTConfig, device: torch.device) -> GPT:
    if not checkpoint_path.exists():
        raise ValueError(f"Checkpoint not found: {checkpoint_path}")

    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model = GPT(model_config)
    model.load_state_dict(payload["model_state"])
    return model.to(device)


def sequence_log_probs(model: GPT, input_ids: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    logits = model(input_ids)
    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]

    token_log_probs = F.log_softmax(shift_logits, dim=-1)
    gather_labels = shift_labels.clone()
    gather_labels[gather_labels == -100] = 0
    gathered = torch.gather(token_log_probs, dim=-1, index=gather_labels.unsqueeze(-1)).squeeze(-1)

    mask = shift_labels != -100
    return (gathered * mask).sum(dim=-1)


def dpo_batch_loss(
    policy_model: GPT,
    reference_model: GPT,
    batch: dict[str, torch.Tensor],
    dpo_beta: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    chosen_input_ids = batch["chosen_input_ids"]
    chosen_labels = batch["chosen_labels"]
    rejected_input_ids = batch["rejected_input_ids"]
    rejected_labels = batch["rejected_labels"]

    pi_chosen = sequence_log_probs(policy_model, chosen_input_ids, chosen_labels)
    pi_rejected = sequence_log_probs(policy_model, rejected_input_ids, rejected_labels)

    with torch.no_grad():
        ref_chosen = sequence_log_probs(reference_model, chosen_input_ids, chosen_labels)
        ref_rejected = sequence_log_probs(reference_model, rejected_input_ids, rejected_labels)

    preference_margin = (pi_chosen - pi_rejected) - (ref_chosen - ref_rejected)
    reward = dpo_beta * preference_margin
    loss = -F.logsigmoid(reward).mean()
    reward_acc = (reward > 0).float().mean()
    margin_mean = preference_margin.mean()
    return loss, reward_acc, margin_mean


def cosine_lr(step: int, config: DPOConfig) -> float:
    if step < config.warmup_steps:
        return float(step + 1) / float(max(1, config.warmup_steps))

    progress = (step - config.warmup_steps) / float(max(1, config.max_steps - config.warmup_steps))
    progress = min(max(progress, 0.0), 1.0)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def run_eval(
    policy_model: GPT,
    reference_model: GPT,
    dataloader: DataLoader,
    device: torch.device,
    use_amp: bool,
    amp_dtype: torch.dtype,
    dpo_beta: float,
    eval_batches: int,
) -> tuple[float, float, float]:
    policy_model.eval()
    losses: list[float] = []
    reward_accs: list[float] = []
    margins: list[float] = []

    with torch.no_grad():
        for idx, batch in enumerate(dataloader):
            if idx >= eval_batches:
                break

            device_batch = {
                key: value.to(device, non_blocking=True)
                for key, value in batch.items()
            }
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
                loss, reward_acc, margin = dpo_batch_loss(
                    policy_model,
                    reference_model,
                    device_batch,
                    dpo_beta,
                )

            losses.append(loss.item())
            reward_accs.append(reward_acc.item())
            margins.append(margin.item())

    policy_model.train()
    avg_loss = sum(losses) / len(losses) if losses else float("nan")
    avg_reward_acc = sum(reward_accs) / len(reward_accs) if reward_accs else float("nan")
    avg_margin = sum(margins) / len(margins) if margins else float("nan")
    return avg_loss, avg_reward_acc, avg_margin


def save_checkpoint(
    path: Path,
    step: int,
    policy_model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    config: DPOConfig,
    best_val_loss: float,
    best_step: int,
) -> None:
    payload = {
        "step": step,
        "model_state": policy_model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scaler_state": scaler.state_dict(),
        "dpo_config": config.to_dict(),
        "best_val_loss": best_val_loss,
        "best_step": best_step,
    }
    torch.save(payload, path)


def maybe_resume(
    resume_path: Path | None,
    policy_model: GPT,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
) -> tuple[int, float, int]:
    if resume_path is None:
        return 0, float("inf"), -1
    if not resume_path.exists():
        raise ValueError(f"Resume checkpoint not found: {resume_path}")

    payload = torch.load(resume_path, map_location=device, weights_only=False)
    policy_model.load_state_dict(payload["model_state"])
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
    config = DPOConfig()
    if args.max_steps is not None:
        config = DPOConfig(max_steps=args.max_steps)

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

    model_config = load_model_config(args.model_config)

    reference_checkpoint = args.reference_checkpoint or args.policy_checkpoint
    policy_model = load_checkpoint_model(args.policy_checkpoint, model_config, device)
    reference_model = load_checkpoint_model(reference_checkpoint, model_config, device)
    reference_model.eval()
    for param in reference_model.parameters():
        param.requires_grad = False

    optimizer = torch.optim.AdamW(
        policy_model.parameters(),
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )
    scaler = torch.amp.GradScaler(device="cuda", enabled=use_amp)

    train_rows = load_preference_jsonl(args.data_dir / config.train_file)
    val_rows = load_preference_jsonl(args.data_dir / config.validation_file)

    train_examples, dropped_train = build_dpo_examples(
        train_rows,
        tokenizer,
        max_seq_len=config.sequence_length,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )
    val_examples, dropped_val = build_dpo_examples(
        val_rows,
        tokenizer,
        max_seq_len=config.sequence_length,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
    )

    train_dataset = DpoDataset(train_examples)
    val_dataset = DpoDataset(val_examples)

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.micro_batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=lambda batch: collate_dpo_batch(batch, pad_token_id=pad_token_id),
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.micro_batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=device.type == "cuda",
        collate_fn=lambda batch: collate_dpo_batch(batch, pad_token_id=pad_token_id),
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
                "dpo": config.to_dict(),
                "policy_checkpoint": str(args.policy_checkpoint),
                "reference_checkpoint": str(reference_checkpoint),
                "model_config": str(args.model_config),
                "tokenizer": str(args.tokenizer),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    step, best_val_loss, best_step = maybe_resume(
        args.resume_from,
        policy_model,
        optimizer,
        scaler,
        device,
    )
    print(f"Device: {device.type}")
    print(f"Starting step: {step}")
    print(f"Train examples: {len(train_dataset)} (dropped={dropped_train})")
    print(f"Validation examples: {len(val_dataset)} (dropped={dropped_val})")
    print(f"TensorBoard log dir: {tb_dir}")

    policy_model.train()
    running_loss = 0.0
    running_reward_acc = 0.0
    running_margin = 0.0
    micro_loss_sum = 0.0
    micro_reward_acc_sum = 0.0
    micro_margin_sum = 0.0
    grad_acc_counter = 0

    train_iter = iter(train_loader)
    while step < config.max_steps:
        try:
            batch = next(train_iter)
        except StopIteration:
            train_iter = iter(train_loader)
            batch = next(train_iter)

        device_batch = {
            key: value.to(device, non_blocking=True)
            for key, value in batch.items()
        }

        with torch.autocast(device_type=device.type, enabled=use_amp, dtype=amp_dtype):
            raw_loss, raw_reward_acc, raw_margin = dpo_batch_loss(
                policy_model,
                reference_model,
                device_batch,
                config.dpo_beta,
            )
            loss = raw_loss / config.grad_accum_steps

        scaler.scale(loss).backward()
        micro_loss_sum += raw_loss.item()
        micro_reward_acc_sum += raw_reward_acc.item()
        micro_margin_sum += raw_margin.item()
        grad_acc_counter += 1

        if grad_acc_counter < config.grad_accum_steps:
            continue

        lr_scale = cosine_lr(step, config)
        for group in optimizer.param_groups:
            group["lr"] = config.learning_rate * lr_scale

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(policy_model.parameters(), config.grad_clip_norm)
        scaler.step(optimizer)
        scaler.update()
        optimizer.zero_grad(set_to_none=True)

        step_loss = micro_loss_sum / config.grad_accum_steps
        step_reward_acc = micro_reward_acc_sum / config.grad_accum_steps
        step_margin = micro_margin_sum / config.grad_accum_steps
        running_loss += step_loss
        running_reward_acc += step_reward_acc
        running_margin += step_margin

        step += 1
        grad_acc_counter = 0
        micro_loss_sum = 0.0
        micro_reward_acc_sum = 0.0
        micro_margin_sum = 0.0

        if step % config.log_every_steps == 0:
            avg_loss = running_loss / config.log_every_steps
            avg_reward_acc = running_reward_acc / config.log_every_steps
            avg_margin = running_margin / config.log_every_steps
            current_lr = optimizer.param_groups[0]["lr"]
            print(
                f"step={step:05d} dpo_loss={avg_loss:.4f} reward_acc={avg_reward_acc:.4f} "
                f"margin={avg_margin:.4f} lr={current_lr:.6e}"
            )
            writer.add_scalar("loss/train", avg_loss, step)
            writer.add_scalar("reward_accuracy/train", avg_reward_acc, step)
            writer.add_scalar("preference_margin/train", avg_margin, step)
            writer.add_scalar("lr", current_lr, step)
            append_metric(
                metrics_path,
                {
                    "step": step,
                    "kind": "train",
                    "dpo_loss": avg_loss,
                    "reward_accuracy": avg_reward_acc,
                    "preference_margin": avg_margin,
                    "lr": current_lr,
                },
            )
            running_loss = 0.0
            running_reward_acc = 0.0
            running_margin = 0.0

        if step % config.eval_every_steps == 0:
            val_loss, val_reward_acc, val_margin = run_eval(
                policy_model,
                reference_model,
                val_loader,
                device,
                use_amp=use_amp,
                amp_dtype=amp_dtype,
                dpo_beta=config.dpo_beta,
                eval_batches=config.eval_batches,
            )
            print(
                f"step={step:05d} val_dpo_loss={val_loss:.4f} "
                f"val_reward_acc={val_reward_acc:.4f} val_margin={val_margin:.4f}"
            )
            writer.add_scalar("loss/val", val_loss, step)
            writer.add_scalar("reward_accuracy/val", val_reward_acc, step)
            writer.add_scalar("preference_margin/val", val_margin, step)
            append_metric(
                metrics_path,
                {
                    "step": step,
                    "kind": "eval",
                    "val_dpo_loss": val_loss,
                    "val_reward_accuracy": val_reward_acc,
                    "val_preference_margin": val_margin,
                },
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_step = step
                best_path = output_dir / "checkpoint_best.pt"
                save_checkpoint(
                    best_path,
                    step,
                    policy_model,
                    optimizer,
                    scaler,
                    config,
                    best_val_loss,
                    best_step,
                )
                print(
                    f"New best checkpoint: {best_path} "
                    f"(step={step}, val_dpo_loss={val_loss:.4f})"
                )

        if step % config.save_every_steps == 0:
            ckpt_path = output_dir / f"checkpoint_step_{step:05d}.pt"
            save_checkpoint(
                ckpt_path,
                step,
                policy_model,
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
        policy_model,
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
        print(f"Best validation DPO loss: {best_val_loss:.4f} at step {best_step}")
    writer.close()


if __name__ == "__main__":
    main()