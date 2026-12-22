"""ลูปเทรนกลาง ใช้ร่วมกันทั้ง pretrain และ chat fine-tune"""

from __future__ import annotations

import json
import math
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path

import torch

from . import MODEL_NAME, MODEL_VERSION
from .config import ModelConfig
from .model import GPT


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def lr_at(step: int, max_steps: int, warmup: int, lr: float, min_lr: float) -> float:
    """warmup เชิงเส้น แล้วค่อย ๆ ลดแบบ cosine"""
    if step < warmup:
        return lr * (step + 1) / warmup
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup) / max(1, max_steps - warmup)
    return min_lr + 0.5 * (1 + math.cos(math.pi * ratio)) * (lr - min_lr)


def save_checkpoint(path: Path, model: GPT, optimizer, step: int, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer else None,
            "model_config": asdict(model.cfg),
            "step": step,
            "model_name": MODEL_NAME,
            "model_version": MODEL_VERSION,
            "extra": extra or {},
        },
        path,
    )


def load_model(path: Path, device: str) -> tuple[GPT, dict]:
    # weights_only=True: ไม่รันโค้ดแปลกปลอมจากไฟล์ checkpoint
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model = GPT(ModelConfig(**ckpt["model_config"]))
    model.load_state_dict(ckpt["model"])
    return model.to(device), ckpt


def train_loop(
    model: GPT,
    train_loader,
    val_loader,
    out_dir: Path,
    *,
    max_steps: int,
    lr: float,
    min_lr: float,
    warmup_steps: int,
    weight_decay: float,
    grad_clip: float,
    grad_accum: int,
    eval_every: int,
    eval_steps: int,
    save_every: int,
    device: str,
    optimizer_state: dict | None = None,
    start_step: int = 0,
    run_info: dict | None = None,
) -> None:
    device_type = "cuda" if device == "cuda" else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    autocast = torch.autocast(device_type, dtype=torch.bfloat16) if use_bf16 else nullcontext()

    optimizer = model.configure_optimizer(weight_decay, lr, device_type)
    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    best_val = float("inf")

    @torch.no_grad()
    def evaluate() -> float:
        model.eval()
        losses = []
        for _ in range(eval_steps):
            x, y = val_loader.batch()
            with autocast:
                _, loss = model(x, targets=y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    model.train()
    t0 = time.time()
    for step in range(start_step, max_steps):
        cur_lr = lr_at(step, max_steps, warmup_steps, lr, min_lr)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        total = 0.0
        for _ in range(grad_accum):
            x, y = train_loader.batch()
            with autocast:
                _, loss = model(x, targets=y)
            (loss / grad_accum).backward()
            total += loss.item() / grad_accum
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

        if step % 10 == 0 or step == max_steps - 1:
            dt = time.time() - t0
            t0 = time.time()
            print(f"step {step:6d} | loss {total:.4f} | lr {cur_lr:.2e} | grad {norm:.2f} | {dt:.1f}s")

        last = step == max_steps - 1
        if (step > 0 and step % eval_every == 0) or last:
            val = evaluate()
            ppl = math.exp(min(val, 20))
            print(f"  >> val loss {val:.4f} | perplexity {ppl:.1f}")
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"step": step, "train_loss": total, "val_loss": val, "lr": cur_lr}) + "\n")
            if val < best_val:
                best_val = val
                save_checkpoint(out_dir / "best.pt", model, None, step, run_info)
        if (step > 0 and step % save_every == 0) or last:
            save_checkpoint(out_dir / "last.pt", model, optimizer, step + 1, run_info)

    print(f"เสร็จแล้ว! val loss ดีที่สุด {best_val:.4f} บันทึกที่ {out_dir}")
