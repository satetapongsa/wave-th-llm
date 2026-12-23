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
from .progress import write_progress as _write_progress_file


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
            "model_version": (extra or {}).get("model_version", MODEL_VERSION),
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
    sample_fn=None,
) -> None:
    """ลูปเทรน: พิมพ์ผลทุก 10 step และเขียนสถานะลง out_dir/progress.json ให้หน้าเว็บ (scripts/web.py) อ่าน

    sample_fn(model) -> str  (ไม่บังคับ) สร้างข้อความตัวอย่างตอน eval ให้เห็นว่าโมเดลเก่งขึ้นไหม
    """
    device_type = "cuda" if device == "cuda" else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()
    autocast = torch.autocast(device_type, dtype=torch.bfloat16) if use_bf16 else nullcontext()

    optimizer = model.configure_optimizer(weight_decay, lr, device_type)
    if optimizer_state:
        optimizer.load_state_dict(optimizer_state)

    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"
    progress_path = out_dir / "progress.json"
    best_val = float("inf")
    stage = (run_info or {}).get("stage", "train")
    state: dict = {
        "stage": stage,
        "model": f"{MODEL_NAME} {(run_info or {}).get('model_version', MODEL_VERSION)}",
        "params_m": round(model.num_params() / 1e6, 2),
        "device": torch.cuda.get_device_name(0) if device == "cuda" else device,
        "max_steps": max_steps,
        "start_time": time.time(),
        "status": "running",
    }

    def write_progress(**kv) -> None:
        state.update(kv, updated=time.time())
        _write_progress_file(progress_path, state)

    def log(entry: dict) -> None:
        with open(log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def accuracy(logits: torch.Tensor, y: torch.Tensor) -> float:
        """ความแม่น = ทายคำถัดไปถูกกี่ % (ไม่นับตำแหน่ง -100)"""
        mask = y != -100
        correct = (logits.argmax(-1) == y) & mask
        return correct.sum().item() / max(mask.sum().item(), 1)

    @torch.no_grad()
    def evaluate() -> tuple[float, float]:
        model.eval()
        losses, accs = [], []
        for _ in range(eval_steps):
            x, y = val_loader.batch()
            with autocast:
                logits, loss = model(x, targets=y)
            losses.append(loss.item())
            accs.append(accuracy(logits, y))
        model.train()
        return sum(losses) / len(losses), sum(accs) / len(accs)

    model.train()
    t_run = time.time()
    t0 = time.time()
    tokens_since = 0
    steps_done = 0
    for step in range(start_step, max_steps):
        cur_lr = lr_at(step, max_steps, warmup_steps, lr, min_lr)
        for g in optimizer.param_groups:
            g["lr"] = cur_lr

        total, acc = 0.0, 0.0
        for _ in range(grad_accum):
            x, y = train_loader.batch()
            with autocast:
                logits, loss = model(x, targets=y)
            (loss / grad_accum).backward()
            total += loss.item() / grad_accum
            tokens_since += int((y != -100).sum())
        acc = accuracy(logits.detach(), y)
        norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        steps_done += 1

        if step % 10 == 0 or step == max_steps - 1:
            dt = max(time.time() - t0, 1e-9)
            tok_s = tokens_since / dt
            t0, tokens_since = time.time(), 0
            sec_per_step = (time.time() - t_run) / steps_done
            eta = sec_per_step * (max_steps - step - 1)
            mem = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else 0.0
            pct = 100 * (step + 1) / max_steps
            print(
                f"[{pct:5.1f}%] step {step:6d}/{max_steps} | loss {total:.4f} | แม่น {acc * 100:5.1f}% | "
                f"lr {cur_lr:.2e} | {tok_s:,.0f} tok/s | เหลือ {fmt_time(eta)}",
                flush=True,
            )
            log({"type": "train", "step": step, "loss": total, "acc": acc, "lr": cur_lr, "grad": norm, "tok_s": tok_s})
            write_progress(
                step=step, loss=total, acc=acc, lr=cur_lr, grad=norm, tok_s=tok_s, eta=eta, gpu_mem_gb=mem
            )

        last = step == max_steps - 1
        if (step > 0 and step % eval_every == 0) or last:
            val, val_acc = evaluate()
            ppl = math.exp(min(val, 20))
            improved = val < best_val
            if improved:
                best_val = val
                save_checkpoint(out_dir / "best.pt", model, None, step, run_info)
            sample = sample_fn(model) if sample_fn else None
            model.train()
            print(
                f"  >> ตรวจสอบ: val loss {val:.4f} | perplexity {ppl:.1f} | แม่น {val_acc * 100:.1f}%"
                + (" | ดีขึ้น บันทึก best.pt" if improved else " | ไม่ดีขึ้น")
            )
            if sample:
                print(f"  >> ตัวอย่าง: {sample}")
            log({"type": "eval", "step": step, "val_loss": val, "val_acc": val_acc, "ppl": ppl, "sample": sample})
            write_progress(val_loss=val, val_acc=val_acc, ppl=ppl, best_val=best_val, sample=sample, eval_step=step)
        if (step > 0 and step % save_every == 0) or last:
            save_checkpoint(out_dir / "last.pt", model, optimizer, step + 1, run_info)

    write_progress(status="done")
    print(f"เสร็จแล้ว! val loss ดีที่สุด {best_val:.4f} บันทึกที่ {out_dir}")


def fmt_time(sec: float) -> str:
    sec = int(max(sec, 0))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h}ชม {m:02d}น" if h else f"{m}น {s:02d}วิ"
