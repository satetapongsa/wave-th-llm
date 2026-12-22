"""เตรียมข้อมูลสำหรับเทรน

- Pretrain: ข้อความยาวต่อกัน -> ตัดเป็นท่อนยาว block_size แบบสุ่ม
- Chat fine-tune (SFT): บทสนทนา -> คิด loss เฉพาะคำตอบของ assistant
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch

from . import MODEL_FULL_NAME
from .tokenizer import ThaiTokenizer

DEFAULT_SYSTEM = f"คุณคือ {MODEL_FULL_NAME} ผู้ช่วยภาษาไทยที่สุภาพ ตอบสั้น กระชับ และเป็นประโยชน์"


# ---------- Pretrain ----------
def encode_to_bin(tok: ThaiTokenizer, text_path: Path, out_dir: Path, val_ratio: float = 0.02) -> dict:
    """เข้ารหัสไฟล์ข้อความทีละบรรทัด แล้วบันทึกเป็น train.bin / val.bin (uint16)"""
    eot = tok.token_id("<|endoftext|>")
    ids: list[int] = []
    with open(text_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                ids.extend(tok.encode(line, allow_special=False))
                ids.append(eot)
    if tok.vocab_size > 65535:
        raise ValueError("vocab ใหญ่เกิน uint16")
    arr = np.array(ids, dtype=np.uint16)
    n_val = max(int(len(arr) * val_ratio), 1)
    out_dir.mkdir(parents=True, exist_ok=True)
    arr[:-n_val].tofile(out_dir / "train.bin")
    arr[-n_val:].tofile(out_dir / "val.bin")
    return {"tokens": len(arr), "train": len(arr) - n_val, "val": n_val}


class PretrainLoader:
    def __init__(self, bin_path: Path, block_size: int, batch_size: int, device: str) -> None:
        self.data = np.memmap(bin_path, dtype=np.uint16, mode="r")
        if len(self.data) <= block_size + 1:
            raise ValueError(f"{bin_path} มีข้อมูลน้อยกว่า block_size ({block_size}) ลดค่า --block-size ลง")
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device

    def batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        ix = np.random.randint(0, len(self.data) - self.block_size - 1, self.batch_size)
        x = np.stack([self.data[i : i + self.block_size] for i in ix]).astype(np.int64)
        y = np.stack([self.data[i + 1 : i + 1 + self.block_size] for i in ix]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device == "cuda":
            return x.pin_memory().to(self.device, non_blocking=True), y.pin_memory().to(self.device, non_blocking=True)
        return x.to(self.device), y.to(self.device)


# ---------- Chat ----------
def format_chat(tok: ThaiTokenizer, messages: list[dict], add_generation_prompt: bool = False):
    """แปลงบทสนทนาเป็น token ids + labels (label = -100 คือไม่คิด loss)

    รูปแบบ: <|system|>...<|end|><|user|>...<|end|><|assistant|>...<|end|>
    """
    role_tok = {r: tok.token_id(f"<|{r}|>") for r in ("system", "user", "assistant")}
    end = tok.token_id("<|end|>")
    if not messages or messages[0]["role"] != "system":
        messages = [{"role": "system", "content": DEFAULT_SYSTEM}] + messages

    ids: list[int] = []
    labels: list[int] = []
    for m in messages:
        role = m["role"]
        if role not in role_tok:
            raise ValueError(f"role ไม่ถูกต้อง: {role}")
        body = tok.encode(m["content"].strip(), allow_special=False) + [end]
        ids.append(role_tok[role])
        labels.append(-100)
        ids.extend(body)
        labels.extend(body if role == "assistant" else [-100] * len(body))
    if add_generation_prompt:
        ids.append(role_tok["assistant"])
        labels.append(-100)
    return ids, labels


def load_chat_jsonl(path: Path) -> list[list[dict]]:
    convs = []
    with open(path, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            msgs = obj["messages"] if isinstance(obj, dict) else obj
            if not all(isinstance(m, dict) and "role" in m and "content" in m for m in msgs):
                raise ValueError(f"{path}:{n} รูปแบบไม่ถูกต้อง")
            convs.append(msgs)
    return convs


class ChatLoader:
    def __init__(self, tok: ThaiTokenizer, convs: list[list[dict]], block_size: int, batch_size: int, device: str):
        self.examples = []
        for msgs in convs:
            ids, labels = format_chat(tok, msgs)
            ids, labels = ids[: block_size + 1], labels[: block_size + 1]
            if any(l != -100 for l in labels[1:]):
                self.examples.append((ids, labels))
        if not self.examples:
            raise ValueError("ไม่มีตัวอย่างแชทที่ใช้ได้")
        self.pad = tok.token_id("<|pad|>")
        self.batch_size = batch_size
        self.device = device

    def batch(self) -> tuple[torch.Tensor, torch.Tensor]:
        picks = random.choices(self.examples, k=self.batch_size)
        T = max(len(ids) for ids, _ in picks) - 1
        x = torch.full((self.batch_size, T), self.pad, dtype=torch.long)
        y = torch.full((self.batch_size, T), -100, dtype=torch.long)
        for b, (ids, labels) in enumerate(picks):
            n = len(ids) - 1
            x[b, :n] = torch.tensor(ids[:-1])
            y[b, :n] = torch.tensor(labels[1:])
        return x.to(self.device), y.to(self.device)
