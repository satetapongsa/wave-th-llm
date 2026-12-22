"""พารามิเตอร์ของโมเดล (ขนาดโมเดล) และการเทรน

ความหมายของแต่ละค่า:
- vocab_size : จำนวน token ทั้งหมดที่ tokenizer รู้จัก
- block_size : ความยาวบริบทสูงสุด (โมเดลมองย้อนหลังได้กี่ token)
- n_layer    : จำนวนชั้น Transformer (ยิ่งมาก ยิ่งฉลาด แต่ช้าลง)
- n_head     : จำนวน attention head ในแต่ละชั้น
- n_embd     : ขนาดเวกเตอร์ที่ใช้แทนแต่ละ token (ความกว้างของโมเดล)
- dropout    : สุ่มปิดบางส่วนระหว่างเทรน กัน overfit (ข้อมูลน้อยให้ใช้ 0.1-0.2)
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ModelConfig:
    vocab_size: int = 8000
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384
    dropout: float = 0.1
    bias: bool = False


# ขนาดสำเร็จรูป: เริ่มจาก tiny ไล่ขึ้นไปตามแรง GPU
PRESETS: dict[str, dict] = {
    # ~2.5M พารามิเตอร์ (ที่ vocab 16000) ใช้ทดสอบว่าโค้ดทำงาน (CPU ก็ได้)
    "tiny": dict(block_size=128, n_layer=2, n_head=4, n_embd=128),
    # ~17M เทรนบน CPU/GPU เล็กได้ เริ่มพูดเป็นประโยค
    "small": dict(block_size=256, n_layer=6, n_head=6, n_embd=384),
    # ~34M เหมาะกับ GPU 8GB
    "base": dict(block_size=512, n_layer=8, n_head=8, n_embd=512),
    # ~97M ต้องใช้ข้อมูลเยอะ (หลายร้อย MB ขึ้นไป) และเวลาเทรนนาน
    "medium": dict(block_size=1024, n_layer=12, n_head=12, n_embd=768),
}


@dataclass
class TrainConfig:
    preset: str = "small"
    batch_size: int = 32
    grad_accum: int = 1           # สะสม gradient หลายรอบก่อนอัปเดต (จำลอง batch ใหญ่)
    max_steps: int = 5000
    lr: float = 3e-4              # learning rate สูงสุด
    min_lr: float = 3e-5          # learning rate ตอนท้าย (cosine decay)
    warmup_steps: int = 200
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 250
    eval_steps: int = 50
    save_every: int = 500
    seed: int = 1337
    model: ModelConfig = field(default_factory=ModelConfig)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), ensure_ascii=False, indent=2), encoding="utf-8")


def model_config_from_preset(preset: str, vocab_size: int, **overrides) -> ModelConfig:
    if preset not in PRESETS:
        raise ValueError(f"ไม่รู้จัก preset '{preset}' เลือกได้: {', '.join(PRESETS)}")
    values = {**PRESETS[preset], **{k: v for k, v in overrides.items() if v is not None}}
    return ModelConfig(vocab_size=vocab_size, **values)
