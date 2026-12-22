"""สร้างโจทย์คณิตศาสตร์ภาษาไทยเอง (สุ่มตัวเลข คำตอบถูกต้องเสมอ)

ใช้สอน WAVE ให้คิดเลข: บวก ลบ คูณ หาร และโจทย์ปัญหาสั้น ๆ
ทุกคำตอบเขียนสมการก่อนแล้วค่อยสรุป เพื่อให้โมเดลเรียนรู้ "วิธีคิด" ไม่ใช่แค่จำคำตอบ
"""

from __future__ import annotations

import random

OPS = {
    "+": ("บวก", lambda a, b: a + b),
    "-": ("ลบ", lambda a, b: a - b),
    "×": ("คูณ", lambda a, b: a * b),
    "÷": ("หาร", lambda a, b: a // b),
}

ASK_TEMPLATES = [
    "{a} {word} {b} เท่ากับเท่าไหร่",
    "{a} {sym} {b} ได้เท่าไร",
    "ช่วยคำนวณ {a} {sym} {b} หน่อย",
    "{a} {sym} {b} = ?",
    "คิดเลขให้หน่อย {a} {word} {b}",
]

ITEMS = [("แอปเปิ้ล", "ผล"), ("ส้ม", "ผล"), ("ดินสอ", "แท่ง"), ("สมุด", "เล่ม"), ("ไข่", "ฟอง"), ("ขนม", "ชิ้น")]
NAMES = ["มานะ", "มานี", "ปิติ", "ชูใจ", "วีระ", "สมศรี"]


def _operands(rng: random.Random, sym: str, level: int) -> tuple[int, int]:
    hi = 10 ** level
    if sym == "+":
        return rng.randint(0, hi), rng.randint(0, hi)
    if sym == "-":
        a, b = rng.randint(0, hi), rng.randint(0, hi)
        return max(a, b), min(a, b)  # ให้ผลลบไม่ติดลบ
    if sym == "×":
        return rng.randint(0, min(hi, 99)), rng.randint(0, 12 if level < 3 else 99)
    b = rng.randint(1, 12 if level < 3 else 99)
    return b * rng.randint(0, min(hi, 99)), b  # หารลงตัวเสมอ


def arithmetic(rng: random.Random, level: int) -> list[dict]:
    sym = rng.choice(list(OPS))
    word, fn = OPS[sym]
    a, b = _operands(rng, sym, level)
    ans = fn(a, b)
    q = rng.choice(ASK_TEMPLATES).format(a=a, b=b, sym=sym, word=word)
    return [
        {"role": "user", "content": q},
        {"role": "assistant", "content": f"{a} {sym} {b} = {ans} ครับ"},
    ]


def word_problem(rng: random.Random, level: int) -> list[dict]:
    item, unit = rng.choice(ITEMS)
    name = rng.choice(NAMES)
    kind = rng.choice(["buy", "give", "share", "price"])
    hi = 10 ** min(level, 2) * 5
    if kind == "buy":
        a, b = rng.randint(1, hi), rng.randint(1, hi)
        q = f"{name}มี{item} {a} {unit} ซื้อเพิ่มอีก {b} {unit} ตอนนี้มีทั้งหมดกี่{unit}"
        ans = f"{a} + {b} = {a + b} ดังนั้น{name}มี{item}ทั้งหมด {a + b} {unit}ครับ"
    elif kind == "give":
        a = rng.randint(2, hi)
        b = rng.randint(1, a)
        q = f"{name}มี{item} {a} {unit} แบ่งให้เพื่อนไป {b} {unit} เหลือกี่{unit}"
        ans = f"{a} - {b} = {a - b} ดังนั้น{name}เหลือ{item} {a - b} {unit}ครับ"
    elif kind == "share":
        people = rng.randint(2, 9)
        each = rng.randint(1, 12)
        total = people * each
        q = f"มี{item} {total} {unit} แบ่งให้เด็ก {people} คนเท่า ๆ กัน ได้คนละกี่{unit}"
        ans = f"{total} ÷ {people} = {each} ดังนั้นได้คนละ {each} {unit}ครับ"
    else:
        price = rng.randint(2, 50)
        n = rng.randint(2, 12)
        q = f"{item}ราคา{unit}ละ {price} บาท ซื้อ {n} {unit} ต้องจ่ายกี่บาท"
        ans = f"{price} × {n} = {price * n} ดังนั้นต้องจ่าย {price * n} บาทครับ"
    return [{"role": "user", "content": q}, {"role": "assistant", "content": ans}]


def generate(n: int, seed: int = 0, max_level: int = 3, word_ratio: float = 0.3) -> list[list[dict]]:
    """สร้างบทสนทนาคณิตศาสตร์ n ชุด (level 1 = เลขหลักเดียว, 3 = หลักร้อย)"""
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        level = rng.randint(1, max_level)
        maker = word_problem if rng.random() < word_ratio else arithmetic
        out.append(maker(rng, level))
    return out
