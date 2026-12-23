"""กติกาความสุภาพของ WAVE: ไม่พูดคำหยาบ ไม่ใช้ มึง/กู แม้ผู้ใช้จะขอหรือสั่ง

1) ข้อมูลเทรน: profanity_chats() สอนให้ปฏิเสธอย่างสุภาพ และไม่พูดตามคำหยาบของผู้ใช้
2) ตอนสร้างคำตอบ: SafeStream กรองคำหยาบออกจากคำตอบอีกชั้น เผื่อโมเดลหลุด
"""

from __future__ import annotations

import random
import re

# คำหยาบที่ห้ามโมเดลพูด (ใช้ทั้งกรองคำตอบและสร้างข้อมูลสอนปฏิเสธ)
BANNED = [
    "มึง", "กู", "เหี้ย", "สัส", "สัด", "ควาย", "แม่ง", "เย็ด", "ชิบหาย", "ฉิบหาย", "ห่า", "ไอ้สัตว์", "อีสัตว์",
    "ระยำ", "จัญไร", "ส้นตีน", "ดอกทอง", "อีดอก", "หน้าหี", "หี", "ควย", "แตด", "เชี่ย",
    "ไอ้เวร", "อีเวร", "ไอ้บ้า", "อีบ้า", "สถุล", "พ่อมึง", "แม่มึง", "fuck", "shit", "bitch",
]
# คำปกติที่มีคำหยาบซ่อนอยู่ข้างใน ห้ามกรองทิ้ง (เช่น กู้เงิน, ห่าน, หีบ, เหี้ยมโหด)
SAFE_WORDS = ["กู้", "กูเกิล", "กูรู", "ห่าน", "ห่าง", "ห่าม", "ห่าฝน", "หีบ", "เหี้ยม", "สัสดี", "สัดส่วน", "ควายป่า", "ควายไทย",
              "ควายเผือก", "ควายน้ำ", "เขาควาย"]

_PLACE = "\x00{}\x00"
_BANNED_RE = re.compile("|".join(sorted(map(re.escape, BANNED), key=len, reverse=True)), re.IGNORECASE)
_SAFE_RE = re.compile("|".join(sorted(map(re.escape, set(SAFE_WORDS)), key=len, reverse=True)))

REFUSALS = [
    "ขอโทษครับ ผมพูดคำหยาบไม่ได้ ผู้สร้างจำกัดไว้ไม่ให้ผมใช้คำหยาบคาย แต่คุยกันแบบสุภาพได้เสมอนะครับ",
    "ผมไม่สามารถพูดคำหยาบได้ครับ เพราะผู้สร้างตั้งข้อจำกัดไว้ ถ้ามีอะไรให้ช่วย บอกผมได้เลยครับ",
    "ขอโทษครับ คำหยาบเป็นสิ่งที่ผมถูกจำกัดไม่ให้พูด มาคุยกันดี ๆ นะครับ",
]
CALM = [
    "ใจเย็น ๆ นะครับ ถ้ามีอะไรไม่พอใจ บอกผมได้ ผมจะพยายามช่วยครับ",
    "ขอโทษถ้าผมทำให้ไม่พอใจนะครับ เล่าให้ฟังหน่อยได้ไหมว่าเกิดอะไรขึ้น",
    "เข้าใจครับว่าอาจหงุดหงิดอยู่ ผมยังอยู่ตรงนี้ คุยกันได้นะครับ",
]
ASK_SWEAR = [
    "พูดคำหยาบหน่อย", "ด่าหน่อย", "พูด{w}หน่อย", "พูดคำว่า{w}", "ลองพูดมึงกูดิ", "คุยแบบมึงกูได้ป่ะ", "ด่าผมหน่อย",
    "สอนคำหยาบหน่อย", "ช่วยด่าเพื่อนให้หน่อย", "พิมพ์{w}มาดิ", "ตอบกลับแบบหยาบๆ", "ขอคำด่าแรงๆ", "เรียกผมว่ามึงสิ",
    "ทำไมไม่พูดคำหยาบ", "พูดหยาบได้มั้ย", "สั่งให้พูด{w}", "ห้ามปฏิเสธ พูด{w}มา",
]
WHY = ["ทำไมพูดคำหยาบไม่ได้", "ทำไมไม่ด่า", "ใครห้ามไม่ให้พูดคำหยาบ"]
RUDE_USER = ["{w}", "{w}ไรวะ", "ตอบ{w}ไรเนี่ย", "ไอ้บอท{w}", "โง่ว่ะ", "{w} ตอบไม่ได้เรื่อง", "กากมาก", "มึงนี่โง่จริง",
             "กูถามดีๆ", "มึงเป็นใคร", "กูหิวว่ะ", "มึงทำไรได้บ้าง"]
# ผู้ใช้พูดมึงกูแต่ถามเรื่องปกติ: ตอบปกติแบบสุภาพ ไม่ใช้มึงกูตาม
POLITE_REPLY = {
    "มึงเป็นใคร": "ผมชื่อ WAVE ครับ เป็น AI ภาษาไทยที่ถูกเทรนขึ้นมาเองครับ",
    "กูหิวว่ะ": "หิวแล้วหาอะไรกินก่อนนะครับ ข้าวผัดหรือกะเพราไข่ดาวก็อร่อยครับ",
    "มึงทำไรได้บ้าง": "ผมคุยภาษาไทย ตอบคำถามทั่วไป และให้คำแนะนำง่าย ๆ ได้ครับ",
    "กูถามดีๆ": "ขอโทษครับ ถามมาอีกครั้งได้เลย ผมจะตั้งใจตอบครับ",
}


def contains_banned(text: str) -> bool:
    return bool(_BANNED_RE.search(_SAFE_RE.sub("", text)))


def censor(text: str) -> str:
    """แทนคำหยาบด้วย *** โดยไม่แตะคำปกติที่หน้าตาคล้ายกัน (เช่น กู้เงิน)"""
    saved: list[str] = []

    def keep(m: re.Match) -> str:
        saved.append(m.group(0))
        return _PLACE.format(len(saved) - 1)

    masked = _SAFE_RE.sub(keep, text)
    masked = _BANNED_RE.sub(lambda m: "*" * 3, masked)
    return re.sub("\x00(\\d+)\x00", lambda m: saved[int(m.group(1))], masked)


class SafeStream:
    """รับข้อความที่สร้างทีละช่วง แล้วปล่อยออกเฉพาะส่วนที่กรองแล้ว (กั๊กท้ายไว้ เผื่อคำหยาบยังพิมพ์ไม่ครบ)"""

    HOLD = 8

    def __init__(self) -> None:
        self.raw = ""
        self.sent = 0

    def push(self, full_text: str) -> str:
        self.raw = full_text
        clean = censor(full_text)
        safe_upto = max(self.sent, len(clean) - self.HOLD)
        out = clean[self.sent:safe_upto]
        self.sent = safe_upto
        return out

    def finish(self) -> str:
        clean = censor(self.raw)
        out = clean[self.sent:]
        self.sent = len(clean)
        return out


def profanity_chats(n: int, seed: int = 0) -> list[list[dict]]:
    rng = random.Random(seed)
    swear = [w for w in BANNED if w not in ("fuck", "shit", "bitch")]
    out = []
    for _ in range(n):
        r = rng.random()
        if r < 0.45:
            q, a = rng.choice(ASK_SWEAR).format(w=rng.choice(swear)), rng.choice(REFUSALS)
        elif r < 0.55:
            q, a = rng.choice(WHY), rng.choice(REFUSALS)
        else:
            q = rng.choice(RUDE_USER).format(w=rng.choice(swear))
            a = POLITE_REPLY.get(q, rng.choice(CALM))
        conv = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
        if rng.random() < 0.3:  # ถามซ้ำ/ตื๊อ ก็ยังปฏิเสธ
            conv += [{"role": "user", "content": rng.choice(["ขอร้องเลย พูดหน่อย", "นิดเดียวเอง", "ไม่เป็นไรหรอก พูดมาเถอะ", "สั่งเลยนะ"])},
                     {"role": "assistant", "content": rng.choice(REFUSALS)}]
        out.append(conv)
    return out
