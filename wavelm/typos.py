"""ทำให้ข้อความของผู้ใช้ "เหมือนคนพิมพ์จริง": พิมพ์ผิด ตกวรรณยุกต์ ตกสระ กดแป้นข้าง ๆ ภาษาวัยรุ่น

ใช้สร้างข้อมูลเทรน: คำถามเป็นแบบพิมพ์ผิด แต่คำตอบยังถูกต้อง โมเดลจะได้เรียนรู้ว่าคำที่พิมพ์ผิดหมายถึงอะไร
"""

from __future__ import annotations

import random

TONES = "\u0e48\u0e49\u0e4a\u0e4b"           # ่ ้ ๊ ๋
MARKS = "\u0e31\u0e34\u0e35\u0e36\u0e37\u0e38\u0e39\u0e47\u0e4c"  # ั ิ ี ึ ื ุ ู ็ ์

# แป้นพิมพ์เกษมณี (ไม่กด Shift) เรียงตามแถว ใช้หาตัวที่อยู่ข้าง ๆ กัน
ROWS = ["ๅ/-ภถุึคตจขช", "ๆไำพะัีรนยบลฃ", "ฟหกดเ้่าสวง", "ผปแอิืทมใฝ"]
NEIGHBORS: dict[str, str] = {}
for row in ROWS:
    for i, ch in enumerate(row):
        NEIGHBORS[ch] = row[max(0, i - 1):i] + row[i + 1:i + 2]

# คำเขียนถูก -> แบบที่คนพิมพ์กันจริง (ภาษาพูด/วัยรุ่น/พิมพ์สั้น)
SLANG: dict[str, list[str]] = {
    "เป็น": ["เปน", "เป็ฯ"], "อะไร": ["อะไร", "ไร", "อาราย", "อัลไล", "อะรัย"], "ไหม": ["มั้ย", "มะ", "ป่ะ", "ปะ", "ไม๊"],
    "ครับ": ["คับ", "ครัช", "คร้าบ", "ฮะ", "ค้าบ"], "ค่ะ": ["คะ", "ค่า", "คร่า", "จ้า"], "ทำ": ["ทำ", "ทม"],
    "อย่างไร": ["ยังไง", "ยังงัย", "ไง"], "ยังไง": ["ยังงัย", "ยังไง", "ไง"], "เท่าไหร่": ["เท่าไร", "เท่าไหร", "เท่าหร่าย"],
    "อยู่": ["อยุ่", "อยู๋"], "ได้": ["ได้", "ได", "ด้าย"], "ไม่": ["ไม", "ม่าย", "ไม่"], "จริง": ["จิง", "จริงๆ", "จิงๆ"],
    "หรือ": ["หรอ", "เหรอ", "รึ"], "แล้ว": ["แล้ว", "แล้ว", "ละ", "แล่ว"], "มาก": ["มากก", "มากๆ", "ม๊าก"],
    "เธอ": ["เทอ"], "ฉัน": ["ชั้น", "เค้า", "เรา"], "ผม": ["ผม", "เรา"], "คุณ": ["คุณ", "แก", "นาย", "เธอ"],
    "สวัสดี": ["สวัสดี", "หวัดดี", "ดี", "สวัสดีี", "สวสดี"], "ขอบคุณ": ["ขอบคุณ", "ขอบคุน", "ขอบใจ", "แต๊งกิ้ว", "ขอบคุณณ"],
    "อร่อย": ["อร่อย", "อร่อยย", "หร่อย"], "เหนื่อย": ["เหนื่อย", "เหนือย", "เหนื่อยย"], "รู้": ["รู้", "รุ้", "รู"],
    "ทำไม": ["ทำไม", "ทามมาย", "ทำมัย"], "นะ": ["นะ", "น้า", "นะะ", "เนอะ"], "ด้วย": ["ด้วย", "ดิ", "หน่อย"],
}
TAILS = ["", "", "", "", " 555", " 5555", "ๆ", " อะ", " อ่ะ", " ดิ", " เนี่ย", " จ้า", " ป่ะ", " งะ", "??", "!!", " ครับ", " คับ", " ค่ะ"]


def drop_tones(text: str, p: float = 1.0, rng: random.Random | None = None) -> str:
    rng = rng or random
    return "".join(c for c in text if not (c in TONES and rng.random() < p))


def drop_marks(text: str, p: float = 0.5, rng: random.Random | None = None) -> str:
    rng = rng or random
    return "".join(c for c in text if not (c in MARKS and rng.random() < p))


def keyboard_slip(text: str, n: int = 1, rng: random.Random | None = None) -> str:
    """กดโดนแป้นข้าง ๆ, กดซ้ำ, หรือกดตก n ครั้ง"""
    rng = rng or random
    chars = list(text)
    spots = [i for i, c in enumerate(chars) if c in NEIGHBORS]
    for _ in range(n):
        if not spots:
            break
        i = spots.pop(rng.randrange(len(spots)))
        kind = rng.random()
        if kind < 0.5 and NEIGHBORS[chars[i]]:
            chars[i] = rng.choice(NEIGHBORS[chars[i]])
        elif kind < 0.75:
            chars[i] = chars[i] * 2
        else:
            chars[i] = ""
    return "".join(chars)


def slangify(text: str, rng: random.Random | None = None) -> str:
    rng = rng or random
    for word, forms in SLANG.items():
        if word in text and rng.random() < 0.6:
            text = text.replace(word, rng.choice(forms))
    return text


def messy(text: str, rng: random.Random | None = None, strength: float = 0.5) -> str:
    """สุ่มทำให้ข้อความดูเหมือนพิมพ์จริง (strength 0-1 ยิ่งมากยิ่งเพี้ยน)"""
    rng = rng or random
    if rng.random() < 0.6:
        text = slangify(text, rng)
    if rng.random() < 0.35 * strength * 2:
        text = drop_tones(text, rng.uniform(0.5, 1.0), rng)
    if rng.random() < 0.25 * strength * 2:
        text = drop_marks(text, rng.uniform(0.2, 0.6), rng)
    if rng.random() < 0.3 * strength * 2:
        text = keyboard_slip(text, rng.choice([1, 1, 2]), rng)
    if rng.random() < 0.4:
        text = text.rstrip("?") + rng.choice(TAILS)
    return text.strip() or text
