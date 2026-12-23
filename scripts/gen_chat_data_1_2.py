"""สร้างชุดข้อมูลแชทของ Coral 1.2: คุยภาษาไทยให้แม่น เข้าใจคำพิมพ์ผิด คำศัพท์ไทย และคุยต่อกันหลายรอบ

ไม่มีคณิตศาสตร์ในรุ่นนี้ ตัวอย่าง:
  python scripts/gen_chat_data_1_2.py
  python scripts/gen_chat_data_1_2.py --casual 50000 --wiki-qa 5000
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import _path  # noqa: F401
from _path import ROOT
from wavelm.casual import casual_chats
from wavelm.chatdata import gibberish, wiki_qa
from wavelm.data import load_chat_jsonl
from wavelm.safety import contains_banned, profanity_chats
from wavelm.typos import messy
from wavelm.vocab import vocab_qa


def messy_users(convs: list[list[dict]], seed: int, ratio: float) -> list[list[dict]]:
    rng = random.Random(seed)
    return [[{**m, "content": messy(m["content"], rng)} if m["role"] == "user" and rng.random() < ratio else m
             for m in conv] for conv in convs]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--casual", type=int, default=40000, help="บทสนทนากันเองหลายรอบ")
    ap.add_argument("--wiki-qa", type=int, default=8000, help="ถาม-ตอบความรู้จาก Wikipedia (เก็บไว้บ้างไม่ให้ลืม)")
    ap.add_argument("--gibberish", type=int, default=1000)
    ap.add_argument("--profanity", type=int, default=3000, help="สอนปฏิเสธคำหยาบ ไม่พูดมึงกู")
    ap.add_argument("--handwritten-repeat", type=int, default=10)
    ap.add_argument("--vocab", type=int, default=8000, help="ถาม-ตอบคำศัพท์ไทย ความหมาย ตัวอย่าง คำตรงข้าม ราชาศัพท์")
    ap.add_argument("--messy-ratio", type=float, default=0.35, help="สัดส่วนข้อความผู้ใช้ที่ทำให้พิมพ์ผิด/ภาษาพูด")
    ap.add_argument("--wiki", default=str(ROOT / "data/raw/thwiki.txt"))
    ap.add_argument("--out", default=str(ROOT / "data/chat_v1_2.jsonl"))
    ap.add_argument("--seed", type=int, default=12)
    args = ap.parse_args()

    wiki = Path(args.wiki)
    parts = {
        "คุยกันเองหลายรอบ": casual_chats(args.casual, args.seed, args.messy_ratio),
        "คำศัพท์ไทย": vocab_qa(args.vocab, args.seed + 1),
        "ถาม-ตอบความรู้": messy_users(wiki_qa(wiki, args.wiki_qa, args.seed), args.seed, 0.4) if wiki.exists() else [],
        "พิมพ์ไม่เข้าใจ": gibberish(args.gibberish, args.seed),
        "ปฏิเสธคำหยาบ": profanity_chats(args.profanity, args.seed),
        "เขียนเอง": messy_users(load_chat_jsonl(ROOT / "data/sample/chat_th.jsonl") * args.handwritten_repeat, args.seed, 0.4),
    }
    # ตัดบทสนทนาที่คำตอบมีคำหยาบทิ้ง (เช่น ข้อความจาก Wikipedia) โมเดลจะได้ไม่เคยเห็นตัวอย่างพูดหยาบ
    for name, convs in parts.items():
        parts[name] = [c for c in convs if not any(m["role"] == "assistant" and contains_banned(m["content"]) for m in c)]
    rows = [c for convs in parts.values() for c in convs]
    random.Random(args.seed).shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for msgs in rows:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    print(f"สร้างแล้ว {len(rows):,} บทสนทนา -> {out}")
    for name, convs in parts.items():
        print(f"  {name:<18} {len(convs):>7,}  ({len(convs) / max(len(rows), 1) * 100:4.1f}%)")
    turns = Counter(len(c) // 2 for c in rows)
    print("  จำนวนรอบถาม-ตอบต่อบทสนทนา:", dict(sorted(turns.items())))
    rng = random.Random(1)
    print("  ตัวอย่างข้อความผู้ใช้:", " | ".join(rng.choice(rows)[0]["content"] for _ in range(8)))


if __name__ == "__main__":
    main()
