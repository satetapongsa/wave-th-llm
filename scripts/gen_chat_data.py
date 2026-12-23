"""สร้างชุดข้อมูลแชทของ WAVE 1.1 (เน้นคุยได้ก่อน แล้วค่อยคณิตศาสตร์ง่าย ๆ)

สัดส่วนเริ่มต้น: บทสนทนาทั่วไป 8,000 + ถาม-ตอบ Wikipedia 40,000 + ความรู้พื้นฐาน 15,000
+ ข้อความพิมพ์ไม่เข้าใจ 800 + คณิตศาสตร์ 4,000 + ตัวอย่างที่เขียนเอง
ตัวอย่าง:
  python scripts/gen_chat_data.py
  python scripts/gen_chat_data.py --small-talk 10000 --wiki-qa 30000 --math 2000
"""

import argparse
import json
import random
from collections import Counter
from pathlib import Path

import _path  # noqa: F401
from _path import ROOT
from wavelm.chatdata import gibberish, small_talk, wiki_qa
from wavelm.knowledge import knowledge_qa
from wavelm.data import load_chat_jsonl
from wavelm.mathdata import generate as math_problems


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--small-talk", type=int, default=8000)
    ap.add_argument("--wiki-qa", type=int, default=40000)
    ap.add_argument("--knowledge", type=int, default=15000, help="ความรู้พื้นฐานที่เขียนเอง")
    ap.add_argument("--gibberish", type=int, default=800)
    ap.add_argument("--math", type=int, default=4000)
    ap.add_argument("--math-level", type=int, default=2, help="1=หลักหน่วย 2=หลักสิบ (เริ่มจากง่าย)")
    ap.add_argument("--handwritten-repeat", type=int, default=20, help="ทำซ้ำบทสนทนาที่เขียนเองกี่รอบ")
    ap.add_argument("--wiki", default=str(ROOT / "data/raw/thwiki.txt"))
    ap.add_argument("--out", default=str(ROOT / "data/chat_v1_1.jsonl"))
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()

    parts: dict[str, list] = {
        "บทสนทนาทั่วไป": small_talk(args.small_talk, args.seed),
        "ถาม-ตอบความรู้": wiki_qa(Path(args.wiki), args.wiki_qa, args.seed) if Path(args.wiki).exists() else [],
        "ความรู้พื้นฐาน": knowledge_qa(args.knowledge, args.seed),
        "พิมพ์ไม่เข้าใจ": gibberish(args.gibberish, args.seed),
        "คณิตศาสตร์": math_problems(args.math, args.seed, max_level=args.math_level, word_ratio=0.3),
        "เขียนเอง": load_chat_jsonl(ROOT / "data/sample/chat_th.jsonl") * args.handwritten_repeat,
    }
    if not parts["ถาม-ตอบความรู้"]:
        print(f"ไม่พบ {args.wiki}: ข้ามถาม-ตอบความรู้ (รัน scripts/01_download_wiki.py ก่อน)")

    rows = [c for convs in parts.values() for c in convs]
    random.Random(args.seed).shuffle(rows)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for msgs in rows:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    print(f"สร้างแล้ว {len(rows):,} บทสนทนา -> {out}")
    for name, convs in parts.items():
        print(f"  {name:<16} {len(convs):>7,}  ({len(convs) / max(len(rows), 1) * 100:4.1f}%)")
    turns = Counter(len(c) // 2 for c in rows)
    print("  จำนวนรอบถาม-ตอบต่อบทสนทนา:", dict(sorted(turns.items())))


if __name__ == "__main__":
    main()
