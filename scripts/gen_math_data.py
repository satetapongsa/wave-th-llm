"""สร้างชุดข้อมูลคณิตศาสตร์ภาษาไทยสำหรับ chat fine-tune

ตัวอย่าง:
  python scripts/gen_math_data.py --n 50000
  python scripts/05_finetune_chat.py --data data/sample/chat_th.jsonl data/math_th.jsonl
"""

import argparse
import json
from pathlib import Path

import _path  # noqa: F401
from _path import ROOT
from wavelm.mathdata import generate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20000, help="จำนวนโจทย์")
    ap.add_argument("--max-level", type=int, default=3, help="1=หลักหน่วย 2=หลักสิบ 3=หลักร้อย")
    ap.add_argument("--word-ratio", type=float, default=0.3, help="สัดส่วนโจทย์ปัญหา")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "data/math_th.jsonl"))
    args = ap.parse_args()

    convs = generate(args.n, args.seed, args.max_level, args.word_ratio)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        for msgs in convs:
            f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")
    print(f"สร้างโจทย์ {len(convs):,} ข้อ -> {out}")
    print("ตัวอย่าง:", convs[0][0]["content"], "->", convs[0][1]["content"])


if __name__ == "__main__":
    main()
