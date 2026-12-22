"""ขั้นที่ 1 (ไม่บังคับ): ดาวน์โหลดข้อความภาษาไทยจาก Wikipedia มาใช้ pretrain

ต้องติดตั้ง: pip install datasets
ตัวอย่าง: python scripts/01_download_wiki.py --max-mb 200
"""

import argparse
import re
from pathlib import Path

import _path  # noqa: F401
from _path import ROOT


def clean(text: str) -> list[str]:
    lines = []
    for line in text.split("\n"):
        line = re.sub(r"\s+", " ", line).strip()
        # เก็บเฉพาะบรรทัดที่ยาวพอและมีตัวอักษรไทย
        if len(line) >= 30 and re.search(r"[\u0E00-\u0E7F]", line):
            lines.append(line)
    return lines


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "data/raw/thwiki.txt"))
    ap.add_argument("--max-mb", type=float, default=200, help="ขนาดไฟล์สูงสุด (MB)")
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset("wikimedia/wikipedia", "20231101.th", split="train", streaming=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    limit = int(args.max_mb * 1024 * 1024)
    written = 0
    with open(out, "w", encoding="utf-8") as f:
        for n, row in enumerate(ds):
            for line in clean(row["text"]):
                data = line + "\n"
                f.write(data)
                written += len(data.encode("utf-8"))
            if n % 1000 == 0:
                print(f"บทความ {n} | {written / 1e6:.1f} MB")
            if written >= limit:
                break
    print(f"บันทึกที่ {out} ({written / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
