"""ขั้นที่ 3: แปลงข้อความทั้งหมดเป็นตัวเลข (token ids) เก็บเป็นไฟล์ .bin

ตัวอย่าง: python scripts/03_prepare_data.py --input data/sample/thai_corpus.txt
"""

import argparse
from pathlib import Path

import _path  # noqa: F401
from _path import ROOT
from thaigpt.data import encode_to_bin
from thaigpt.tokenizer import ThaiTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer/thai_bpe.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "data"))
    ap.add_argument("--val-ratio", type=float, default=0.02)
    args = ap.parse_args()

    tok = ThaiTokenizer.load(args.tokenizer)
    stats = encode_to_bin(tok, Path(args.input), Path(args.out_dir), args.val_ratio)
    print(f"ได้ {stats['tokens']:,} tokens (train {stats['train']:,} / val {stats['val']:,}) -> {args.out_dir}")


if __name__ == "__main__":
    main()
