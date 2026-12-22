"""ขั้นที่ 2: เทรน tokenizer (สอนให้รู้จัก "คำ/ชิ้นคำ" ภาษาไทย)

ตัวอย่าง:
  python scripts/02_train_tokenizer.py --input data/sample/thai_corpus.txt --vocab-size 2000
  python scripts/02_train_tokenizer.py --input data/raw/thwiki.txt --vocab-size 16000 --max-mb 50
"""

import argparse
import time

import _path  # noqa: F401
from _path import ROOT
from thaigpt.tokenizer import ThaiTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--vocab-size", type=int, default=8000)
    ap.add_argument("--out", default=str(ROOT / "tokenizer/thai_bpe.json"))
    ap.add_argument("--max-mb", type=float, default=30, help="ใช้ข้อความแค่กี่ MB ในการเทรน tokenizer")
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        text = f.read(int(args.max_mb * 1024 * 1024))
    print(f"เทรน tokenizer จากข้อความ {len(text):,} ตัวอักษร -> vocab {args.vocab_size}")

    t0 = time.time()
    tok = ThaiTokenizer()
    tok.train(text, args.vocab_size, verbose=True)
    tok.save(args.out)
    print(f"เสร็จใน {time.time() - t0:.1f}s | vocab จริง {tok.vocab_size} | บันทึกที่ {args.out}")

    sample = "สวัสดีครับ วันนี้อากาศดีมาก"
    ids = tok.encode(sample)
    pieces = [tok.decode([i]) for i in ids]
    print(f"ตัวอย่าง: {sample!r} -> {len(ids)} tokens: {pieces}")


if __name__ == "__main__":
    main()
