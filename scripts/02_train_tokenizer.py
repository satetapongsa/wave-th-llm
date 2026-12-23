"""ขั้นที่ 2: เทรน tokenizer (สอนให้รู้จัก "คำ/ชิ้นคำ" ภาษาไทย)

ตัวอย่าง:
  python scripts/02_train_tokenizer.py --input data/sample/thai_corpus.txt --vocab-size 2000
  python scripts/02_train_tokenizer.py --input data/raw/thwiki.txt --vocab-size 16000 --max-mb 20

ดูความคืบหน้าแบบสด: python scripts/web.py แท็บ "ดูการเทรน"
"""

import argparse
import time
from pathlib import Path

import _path  # noqa: F401
from _path import ROOT
from wavelm import MODEL_FULL_NAME
from wavelm.progress import write_progress
from wavelm.tokenizer import ThaiTokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--vocab-size", type=int, default=32000)
    ap.add_argument("--out", default=str(ROOT / "tokenizer/thai_bpe_32k.json"))
    ap.add_argument("--max-mb", type=float, default=30, help="ใช้ข้อความแค่กี่ MB ในการเทรน tokenizer")
    ap.add_argument("--progress-dir", default=str(ROOT / "checkpoints/tokenizer"))
    args = ap.parse_args()

    with open(args.input, encoding="utf-8") as f:
        text = f.read(int(args.max_mb * 1024 * 1024))
    print(f"เทรน tokenizer จากข้อความ {len(text):,} ตัวอักษร -> vocab {args.vocab_size}", flush=True)

    prog_dir = Path(args.progress_dir)
    prog_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    pieces: list[str] = []

    def on_progress(info: dict) -> None:
        if info.get("piece") and "\ufffd" not in info["piece"]:
            pieces.append(info["piece"])
        done, total = info["done"], info["total"]
        elapsed = time.time() - t0
        state = {
            "stage": "tokenizer",
            "model": MODEL_FULL_NAME,
            "status": "running",
            "phase": info["phase"],
            "done": done,
            "total": total,
            "vocab_now": 256 + done,
            "vocab_target": args.vocab_size,
            "recent_pieces": pieces[-12:],
            "start_time": t0,
            "elapsed": elapsed,
            "updated": time.time(),
            "chars": len(text),
        }
        write_progress(prog_dir / "progress.json", state)
        if done and done % 500 < 50:
            print(f"  [{done / total * 100:5.1f}%] เรียนคำแล้ว {done:,}/{total:,} | ล่าสุด {info.get('piece')!r}", flush=True)
        elif not done:
            print(f"  {info['phase']}", flush=True)

    tok = ThaiTokenizer()
    tok.train(text, args.vocab_size, progress_cb=on_progress)
    tok.save(args.out)

    state = {"stage": "tokenizer", "model": MODEL_FULL_NAME, "status": "done", "phase": "เสร็จแล้ว",
             "done": len(tok.merges), "total": len(tok.merges), "vocab_now": tok.vocab_size,
             "vocab_target": args.vocab_size, "recent_pieces": pieces[-12:], "start_time": t0,
             "elapsed": time.time() - t0, "updated": time.time(), "chars": len(text)}
    write_progress(prog_dir / "progress.json", state)
    print(f"เสร็จใน {time.time() - t0:.1f}s | vocab จริง {tok.vocab_size} | บันทึกที่ {args.out}")

    sample = "สวัสดีครับ วันนี้อากาศดีมาก"
    ids = tok.encode(sample)
    print(f"ตัวอย่าง: {sample!r} -> {len(ids)} tokens: {[tok.decode([i]) for i in ids]}")


if __name__ == "__main__":
    main()
