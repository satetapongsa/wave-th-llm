"""ขั้นที่ 6: คุยกับโมเดลของเราในเทอร์มินัล

ตัวอย่าง:
  python scripts/06_chat.py                                   # ใช้ checkpoints/chat/best.pt
  python scripts/06_chat.py --mode complete --model checkpoints/pretrain/best.pt  # ให้แต่งต่อข้อความ

คำสั่งระหว่างคุย: /reset ล้างประวัติ, /exit ออก
"""

import argparse
import sys
from pathlib import Path

import torch

import _path  # noqa: F401
from _path import ROOT
from wavelm.data import format_chat
from wavelm.safety import SafeStream, censor
from wavelm.tokenizer import ThaiTokenizer
from wavelm.trainer import load_model, pick_device


def stream(model, tok, ids, args, stop_ids) -> str:
    """พิมพ์ข้อความออกมาทีละ token และรวบรวมผลลัพธ์"""
    x = torch.tensor([ids], device=next(model.parameters()).device)
    out: list[int] = []
    safe = SafeStream()  # กรองคำหยาบออกจากคำตอบ
    for t in model.generate(
        x,
        args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        stop_ids=stop_ids,
    ):
        out.append(t)
        text = tok.decode(out, skip_special=True)
        if not text.endswith("\ufffd"):  # รอให้ตัวอักษรไทยครบ bytes ก่อนพิมพ์
            sys.stdout.write(safe.push(text))
            sys.stdout.flush()
    sys.stdout.write(safe.finish())
    print()
    return censor(safe.raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "checkpoints/coral-1.2/best.pt"))
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer/thai_bpe_32k.json"))
    ap.add_argument("--mode", choices=["chat", "complete"], default="chat")
    ap.add_argument("--system", default=None, help="ข้อความกำหนดบุคลิกของผู้ช่วย")
    ap.add_argument("--max-new-tokens", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--top-p", type=float, default=0.9)
    ap.add_argument("--repetition-penalty", type=float, default=1.1)
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    device = pick_device()
    tok = ThaiTokenizer.load(args.tokenizer)
    model, ckpt = load_model(Path(args.model), device)
    model.eval()
    name = f"{ckpt.get('model_name', 'WAVE')} {ckpt.get('model_version', '?')}"
    print(f"{name} | {args.model} ({model.num_params() / 1e6:.1f}M พารามิเตอร์) บน {device}")
    print("พิมพ์ /exit เพื่อออก, /reset เพื่อเริ่มใหม่\n")

    history: list[dict] = []
    if args.system:
        history.append({"role": "system", "content": args.system})
    stop = {tok.token_id("<|end|>"), tok.token_id("<|endoftext|>")}

    while True:
        try:
            user = input("คุณ: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user == "/exit":
            break
        if user == "/reset":
            history = history[:1] if args.system else []
            print("(ล้างประวัติแล้ว)")
            continue

        if args.mode == "complete":
            ids = tok.encode(user, allow_special=False)
            sys.stdout.write("WAVE: " + user)
            stream(model, tok, ids, args, {tok.token_id("<|endoftext|>")})
            continue

        history.append({"role": "user", "content": user})
        ids, _ = format_chat(tok, history, add_generation_prompt=True)
        # ถ้าบทสนทนายาวเกินบริบท ตัดของเก่าทิ้ง
        first = 1 if history[0]["role"] == "system" else 0
        while len(ids) + args.max_new_tokens > model.cfg.block_size and len(history) > first + 1:
            history.pop(first)
            ids, _ = format_chat(tok, history, add_generation_prompt=True)
        ids = ids[-(model.cfg.block_size - 1) :]
        sys.stdout.write(f"{ckpt.get('model_name', 'WAVE')}: ")
        reply = stream(model, tok, ids, args, stop)
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()
