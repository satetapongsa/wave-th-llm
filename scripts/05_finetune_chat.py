"""ขั้นที่ 5: Chat fine-tune (SFT) — สอนโมเดลที่ pretrain แล้วให้ "ตอบคำถาม" แบบแชท

ข้อมูลเป็น JSONL บรรทัดละ 1 บทสนทนา:
  {"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}

ตัวอย่าง:
  python scripts/05_finetune_chat.py --base checkpoints/pretrain/best.pt --data data/sample/chat_th.jsonl
"""

import argparse
import json
import random
from pathlib import Path

import torch

import _path  # noqa: F401
from _path import ROOT
from wavelm.data import ChatLoader, load_chat_jsonl
from wavelm.sample import make_sampler
from wavelm.tokenizer import ThaiTokenizer
from wavelm.trainer import load_model, pick_device, train_loop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default=str(ROOT / "checkpoints/coral-1.2/best.pt"))
    ap.add_argument("--data", nargs="+", default=[str(ROOT / "data/chat_coral.jsonl")])
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer/thai_bpe_32k.json"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/coral-next"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=1000)
    ap.add_argument("--lr", type=float, default=1e-4, help="ใช้ค่าต่ำกว่า pretrain เพื่อไม่ให้ลืมของเดิม")
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--eval-steps", type=int, default=10)
    ap.add_argument("--save-every", type=int, default=200)
    ap.add_argument("--val-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--model-version", default=None, help="เลขเวอร์ชันที่จะบันทึก เช่น 1.1 (ไม่ใส่ = ตาม wavelm)")
    args = ap.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = pick_device()
    tok = ThaiTokenizer.load(args.tokenizer)
    model, _ = load_model(Path(args.base), device)
    if model.cfg.vocab_size != tok.vocab_size:
        raise SystemExit("tokenizer ไม่ตรงกับโมเดล ต้องใช้ตัวเดียวกับตอน pretrain")

    convs = [c for path in args.data for c in load_chat_jsonl(Path(path))]
    random.shuffle(convs)
    n_val = max(1, int(len(convs) * args.val_ratio))
    val_convs = convs[:n_val]
    train_convs = convs[n_val:] or convs
    print(f"device: {device} | บทสนทนา train {len(train_convs)} / val {len(val_convs)}")

    bs = model.cfg.block_size
    train = ChatLoader(tok, train_convs, bs, args.batch_size, device)
    val = ChatLoader(tok, val_convs, bs, args.batch_size, device)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    train_loop(
        model,
        train,
        val,
        out_dir,
        max_steps=args.max_steps,
        lr=args.lr,
        min_lr=args.min_lr,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        grad_clip=args.grad_clip,
        grad_accum=args.grad_accum,
        eval_every=args.eval_every,
        eval_steps=args.eval_steps,
        save_every=args.save_every,
        device=device,
        run_info={"stage": "chat", "tokenizer": args.tokenizer, "base": args.base,
                  **({"model_version": args.model_version} if args.model_version else {})},
        sample_fn=make_sampler(tok, ["สวัสดี", "คุณชื่ออะไร", "12 + 7 เท่ากับเท่าไหร่", "8 × 6 ได้เท่าไร"], chat=True),
    )


if __name__ == "__main__":
    main()
