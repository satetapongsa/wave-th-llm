"""ขั้นที่ 4: Pretrain — สอนโมเดลให้ "ทายคำถัดไป" จากข้อความภาษาไทยจำนวนมาก

ตัวอย่าง:
  python scripts/04_pretrain.py --preset tiny --max-steps 300          # ทดสอบเร็ว ๆ
  python scripts/04_pretrain.py --preset small --max-steps 5000        # เริ่มพูดได้
  python scripts/04_pretrain.py --resume checkpoints/pretrain/last.pt  # เทรนต่อ
"""

import argparse
import json
from pathlib import Path

import torch

import _path  # noqa: F401
from _path import ROOT
from wavelm.config import PRESETS, model_config_from_preset
from wavelm.data import PretrainLoader
from wavelm.model import GPT
from wavelm.sample import make_sampler
from wavelm.tokenizer import ThaiTokenizer
from wavelm.trainer import load_model, pick_device, train_loop


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", default="small", choices=list(PRESETS))
    ap.add_argument("--tokenizer", default=str(ROOT / "tokenizer/thai_bpe_32k.json"))
    ap.add_argument("--data-dir", default=str(ROOT / "data"))
    ap.add_argument("--out-dir", default=str(ROOT / "checkpoints/base"))
    ap.add_argument("--resume", default=None, help="ไฟล์ last.pt เพื่อเทรนต่อ")
    # พารามิเตอร์โมเดล (ไม่ใส่ = ใช้ค่าจาก preset)
    ap.add_argument("--block-size", type=int)
    ap.add_argument("--n-layer", type=int)
    ap.add_argument("--n-head", type=int)
    ap.add_argument("--n-embd", type=int)
    ap.add_argument("--dropout", type=float, default=0.1)
    # พารามิเตอร์การเทรน
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--max-steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr", type=float, default=6e-5)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--eval-steps", type=int, default=20)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=1337)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = pick_device()
    tok = ThaiTokenizer.load(args.tokenizer)

    start_step, opt_state = 0, None
    if args.resume:
        model, ckpt = load_model(Path(args.resume), device)
        start_step, opt_state = ckpt["step"], ckpt["optimizer"]
        print(f"เทรนต่อจาก step {start_step}")
    else:
        cfg = model_config_from_preset(
            args.preset,
            vocab_size=tok.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )
        model = GPT(cfg).to(device)

    cfg = model.cfg
    print(f"device: {device} | พารามิเตอร์: {model.num_params() / 1e6:.2f}M | config: {cfg}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args), ensure_ascii=False, indent=2), encoding="utf-8")

    train = PretrainLoader(Path(args.data_dir) / "train.bin", cfg.block_size, args.batch_size, device)
    val = PretrainLoader(Path(args.data_dir) / "val.bin", cfg.block_size, args.batch_size, device)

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
        optimizer_state=opt_state,
        start_step=start_step,
        run_info={"stage": "pretrain", "tokenizer": args.tokenizer},
        sample_fn=make_sampler(tok, ["ประเทศไทย", "ภาษาไทยเป็น", "วันนี้อากาศ"], chat=False),
    )


if __name__ == "__main__":
    main()
