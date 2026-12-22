"""ดูการเทรนแบบสด: รอบเทรน, ความแม่น, loss, เวลาที่เหลือ, สุขภาพการเทรน

เปิดในอีกหน้าต่าง Terminal ระหว่างที่เทรนอยู่:
  python scripts/monitor.py                          # เลือกการเทรนล่าสุดให้อัตโนมัติ
  python scripts/monitor.py --dir checkpoints/chat   # ระบุโฟลเดอร์
  python scripts/monitor.py --once                   # แสดงครั้งเดียวแล้วจบ
กด Ctrl+C เพื่อออก (การเทรนไม่หยุด)
"""

import argparse
import json
import math
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import _path  # noqa: F401
from _path import ROOT

BARS = "▁▂▃▄▅▆▇█"
G, Y, R, C, B, D, X = "\033[32m", "\033[33m", "\033[31m", "\033[36m", "\033[1m", "\033[2m", "\033[0m"


def fmt_time(sec: float) -> str:
    sec = int(max(sec or 0, 0))
    h, m, s = sec // 3600, sec % 3600 // 60, sec % 60
    return f"{h} ชม. {m:02d} นาที" if h else f"{m} นาที {s:02d} วินาที"


def sparkline(values: list[float], width: int = 60) -> str:
    vals = [v for v in values if v is not None and math.isfinite(v)][-width:]
    if not vals:
        return ""
    lo, hi = min(vals), max(vals)
    span = hi - lo or 1
    return "".join(BARS[int((v - lo) / span * (len(BARS) - 1))] for v in vals)


def bar(frac: float, width: int = 40) -> str:
    n = int(frac * width)
    return G + "█" * n + D + "░" * (width - n) + X


def read_log(path: Path) -> tuple[list[dict], list[dict]]:
    train, evals = [], []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                e = json.loads(line)
            except json.JSONDecodeError:
                continue  # บรรทัดที่กำลังเขียนอยู่
            (evals if e.get("type") == "eval" or "val_loss" in e else train).append(e)
    return train, evals


def health(p: dict, train: list[dict], evals: list[dict]) -> list[str]:
    """ข้อสังเกตอัตโนมัติ ว่าการเทรนไปได้ดีไหม"""
    tips = []
    loss = p.get("loss")
    if loss is not None and not math.isfinite(loss):
        return [R + "loss เป็น NaN/Inf: การเทรนพัง ลองลด --lr แล้วเริ่มใหม่" + X]
    if len(train) >= 20:
        old = sum(e["loss"] for e in train[-20:-10]) / 10
        new = sum(e["loss"] for e in train[-10:]) / 10
        if new < old * 0.995:
            tips.append(G + "loss ยังลดลงเรื่อย ๆ: โมเดลกำลังเรียนรู้" + X)
        elif new > old * 1.05:
            tips.append(Y + "loss เริ่มสูงขึ้น: ถ้าเป็นนาน ลองลด learning rate" + X)
        else:
            tips.append(Y + "loss เริ่มนิ่ง: อาจต้องใช้ข้อมูลเพิ่มหรือโมเดลใหญ่ขึ้น" + X)
    if len(evals) >= 3:
        v = [e["val_loss"] for e in evals[-3:]]
        if v[0] < v[1] < v[2]:
            tips.append(R + "val loss สูงขึ้น 3 ครั้งติด: เริ่ม overfit (จำข้อมูล) พิจารณาหยุด ใช้ best.pt" + X)
    grad = p.get("grad")
    if grad is not None and grad > 5:
        tips.append(Y + f"grad norm สูง ({grad:.1f}): การเทรนอาจไม่เสถียร" + X)
    if p.get("updated") and time.time() - p["updated"] > 300 and p.get("status") == "running":
        tips.append(R + "ไม่มีอัปเดตเกิน 5 นาที: การเทรนอาจหยุดหรือค้าง" + X)
    return tips


def render(run_dir: Path) -> str:
    prog_path = run_dir / "progress.json"
    if not prog_path.exists():
        return f"ยังไม่มีข้อมูลการเทรนใน {run_dir} (รอสักครู่หลังเริ่มเทรน)"
    try:
        p = json.loads(prog_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return "กำลังอ่านข้อมูล..."
    if p.get("stage") == "tokenizer":
        return render_tokenizer(p, run_dir)
    train, evals = read_log(run_dir / "log.jsonl")

    step, max_steps = p.get("step", 0), p.get("max_steps", 1)
    frac = (step + 1) / max_steps
    elapsed = time.time() - p.get("start_time", time.time())
    eta = p.get("eta", 0)
    finish = datetime.fromtimestamp(time.time() + eta).strftime("%H:%M") if p.get("status") == "running" else "-"
    status = G + "เสร็จแล้ว" + X if p.get("status") == "done" else C + "กำลังเทรน" + X

    out = []
    out.append(f"{B}{p.get('model', 'WAVE')}{X}  | ขั้น: {B}{p.get('stage')}{X} | {status} | "
               f"{p.get('params_m')}M พารามิเตอร์ | {p.get('device')}")
    out.append(D + str(run_dir) + X)
    out.append("")
    out.append(f"รอบเทรน   {bar(frac)} {frac * 100:5.1f}%   step {step:,} / {max_steps:,}")
    out.append(f"เวลา      ผ่านไป {fmt_time(elapsed)} | เหลือประมาณ {fmt_time(eta)} | น่าจะเสร็จ {finish}")
    out.append("")
    out.append(f"{B}ตอนเทรน{X}")
    out.append(f"  loss         {p.get('loss', 0):.4f}   (ยิ่งต่ำยิ่งดี)")
    out.append(f"  ความแม่น     {p.get('acc', 0) * 100:5.1f}%   (ทายคำถัดไปถูก)")
    out.append(f"  learning rate {p.get('lr', 0):.2e} | grad norm {p.get('grad', 0):.2f}")
    out.append(f"  ความเร็ว     {p.get('tok_s', 0):,.0f} token/วินาที | GPU ใช้ {p.get('gpu_mem_gb', 0):.2f} GB")
    out.append(f"  กราฟ loss    {C}{sparkline([e['loss'] for e in train])}{X}")
    out.append(f"  กราฟแม่น     {G}{sparkline([e.get('acc') for e in train])}{X}")
    out.append("")
    out.append(f"{B}ตรวจสอบกับข้อมูลที่ไม่เคยเห็น (validation){X}")
    if p.get("val_loss") is not None:
        out.append(f"  val loss     {p['val_loss']:.4f} | ดีที่สุด {p.get('best_val', 0):.4f}")
        out.append(f"  perplexity   {p.get('ppl', 0):.1f}   (ลังเลระหว่างกี่คำ ยิ่งต่ำยิ่งดี)")
        out.append(f"  ความแม่น     {p.get('val_acc', 0) * 100:5.1f}%")
        out.append(f"  {D}ประวัติ (step: val loss / แม่น){X}")
        prev = None
        for e in evals[-5:]:
            arrow = "" if prev is None else (G + " ↓ดีขึ้น" + X if e["val_loss"] < prev else R + " ↑แย่ลง" + X)
            out.append(f"    {e['step']:>7,}: {e['val_loss']:.4f} / {e.get('val_acc', 0) * 100:5.1f}%{arrow}")
            prev = e["val_loss"]
    else:
        out.append(f"  {D}ยังไม่ถึงรอบตรวจสอบแรก{X}")
    if p.get("sample"):
        out.append("")
        out.append(f"{B}ตัวอย่างที่โมเดลเขียน (step {p.get('eval_step', '?'):,}){X}")
        out.append("  " + p["sample"][:300])
    tips = health(p, train, evals)
    if tips:
        out.append("")
        out.append(f"{B}สุขภาพการเทรน{X}")
        out.extend("  " + t for t in tips)
    out.append("")
    out.append(D + f"อัปเดต {datetime.now():%H:%M:%S} | Ctrl+C เพื่อออก (การเทรนยังทำงานต่อ)" + X)
    return "\n".join(out)


def render_tokenizer(p: dict, run_dir: Path) -> str:
    done, total = p.get("done", 0), max(p.get("total", 1), 1)
    frac = done / total
    elapsed = time.time() - p.get("start_time", time.time()) if p.get("status") == "running" else p.get("elapsed", 0)
    # ช่วงแรกคำที่เจอบ่อยเรียนช้ากว่า ช่วงหลังเร็วขึ้น ETA จึงเป็นค่าประมาณสูงสุด
    eta = elapsed / frac * (1 - frac) if frac > 0.01 else None
    status = G + "เสร็จแล้ว" + X if p.get("status") == "done" else C + "กำลังเทรน" + X
    out = [
        f"{B}{p.get('model', 'WAVE')}{X}  | ขั้น: {B}tokenizer (สร้างคลังคำ){X} | {status} | ใช้ CPU",
        D + str(run_dir) + X,
        "",
        f"กำลังทำ   {p.get('phase')}",
        f"คำที่เรียน {bar(frac)} {frac * 100:5.1f}%   {done:,} / {total:,} คำใหม่",
        f"ขนาดคลัง  {p.get('vocab_now', 0):,} / {p.get('vocab_target', 0):,} token | ข้อความ {p.get('chars', 0):,} ตัวอักษร",
        f"เวลา      ผ่านไป {fmt_time(elapsed)}" + (f" | เหลือไม่เกินประมาณ {fmt_time(eta)}" if eta else ""),
    ]
    if p.get("recent_pieces"):
        out += ["", f"{B}คำ/ชิ้นคำที่เพิ่งเรียนได้{X}", "  " + "  ".join(repr(x) for x in p["recent_pieces"])]
    if p.get("status") == "running" and time.time() - p.get("updated", time.time()) > 120:
        out += ["", Y + "ยังไม่มีอัปเดตเกิน 2 นาที: ช่วงแรกอาจช้าเพราะคำที่พบบ่อยมาก รอได้" + X]
    out += ["", D + f"อัปเดต {datetime.now():%H:%M:%S} | Ctrl+C เพื่อออก (การเทรนยังทำงานต่อ)" + X]
    return "\n".join(out)


def latest_run() -> Path:
    found = sorted((ROOT / "checkpoints").glob("*/progress.json"), key=lambda f: f.stat().st_mtime)
    return found[-1].parent if found else ROOT / "checkpoints/pretrain"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=None, help="โฟลเดอร์ checkpoint (ไม่ใส่ = ล่าสุด)")
    ap.add_argument("--every", type=float, default=2.0, help="รีเฟรชทุกกี่วินาที")
    ap.add_argument("--once", action="store_true")
    args = ap.parse_args()

    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if os.name == "nt":
        os.system("")  # เปิดสีและการล้างจอใน Windows Terminal / PowerShell

    if args.once:
        print(render(Path(args.dir) if args.dir else latest_run()))
        return
    try:
        while True:
            run_dir = Path(args.dir) if args.dir else latest_run()
            sys.stdout.write("\033[H\033[2J" + render(run_dir) + "\n")
            sys.stdout.flush()
            time.sleep(args.every)
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
