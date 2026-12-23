"""หน้าเว็บของ WAVE: แชทกับโมเดล และดูการเทรนแบบสด (รันในเครื่อง ไม่ส่งข้อมูลออกนอกเครื่อง)

ใช้:  python scripts/web.py            แล้วเปิด http://127.0.0.1:7860
      python scripts/web.py --port 8000
"""

from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch

import _path  # noqa: F401
from _path import ROOT
from wavelm.data import format_chat
from wavelm.safety import SafeStream
from wavelm.tokenizer import ThaiTokenizer
from wavelm.trainer import load_model, pick_device

CKPT = ROOT / "checkpoints"
PAGE = Path(__file__).with_name("web_page.html")
MAX_BODY = 64 * 1024
MAX_MSG_CHARS = 2000
MAX_TURNS = 40

# โมเดลแชทที่เลือกได้ (key -> ไฟล์โมเดล, tokenizer) เลือกได้เฉพาะในรายการนี้เท่านั้น
MODELS = {
    "1.2": ("chat-1.2/best.pt", "tokenizer/thai_bpe_32k.json", "WAVE 1.2 (กันเอง)"),
    "1.1": ("chat-1.1/best.pt", "tokenizer/thai_bpe_32k.json", "WAVE 1.1 (คลังคำ 32k)"),
    "1.0-big": ("chat-1.0-big/best.pt", "tokenizer/thai_bpe.json", "WAVE 1.0 (แชทชุดใหญ่)"),
    "1.0": ("chat/best.pt", "tokenizer/thai_bpe.json", "WAVE 1.0 (แชทชุดเล็ก)"),
}


class Engine:
    """โหลดโมเดลทีละตัว (ประหยัดหน่วยความจำการ์ดจอ) และให้คุยได้ทีละคำขอ"""

    def __init__(self) -> None:
        self.device = pick_device()
        self.lock = threading.Lock()
        self.key: str | None = None
        self.model = None
        self.tok = None

    def available(self) -> list[dict]:
        return [{"key": k, "label": label} for k, (m, t, label) in MODELS.items()
                if (CKPT / m).exists() and (ROOT / t).exists()]

    def _load(self, key: str) -> None:
        if key == self.key:
            return
        m, t, _ = MODELS[key]
        self.model = None
        if self.device == "cuda":
            torch.cuda.empty_cache()
        self.model, _ = load_model(CKPT / m, self.device)
        self.model.eval()
        self.tok = ThaiTokenizer.load(ROOT / t)
        self.key = key

    def reply(self, key: str, messages: list[dict], temperature: float):
        """yield ข้อความตอบทีละช่วง (เฉพาะส่วนที่เพิ่มขึ้น)"""
        with self.lock:
            self._load(key)
            tok, model = self.tok, self.model
            max_new = 200
            history = list(messages)
            ids, _ = format_chat(tok, history, add_generation_prompt=True)
            while len(ids) + max_new > model.cfg.block_size and len(history) > 1:
                history.pop(0)
                ids, _ = format_chat(tok, history, add_generation_prompt=True)
            ids = ids[-(model.cfg.block_size - 1):]
            stop = {tok.token_id("<|end|>"), tok.token_id("<|endoftext|>")}
            x = torch.tensor([ids], device=self.device)
            out: list[int] = []
            safe = SafeStream()  # กรองคำหยาบออกจากคำตอบทุกครั้ง
            with torch.no_grad():
                for t in model.generate(x, max_new, temperature=temperature, top_k=50, top_p=0.9,
                                        repetition_penalty=1.15, stop_ids=stop):
                    out.append(t)
                    text = tok.decode(out, skip_special=True)
                    if not text.endswith("\ufffd"):
                        piece = safe.push(text)
                        if piece:
                            yield piece
            rest = safe.finish()
            if rest:
                yield rest


def read_progress() -> list[dict]:
    """สถานะการเทรนทุกโฟลเดอร์ใน checkpoints/ พร้อมประวัติ loss ล่าสุด"""
    runs = []
    for d in sorted(CKPT.iterdir()) if CKPT.exists() else []:
        p = d / "progress.json"
        if not p.exists():
            continue
        try:
            state = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        train, evals = [], []
        log = d / "log.jsonl"
        if log.exists():
            try:
                lines = log.read_text(encoding="utf-8").splitlines()[-400:]
            except OSError:
                lines = []
            for line in lines:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if r.get("type") == "train":
                    train.append([r["step"], r.get("loss"), r.get("acc")])
                elif r.get("type") == "eval":
                    evals.append([r["step"], r.get("val_loss"), r.get("val_acc"), r.get("sample", "")])
        state["name"] = d.name
        state["train"] = train
        state["evals"] = evals[-20:]
        state["age"] = time.time() - state.get("updated", 0)
        runs.append(state)
    return runs


def validate_chat(body: dict) -> tuple[str, list[dict], float]:
    key = body.get("model")
    if key not in MODELS:
        raise ValueError("ไม่รู้จักโมเดลนี้")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs or len(msgs) > MAX_TURNS:
        raise ValueError("ข้อความไม่ถูกต้อง")
    clean = []
    for m in msgs:
        if not isinstance(m, dict) or m.get("role") not in ("user", "assistant"):
            raise ValueError("ข้อความไม่ถูกต้อง")
        c = m.get("content")
        if not isinstance(c, str) or not c.strip() or len(c) > MAX_MSG_CHARS:
            raise ValueError("ข้อความว่างหรือยาวเกินไป")
        clean.append({"role": m["role"], "content": c.strip()})
    if clean[-1]["role"] != "user":
        raise ValueError("ข้อความสุดท้ายต้องเป็นของผู้ใช้")
    try:
        temp = min(max(float(body.get("temperature", 0.5)), 0.0), 1.5)
    except (TypeError, ValueError):
        temp = 0.5
    return key, clean, temp


def make_handler(engine: Engine, port: int):
    allowed_hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}

    class Handler(BaseHTTPRequestHandler):
        server_version = "WAVE"

        def log_message(self, fmt, *args):  # ไม่พิมพ์ log ทุกคำขอ
            pass

        def _host_ok(self) -> bool:
            # กันเว็บอื่นแอบเรียกผ่าน DNS rebinding: รับเฉพาะ host ของเครื่องนี้
            return self.headers.get("Host", "") in allowed_hosts

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, obj) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8")

        def do_GET(self):
            if not self._host_ok():
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            if self.path == "/":
                page = PAGE.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page)))
                self.send_header("Content-Security-Policy",
                                 "default-src 'self'; style-src 'self' 'unsafe-inline'; script-src 'self' 'unsafe-inline'")
                self.end_headers()
                self.wfile.write(page)
            elif self.path == "/api/models":
                self._json(200, engine.available())
            elif self.path == "/api/progress":
                self._json(200, read_progress())
            else:
                self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

        def do_POST(self):
            if not self._host_ok() or self.path != "/api/chat":
                return self._json(HTTPStatus.FORBIDDEN, {"error": "forbidden"})
            if "application/json" not in self.headers.get("Content-Type", ""):
                return self._json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "ต้องส่งเป็น JSON"})
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = -1
            if not 0 < length <= MAX_BODY:
                return self._json(HTTPStatus.REQUEST_ENTITY_TOO_LARGE, {"error": "ข้อความยาวเกินไป"})
            try:
                body = json.loads(self.rfile.read(length).decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return self._json(HTTPStatus.BAD_REQUEST, {"error": "ข้อมูลไม่ถูกต้อง"})
            try:
                key, msgs, temp = validate_chat(body if isinstance(body, dict) else {})
            except ValueError as e:
                return self._json(HTTPStatus.BAD_REQUEST, {"error": str(e)})
            if key not in {m["key"] for m in engine.available()}:
                return self._json(HTTPStatus.NOT_FOUND, {"error": "โมเดลนี้ยังเทรนไม่เสร็จ"})

            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "close")  # ส่งทีละช่วงจนจบแล้วปิดการเชื่อมต่อ
            self.end_headers()
            try:
                for piece in engine.reply(key, msgs, temp):
                    data = piece.encode("utf-8")
                    if data:
                        self.wfile.write(data)
                        self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                pass  # ผู้ใช้ปิดหน้าหรือกดหยุด
            except Exception as e:  # ไม่ส่งรายละเอียดภายในออกไป
                print("chat error:", type(e).__name__, e)
                try:
                    msg = "\n(เกิดข้อผิดพลาดในการสร้างคำตอบ)".encode("utf-8")
                    self.wfile.write(msg)
                except OSError:
                    pass

    return Handler


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    engine = Engine()
    srv = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(engine, args.port))
    url = f"http://127.0.0.1:{args.port}"
    print(f"WAVE เว็บพร้อมแล้ว: {url}  (ใช้ {engine.device}, กด Ctrl+C เพื่อปิด)")
    if not args.no_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()


if __name__ == "__main__":
    main()
