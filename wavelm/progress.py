"""เขียนไฟล์สถานะการเทรน (progress.json) ให้หน้าเว็บ (scripts/web.py) อ่าน"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path


def write_progress(path: Path, state: dict) -> bool:
    """เขียนแบบ atomic; บน Windows ถ้า monitor กำลังเปิดไฟล์อยู่จะลองใหม่สั้น ๆ
    ถ้ายังไม่ได้ก็ข้ามรอบนี้ไป การเทรนต้องไม่ล้มเพราะไฟล์สถานะ"""
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp")
    try:
        tmp.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
        for _ in range(5):
            try:
                os.replace(tmp, path)
                return True
            except PermissionError:
                time.sleep(0.05)
    except OSError:
        pass
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass
    return False
