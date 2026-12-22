"""Byte-level BPE tokenizer สำหรับภาษาไทย (เขียนเองทั้งหมด)

ขั้นตอน:
1. แบ่งข้อความเป็นก้อน (pre-tokenize) ตามชนิดตัวอักษร: ไทย / อังกฤษ / ตัวเลข / ช่องว่าง / สัญลักษณ์
2. แปลงแต่ละก้อนเป็น UTF-8 bytes (ตัวไทย 1 ตัว = 3 bytes)
3. หาคู่ token ที่เจอบ่อยที่สุด แล้วรวมเป็น token ใหม่ ทำซ้ำจนได้ขนาด vocab ที่ต้องการ
"""

from __future__ import annotations

import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path

import regex as re

# ภาษาไทยไม่มีช่องว่างระหว่างคำ จึงแบ่งก้อนแบบใกล้เคียงพยางค์:
# - ขึ้นก้อนใหม่ก่อนสระหน้า เ แ โ ใ ไ (เป็นจุดเริ่มพยางค์เสมอ)
# - สระบน/ล่างและวรรณยุกต์ติดไปกับตัวอักษรข้างหน้าเสมอ ไม่ถูกตัดแยก
# - ก้อนหนึ่งยาวไม่เกิน 8 ตัวอักษรหลัก
# ตัวเลขแยกทีละหลัก (1 หลัก = 1 token) ช่วยให้โมเดลเรียนคณิตศาสตร์ได้ดีขึ้น
_LEAD = r"[\u0E40-\u0E44]"
_MARK = r"[\u0E31\u0E34-\u0E3A\u0E47-\u0E4E]"
_BASE = r"[\p{Thai}--[\u0E40-\u0E44\u0E31\u0E34-\u0E3A\u0E47-\u0E4E\u0E3F\u0E50-\u0E59]]"
PRETOKENIZE_PATTERN = re.compile(
    rf""" ?{_LEAD}?(?:{_BASE}{_MARK}*){{1,8}}| ?{_LEAD}{_MARK}*| ?{_MARK}+| ?\p{{L}}+|\p{{N}}| ?[^\s\p{{L}}\p{{N}}]+|\s+(?!\S)|\s+""",
    re.V1,
)

SPECIAL_TOKENS = [
    "<|endoftext|>",
    "<|pad|>",
    "<|system|>",
    "<|user|>",
    "<|assistant|>",
    "<|end|>",
]


def _merge(ids: tuple[int, ...], pair: tuple[int, int], new_id: int) -> tuple[int, ...]:
    out = []
    i = 0
    n = len(ids)
    while i < n:
        if i < n - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class ThaiTokenizer:
    def __init__(self) -> None:
        self.merges: dict[tuple[int, int], int] = {}
        self.vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        self.special: dict[str, int] = {}
        self._special_pattern = None
        self._cache: dict[str, list[int]] = {}

    # ---------- ข้อมูลพื้นฐาน ----------
    @property
    def vocab_size(self) -> int:
        return len(self.vocab) + len(self.special)

    def token_id(self, name: str) -> int:
        return self.special[name]

    # ---------- เทรน ----------
    def train(self, text: str, vocab_size: int, verbose: bool = False, progress_cb=None) -> None:
        """progress_cb(info: dict) ถูกเรียกเป็นระยะ เพื่อแสดงความคืบหน้า"""
        report = progress_cb or (lambda info: None)
        n_merges = vocab_size - 256 - len(SPECIAL_TOKENS)
        if n_merges < 0:
            raise ValueError("vocab_size ต้องมากกว่า 256 + จำนวน special token")

        report({"phase": "นับก้อนคำในข้อความ", "done": 0, "total": n_merges})
        chunk_counts = Counter(PRETOKENIZE_PATTERN.findall(text))

        self.merges = {}
        self.vocab = {i: bytes([i]) for i in range(256)}

        # ทางลัด: อักษรไทย 1 ตัว = 3 bytes ถ้าเริ่มจาก bytes ร้อยกว่ารอบแรกต้องไล่รวม bytes ของทุกตัวอักษร
        # ซึ่งช้ามาก จึงสร้าง merge ของตัวอักษรที่พบบ่อยไว้ก่อน (ได้ผลเหมือน BPE ปกติ แต่เร็วกว่ามาก)
        report({"phase": "สร้างตัวอักษรพื้นฐาน", "done": 0, "total": n_merges})
        char_counts: Counter = Counter()
        for chunk, c in chunk_counts.items():
            for ch in chunk:
                char_counts[ch] += c
        char_id: dict[str, int] = {}
        budget = n_merges // 4  # ใช้ vocab ไม่เกิน 1/4 กับตัวอักษร
        for ch, c in char_counts.most_common():
            bs = ch.encode("utf-8")
            if len(bs) == 1:
                continue
            if c < 20:
                break
            needed, cur = 0, bs[0]
            for j in range(1, len(bs)):
                nxt = self.merges.get((cur, bs[j]))
                if nxt is None:
                    needed = len(bs) - j
                    break
                cur = nxt
            if len(self.merges) + needed > budget:
                break
            cur = bs[0]
            for j in range(1, len(bs)):
                pair = (cur, bs[j])
                if pair not in self.merges:
                    nid = 256 + len(self.merges)
                    self.merges[pair] = nid
                    self.vocab[nid] = self.vocab[cur] + bytes([bs[j]])
                cur = self.merges[pair]
            char_id[ch] = cur
        n_seed = len(self.merges)

        def to_ids(chunk: str) -> tuple[int, ...]:
            out: list[int] = []
            for ch in chunk:
                cid = char_id.get(ch)
                if cid is None:
                    out.extend(ch.encode("utf-8"))
                else:
                    out.append(cid)
            return tuple(out)

        words: list[tuple[int, ...]] = [to_ids(c) for c in chunk_counts]
        freqs: list[int] = list(chunk_counts.values())

        # นับคู่ทั้งหมด + จำว่าคู่ไหนอยู่ในคำไหน (ทำให้ merge เร็วขึ้นมาก)
        pair_counts: Counter = Counter()
        where: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, w in enumerate(words):
            for p in zip(w, w[1:]):
                pair_counts[p] += freqs[wi]
                where[p].add(wi)

        report({"phase": f"เตรียมคู่ตัวอักษร {len(pair_counts):,} คู่ จาก {len(words):,} ก้อนคำ", "done": 0, "total": n_merges})

        # heap แบบ lazy: เก็บ (-count, pair) แล้วทิ้งรายการที่ค่าเก่าไม่ตรงตอน pop
        heap = [(-c, p) for p, c in pair_counts.items()]
        heapq.heapify(heap)

        k = n_seed
        while k < n_merges:
            pair, count = None, 0
            while heap:
                neg, p = heapq.heappop(heap)
                if pair_counts.get(p, 0) == -neg:
                    pair, count = p, -neg
                    break
            if pair is None or count < 2:
                break
            if pair in self.merges:
                # คู่นี้มีอยู่แล้วจากขั้นตัวอักษร (เจอใน bytes ของตัวอักษรที่ไม่ค่อยพบ) ใช้ id เดิม
                new_id = self.merges[pair]
            else:
                new_id = 256 + k
                self.merges[pair] = new_id
                self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
                k += 1

            for wi in list(where[pair]):
                old = words[wi]
                new = _merge(old, pair, new_id)
                if new == old:
                    continue
                f = freqs[wi]
                touched = set()
                for p in zip(old, old[1:]):
                    pair_counts[p] -= f
                    touched.add(p)
                for p in zip(new, new[1:]):
                    pair_counts[p] += f
                    where[p].add(wi)
                    touched.add(p)
                for p in touched:
                    c = pair_counts.get(p, 0)
                    if c <= 0:
                        pair_counts.pop(p, None)
                    elif p != pair:
                        heapq.heappush(heap, (-c, p))
                words[wi] = new
            pair_counts.pop(pair, None)
            where.pop(pair, None)

            if k % 50 == 0 or k == n_merges - 1:
                piece = self.vocab[new_id].decode("utf-8", errors="replace")
                report({"phase": "เรียนคำใหม่", "done": k + 1, "total": n_merges, "piece": piece, "count": count})
                if verbose and (k % 500 == 0 or k == n_merges - 1):
                    print(f"merge {k + 1}/{n_merges}: {piece!r} (เจอ {count} ครั้ง)", flush=True)

        self._set_special(SPECIAL_TOKENS)

    def _set_special(self, names: list[str]) -> None:
        base = len(self.vocab)
        self.special = {name: base + i for i, name in enumerate(names)}
        self._special_pattern = re.compile("(" + "|".join(re.escape(s) for s in names) + ")")
        self._cache = {}

    # ---------- encode / decode ----------
    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        ids = tuple(chunk.encode("utf-8"))
        while len(ids) >= 2:
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = _merge(ids, pair, self.merges[pair])
        out = list(ids)
        if len(self._cache) < 200_000:
            self._cache[chunk] = out
        return out

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        parts = self._special_pattern.split(text) if allow_special and self._special_pattern else [text]
        out: list[int] = []
        for part in parts:
            if not part:
                continue
            if allow_special and part in self.special:
                out.append(self.special[part])
                continue
            for chunk in PRETOKENIZE_PATTERN.findall(part):
                out.extend(self._encode_chunk(chunk))
        return out

    def decode(self, ids: list[int], skip_special: bool = False) -> str:
        inv_special = {v: k for k, v in self.special.items()}
        buf = bytearray()
        for i in ids:
            if i in self.vocab:
                buf.extend(self.vocab[i])
            elif i in inv_special:
                if not skip_special:
                    buf.extend(inv_special[i].encode("utf-8"))
            else:
                raise ValueError(f"ไม่รู้จัก token id {i}")
        return buf.decode("utf-8", errors="replace")

    # ---------- บันทึก / โหลด ----------
    def save(self, path: str | Path) -> None:
        data = {
            "type": "wave-byte-bpe",
            "merges": [[a, b] for (a, b) in self.merges],
            "special": list(self.special),
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ThaiTokenizer":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        tok = cls()
        for k, (a, b) in enumerate(data["merges"]):
            new_id = 256 + k
            tok.merges[(a, b)] = new_id
            tok.vocab[new_id] = tok.vocab[a] + tok.vocab[b]
        tok._set_special(data["special"])
        return tok
