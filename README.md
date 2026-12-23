# WAVE 1.0 — โมเดลภาษาไทยที่เทรนเองตั้งแต่ศูนย์

**WAVE** คือ LLM ภาษาไทยของเราเอง สร้างด้วย PyTorch ล้วน ๆ ไม่ใช้โมเดลสำเร็จรูป ทุกส่วนเขียนเอง:
tokenizer → โมเดล Transformer → pretrain → chat fine-tune → คุยได้จริง

License: [MIT](LICENSE) © 2026 satetapongsa

## เวอร์ชันของโมเดล

| เวอร์ชัน | สถานะ | สิ่งที่เพิ่ม |
|---|---|---|
| **WAVE 1.0** | กำลังพัฒนา | รุ่นแรก: tokenizer ไทย, pretrain, แชทพื้นฐาน, คณิตศาสตร์พื้นฐาน |
| WAVE 1.1 | เตรียมแล้ว | คลังคำ 32,000 + pretrain ใหม่ + เน้นคุยได้: บทสนทนา 8,000 + ถาม-ตอบความรู้ 25,000 + คณิตศาสตร์ง่าย 4,000 |
| WAVE 1.2 | แผน | คณิตศาสตร์หลายขั้น แสดงวิธีคิด |

พัฒนาใหญ่หนึ่งครั้ง = ขยับเวอร์ชัน 1.0 → 1.1 → 1.2 … ทุกอย่างเทรนเองทั้งหมด รายละเอียดดูที่ [CHANGELOG.md](CHANGELOG.md)

---

## เส้นทางจาก 0 สู่คุยได้

| ขั้น | ทำอะไร | ไฟล์ |
|---|---|---|
| 1 | หาข้อความภาษาไทยจำนวนมาก (Wikipedia ฯลฯ) | `scripts/01_download_wiki.py` |
| 2 | เทรน tokenizer ให้รู้จักชิ้นคำภาษาไทย | `scripts/02_train_tokenizer.py` |
| 3 | แปลงข้อความเป็นตัวเลข (token ids) | `scripts/03_prepare_data.py` |
| 4 | **Pretrain**: ฝึกทายคำถัดไป → โมเดลเริ่ม "พูดไทยเป็น" | `scripts/04_pretrain.py` |
| 5 | **Chat fine-tune**: ฝึกจากบทสนทนา → โมเดล "ตอบคำถามเป็น" | `scripts/05_finetune_chat.py` |
| 5.1 | สร้างโจทย์คณิตศาสตร์ภาษาไทยเอง ไว้สอนคิดเลข | `scripts/gen_math_data.py` |
| 6 | คุยกับโมเดลในเทอร์มินัล | `scripts/06_chat.py` |

## โครงสร้างโปรเจค

```
wavelm/
  tokenizer.py   Byte-level BPE ภาษาไทย (เขียนเอง)
  model.py       GPT: RMSNorm, RoPE, SwiGLU, causal attention, KV cache
  config.py      ขนาดโมเดลสำเร็จรูป (tiny / small / base / medium)
  data.py        ตัวโหลดข้อมูล pretrain และแชท
  trainer.py     ลูปเทรน, learning rate schedule, checkpoint
scripts/         ขั้นที่ 1-6
data/sample/     ข้อมูลตัวอย่าง (ข้อความไทย + บทสนทนา)
tests/           เทสต์ด้วย pytest
```

## ติดตั้ง

```powershell
python -m venv .venv
```
```powershell
.venv\Scripts\Activate.ps1
```
```powershell
pip install -r requirements.txt
```

**ใช้ GPU NVIDIA** (เร็วกว่า CPU หลายสิบเท่า) ติดตั้ง PyTorch แบบ CUDA แทน (การ์ดซีรีส์ RTX 50 ต้องใช้ CUDA 12.8 ขึ้นไป):

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cu128
```

เช็กว่าใช้ GPU ได้:

```powershell
python -c "import torch; print(torch.cuda.is_available())"
```

## ลองเร็ว ๆ ด้วยข้อมูลตัวอย่าง (ไม่กี่นาที บน CPU)

```powershell
python scripts/02_train_tokenizer.py --input data/sample/thai_corpus.txt --vocab-size 1000
```
```powershell
python scripts/03_prepare_data.py --input data/sample/thai_corpus.txt --val-ratio 0.1
```
```powershell
python scripts/04_pretrain.py --preset tiny --block-size 64 --batch-size 16 --max-steps 300 --lr 3e-3
```
```powershell
python scripts/05_finetune_chat.py --base checkpoints/pretrain/last.pt --max-steps 300 --lr 1e-3
```
```powershell
python scripts/06_chat.py --model checkpoints/chat/last.pt
```

ข้อมูลตัวอย่างมีน้อยมาก โมเดลจะ "จำ" คำตอบได้ แต่ยังไม่ฉลาดจริง ใช้เพื่อดูว่าทุกขั้นทำงาน

## เทรนจริง (GPU 8GB)

```powershell
python scripts/01_download_wiki.py --max-mb 300
```
```powershell
python scripts/02_train_tokenizer.py --input data/raw/thwiki.txt --vocab-size 16000 --max-mb 50
```
```powershell
python scripts/03_prepare_data.py --input data/raw/thwiki.txt
```
```powershell
python scripts/04_pretrain.py --preset base --batch-size 16 --grad-accum 4 --max-steps 20000
```
```powershell
python scripts/gen_math_data.py --n 50000
```
```powershell
python scripts/05_finetune_chat.py --base checkpoints/pretrain/best.pt --data data/sample/chat_th.jsonl data/math_th.jsonl data/my_chat.jsonl
```
```powershell
python scripts/06_chat.py
```

เทรนค้าง/ปิดเครื่องไป เทรนต่อได้:

```powershell
python scripts/04_pretrain.py --resume checkpoints/pretrain/last.pt --max-steps 40000
```

## พารามิเตอร์สำคัญ

**ขนาดโมเดล** (`--preset` หรือกำหนดเอง, นับที่ vocab 16000)

| preset | พารามิเตอร์ | n_layer | n_head | n_embd | block_size | เหมาะกับ |
|---|---|---|---|---|---|---|
| tiny | ~2.5M | 2 | 4 | 128 | 128 | ทดสอบโค้ด |
| small | ~17M | 6 | 6 | 384 | 256 | CPU / GPU เล็ก |
| base | ~34M | 8 | 8 | 512 | 512 | GPU 8GB |
| medium | ~97M | 12 | 12 | 768 | 1024 | GPU 12GB+ ข้อมูลเยอะ |

- `n_layer` จำนวนชั้น — ลึกขึ้น คิดซับซ้อนได้มากขึ้น
- `n_head` จำนวน attention head — มองความสัมพันธ์ของคำได้หลายมุม (`n_embd` ต้องหาร `n_head` ลงตัว)
- `n_embd` ความกว้าง — ยิ่งกว้าง ยิ่งจำความรู้ได้มาก
- `block_size` ความยาวบริบท — มองย้อนหลังได้กี่ token
- `--vocab-size` ขนาดคลังคำของ tokenizer (8000-32000 เหมาะกับภาษาไทย)

**การเทรน**

- `--lr` learning rate — สูงไปจะพัง (loss พุ่ง), ต่ำไปจะช้า; pretrain ~3e-4 ถึง 6e-4, fine-tune ~1e-4
- `--batch-size` × `--grad-accum` = จำนวนตัวอย่างต่อการอัปเดตหนึ่งครั้ง (GPU เต็มให้ลด batch เพิ่ม grad-accum)
- `--max-steps` จำนวนรอบเทรน
- `--dropout` กัน overfit (ข้อมูลน้อยใช้ 0.1-0.2, ข้อมูลเยอะใช้ 0)

**การสร้างข้อความ** (ตอนคุย)

- `--temperature` ต่ำ = ตอบตรง ๆ ซ้ำ ๆ, สูง = สร้างสรรค์แต่มั่วง่าย
- `--top-k` / `--top-p` จำกัดตัวเลือกคำถัดไป
- `--repetition-penalty` ลดการพูดวนซ้ำ

## เทรน WAVE 1.1 (หลังจาก 1.0 เสร็จ)

```powershell
.\scripts\train_wave_1_1.ps1
```
```powershell
python scripts/06_chat.py --model checkpoints/chat-1.1/best.pt --tokenizer tokenizer/thai_bpe_32k.json
```

## ดูการเทรนแบบสด

เปิด Terminal อีกหน้าต่างระหว่างเทรน:

```powershell
python scripts/monitor.py
```

แสดง: รอบเทรน (%), เวลาที่เหลือ, loss, ความแม่น (ทายคำถัดไปถูกกี่ %), ความเร็ว token/วินาที, หน่วยความจำ GPU,
กราฟ loss และความแม่น, ผลตรวจกับข้อมูล validation, ตัวอย่างข้อความที่โมเดลเขียน และคำเตือนอัตโนมัติ (overfit, loss พัง, การเทรนค้าง)

## อ่านค่า loss

- `loss` ลดลงเรื่อย ๆ = กำลังเรียนรู้
- `val loss` เริ่มสูงขึ้นขณะ `loss` ยังลด = overfit (จำข้อมูล) → เพิ่มข้อมูล เพิ่ม dropout หรือหยุดเทรน
- `perplexity` ยิ่งต่ำยิ่งดี (ประมาณว่าโมเดลลังเลระหว่างกี่คำ)
- ประวัติ loss บันทึกที่ `checkpoints/*/log.jsonl`

## ทำข้อมูลแชทของตัวเอง

ไฟล์ JSONL บรรทัดละหนึ่งบทสนทนา:

```json
{"messages": [{"role": "user", "content": "สวัสดี"}, {"role": "assistant", "content": "สวัสดีครับ"}]}
```

ใส่ `{"role": "system", "content": "..."}` เป็นข้อความแรกเพื่อกำหนดบุคลิกได้ ยิ่งมีบทสนทนาหลากหลาย (หลักพันถึงหลักหมื่น) โมเดลยิ่งคุยเก่ง

## ความคาดหวังที่ตรงจริง

- โมเดล 17-34M ที่เทรนจาก Wikipedia ไทยจะพูดไทยเป็นประโยคได้ แต่ความรู้และเหตุผลยังจำกัด
- ความฉลาดขึ้นกับ **ข้อมูล** (ปริมาณ + คุณภาพ) มากกว่าขนาดโมเดล กฎคร่าว ๆ: ใช้ข้อมูลประมาณ 20 token ต่อ 1 พารามิเตอร์
- อยากเก่งขึ้น: เพิ่มข้อมูลไทยคุณภาพดี → ขยาย preset → เพิ่มข้อมูลแชท

## เทสต์

```powershell
python -m pytest -q
```

## หน้าเว็บ (แชท + ดูการเทรน)

```
python scripts/web.py
```

เปิด http://127.0.0.1:7860 อัตโนมัติ มี 2 แท็บ:
- **แชท**: เลือกโมเดลที่มุมขวาบน แล้วคุยได้เลย คำตอบขึ้นทีละคำ
- **ดูการเทรน**: ความคืบหน้า, loss, ความแม่นยำ, กราฟ และตัวอย่างคำตอบ อัปเดตทุก 3 วินาที

ทำงานในเครื่องอย่างเดียว (ฟังแค่ 127.0.0.1) ไม่ส่งข้อมูลออกนอกเครื่อง
