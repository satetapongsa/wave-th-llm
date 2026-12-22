from thaigpt.tokenizer import SPECIAL_TOKENS, ThaiTokenizer

TEXT = (
    "สวัสดีครับ วันนี้อากาศดีมาก เราไปเที่ยวทะเลกันเถอะ "
    "ภาษาไทยเป็นภาษาที่สวยงาม มีพยัญชนะ 44 ตัว สระ และวรรณยุกต์ "
    "Hello world! ราคา 1,250 บาท ฿99 "
) * 20


def make_tok(vocab_size=400):
    tok = ThaiTokenizer()
    tok.train(TEXT, vocab_size=vocab_size)
    return tok


def test_roundtrip_thai_and_english():
    tok = make_tok()
    for s in ["สวัสดีครับ", "ภาษาไทย ABC 123", "ไม่เคยเห็นคำนี้มาก่อนเลย 🙂", ""]:
        assert tok.decode(tok.encode(s)) == s


def test_compresses_text():
    tok = make_tok()
    s = "ภาษาไทยเป็นภาษาที่สวยงาม"
    assert len(tok.encode(s)) < len(s.encode("utf-8"))


def test_special_tokens():
    tok = make_tok()
    ids = tok.encode("<|user|>สวัสดี<|end|>")
    assert ids[0] == tok.token_id("<|user|>")
    assert ids[-1] == tok.token_id("<|end|>")
    assert tok.vocab_size == len(tok.vocab) + len(SPECIAL_TOKENS)


def test_save_load(tmp_path):
    tok = make_tok()
    p = tmp_path / "tok.json"
    tok.save(p)
    tok2 = ThaiTokenizer.load(p)
    s = "วันนี้อากาศดีมาก Hello"
    assert tok.encode(s) == tok2.encode(s)
    assert tok2.special == tok.special
