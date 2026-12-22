from thaigpt.data import ChatLoader, format_chat
from thaigpt.tokenizer import ThaiTokenizer


def make_tok():
    tok = ThaiTokenizer()
    tok.train("สวัสดีครับ ยินดีที่ได้รู้จัก วันนี้อากาศดี " * 30, vocab_size=320)
    return tok


def test_loss_only_on_assistant():
    tok = make_tok()
    msgs = [{"role": "user", "content": "สวัสดี"}, {"role": "assistant", "content": "สวัสดีครับ"}]
    ids, labels = format_chat(tok, msgs)
    assert len(ids) == len(labels)
    trained = [i for i, l in zip(ids, labels) if l != -100]
    # คิด loss เฉพาะคำตอบ + <|end|> ปิดท้าย
    assert tok.decode(trained) == "สวัสดีครับ<|end|>"
    assert ids[0] == tok.token_id("<|system|>")


def test_generation_prompt_ends_with_assistant():
    tok = make_tok()
    ids, _ = format_chat(tok, [{"role": "user", "content": "ดี"}], add_generation_prompt=True)
    assert ids[-1] == tok.token_id("<|assistant|>")


def test_chat_loader_batch_shapes():
    tok = make_tok()
    convs = [[{"role": "user", "content": "สวัสดี"}, {"role": "assistant", "content": "ยินดีที่ได้รู้จัก"}]] * 3
    x, y = ChatLoader(tok, convs, block_size=512, batch_size=4, device="cpu").batch()
    assert x.shape == y.shape and x.shape[0] == 4
    assert (y != -100).any()
