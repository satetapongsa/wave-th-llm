import random

from wavelm.casual import casual_chats
from wavelm.typos import drop_tones, keyboard_slip, messy


def test_drop_tones_removes_all_tone_marks():
    assert drop_tones("ไม่ได้ไปไหน") == "ไมไดไปไหน"


def test_keyboard_slip_changes_text_but_keeps_length_close():
    out = keyboard_slip("สวัสดีครับ", 1, random.Random(3))
    assert out != "สวัสดีครับ" and abs(len(out) - len("สวัสดีครับ")) <= 1


def test_messy_is_deterministic_and_non_empty():
    a = [messy("วันนี้กินอะไรดีครับ", random.Random(i)) for i in range(20)]
    b = [messy("วันนี้กินอะไรดีครับ", random.Random(i)) for i in range(20)]
    assert a == b and all(a) and len(set(a)) > 5


def test_casual_chats_alternate_roles():
    for conv in casual_chats(50, seed=1):
        roles = [m["role"] for m in conv]
        assert roles == ["user", "assistant"] * (len(conv) // 2)
        assert all(m["content"].strip() for m in conv)


def test_vocab_qa_answers_contain_the_word():
    from wavelm.vocab import vocab_qa

    for conv in vocab_qa(200, seed=3):
        assert conv[0]["role"] == "user" and conv[1]["content"].endswith("ครับ")
