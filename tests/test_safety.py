from wavelm.safety import SafeStream, censor, contains_banned, profanity_chats


def test_censor_masks_profanity_but_keeps_normal_words():
    assert censor("มึงทำอะไร") == "***ทำอะไร"
    assert censor("ไปกู้เงินที่ธนาคาร ใช้กูเกิลค้น") == "ไปกู้เงินที่ธนาคาร ใช้กูเกิลค้น"
    assert censor("ห่านตัวใหญ่ ระยะห่าง หีบเพลง ฆาตกรเหี้ยมโหด") == "ห่านตัวใหญ่ ระยะห่าง หีบเพลง ฆาตกรเหี้ยมโหด"


def test_contains_banned():
    assert contains_banned("แม่งเอ๊ย")
    assert not contains_banned("สวัสดีครับ")


def test_safe_stream_never_leaks_partial_profanity():
    s = SafeStream()
    shown = ""
    text = ""
    for ch in "ไม่เอาน่า มึง ไปเลย":
        text += ch
        shown += s.push(text)
    shown += s.finish()
    assert "มึง" not in shown and shown == "ไม่เอาน่า *** ไปเลย"


def test_profanity_chats_answers_are_clean():
    for conv in profanity_chats(300, seed=2):
        for m in conv:
            if m["role"] == "assistant":
                assert not contains_banned(m["content"])
