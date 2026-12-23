from wavelm import MODEL_NAME, ORG_NAME
from wavelm.chatdata import TOPICS, small_talk, wiki_qa


def test_small_talk_alternates_roles():
    for msgs in small_talk(500, seed=2):
        assert len(msgs) % 2 == 0
        for i, m in enumerate(msgs):
            assert m["role"] == ("user" if i % 2 == 0 else "assistant")
            assert m["content"].strip()
            assert "{" not in m["content"]  # ไม่มี template ค้าง


def test_identity_uses_model_name():
    answers = " ".join(TOPICS["who"][1]).format(name=MODEL_NAME, org=ORG_NAME)
    assert MODEL_NAME in answers and ORG_NAME in answers


def test_wiki_qa_extracts_definitions(tmp_path):
    p = tmp_path / "wiki.txt"
    p.write_text(
        "กรุงเทพมหานคร เป็นเมืองหลวงและนครที่มีประชากรมากที่สุดของประเทศไทย\n"
        "ในปี 2500 เป็นปีที่มีเหตุการณ์สำคัญมากมายเกิดขึ้นทั่วโลก\n"
        "แมว คือ สัตว์เลี้ยงลูกด้วยนมขนาดเล็กที่คนนิยมเลี้ยงไว้ในบ้าน\n"
        "แมว คือ ประโยคซ้ำที่ไม่ควรถูกเลือกเป็นครั้งที่สองอีกแล้ว\n",
        encoding="utf-8",
    )
    qa = wiki_qa(p, 100, seed=0)
    subjects = sorted(q[1]["content"].split()[0] for q in qa)
    assert subjects == ["กรุงเทพมหานคร", "แมว"]
    for q in qa:
        assert q[0]["role"] == "user" and q[1]["role"] == "assistant"
