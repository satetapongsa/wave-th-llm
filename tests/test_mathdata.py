import re

from wavelm.mathdata import generate

CALC = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "×": lambda a, b: a * b, "÷": lambda a, b: a / b}


def test_every_answer_is_correct():
    for msgs in generate(2000, seed=1):
        assert msgs[0]["role"] == "user" and msgs[1]["role"] == "assistant"
        m = re.match(r"(\d+) ([+\-×÷]) (\d+) = (\d+)", msgs[1]["content"])
        assert m, msgs[1]["content"]
        a, op, b, ans = int(m[1]), m[2], int(m[3]), int(m[4])
        assert CALC[op](a, b) == ans
        assert ans >= 0


def test_deterministic_with_seed():
    assert generate(50, seed=7) == generate(50, seed=7)
