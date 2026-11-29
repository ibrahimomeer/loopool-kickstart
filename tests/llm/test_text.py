from __future__ import annotations

import pytest

from loopool.llm.text import tidy


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, None),
        ("", None),
        ("   \n ", None),
        ('"Nice pot!"', "Nice pot!"),
        ("**Nice** pot, `Lee`.\n\nNext up: Sam.", "Nice pot, Lee. Next up: Sam."),
        ("# Heading\n> quoted", "Heading quoted"),
        ("***", None),
    ],
)
def test_plain_text_one_paragraph(raw, expected):
    assert tidy(raw, 200) == expected


def test_long_text_is_cut_at_a_sentence_end_when_there_is_one_in_the_second_half():
    t = "Lee potted the 3 and now has a clear shot at the 5. Sam sits."
    assert tidy(t, 55) == "Lee potted the 3 and now has a clear shot at the 5."


def test_a_sentence_end_in_the_first_half_is_not_worth_cutting_at():
    t = "Lee potted the 3. Sam is next to shoot and has ball in hand after the scratch."
    assert tidy(t, 40) == "Lee potted the 3. Sam is next to shoot…"


def test_long_text_without_a_sentence_end_is_cut_at_a_word_and_marked():
    out = tidy("word " * 100, 50)
    assert out is not None and len(out) <= 51 and out.endswith("…") and "  " not in out


def test_the_limit_is_never_exceeded():
    for limit in (10, 33, 120):
        out = tidy("Sentence one is here. " * 30, limit)
        assert out is not None and len(out) <= limit + 1
