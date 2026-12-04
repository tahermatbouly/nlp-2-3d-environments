"""
Rules that turn the agent's text into text the speech model reads well.
Run from the repo root:  python -m pytest backend/tests/test_tts_text.py
"""

import pytest

from backend.tts_text import prepare_for_tts, spell_egyptian


@pytest.mark.parametrize(
    "number, words",
    [
        (0, "صفر"), (1, "واحد"), (2, "اتنين"), (5, "خمسة"), (10, "عشرة"),
        (11, "احداشر"), (15, "خمستاشر"), (20, "عشرين"), (21, "واحد وعشرين"),
        (99, "تسعة وتسعين"), (100, "مية"), (105, "مية وخمسة"), (120, "مية وعشرين"),
        (200, "ميتين"), (300, "تلتمية"), (999, "تسعمية وتسعة وتسعين"),
        (1000, "ألف"), (1001, "ألف وواحد"), (2000, "ألفين"), (3000, "تلات تلاف"),
        (10000, "عشر تلاف"), (11000, "احداشر ألف"), (100000, "مية ألف"),
        (250000, "ميتين وخمسين ألف"), (1000000, "مليون"), (2000000, "مليونين"),
        (2500000, "مليونين وخمسمية ألف"), (3000000, "تلاتة مليون"),
        (12000000, "اتناشر مليون"), (1250300, "مليون وميتين وخمسين ألف وتلتمية"),
    ],
)
def test_numbers_are_spelled_in_egyptian_arabic(number, words):
    assert spell_egyptian(number) == words


def test_the_agents_real_summary_lines():
    assert prepare_for_tts("الميزانية: 2500000 جنيه.") == "الميزانية، مليونين وخمسمية ألف جنيه."
    assert prepare_for_tts("المساحة: 120 متر مربع.") == "المساحة، مية وعشرين متر مربع."
    assert prepare_for_tts("البلكونات: 1.") == "البلكونات، واحد."


def test_digits_in_any_script_and_thousands_separators():
    assert prepare_for_tts("كام حمام؟ مثلاً ١ أو ٢.") == "كام حمام؟ مثلا واحد أو اتنين."
    assert prepare_for_tts("1,500,000 جنيه") == "مليون وخمسمية ألف جنيه"
    assert prepare_for_tts("۴ أوض") == "أربعة أوض"


def test_decimals_percent_and_unreadable_long_numbers():
    assert prepare_for_tts("12.5 متر") == "اتناشر فاصلة خمسة متر"
    assert prepare_for_tts("15%") == "خمستاشر في المية"
    assert prepare_for_tts("007") == "صفر صفر سبعة"
    assert prepare_for_tts("1234567890") == "واحد اتنين تلاتة أربعة خمسة ستة سبعة تمانية تسعة صفر"


def test_vowel_marks_quotes_brackets_and_colons():
    assert prepare_for_tts("تمام، عدّلت:") == "تمام، عدلت،"
    assert prepare_for_tts("تقريباً") == "تقريبا"
    assert prepare_for_tts('حد زي "أقل من ١٠٠"، أو') == "حد زي أقل من مية، أو"
    assert prepare_for_tts("أمريكاني مفتوح (افتراضي). ريسبشن") == "أمريكاني مفتوح، افتراضي. ريسبشن"


def test_short_phrases_and_plain_sentences_are_left_alone():
    for text in ("حاضر.", "وكمان،", "خد وقتك.", "عايز كام حمام؟", "Hello there."):
        assert prepare_for_tts(text) == text


def test_the_result_is_stable_and_never_empty():
    text = "تمام، عدّلت: الميزانية: 2500000 جنيه (افتراضي)."

    once = prepare_for_tts(text)

    assert prepare_for_tts(once) == once
    assert prepare_for_tts("()") == "()"
    assert prepare_for_tts("   ") == ""
    assert prepare_for_tts(None) == ""
