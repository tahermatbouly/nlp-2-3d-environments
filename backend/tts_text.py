"""
Turns the agent's text into text a speech model reads well.

Why this exists: OmniVoice plans how long each clip should be from the
characters in the text, and the model was fine-tuned on Egyptian
transcripts written in words. Text that is full of digits, colons,
brackets, quotes and vowel marks (diacritics) is outside what it saw, so
it can mispronounce, mumble a number, or fill the planned time with
sounds that are not in the text.

What it changes (only the text sent to the speech model; the chat on
screen is untouched):

    - digits -> Egyptian Arabic words      2500000 -> مليونين وخمسمية ألف
    - vowel marks removed                   عدّلت   -> عدلت
    - ":" ";" -> "،", brackets -> commas, quotes removed

Bump CACHE_TAG whenever the rules change: it is part of the cached audio
file name, so clips made with the old rules are never replayed.
"""

import re

CACHE_TAG = "tp1"

# ============================================================
# Numbers -> Egyptian Arabic words
# ============================================================

_DIGITS = {ord(c): str(i) for i, c in enumerate("٠١٢٣٤٥٦٧٨٩")}
_DIGITS.update({ord(c): str(i) for i, c in enumerate("۰۱۲۳۴۵۶۷۸۹")})

_ONES = [
    "صفر", "واحد", "اتنين", "تلاتة", "أربعة", "خمسة", "ستة", "سبعة", "تمانية", "تسعة",
    "عشرة", "احداشر", "اتناشر", "تلاتاشر", "أربعتاشر", "خمستاشر", "ستاشر", "سبعتاشر",
    "تمنتاشر", "تسعتاشر",
]

_TENS = {
    2: "عشرين", 3: "تلاتين", 4: "أربعين", 5: "خمسين",
    6: "ستين", 7: "سبعين", 8: "تمانين", 9: "تسعين",
}

_HUNDREDS = {
    1: "مية", 2: "ميتين", 3: "تلتمية", 4: "ربعمية", 5: "خمسمية",
    6: "ستمية", 7: "سبعمية", 8: "تمنمية", 9: "تسعمية",
}

# 3 to 10 thousand: "تلات تلاف", not "تلاتة ألف"
_FEW_THOUSANDS = {
    3: "تلات تلاف", 4: "أربع تلاف", 5: "خمس تلاف", 6: "ست تلاف",
    7: "سبع تلاف", 8: "تمن تلاف", 9: "تسع تلاف", 10: "عشر تلاف",
}


def _below_100(n: int) -> str:

    if n < 20:
        return _ONES[n]

    tens, unit = divmod(n, 10)

    return _TENS[tens] if unit == 0 else f"{_ONES[unit]} و{_TENS[tens]}"


def _below_1000(n: int) -> str:

    hundreds, rest = divmod(n, 100)

    parts = []

    if hundreds:
        parts.append(_HUNDREDS[hundreds])

    if rest:
        parts.append(_below_100(rest))

    return " و".join(parts)


def spell_egyptian(n: int) -> str:
    """0 to 999,999,999 in Egyptian Arabic words."""

    if n == 0:
        return _ONES[0]

    millions, rest = divmod(n, 1_000_000)
    thousands, units = divmod(rest, 1000)

    parts = []

    if millions:
        if millions == 1:
            parts.append("مليون")
        elif millions == 2:
            parts.append("مليونين")
        else:
            parts.append(f"{_below_1000(millions)} مليون")

    if thousands:
        if thousands == 1:
            parts.append("ألف")
        elif thousands == 2:
            parts.append("ألفين")
        elif thousands <= 10:
            parts.append(_FEW_THOUSANDS[thousands])
        else:
            parts.append(f"{_below_1000(thousands)} ألف")

    if units:
        parts.append(_below_1000(units))

    return " و".join(parts)


def _digit_by_digit(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits)


_NUMBER = re.compile(r"\d+(?:[.٫]\d+)?")


def _spell_number(match: re.Match) -> str:

    token = match.group(0)

    whole, _, fraction = token.replace("٫", ".").partition(".")

    # Too long (a phone number, an id) or with leading zeros: read it digit by digit.
    if len(whole) > 9 or (len(whole) > 1 and whole.startswith("0")):
        spoken = _digit_by_digit(whole)
    else:
        spoken = spell_egyptian(int(whole))

    if fraction:
        spoken += " فاصلة " + _digit_by_digit(fraction)

    return spoken


def _spell_numbers(text: str) -> str:

    text = text.translate(_DIGITS)

    # 1,500,000 -> 1500000 (only real thousands groups)
    text = re.sub(r"(?<=\d)[,٬](?=\d{3}(?!\d))", "", text)

    text = re.sub(r"\s*%", " في المية", text)

    return _NUMBER.sub(_spell_number, text)


# ============================================================
# Symbols and vowel marks
# ============================================================

# fatha, damma, kasra, shadda, sukun, tanween, superscript alef, tatweel
_DIACRITICS = re.compile(r"[\u064B-\u065F\u0670\u0640]")


def _clean_symbols(text: str) -> str:

    text = _DIACRITICS.sub("", text)

    text = re.sub(r'[«»"“”„]', "", text)

    # "(assumed)" -> ", assumed,"
    text = re.sub(r"[(\[{]", "، ", text)
    text = re.sub(r"[)\]}]", "، ", text)

    # "label: value" is spoken as a short pause
    text = re.sub(r"[:؛;]", "،", text)

    text = text.replace("…", ".")

    # ---- tidy the punctuation this created ----
    text = re.sub(r"\s+([،,.؟?!])", r"\1", text)          # no space before punctuation
    text = re.sub(r"([،,]\s*){2,}", "، ", text)            # "،،" -> "،"
    text = re.sub(r"[،,]\s*([.؟?!])", r"\1", text)         # "،." -> "."
    text = re.sub(r"([.؟?!])\s*[،,]", r"\1", text)         # ".،" -> "."
    text = re.sub(r"^[\s،,]+", "", text)                   # nothing but spaces before the text

    return " ".join(text.split())


# ============================================================
# Public
# ============================================================

def prepare_for_tts(text: str) -> str:
    """The text to send to the speech model. Never returns an empty string for non-empty input."""

    original = (text or "").strip()

    if not original:
        return ""

    prepared = _clean_symbols(_spell_numbers(original))

    return prepared or original
