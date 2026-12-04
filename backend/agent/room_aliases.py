"""
The words people use for rooms -> the room ids the agent works with.

"الباب الرئيسي يفتح على الريسبشن" must end up as entrance_room = "living",
whatever word the model copies from the user. This is plain data plus one
function, so it is safe to use anywhere and easy to extend: add a word to
a list below.
"""

import re

# normalised word (see _normalise) -> room id
_ALIASES = {
    "living": [
        "living", "living room", "livingroom", "lounge", "reception", "salon",
        "sitting room", "ريسبشن", "ريسيبشن", "استقبال", "صاله", "معيشه",
        "ليفينج", "ليفنج", "صالون",
    ],
    "kitchen": ["kitchen", "مطبخ"],
    "dining": ["dining", "dining room", "سفره"],
}

# words that only say "room" and carry no meaning of their own
_FILLER = {"room", "the", "اوضه", "غرفه", "حجره"}

_WORD_TO_ID = {word: rid for rid, words in _ALIASES.items() for word in words}


def _normalise(text: str) -> str:

    text = text.strip().lower()

    text = re.sub(r"[\u064B-\u065F\u0670\u0640]", "", text)          # vowel marks, tatweel
    text = text.translate(str.maketrans("أإآٱ", "اااا"))
    text = text.replace("ة", "ه").replace("ى", "ي")
    text = re.sub(r"[^\w\s]", " ", text)

    words = []

    for word in text.split():

        if word in _FILLER:
            continue

        # "الريسبشن" -> "ريسبشن"
        if word.startswith("ال") and len(word) > 4:
            word = word[2:]

        words.append(word)

    return " ".join(words)


def normalize_room_word(text) -> str | None:
    """A room id for what the user (or the model) wrote, or None if unsure."""

    if not text:
        return None

    return _WORD_TO_ID.get(_normalise(str(text)))
