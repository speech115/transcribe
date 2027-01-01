from __future__ import annotations

import re
from typing import Literal

DetectedLang = Literal["ru", "en", "mixed", "auto"]

_EN_STOPWORDS = frozenset(
    (
        "the be to of and a in that have i it for not on with he as you do at this but his by "
        "from they we say her she or an will my one all would there their what so up out if "
        "about who get which go me is are was were can your has had no yes"
    ).split()
)


def detect_language(text: str) -> DetectedLang:
    cyrillic, latin = len(re.findall(r"[А-Яа-яЁё]", text)), len(re.findall(r"[A-Za-z]", text))
    if cyrillic + latin < 20:
        return "auto"
    share = cyrillic / (cyrillic + latin)
    if share >= 0.2:
        return "mixed" if share <= 0.8 else "ru"
    return "en" if share < 0.05 and _is_english(text, latin) else "auto"


def _is_english(text: str, latin: int) -> bool:
    words = re.findall(r"[a-z]+", text.lower())
    accented = len(re.findall(r"[À-ÖØ-öø-ÿĀ-ž]", text))
    common = sum(word in _EN_STOPWORDS for word in words)
    return len(words) >= 8 and accented < 0.02 * latin and common >= 0.2 * len(words)
