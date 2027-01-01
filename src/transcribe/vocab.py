import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import NamedTuple

from . import Word, parsing

# Алиас с «?» на конце бывает и обычным словом («кодекс?»): он заменяется, только если
# в пределах CONTEXT_WORDS слов говорят об ИИ.
CONTEXT_WORDS = 30
_AI_CONTEXT_RE = re.compile(
    r"ии|ai|llm|mcp|api|cli|(chat)?gpt|claude|openai|anthropic|gemini|grok|deepseek"
    r"|openclaw|opencode|codex|opus|sonnet|haiku|hermes"
    r"|модел(ь|и|ью|ей|ям|ями|ях)|(суб)?агент(а|у|ом|е|ы|ов|ам|ами|ах)?|пром(п)?т\w*"
    r"|нейросет\w*|нейронк\w*|(чат-?)?бот(а|у|ом|е|ы|ов|ам|ами|ах)?"
    r"|(sub)?agents?|models?|prompts?",
    re.IGNORECASE,
)

type Terms = dict[tuple[str, ...], str]  # lowercase words of a spoken form -> the right spelling


class Vocab(NamedTuple):
    plain: Terms
    near_ai: Terms


def load_vocab(path: Path) -> Vocab:
    vocab = Vocab({}, {})
    with parsing(f"словарь {path}"):
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    for line in lines:
        term, _, aliases = line.partition("=")
        if not (term := term.strip()) or term.startswith("#"):
            continue
        for form in (*aliases.split(","), term):
            terms = vocab.near_ai if form.strip().endswith("?") else vocab.plain
            if key := tuple(form.lower().rstrip("? ").split()):
                terms.setdefault(key, term)
    return vocab


def apply_vocab(words: Sequence[Word], vocab: Vocab) -> list[Word]:
    fixed = _replace(words, vocab.plain, range(len(words)))
    # Вторым проходом: контекст виден уже с исправленными терминами («клод» -> Claude).
    near: set[int] = set()
    for i, word in enumerate(fixed):
        if any(_AI_CONTEXT_RE.fullmatch(_split(part)[1]) for part in word["text"].split()):
            near.update(range(i - CONTEXT_WORDS, i + CONTEXT_WORDS + 1))
    return _replace(fixed, vocab.near_ai, near)


def _split(text: str) -> tuple[str, str, str]:
    """Punctuation before, the word itself, punctuation after."""
    core = re.sub(r"^\W+|\W+$", "", text)
    before, _, after = text.partition(core) if core else (text, "", "")
    return before, core, after


def _replace(
    words: Sequence[Word], terms: Mapping[tuple[str, ...], str], allowed: range | set[int]
) -> list[Word]:
    lengths = sorted({len(key) for key in terms}, reverse=True)
    parts = [_split(word["text"]) for word in words]
    cores = [core.lower() for _, core, _ in parts]
    out: list[Word] = []
    i = 0
    while i < len(words):
        size = next((n for n in lengths if i in allowed and tuple(cores[i : i + n]) in terms), 0)
        if size:
            end = i + size - 1
            text = parts[i][0] + terms[tuple(cores[i : i + size])] + parts[end][2]
            out.append({"start": words[i]["start"], "end": words[end]["end"], "text": text})
        else:
            out.append(words[i])
        i += size or 1
    return out
