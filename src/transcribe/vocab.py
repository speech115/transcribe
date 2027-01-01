from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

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


@dataclass(frozen=True, slots=True)
class VocabEntry:
    canonical: str
    aliases: tuple[str, ...] = ()
    context_aliases: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class _Token:
    word: Word
    before: str
    core: str
    after: str


def load_vocab(path: Path) -> tuple[VocabEntry, ...]:
    with parsing(f"словарь {path}"):
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
    return tuple(_parse_entry(line) for line in lines if line and line[0] not in "#=")


def _parse_entry(line: str) -> VocabEntry:
    canonical, _, right = line.partition("=")
    forms = [form for raw in right.split(",") if (form := raw.strip()).rstrip("? ")]
    return VocabEntry(
        canonical.strip(),
        tuple(f for f in forms if not f.endswith("?")),
        tuple(f.rstrip("? ") for f in forms if f.endswith("?")),
    )


def apply_vocab(words: Sequence[Word], entries: Sequence[VocabEntry]) -> tuple[Word, ...]:
    plain = [(form, e.canonical) for e in entries for form in (*e.aliases, e.canonical)]
    tokens = _tokenize(words)
    fixed = _replace(tokens, plain, [True] * len(tokens))
    # Вторым проходом: контекст виден уже с исправленными терминами («клод» -> Claude).
    tokens = _tokenize(fixed)
    ambiguous = [(form, e.canonical) for e in entries for form in e.context_aliases]
    return _replace(tokens, ambiguous, _near_ai(tokens))


def _tokenize(words: Sequence[Word]) -> list[_Token]:
    tokens: list[_Token] = []
    for word in words:
        text = word["text"]
        core = re.sub(r"^\W+|\W+$", "", text)
        before, _, after = text.partition(core) if core else (text, "", "")
        tokens.append(_Token(word, before, core, after))
    return tokens


def _near_ai(tokens: Sequence[_Token]) -> list[bool]:
    near = [False] * len(tokens)
    for i, token in enumerate(tokens):
        if any(_AI_CONTEXT_RE.fullmatch(part) for part in token.core.split()):
            window = range(max(0, i - CONTEXT_WORDS), min(len(tokens), i + CONTEXT_WORDS + 1))
            near[window.start : window.stop] = [True] * len(window)
    return near


def _replace(
    tokens: Sequence[_Token], forms: Iterable[tuple[str, str]], allowed: Sequence[bool]
) -> tuple[Word, ...]:
    terms: dict[tuple[str, ...], str] = {}
    for form, canonical in forms:
        terms.setdefault(tuple(form.lower().split()), canonical)
    lengths = sorted({len(key) for key in terms}, reverse=True)
    cores = [token.core.lower() for token in tokens]
    out: list[Word] = []
    i = 0
    while i < len(tokens):
        keys = (tuple(cores[i : i + n]) for n in lengths if allowed[i])
        if key := next((key for key in keys if key in terms), None):
            first, last = tokens[i], tokens[i + len(key) - 1]
            text = f"{first.before}{terms[key]}{last.after}"
            out.append({"start": first.word["start"], "end": last.word["end"], "text": text})
            i += len(key)
        else:
            out.append(tokens[i].word)
            i += 1
    return tuple(out)
