from __future__ import annotations

import os
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

from . import RunError, WordTiming

_TOKEN_RE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.DOTALL)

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


def default_vocab_path() -> Path | None:
    if env := os.environ.get("TRANSCRIBE_VOCAB", "").strip():
        cand = Path(env).expanduser()
    else:
        cand = Path.home() / ".config/transcribe/vocab.txt"
    return cand if cand.is_file() else None


def load_vocab(path: Path) -> tuple[VocabEntry, ...]:
    if not path.is_file():
        raise RunError(f"файл словаря не найден: {path}")
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError) as exc:
        raise RunError(f"не удалось прочитать словарь {path}: {exc}") from exc
    entries: list[VocabEntry] = []
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" in line:
            left, right = line.split("=", 1)
            canon = left.strip()
            forms = [a.strip() for a in right.split(",")]
            aliases = tuple(a for a in forms if a and not a.endswith("?"))
            context_aliases = tuple(a for f in forms if f.endswith("?") and (a := f.rstrip("? ")))
        else:
            canon, aliases, context_aliases = line, (), ()
        if canon:
            entries.append(VocabEntry(canon, aliases, context_aliases))
    return tuple(entries)


def _split_token(text: str) -> tuple[str, str, str]:
    m = _TOKEN_RE.match(text)
    if not m:
        return "", text, ""
    return m.group(1), m.group(2), m.group(3)


def _build_indexes(
    forms: Iterable[tuple[str, str]],
) -> tuple[
    list[tuple[tuple[str, ...], str]],
    dict[str, str],
]:
    multi: dict[tuple[str, ...], str] = {}
    single: dict[str, str] = {}
    for form, canon in forms:
        toks = tuple(t.lower() for t in form.split() if t)
        if len(toks) > 1:
            multi.setdefault(toks, canon)
        elif len(toks) == 1:
            single.setdefault(toks[0], canon)
    ordered_multi = sorted(multi.items(), key=lambda x: len(x[0]), reverse=True)
    return ordered_multi, single


def _match_multi(
    parsed: Sequence[tuple[WordTiming, str, str, str]],
    idx: int,
    ordered_multi: Sequence[tuple[tuple[str, ...], str]],
) -> tuple[int, str] | None:
    for phrase, canon in ordered_multi:
        n = len(phrase)
        if idx + n <= len(parsed) and all(
            parsed[idx + k][2].lower() == phrase[k] for k in range(n)
        ):
            return n, canon
    return None


def apply_vocab_to_words(
    words: Sequence[WordTiming], entries: Sequence[VocabEntry]
) -> tuple[WordTiming, ...]:
    if not words or not entries:
        return tuple(words)
    out = _replace(
        words, [(form, e.canonical) for e in entries for form in (*e.aliases, e.canonical)]
    )
    # Вторым проходом: контекст виден уже с исправленными терминами («клод» -> Claude).
    context_forms = [(form, e.canonical) for e in entries for form in e.context_aliases]
    return _replace(out, context_forms, near_ai_only=True) if context_forms else out


def _near_ai(parsed: Sequence[tuple[WordTiming, str, str, str]]) -> list[bool]:
    near = [False] * len(parsed)
    for i, (_, _, core, _) in enumerate(parsed):
        if any(_AI_CONTEXT_RE.fullmatch(part) for part in core.split()):
            lo, hi = max(0, i - CONTEXT_WORDS), min(len(parsed), i + CONTEXT_WORDS + 1)
            near[lo:hi] = [True] * (hi - lo)
    return near


def _replace(
    words: Sequence[WordTiming], forms: Iterable[tuple[str, str]], *, near_ai_only: bool = False
) -> tuple[WordTiming, ...]:
    ordered_multi, single = _build_indexes(forms)
    parsed = [(w, *_split_token(w["text"])) for w in words]
    allowed = _near_ai(parsed) if near_ai_only else [True] * len(parsed)
    out: list[WordTiming] = []
    i = 0
    while i < len(parsed):
        w, pre, core, post = parsed[i]
        if not allowed[i]:
            out.append(w)
            i += 1
            continue
        if m := _match_multi(parsed, i, ordered_multi):
            n, canon = m
            last_w, _, _, last_post = parsed[i + n - 1]
            out.append(
                {"start": w["start"], "end": last_w["end"], "text": f"{pre}{canon}{last_post}"}
            )
            i += n
            continue
        repl = single.get(core.lower())
        out.append({**w, "text": f"{pre}{repl}{post}"} if repl else w)
        i += 1
    return tuple(out)
