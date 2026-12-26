from __future__ import annotations

import os
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from . import RunError, WordTiming

_TOKEN_RE = re.compile(r"^([^\w]*)(.*?)([^\w]*)$", re.DOTALL)


@dataclass(frozen=True, slots=True)
class VocabEntry:
    canonical: str
    aliases: tuple[str, ...] = ()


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
            aliases = tuple(a.strip() for a in right.split(",") if a.strip())
        else:
            canon, aliases = line, ()
        if canon:
            entries.append(VocabEntry(canon, aliases))
    return tuple(entries)


def _split_token(text: str) -> tuple[str, str, str]:
    m = _TOKEN_RE.match(text)
    if not m:
        return "", text, ""
    return m.group(1), m.group(2), m.group(3)


def _build_indexes(
    entries: Sequence[VocabEntry],
) -> tuple[
    list[tuple[tuple[str, ...], str]],
    dict[str, str],
]:
    multi: dict[tuple[str, ...], str] = {}
    single: dict[str, str] = {}
    for entry in entries:
        canon = entry.canonical
        for form in (*entry.aliases, canon):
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
    ordered_multi, single = _build_indexes(entries)
    parsed = [(w, *_split_token(w["text"])) for w in words]
    out: list[WordTiming] = []
    i = 0
    while i < len(parsed):
        w, pre, core, post = parsed[i]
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
