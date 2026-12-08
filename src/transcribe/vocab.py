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


def write_parakeet_vocab(entries: Sequence[VocabEntry], path: Path) -> Path:
    terms = list(dict.fromkeys(e.canonical for e in entries if e.canonical))
    path.write_text("\n".join(terms) + ("\n" if terms else ""), encoding="utf-8")
    return path


def _script_family(text: str) -> str:
    if text and text.isascii() and any(c.isalpha() for c in text):
        return "ascii"
    if text and all("а" <= c <= "я" or c == "ё" for c in text if c.isalpha()):
        return "cyr"
    return ""


def _edit_distance_one(a: str, b: str) -> bool:
    if a == b or abs(len(a) - len(b)) > 1:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b, strict=True)) == 1
    short, long_ = (a, b) if len(a) < len(b) else (b, a)
    i = j = diffs = 0
    while i < len(short) and j < len(long_):
        if short[i] != long_[j]:
            if diffs:
                return False
            diffs += 1
            j += 1
        else:
            i += 1
            j += 1
    return True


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
    list[tuple[str, str, str]],
]:
    multi: dict[tuple[str, ...], str] = {}
    single: dict[str, str] = {}
    fuzzy: list[tuple[str, str, str]] = []
    for entry in entries:
        canon = entry.canonical
        for form in (*entry.aliases, canon):
            toks = tuple(t.lower() for t in form.split() if t)
            if len(toks) > 1:
                multi.setdefault(toks, canon)
            elif len(toks) == 1:
                single.setdefault(toks[0], canon)
        if " " not in canon and len(canon) >= 6 and (fam := _script_family(canon.lower())):
            fuzzy.append((canon, canon.lower(), fam))
    ordered_multi = sorted(multi.items(), key=lambda x: len(x[0]), reverse=True)
    return ordered_multi, single, fuzzy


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


def _fuzzy_match(core_low: str, fuzzy: Sequence[tuple[str, str, str]]) -> str | None:
    fam = _script_family(core_low)
    if len(core_low) < 5 or not fam:
        return None
    hits = [
        canon
        for canon, cand_low, cand_fam in fuzzy
        if cand_fam == fam and _edit_distance_one(core_low, cand_low)
    ]
    return hits[0] if len(hits) == 1 else None


def apply_vocab_to_words(
    words: Sequence[WordTiming], entries: Sequence[VocabEntry]
) -> tuple[WordTiming, ...]:
    if not words or not entries:
        return tuple(words)
    ordered_multi, single, fuzzy = _build_indexes(entries)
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
        low = core.lower()
        repl = single.get(low) or (_fuzzy_match(low, fuzzy) if low else None)
        out.append({**w, "text": f"{pre}{repl}{post}"} if repl else w)
        i += 1
    return tuple(out)
