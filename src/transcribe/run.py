"""One recording from the source to the files of its transcript."""

import json
import re
import sys
import tempfile
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from itertools import chain, count
from pathlib import Path
from typing import NamedTuple

from . import RunError, Word, fluid, gigaam
from .fluid import Diarization
from .media import prepare
from .turns import Turn, build_turns
from .vocab import Vocab, apply_vocab
from .voices import Voice

ENGINE = "gigaam-mlx-multilingual_v2"
ARTIFACT_NAMES = ("transcript.md", "transcript.json", "manifest.json", "transcript.srt")


class Options(NamedTuple):
    speakers: str  # auto, off or a number
    lang: str
    srt: bool
    vocab: Vocab
    voices: Mapping[str, Voice]


class Transcript(NamedTuple):
    words: list[Word]
    language: str
    diar: Diarization = Diarization((), {})
    error: str | None = None  # why there are no speakers


def run(source: str, out: Path | None, root: Path, opts: Options) -> tuple[list[Path], str]:
    """Written files, transcript.md first, and a summary line."""
    if out:
        _claim(out)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            _stage("Готовлю звук…")
            media = prepare(source, Path(tmp))
            found = _transcribe(media.audio, opts)
    finally:
        _stage("")
    out = out or _new_folder(root, media.title)
    _claim(out)  # another run may have written there meanwhile
    speakers = max(len({seg.speaker for seg in found.diar.segments}), 1)
    length = _clock(media.duration)
    info = {
        "source": source if "://" in source else media.path.name,
        "source_path": None if "://" in source else str(media.path),
        "duration": media.duration,
        "speakers": speakers,
        "language": found.language,
        "engine": f"{ENGINE} + fluidaudio-offline" if speakers > 1 else ENGINE,
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    turns = build_turns(found.words, found.diar.segments)
    vectors = {name: [round(v, 5) for v in vec] for name, vec in sorted(found.diar.vectors.items())}
    files = {
        "transcript.md": _markdown({**info, "duration": length}, turns),
        "transcript.json": _to_json({**info, "turns": turns, "words": found.words}),
        "manifest.json": _to_json(
            {**info, "diarization_error": found.error, "speaker_embeddings": vectors}
        ),
    }
    if opts.srt:
        cues = build_turns(found.words, found.diar.segments, max_chars=80, max_duration=6.0)
        files["transcript.srt"] = _srt(cues, several=speakers > 1)
    for name, text in files.items():
        (out / name).write_text(text, encoding="utf-8")
    warning = f"\n  ⚠ diarization failed: {found.error}" if found.error else ""
    summary = f"✓ {speakers} спикер(ов) · {length} · {found.language}{warning}"
    return [out / name for name in files], summary


def _stage(text: str) -> None:
    """Show the current step on one terminal line, replacing the previous one."""
    if sys.stderr.isatty():
        sys.stderr.write(f"\r\033[K{text}")
        sys.stderr.flush()


def _claim(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ARTIFACT_NAMES):
        raise RunError(f"в {out} уже есть расшифровка")


def _new_folder(root: Path, title: str) -> Path:
    name = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f/:]+", " - ", title)).strip(" .-_")[:180]
    first = root / (name or "transcript")
    numbered = (first.with_name(f"{first.name} ({i})") for i in count(2))
    return next(path for path in chain([first], numbered) if not path.exists())


def _transcribe(wav: Path, opts: Options) -> Transcript:
    with ThreadPoolExecutor(1) as pool:
        wants_speakers = opts.speakers != "off"
        job = (
            pool.submit(fluid.diarize, wav, opts.speakers, opts.voices) if wants_speakers else None
        )
        _stage("Распознаю речь…")
        try:
            words, lang = gigaam.transcribe(wav, opts.lang)
        except Exception as exc:
            raise RunError(f"gigaam-mlx: {exc}") from exc
        if not words:
            raise RunError("ASR вернул пустой результат")
        found = Transcript(apply_vocab(words, opts.vocab), lang)
        _stage("Определяю, кто говорит…" if job else "")
        try:
            return found._replace(diar=job.result()) if job else found
        except RunError as exc:  # a transcript without speakers is still useful
            return found._replace(error=" ".join(str(exc).split())[:500])


def _to_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def _clock(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{sec:02}" if hours else f"{minutes:02}:{sec:02}"


def _markdown(info: Mapping[str, object], turns: Sequence[Turn]) -> str:
    source = json.dumps(info["source"], ensure_ascii=False)
    keys = ("duration", "speakers", "language", "engine", "generated")
    header = ["---", f"source: {source}", *(f"{key}: {info[key]}" for key in keys), "---"]
    paragraphs = ["\n".join(header)]
    for turn in turns:
        who = f" · {turn['speaker']}" if info["speakers"] != 1 and turn["speaker"] else ""
        over = f" (+{', '.join(turn['overlap'])})" if who and "overlap" in turn else ""
        paragraphs.append(f"**[{_clock(turn['start'])}{who}{over}]** {turn['text']}")
    return "\n\n".join(paragraphs) + "\n"


def _srt(cues: Sequence[Turn], *, several: bool) -> str:
    def stamp(seconds: float) -> str:
        total, ms = divmod(round(seconds * 1000), 1000)
        return f"{total // 3600:02}:{total // 60 % 60:02}:{total % 60:02},{ms:03}"

    blocks: list[str] = []
    for number, cue in enumerate(cues, 1):
        who = f"{cue['speaker'] or 'UNKNOWN'}: " if several else ""
        span = f"{stamp(cue['start'])} --> {stamp(cue['end'])}"
        blocks.append(f"{number}\n{span}\n{who}{cue['text']}\n")
    return "\n".join(blocks)
