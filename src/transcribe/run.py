from __future__ import annotations

import re
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from itertools import chain, count
from pathlib import Path

from . import RunError, fluid, gigaam
from .artifacts import (
    ARTIFACT_NAMES,
    Engine,
    OutDir,
    SubtitleFormat,
    Transcript,
    check_output,
    publish,
    render,
)
from .fluid import Diarization, Speakers
from .language import detect_language
from .media import LocalFile, Source, parse_source, prepare
from .vocab import VocabEntry, apply_vocab
from .voices import Voice, VoiceStore


@dataclass(frozen=True, slots=True)
class Asr:
    engine: Engine
    lang: str = "auto"


@dataclass(frozen=True, slots=True)
class OutRoot:
    """A new folder named after the source is created inside."""

    path: Path


type Destination = OutDir | OutRoot


@dataclass(frozen=True, slots=True)
class RunOptions:
    speakers: Speakers = "auto"
    asr: Asr | None = None  # None: listen to the recording and decide
    formats: tuple[SubtitleFormat, ...] = ()
    vocab: tuple[VocabEntry, ...] = ()
    voices: VoiceStore = field(default_factory=dict[str, Voice])


@dataclass(frozen=True, slots=True)
class RunResult:
    files: tuple[Path, ...]  # transcript.md comes first
    speakers: int
    duration_s: float
    language: str
    diar_error: str | None = None


def _stage(text: str) -> None:
    if sys.stderr.isatty():
        sys.stderr.write(f"\r\033[K{text}")
        sys.stderr.flush()


def pick_asr(engine: str, lang: str) -> Asr | None:
    lang = lang.strip().lower() or "auto"
    if engine == "gigaam" or (engine == "auto" and lang in gigaam.LANGS):
        return Asr("gigaam", lang)
    return None if engine == lang == "auto" else Asr("parakeet", lang)


def _recognize(wav: Path, opts: RunOptions) -> Transcript:
    started = time.perf_counter()
    asr = opts.asr
    if asr is None:
        heard = gigaam.probe_language(wav)
        asr = Asr("gigaam", "ru" if heard == "mixed" else heard)
    if asr.engine == "gigaam":
        words, lang = gigaam.transcribe(wav, asr.lang), asr.lang
    else:
        words, heard = fluid.transcribe(wav, asr.lang)
        lang = heard if asr.lang == "auto" else asr.lang
    seconds = time.perf_counter() - started
    if not words:
        raise RunError("ASR вернул пустой результат")
    words = apply_vocab(words, opts.vocab)
    if lang == "auto":
        lang = detect_language(" ".join(w["text"] for w in words))
    return Transcript(words, asr.engine, lang, seconds, Diarization(requested=False))


def _transcribe(wav: Path, opts: RunOptions) -> Transcript:
    _stage("Transcribing…")
    if opts.speakers == "off":
        return _recognize(wav, opts)
    with fluid.diarizing(wav, opts.speakers, opts.voices) as finish:
        transcript = _recognize(wav, opts)
        _stage("Identifying speakers…")
        try:
            diar = finish()
        except RunError as exc:  # a transcript without speakers is still useful
            diar = Diarization(error=" ".join(str(exc).split())[:500])
    return replace(transcript, diarization=diar)


def _check_destination(source: Source, dest: Destination) -> None:
    if isinstance(dest, OutDir):
        check_output(dest)
        if isinstance(source, LocalFile) and source.path in [dest.path / n for n in ARTIFACT_NAMES]:
            raise RunError("output would overwrite the source file")


def _resolve(dest: Destination, title: str) -> OutDir:
    if isinstance(dest, OutDir):
        return dest
    name = re.sub(r"\s+", " ", re.sub(r"[\x00-\x1f/:]+", " - ", title)).strip(" .-_")[:180]
    first = dest.path / (name or "transcript")
    numbered = (first.with_name(f"{first.name} ({i})") for i in count(2))
    return OutDir(next(path for path in chain([first], numbered) if not path.exists()))


def run(raw: str, dest: Destination, opts: RunOptions) -> RunResult:
    source = parse_source(raw)
    _check_destination(source, dest)
    with tempfile.TemporaryDirectory(prefix="transcribe_") as tmp:
        _stage("Preparing audio…")
        media = prepare(source, Path(tmp))
        transcript = _transcribe(media.audio, opts)
    _stage("")
    out = _resolve(dest, media.title)
    details = {
        "out_dir": str(out.path),
        **({"vocab_terms": len(opts.vocab)} if opts.vocab else {}),
    }
    files = render(source, media, transcript, opts.formats, details)
    publish(out, files)
    return RunResult(
        files=tuple(out.path / name for name in files),
        speakers=transcript.speakers,
        duration_s=media.duration,
        language=transcript.language,
        diar_error=transcript.diarization.error,
    )
