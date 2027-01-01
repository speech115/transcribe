from __future__ import annotations

import re
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import chain, count
from pathlib import Path

from . import RunError, Word, fluid, gigaam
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
from .fluid import Diarization, SpeakerCount, Speakers
from .language import detect_language
from .media import Channels, LocalFile, Source, parse_source, prepare
from .turns import assign_speakers
from .vocab import VocabEntry, apply_vocab
from .voices import Segment, Voice, VoiceStore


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
    channels: Channels = "auto"
    denoise: bool = False
    vocab: tuple[VocabEntry, ...] = ()
    voices: VoiceStore = field(default_factory=dict[str, Voice])


@dataclass(frozen=True, slots=True)
class RunResult:
    files: tuple[Path, ...]  # transcript.md comes first
    speakers: int
    duration_s: float
    language: str
    diar_error: str | None = None


@dataclass(frozen=True, slots=True)
class _Speech:
    words: tuple[Word, ...]
    asr: Asr
    seconds: float


def _stage(text: str) -> None:
    if sys.stderr.isatty():
        sys.stderr.write(f"\r\033[K{text}")
        sys.stderr.flush()


def pick_asr(engine: str, lang: str) -> Asr | None:
    lang = lang.strip().lower() or "auto"
    if engine == "gigaam" or (engine == "auto" and lang in gigaam.LANGS):
        return Asr("gigaam", lang)
    return None if engine == lang == "auto" else Asr("parakeet", lang)


def _recognize(wav: Path, opts: RunOptions) -> _Speech:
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
    return _Speech(apply_vocab(words, opts.vocab), Asr(asr.engine, lang), seconds)


def _transcript(
    words: tuple[Word, ...], asr: Asr, seconds: float, diarization: Diarization
) -> Transcript:
    if not words:
        raise RunError("ASR вернул пустой результат")
    lang = asr.lang if asr.lang != "auto" else detect_language(" ".join(w["text"] for w in words))
    return Transcript(words, asr.engine, lang, seconds, diarization)


def _or_failed(finish: Callable[[], Diarization]) -> Diarization:
    """A transcript without speakers is still useful, so a diarization failure is only noted."""
    try:
        return finish()
    except RunError as exc:
        return Diarization(error=" ".join(str(exc).split())[:500])


def _transcribe_mono(wav: Path, opts: RunOptions) -> Transcript:
    _stage("Transcribing…")
    if opts.speakers == "off":
        speech, diar = _recognize(wav, opts), Diarization(requested=False)
    else:
        with fluid.diarizing(wav, opts.speakers, opts.voices) as finish:
            speech = _recognize(wav, opts)
            _stage("Identifying speakers…")
            diar = _or_failed(finish)
    return _transcript(speech.words, speech.asr, speech.seconds, diar)


def _speech_spans(words: Sequence[Word], speaker: str) -> tuple[Segment, ...]:
    spans: list[Segment] = []
    for word in words:
        if spans and word["start"] - spans[-1].end <= 1.5:
            spans[-1] = spans[-1]._replace(end=max(spans[-1].end, word["end"]))
        else:
            spans.append(Segment(word["start"], word["end"], speaker))
    return tuple(spans)


def _diarize_channel(
    wav: Path, words: Sequence[Word], speakers: SpeakerCount, opts: RunOptions
) -> Diarization:
    if opts.speakers == "off" or not words:
        return Diarization(requested=False)
    return _or_failed(lambda: fluid.diarize(wav, speakers, opts.voices))


def _unnamed(diar: Diarization) -> dict[str, str]:
    """Labels that matched no saved voice, with their names on the second channel."""
    labels = {seg.speaker for seg in diar.segments if re.fullmatch(r"S\d+", seg.speaker)}
    return {label: f"CH{int(label[1:]) + 1}" for label in labels}


def _transcribe_call(left: Path, right: Path, opts: RunOptions) -> Transcript:
    """A call with the recording's owner on the left channel and everyone else on the right."""
    _stage("Transcribing…")
    mine, theirs = _recognize(left, opts), _recognize(right, opts)
    _stage("Identifying speakers…")
    me = _diarize_channel(left, mine.words if opts.voices else (), 1, opts)
    if _unnamed(me):
        me = Diarization()
    others = max(opts.speakers - 1, 1) if isinstance(opts.speakers, int) else "auto"
    them = _diarize_channel(right, theirs.words, others, opts)
    them = them.renamed(_unnamed(them))
    words: list[Word] = []
    segments: list[Segment] = []
    for speech, diar, channel in ((mine, me, "CH1"), (theirs, them, "CH2")):
        found = diar.segments or _speech_spans(speech.words, channel)
        names = {seg.speaker for seg in found}
        fallback = found[0].speaker if len(names) == 1 else channel
        speakers = assign_speakers(speech.words, found)
        for word, speaker in zip(speech.words, speakers, strict=True):
            word["speaker"] = speaker or fallback
        words += speech.words
        segments += found
    diarization = Diarization(
        requested=opts.speakers != "off",
        segments=tuple(sorted(segments, key=lambda seg: seg.start)),
        vectors={**me.vectors, **them.vectors},
        elapsed_s=me.elapsed_s + them.elapsed_s,
        error="; ".join(diar.error for diar in (me, them) if diar.error) or None,
    )
    main = mine if len(mine.words) >= len(theirs.words) else theirs
    ordered = tuple(sorted(words, key=lambda word: word["start"]))
    return _transcript(ordered, main.asr, mine.seconds + theirs.seconds, diarization)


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
        media = prepare(source, Path(tmp), opts.channels, denoise=opts.denoise)
        match media.tracks:
            case (left, right):
                transcript = _transcribe_call(left, right, opts)
            case (track,):
                transcript = _transcribe_mono(track, opts)
    _stage("")
    out = _resolve(dest, media.title)
    details = {
        "out_dir": str(out.path),
        **({"vocab_terms": len(opts.vocab)} if opts.vocab else {}),
        **({"denoise": True} if opts.denoise else {}),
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
