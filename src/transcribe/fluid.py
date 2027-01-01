"""FluidAudio: who speaks when (diarization) and Parakeet speech recognition."""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
import time
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from . import RunError, Word, parsing
from .media import spawn
from .voices import Segment, Vector, VoiceStore, match_speakers, merge_same_voice, speaker_vectors

_IN_REPO = Path(__file__).resolve().parents[2] / "vendor/fluidaudiocli"
_INSTALLED = Path(sys.prefix) / "share/transcribe/vendor/fluidaudiocli"
BINARY = _IN_REPO if _IN_REPO.exists() else _INSTALLED


@dataclass(frozen=True, slots=True)
class SpeakerRange:
    low: int
    high: int | None = None


type SpeakerCount = Literal["auto"] | int | SpeakerRange
type Speakers = Literal["off"] | SpeakerCount


@dataclass(frozen=True, slots=True)
class Diarization:
    requested: bool = True
    segments: tuple[Segment, ...] = ()
    vectors: Mapping[str, Vector] = field(default_factory=dict[str, Vector])
    elapsed_s: float = 0.0
    error: str | None = None

    @property
    def status(self) -> Literal["skipped", "success", "failed"]:
        if self.error is not None:
            return "failed"
        return "success" if self.requested or self.segments else "skipped"

    def renamed(self, names: Mapping[str, str]) -> Diarization:
        return replace(
            self,
            segments=tuple(
                seg._replace(speaker=names.get(seg.speaker, seg.speaker)) for seg in self.segments
            ),
            vectors={names.get(label, label): vec for label, vec in self.vectors.items()},
        )


def parse_speakers(value: str) -> Speakers:
    if value in ("off", "auto"):
        return value
    match = re.fullmatch(r"([1-9]\d{0,8})(?:(\+)|-([1-9]\d{0,8}))?", value, re.ASCII)
    low = int(match[1]) if match else 0
    high = int(match[3]) if match and match[3] else low
    if not match or high < low:
        raise RunError("--speakers: укажите auto, off, число N или диапазон (2-4, 2+)")
    if match[2]:
        return SpeakerRange(low)
    return low if low == high else SpeakerRange(low, high)


def _count_flags(speakers: SpeakerCount) -> list[str]:
    match speakers:
        case "auto":
            return []
        case int():
            return ["--num-speakers", str(speakers)]
        case SpeakerRange(low, high):
            upper = [] if high is None else ["--max-speakers", str(high)]
            return ["--min-speakers", str(low), *upper]


@contextmanager
def _engine(*args: str | Path) -> Generator[Callable[[], tuple[Any, float]]]:
    """Start the engine; the yielded function waits for its JSON reply and run time."""
    with tempfile.TemporaryDirectory(prefix="engine_") as tmp:
        reply, started = Path(tmp) / "reply.json", time.time()
        with spawn([BINARY, *args, reply]) as finish:

            def result() -> tuple[Any, float]:
                finish()
                with parsing("ответ движка"):
                    elapsed = reply.stat().st_mtime - started
                    return json.loads(reply.read_text(encoding="utf-8")), elapsed

            yield result


@contextmanager
def diarizing(
    wav: Path, speakers: SpeakerCount, voices: VoiceStore
) -> Generator[Callable[[], Diarization]]:
    """Diarize in the background; the yielded function waits for the outcome.

    GigaAM runs on the Metal GPU, so the diarizer stays on the Neural Engine.
    """
    flags = ["--mode", "offline", "--compute-units", "ane", *_count_flags(speakers)]
    with _engine("process", wav, *flags, "--output") as result:

        def finish() -> Diarization:
            reply, elapsed = result()
            diar = _parse_diarization(reply, merge=speakers == "auto")
            return replace(diar.renamed(match_speakers(diar.vectors, voices)), elapsed_s=elapsed)

        yield finish


def diarize(wav: Path, speakers: SpeakerCount, voices: VoiceStore) -> Diarization:
    with diarizing(wav, speakers, voices) as finish:
        return finish()


def _parse_segment(raw: Any) -> Segment:
    embedding = tuple(float(v) for v in raw.get("embedding") or ())
    start, end = _parse_span(raw["startTimeSeconds"], raw["endTimeSeconds"])
    return Segment(
        start, end, str(raw["speakerId"]), float(raw.get("qualityScore", 1.0)), embedding
    )


def _parse_span(start: Any, end: Any) -> tuple[float, float]:
    span = float(start), float(end)
    if not 0 <= span[0] <= span[1] < math.inf:
        raise ValueError(f"некорректный таймкод {span}")
    return span


def _parse_diarization(reply: Any, *, merge: bool) -> Diarization:
    with parsing("некорректные segments"):
        found = [_parse_segment(raw) for raw in reply["segments"]]
        segments = merge_same_voice(found) if merge else found
        vectors = speaker_vectors(segments)
    ordered = sorted(segments, key=lambda seg: seg.start)
    speakers = dict.fromkeys(seg.speaker for seg in ordered)
    names = {speaker: f"S{i}" for i, speaker in enumerate(speakers, 1)}
    return Diarization(segments=tuple(ordered), vectors=vectors).renamed(names)


def transcribe(wav: Path, lang: str) -> tuple[tuple[Word, ...], str]:
    """Words and the language the engine reports, or "auto"."""
    flags = ["--word-timestamps", "--model-version", "ultra"]
    flags += [] if lang == "auto" else ["--language", lang]
    with _engine("transcribe", wav, *flags, "--output-json") as result:
        reply, _ = result()
    with parsing("некорректные wordTimings"):
        words = [_parse_word(raw) for raw in reply["wordTimings"]]
        return tuple(sorted(words, key=lambda w: w["start"])), reply.get("language") or "auto"


def _parse_word(raw: Any) -> Word:
    start, end = _parse_span(raw["startTime"], raw["endTime"])
    if not raw["word"].strip():
        raise ValueError("пустое слово")
    return {"start": start, "end": end, "text": raw["word"]}
