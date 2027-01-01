"""FluidAudio: who speaks when (diarization)."""

from __future__ import annotations

import json
import math
import re
import sys
import tempfile
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from . import RunError, parsing
from .media import spawn
from .voices import Segment, Vector, VoiceStore, match_speakers, merge_same_voice, speaker_vectors

_IN_REPO = Path(__file__).resolve().parents[2] / "vendor/fluidaudiocli"
_INSTALLED = Path(sys.prefix) / "share/transcribe/vendor/fluidaudiocli"
BINARY = _IN_REPO if _IN_REPO.exists() else _INSTALLED

type SpeakerCount = Literal["auto"] | int
type Speakers = Literal["off"] | SpeakerCount


@dataclass(frozen=True, slots=True)
class Diarization:
    segments: tuple[Segment, ...] = ()
    vectors: Mapping[str, Vector] = field(default_factory=dict[str, Vector])
    error: str | None = None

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
    if not re.fullmatch(r"[1-9]\d{0,8}", value, re.ASCII):
        raise RunError("--speakers: укажите auto, off или число")
    return int(value)


@contextmanager
def diarizing(
    wav: Path, speakers: SpeakerCount, voices: VoiceStore
) -> Generator[Callable[[], Diarization]]:
    """Diarize in the background; the yielded function waits for the outcome.

    GigaAM runs on the Metal GPU, so the diarizer stays on the Neural Engine.
    """
    count = [] if speakers == "auto" else ["--num-speakers", str(speakers)]
    with tempfile.TemporaryDirectory(prefix="engine_") as tmp:
        reply = Path(tmp) / "reply.json"
        flags = ["--mode", "offline", "--compute-units", "ane", *count, "--output", reply]
        with spawn([BINARY, "process", wav, *flags]) as wait:

            def finish() -> Diarization:
                wait()
                diar = _parse_diarization(reply, merge=speakers == "auto")
                return diar.renamed(match_speakers(diar.vectors, voices))

            yield finish


def diarize(wav: Path, speakers: SpeakerCount, voices: VoiceStore) -> Diarization:
    with diarizing(wav, speakers, voices) as finish:
        return finish()


def _parse_segment(raw: Any) -> Segment:
    start, end = float(raw["startTimeSeconds"]), float(raw["endTimeSeconds"])
    if not 0 <= start <= end < math.inf:
        raise ValueError(f"некорректный таймкод {start}–{end}")
    embedding = tuple(float(v) for v in raw.get("embedding") or ())
    quality = float(raw.get("qualityScore", 1.0))
    return Segment(start, end, str(raw["speakerId"]), quality, embedding)


def _parse_diarization(reply: Path, *, merge: bool) -> Diarization:
    with parsing("некорректные segments"):
        data = json.loads(reply.read_text(encoding="utf-8"))
        found = [_parse_segment(raw) for raw in data["segments"]]
        segments = merge_same_voice(found) if merge else found
        vectors = speaker_vectors(segments)
    ordered = sorted(segments, key=lambda seg: seg.start)
    speakers = dict.fromkeys(seg.speaker for seg in ordered)
    names = {speaker: f"S{i}" for i, speaker in enumerate(speakers, 1)}
    return Diarization(segments=tuple(ordered), vectors=vectors).renamed(names)
