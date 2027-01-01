"""FluidAudio: who speaks when (diarization), and saving a speaker under a name."""

import json
import sys
import tempfile
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple

from . import RunError, parsing
from .media import prepare, run_cmd
from .voices import (
    Segment,
    Vector,
    Voice,
    add_voice,
    load_voices,
    match_speakers,
    merge_same_voice,
    normalize,
    speaker_vectors,
)

_IN_REPO = Path(__file__).resolve().parents[2] / "vendor/fluidaudiocli"
_INSTALLED = Path(sys.prefix) / "share/transcribe/vendor/fluidaudiocli"
BINARY = _IN_REPO if _IN_REPO.exists() else _INSTALLED


class Diarization(NamedTuple):
    segments: Sequence[Segment]
    vectors: Mapping[str, Vector]


def diarize(wav: Path, speakers: str, voices: Mapping[str, Voice]) -> Diarization:
    """GigaAM runs on the Metal GPU meanwhile, so the diarizer stays on the Neural Engine."""
    count = [] if speakers == "auto" else ["--num-speakers", speakers]
    with tempfile.TemporaryDirectory() as tmp:
        reply = Path(tmp) / "reply.json"
        flags = ["--mode", "offline", "--compute-units", "ane", *count, "--output", reply]
        try:
            run_cmd([BINARY, "process", wav, *flags])
        except RunError as exc:
            if "noSpeechDetected" in str(exc):
                return Diarization((), {})
            raise
        with parsing("некорректные segments"):
            raw: Any = json.loads(reply.read_text(encoding="utf-8"))
            segments: Sequence[Segment] = sorted(_parse_segment(item) for item in raw["segments"])
            if speakers == "auto":
                segments = merge_same_voice(segments)
            vectors = speaker_vectors(segments)
    found = dict.fromkeys(seg.speaker for seg in segments)
    names = {speaker: f"S{i}" for i, speaker in enumerate(found, 1)}
    names |= match_speakers(vectors, voices)
    return Diarization(
        [seg._replace(speaker=names[seg.speaker]) for seg in segments],
        {names[speaker]: vec for speaker, vec in vectors.items()},
    )


def _parse_segment(raw: Any) -> Segment:
    start, end = float(raw["startTimeSeconds"]), float(raw["endTimeSeconds"])
    embedding = tuple(float(v) for v in raw["embedding"])
    return Segment(start, end, str(raw["speakerId"]), embedding)


def _load(source: str) -> Diarization:
    """Speakers of a recording, or of its saved scan or transcript folder."""
    path = Path(source).expanduser()
    path = path / "manifest.json" if path.is_dir() else path
    if path.suffix.lower() != ".json":
        with tempfile.TemporaryDirectory() as tmp:
            return diarize(prepare(source, Path(tmp)).audio, "auto", {})
    with parsing(f"нет speaker_embeddings в {path}"):
        saved: Any = json.loads(path.read_text(encoding="utf-8"))
        segments = [
            Segment(float(a), float(b), str(who)) for a, b, who in saved.get("segments", ())
        ]
        vectors = {name: normalize(vec) for name, vec in saved["speaker_embeddings"].items()}
        return Diarization(segments, vectors)


def scan_voices(source: str) -> dict[str, object]:
    """Who speaks in a recording, without transcribing it.

    A saved scan (.json) is matched against the current voices again, without the audio.
    """
    segments, vectors = _load(source)
    if vectors and not segments:
        raise RunError(f"в {source} нет segments: сканируйте саму запись")
    seconds = Counter[str]()
    for seg in segments:
        seconds[seg.speaker] += seg.end - seg.start  # pyright: ignore[reportArgumentType]
    store = load_voices()
    names = match_speakers(vectors, store)
    return {
        "speakers": {k: {"name": names.get(k), "seconds": round(v, 1)} for k, v in seconds.items()},
        "segments": [[round(s.start, 2), round(s.end, 2), s.speaker] for s in segments],
        "speaker_embeddings": {k: [round(x, 5) for x in v] for k, v in vectors.items()},
        "known_voices": sorted(store),
    }


def enroll_voice(name: str, source: str, speaker: str | None = None) -> tuple[str, int]:
    """Save a voice from a transcript folder, a scan or a recording; returns (label, samples)."""
    vectors = _load(source).vectors
    label = speaker or (next(iter(vectors)) if len(vectors) == 1 else "")
    if label not in vectors:
        raise RunError(f"укажите --speaker, один из: {', '.join(vectors) or 'голосов нет'}")
    return label, add_voice(name.strip(), vectors[label])
