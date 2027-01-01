"""Voices: who speaks in a recording, and saving a speaker under a name."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from . import RunError, parsing
from .artifacts import OutDir, publish, rename_speaker
from .fluid import Diarization, SpeakerCount, diarize
from .media import LocalFile, prepare
from .voices import Segment, Vector, add_voice, load_voices, match_speakers, normalize, voices_path


def _diarize_media(path: Path, speakers: SpeakerCount) -> Diarization:
    with tempfile.TemporaryDirectory(prefix="transcribe-voice-") as tmp:
        media = prepare(LocalFile(path.resolve()), Path(tmp), "mono", denoise=False)
        return diarize(media.tracks[0], speakers, {})


def _load_scan(path: Path) -> Diarization:
    with parsing(f"некорректный результат scan {path}"):
        saved: Any = json.loads(path.read_text(encoding="utf-8"))
        segments = tuple(Segment(float(a), float(b), str(who)) for a, b, who in saved["segments"])
        vectors = {name: normalize(vec) for name, vec in saved["speaker_embeddings"].items()}
        return Diarization(segments=segments, vectors=vectors)


def scan_voices(source: str) -> dict[str, object]:
    """Who speaks in a recording, without transcribing it.

    A saved scan (.json) is matched against the current voices again, without the audio.
    `enroll_voice` accepts the saved scan as a source.
    """
    path = Path(source).expanduser()
    if not path.is_file():
        raise RunError(f"источник не найден: {source}")
    try:
        diar = _load_scan(path) if path.suffix.lower() == ".json" else _diarize_media(path, "auto")
    except RunError as exc:
        if "noSpeechDetected" not in str(exc):
            raise
        diar = Diarization()
    seconds: dict[str, float] = {}
    for seg in diar.segments:
        seconds[seg.speaker] = seconds.get(seg.speaker, 0.0) + seg.end - seg.start
    store = load_voices(voices_path())
    names = match_speakers(diar.vectors, store)
    return {
        "speakers": {k: {"name": names.get(k), "seconds": round(v, 1)} for k, v in seconds.items()},
        "segments": [[round(s.start, 2), round(s.end, 2), s.speaker] for s in diar.segments],
        "speaker_embeddings": {k: [round(x, 5) for x in v] for k, v in diar.vectors.items()},
        "known_voices": sorted(store),
    }


def enroll_voice(name: str, source: str, speaker: str | None = None) -> tuple[str, int]:
    """Save a voice from a transcript folder, a scan or a recording; returns (label, samples)."""
    name, path = name.strip(), Path(source).expanduser()
    if path.is_dir():
        path /= "manifest.json"
    if not path.is_file():
        raise RunError(f"источник не найден: {path}")
    if path.suffix.lower() == ".json":
        with parsing(f"нет speaker_embeddings в {path}"):
            saved: Any = json.loads(path.read_text(encoding="utf-8"))
            vectors = {str(k): normalize(vec) for k, vec in saved["speaker_embeddings"].items()}
    else:
        vectors = dict(_diarize_media(path, "auto" if speaker else 1).vectors)
    label, vector = _pick(vectors, speaker)
    is_transcript = path.name == "manifest.json" and (path.parent / "transcript.json").is_file()
    renamed = rename_speaker(path.parent, label, name) if is_transcript and name != label else {}
    samples = add_voice(voices_path(), name, vector)
    if renamed:
        publish(OutDir(path.parent, overwrite=True), renamed)
    return label, samples


def _pick(vectors: dict[str, Vector], speaker: str | None) -> tuple[str, Vector]:
    labels = [speaker] if speaker else list(vectors)
    if len(labels) != 1 or labels[0] not in vectors:
        raise RunError(f"укажите --speaker, один из: {', '.join(vectors) or 'голосов нет'}")
    return labels[0], vectors[labels[0]]
