"""The files of a finished transcript: rendering and atomic publishing."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from . import RunError, Word
from .fluid import Diarization
from .media import LocalFile, Media, Source, YouTube
from .turns import Turn, build_turns

SubtitleFormat = Literal["srt", "vtt"]

ENGINE = "gigaam-mlx-multilingual_v2"
ARTIFACT_NAMES = (
    "transcript.md",
    "transcript.json",
    "manifest.json",
    "transcript.srt",
    "transcript.vtt",
)


@dataclass(frozen=True, slots=True)
class OutDir:
    path: Path
    overwrite: bool = False


@dataclass(frozen=True, slots=True)
class Transcript:
    words: tuple[Word, ...]
    language: str
    diarization: Diarization | None = None  # None: not asked for

    @property
    def speakers(self) -> int:
        segments = self.diarization.segments if self.diarization else ()
        return max(len({seg.speaker for seg in segments}), 1)


def format_duration(seconds: float) -> str:
    minutes, sec = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02}:{sec:02}" if hours else f"{minutes:02}:{sec:02}"


def _to_json(data: object) -> str:
    return json.dumps(data, ensure_ascii=False, indent=2)


def render(
    source: Source,
    media: Media,
    transcript: Transcript,
    formats: Sequence[SubtitleFormat] = (),
    details: Mapping[str, object] | None = None,
) -> dict[str, str]:
    """Contents by file name. `details` go to the manifest as they are."""
    diar, several = transcript.diarization or Diarization(), transcript.speakers > 1
    turns = build_turns(transcript.words, diar.segments)
    cues = build_turns(transcript.words, diar.segments, max_chars=80, max_duration=6.0)
    vectors = {name: [round(v, 5) for v in vec] for name, vec in sorted(diar.vectors.items())}
    name = source.url if isinstance(source, YouTube) else source.path.name
    facts = {
        "speakers": transcript.speakers,
        "language": transcript.language,
        "engine": f"{ENGINE} + fluidaudio-offline" if several else ENGINE,
        "generated": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }
    meta = {
        "source": name,
        "source_path": str(source.path) if isinstance(source, LocalFile) else None,
        "duration": media.duration,
        **facts,
        "subtitle_formats": list(formats),
    }
    manifest = {
        **meta,
        "words": len(transcript.words),
        "turns": len(turns),
        "diarization": _diarization_info(transcript.diarization),
        **({"speaker_embeddings": vectors} if vectors else {}),
        **(details or {}),
    }
    duration = format_duration(media.duration)
    header = {"source": json.dumps(name, ensure_ascii=False), "duration": duration, **facts}
    return {
        "transcript.md": _markdown(header, turns, several=several),
        "transcript.json": _to_json({**meta, "turns": turns, "words": transcript.words}),
        "manifest.json": _to_json(manifest),
        **{f"transcript.{fmt}": _subtitles(cues, fmt, several=several) for fmt in formats},
    }


def _diarization_info(diar: Diarization | None) -> dict[str, object]:
    error = diar.error if diar else None
    return {
        "requested": diar is not None,
        "status": "failed" if error else "success" if diar else "skipped",
        "fallback": "single-speaker" if error else None,
        "error": error,
    }


def _markdown(header: Mapping[str, object], turns: Sequence[Turn], *, several: bool) -> str:
    lines = ["---", *(f"{key}: {value}" for key, value in header.items()), "---"]
    paragraphs = ["\n".join(lines)]
    for turn in turns:
        who = f" · {turn['speaker']}" if several and turn["speaker"] else ""
        over = f" (+{', '.join(turn.get('overlap', ()))})" if who and "overlap" in turn else ""
        paragraphs.append(f"**[{format_duration(turn['start'])}{who}{over}]** {turn['text']}")
    return "\n\n".join(paragraphs).rstrip() + "\n"


def _subtitles(cues: Sequence[Turn], fmt: SubtitleFormat, *, several: bool) -> str:
    def stamp(seconds: float) -> str:
        total, ms = divmod(round(seconds * 1000), 1000)
        clock = f"{total // 3600:02}:{total // 60 % 60:02}:{total % 60:02}"
        return f"{clock},{ms:03}" if fmt == "srt" else f"{clock}.{ms:03}"

    blocks = ["WEBVTT"] if fmt == "vtt" else []
    for number, cue in enumerate(cues, 1):
        index = f"{number}\n" if fmt == "srt" else ""
        who = f"{cue['speaker'] or 'UNKNOWN'}: " if several else ""
        blocks.append(f"{index}{stamp(cue['start'])} --> {stamp(cue['end'])}\n{who}{cue['text']}")
    return "\n\n".join(blocks) + "\n"


def check_output(out: OutDir) -> None:
    folder = out.path
    if folder.exists() and not folder.is_dir():
        raise RunError(f"output is not a directory: {folder}")
    for path in (folder / name for name in ARTIFACT_NAMES):
        if path.is_dir() and not path.is_symlink():
            raise RunError(f"expected an artifact file, found directory: {path}")
        if not out.overwrite and os.path.lexists(path):
            raise RunError("output already exists; use --overwrite")


def publish(out: OutDir, files: Mapping[str, str]) -> None:
    check_output(out)
    folder = out.path
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".transcribe-", dir=folder) as tmp:
        for name, text in files.items():
            (Path(tmp) / name).write_text(text, encoding="utf-8")
        for name in set(ARTIFACT_NAMES) - files.keys():
            (folder / name).unlink(missing_ok=True)
        for name in files:
            os.replace(Path(tmp) / name, folder / name)
