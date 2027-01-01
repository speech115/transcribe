"""The files of a finished transcript: rendering, atomic publishing, renaming a speaker."""

from __future__ import annotations

import json
import os
import re
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from . import RunError, Word, parsing
from .fluid import Diarization
from .media import LocalFile, Media, Source, YouTube
from .turns import Turn, build_turns

Engine = Literal["gigaam", "parakeet"]
SubtitleFormat = Literal["srt", "vtt"]

ENGINE_LABELS: Mapping[Engine, str] = {
    "gigaam": "gigaam-mlx-multilingual_v2",
    "parakeet": "fluidaudio-parakeet-ultra",
}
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
    engine: Engine
    language: str
    asr_s: float
    diarization: Diarization

    @property
    def speakers(self) -> int:
        return max(len({seg.speaker for seg in self.diarization.segments}), 1)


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
    diar, several = transcript.diarization, transcript.speakers > 1
    turns = build_turns(transcript.words, diar.segments)
    cues = build_turns(transcript.words, diar.segments, max_chars=80, max_duration=6.0)
    label = ENGINE_LABELS[transcript.engine]
    name = source.url if isinstance(source, YouTube) else source.path.name
    facts = {
        "speakers": transcript.speakers,
        "language": transcript.language,
        "engine": f"{label} + fluidaudio-offline" if several else label,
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
        "timings_s": {
            "prep_s": round(media.prep_s, 1),
            "asr_s": round(transcript.asr_s, 1),
            "diar_s": None if diar.status == "skipped" else round(diar.elapsed_s, 1),
            "total_s": round(time.perf_counter() - media.started, 1),
        },
        "asr_engine": transcript.engine,
        "words": len(transcript.words),
        "turns": len(turns),
        "diarization": _diarization_info(diar),
        **_speaker_embeddings(diar),
        **({"channels": "split"} if len(media.tracks) > 1 else {}),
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


def _diarization_info(diar: Diarization) -> dict[str, object]:
    fallback = "channels" if diar.segments else "single-speaker"
    return {
        "requested": diar.requested,
        "status": diar.status,
        "fallback": fallback if diar.status == "failed" else None,
        "error": diar.error,
    }


def _speaker_embeddings(diar: Diarization) -> dict[str, object]:
    rounded = {name: [round(v, 5) for v in vec] for name, vec in sorted(diar.vectors.items())}
    return {"speaker_embeddings": rounded} if rounded else {}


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


def rename_speaker(folder: Path, old: str, new: str) -> dict[str, str]:
    """Artifacts of a finished transcript with one speaker label replaced."""
    with parsing(f"не удалось обновить расшифровку {folder}"):
        files = {
            path.name: path.read_text(encoding="utf-8")
            for path in (folder / name for name in ARTIFACT_NAMES)
            if path.is_file()
        }
        data: Any = json.loads(files["transcript.json"])
        manifest: Any = json.loads(files["manifest.json"])
        vectors = manifest["speaker_embeddings"]
        items = [*data["turns"], *data["words"]]
        if new in vectors or any(item.get("speaker") == new for item in items):
            raise RunError(f"в {folder} уже есть спикер {new}")
        for item in items:
            if item.get("speaker") == old:
                item["speaker"] = new
            if "overlap" in item:
                item["overlap"] = [new if name == old else name for name in item["overlap"]]
        manifest["speaker_embeddings"] = {new if k == old else k: v for k, v in vectors.items()}
    files["transcript.json"], files["manifest.json"] = _to_json(data), _to_json(manifest)
    label = re.compile(rf"( · |\(\+|, ){re.escape(old)}(?= \(\+|, |\)|\])")
    tag = re.compile(r"^\*\*\[[\d:]+ · .+?\]\*\* ", re.MULTILINE)
    cue = re.compile(rf"( --> [^\n]+\n){re.escape(old)}: ")
    for name, text in files.items():
        if name.endswith(".md"):
            files[name] = tag.sub(lambda m: label.sub(lambda n: n[1] + new, m[0]), text)
        elif name.endswith((".srt", ".vtt")):
            files[name] = cue.sub(lambda m: f"{m[1]}{new}: ", text)
    return files
