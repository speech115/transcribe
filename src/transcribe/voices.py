from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime
from itertools import combinations
from pathlib import Path
from typing import Any, NamedTuple

from . import RunError, parsing

type Vector = tuple[float, ...]

# The closest pair of different people among 18 enrolled voices scores 0.61, and one person
# whose sound changed mid-call scored 0.73 against themselves.
SAME_VOICE_MIN = 0.70
KNOWN_VOICE_MIN = 0.68


class Segment(NamedTuple):
    start: float
    end: float
    speaker: str
    quality: float = 1.0
    embedding: Vector = ()


class Voice(NamedTuple):
    vector: Vector
    samples: int


type VoiceStore = Mapping[str, Voice]


def normalize(vec: Iterable[float]) -> Vector:
    """Unit vector, or () when there is no direction to keep."""
    values = tuple(vec)
    norm = math.hypot(*values)
    return tuple(v / norm for v in values) if 0 < norm < math.inf else ()


def similarity(a: Vector, b: Vector) -> float:
    return math.sumprod(a, b) if len(a) == len(b) else 0.0


def speaker_vectors(segments: Iterable[Segment]) -> dict[str, Vector]:
    """Mean voice of every speaker, weighted by segment length."""
    sums: dict[str, list[float]] = {}
    for seg in segments:
        if seg.embedding:
            weight = max(seg.end - seg.start, 0.1)
            total = sums.get(seg.speaker, [0.0] * len(seg.embedding))
            pairs = zip(total, seg.embedding, strict=True)
            sums[seg.speaker] = [acc + weight * v for acc, v in pairs]
    return {speaker: vec for speaker, total in sums.items() if (vec := normalize(total))}


def merge_same_voice(segments: Sequence[Segment]) -> Sequence[Segment]:
    """Join speakers whose voices are too alike to be two people.

    The engine splits one person in two when their sound changes mid-call, for example
    after they move away from the microphone.
    """
    vectors = speaker_vectors(segments)
    score, keep, drop = max(
        ((similarity(vectors[a], vectors[b]), a, b) for a, b in combinations(vectors, 2)),
        default=(0.0, "", ""),
    )
    if score < SAME_VOICE_MIN:
        return segments
    return merge_same_voice(
        [seg._replace(speaker=keep) if seg.speaker == drop else seg for seg in segments]
    )


def match_speakers(vectors: Mapping[str, Vector], store: VoiceStore) -> dict[str, str]:
    """One-to-one speaker names, the closest pairs first."""
    scored = (
        (similarity(vec, voice.vector), speaker, name)
        for speaker, vec in vectors.items()
        for name, voice in store.items()
    )
    names: dict[str, str] = {}
    for score, speaker, name in sorted(scored, reverse=True):
        if score >= KNOWN_VOICE_MIN and speaker not in names and name not in names.values():
            names[speaker] = name
    return names


def voices_path() -> Path:
    default = "~/.config/transcribe/voices.json"
    return Path(os.environ.get("TRANSCRIBE_VOICES", "").strip() or default).expanduser()


def _parse_voice(name: str, item: Any) -> Voice:
    voice = Voice(normalize(item["embedding"]), int(item.get("samples", 1)))
    if not name.strip() or not voice.vector or voice.samples < 1:
        raise ValueError(f"некорректная запись голоса {name!r}")
    return voice


def load_voices(path: Path) -> dict[str, Voice]:
    if not path.is_file():
        return {}
    with parsing(f"некорректный файл голосов {path}"):
        data: Any = json.loads(path.read_text(encoding="utf-8"))
        return {name.strip(): _parse_voice(name, item) for name, item in data["voices"].items()}


def _save_voices(path: Path, store: VoiceStore) -> None:
    updated = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    voices = {
        name: {
            "embedding": [round(v, 6) for v in voice.vector],
            "samples": voice.samples,
            "updated": updated,
        }
        for name, voice in sorted(store.items())
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".voices-", dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        text = json.dumps({"version": 1, "voices": voices}, ensure_ascii=False, indent=2)
        staged.write_text(text + "\n", encoding="utf-8")
        staged.chmod(0o600)
        os.replace(staged, path)


def add_voice(path: Path, name: str, vector: Iterable[float]) -> int:
    """Average a new sample into the named voice; returns how many samples it has now."""
    name, vec = name.strip(), normalize(vector)
    if not name or not vec:
        raise RunError("пустое имя или некорректный вектор голоса")
    store = load_voices(path)
    old = store.get(name)
    if old and len(old.vector) == len(vec):
        pairs = zip(old.vector, vec, strict=True)
        mean = normalize(a * old.samples + b for a, b in pairs)
        voice = Voice(mean or vec, old.samples + 1)
    else:
        voice = Voice(vec, 1)
    _save_voices(path, {**store, name: voice})
    return voice.samples


def remove_voice(path: Path, name: str) -> None:
    store = load_voices(path)
    if name.strip() not in store:
        raise RunError(f"голос не найден: {name}")
    del store[name.strip()]
    _save_voices(path, store)
